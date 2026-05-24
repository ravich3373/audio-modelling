"""LEVM trainer. Reuses src/dlvm/ infrastructure (PerchFeatureStore, PerchWindowDataset, evaluate_all,
_load_eval_bundle, run_diagnostics, _build_scheduler, ModelEMA, _class_balanced_sampler) — only the
forward signature differs, so the trainer body mirrors run_dlvm_training.
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler

from src.ema import ModelEMA
from src.perch_decoder.dataset import PerchFeatureStore, PerchWindowDataset
from src.perch_decoder.trainer import _build_scheduler, evaluate_all, _load_eval_bundle
from src.perch_decoder.diagnostics import run_diagnostics
from src.dlvm.trainer import _class_balanced_sampler                           # reuse: effective-number sampler
from .config import LEVMConfig
from .model import LatentEventModel
from .loss import LEVMLoss


def _diagnose_alpha_A(model, exp_dir, class_map_csv: str = "experiments/perch_eval/class_map.csv"):
    """Write LEVM-specific diagnostics: per-class residual gate α, top-A entries per y1 class, A drift
    from sparse-identity init. Goes into `exp_dir/levm_diag.md` (in addition to the shared diagnostics.md)."""
    import pandas as pd
    cmap = pd.read_csv(class_map_csv).sort_values("our_id").reset_index(drop=True)
    A = model.A.detach().cpu().numpy()                                          # (Y, C)
    alpha = torch.sigmoid(model.residual_gate_logit).detach().cpu().numpy()     # (Y,)
    perch_col = cmap.perch_class_id.values.astype(np.int64)

    lines = ["# LEVM diagnostics\n", "## Residual gate α per y1 class (sigmoid of g)\n"]
    in_perch = perch_col >= 0
    lines.append(f"- not-in-Perch (n=31): α mean {alpha[~in_perch].mean():.3f} median {np.median(alpha[~in_perch]):.3f}\n")
    lines.append(f"- in-Perch (n=203):   α mean {alpha[in_perch].mean():.3f} median {np.median(alpha[in_perch]):.3f}\n")
    lines.append(f"  -> if working correctly, not-in-Perch α >> in-Perch α (residual is the only path for y2)\n")

    lines.append("\n## Top-3 contributing canonical (z) classes per y1 class\n")
    lines.append("our_id | label | top1_c | A[top1] | top2_c | A[top2] | top3_c | A[top3]\n")
    lines.append("-------|-------|--------|---------|--------|---------|--------|--------\n")
    for j in range(min(20, len(cmap))):                                         # first 20 classes for brevity
        row = A[j]
        topk = np.argsort(np.abs(row))[::-1][:3]
        lab = cmap.iloc[j]["common_name"]
        lines.append(f"{j} | {lab} | {topk[0]} | {row[topk[0]]:.2f} | {topk[1]} | {row[topk[1]]:.2f} | {topk[2]} | {row[topk[2]]:.2f}\n")

    lines.append("\n## A drift from sparse-identity init\n")
    A_init = np.zeros_like(A)
    valid = perch_col >= 0
    A_init[np.where(valid)[0], perch_col[valid].clip(min=0)] = 5.0
    drift = np.abs(A - A_init).mean()
    init_norm = np.abs(A_init).mean()
    lines.append(f"- mean |A - A_init| = {drift:.4f} (init mean |A_init| = {init_norm:.4f})\n")
    lines.append(f"- mean |A| (final)  = {np.abs(A).mean():.4f}  -> drift ratio {drift / (init_norm + 1e-8):.2f}\n")
    Path(exp_dir, "levm_diag.md").write_text("".join(lines))


def _maybe_diagnose(cfg, store, exp_dir, device):
    if not getattr(cfg, "run_diagnostics", False):
        return
    try:
        best = Path(exp_dir) / "best_model.pt"
        if not best.exists():
            print("[levm] no best_model.pt; skipping diagnostics"); return
        model = LatentEventModel(cfg, store.num_sites, store.perch_col).to(device)
        model.load_state_dict(torch.load(best, map_location=device))
        print("[levm] end-of-training diagnostics on best checkpoint...")
        R = run_diagnostics(cfg, store, None, device, exp_dir, model=model)     # shared per-class drift / mosaic AUC
        _diagnose_alpha_A(model, exp_dir)                                       # LEVM-specific A + α inspection
        print(f"[levm] diagnostics: shared mosaic AUC {R.get('decoder_mosaic_auc')} | LEVM α/A -> {exp_dir}/levm_diag.md")
    except Exception as e:
        import traceback; traceback.print_exc(); print(f"[levm] diagnostics FAILED (non-fatal): {e}")


def run_levm_training(cfg: LEVMConfig):
    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed)
    device = torch.device(f"cuda:{cfg.gpu}" if torch.cuda.is_available() else "cpu")
    exp_dir = Path(cfg.output_dir) / cfg.experiment_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(exp_dir / "config.json")

    store = PerchFeatureStore(cfg.feat_dir, preload_logits=cfg.preload_logits)
    train_ds = PerchWindowDataset(store, cfg, "train")
    val_ds = PerchWindowDataset(store, cfg, "val")
    sampler = _class_balanced_sampler(cfg, store, train_ds) if cfg.class_balanced else None
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=(sampler is None), sampler=sampler,
                              num_workers=cfg.num_workers, pin_memory=cfg.pin_memory, drop_last=True,
                              persistent_workers=cfg.num_workers > 0)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size * 2, shuffle=False, num_workers=cfg.num_workers)
    eval_bundle = _load_eval_bundle(cfg, store)

    model = LatentEventModel(cfg, store.num_sites, store.perch_col).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_perch_in = int((torch.as_tensor(store.perch_col) >= 0).sum())
    print(f"[levm] {cfg.experiment_name} | params {n_params/1e6:.2f}M (protohead alone: "
          f"{cfg.num_canonical * cfg.num_prototypes * cfg.d_model / 1e6:.1f}M) | "
          f"train={len(train_ds)} val={len(val_ds)} | A_init: {n_perch_in}/{cfg.num_classes} mapped @ {cfg.init_A_val}")

    criterion = LEVMLoss(cfg).to(device)
    optimizer = torch.optim.AdamW(list(model.parameters()) + list(criterion.parameters()),
                                  lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = _build_scheduler(optimizer, cfg, len(train_loader))
    scaler = GradScaler("cuda", enabled=cfg.mixed_precision)
    ema = ModelEMA(model, decay=cfg.ema_decay, schedule="constant") if cfg.use_ema else None

    history, best, gstep = [], -1.0, 0
    for epoch in range(cfg.epochs):
        t0 = time.time(); model.train()
        losses, y1s, zhs, zss, A_l1s, alpha_l1s = [], [], [], [], [], []
        for b in train_loader:
            sp = b["spatial"].to(device); lg = b["perch_logits"].to(device); y = b["label"].to(device).float()
            h, s, mo = b["hour"].to(device), b["site"].to(device), b["month"].to(device)
            optimizer.zero_grad(set_to_none=True)
            with autocast("cuda", enabled=cfg.mixed_precision):
                out = model.forward_train(sp, lg, h, s, mo)
                loss, comp = criterion(out, y, lg, model.perch_col, model.perch_mask,
                                       model.A, out["alpha"])
            scaler.scale(loss).backward()
            if cfg.clip_grad > 0:
                scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_grad)
            scaler.step(optimizer); scaler.update()
            if ema is not None: ema.step(model, global_step=gstep)
            losses.append(float(loss.detach()))
            y1s.append(comp["y1"]); zhs.append(comp["z_hard"]); zss.append(comp["z_soft"])
            A_l1s.append(comp["L1_A"]); alpha_l1s.append(comp["L1_alpha"])
            gstep += 1
        if scheduler is not None: scheduler.step()

        ev = evaluate_all(model, val_loader, eval_bundle, device, cfg, ema)
        # peek at α statistics each epoch — health signal
        with torch.no_grad():
            alpha_now = torch.sigmoid(model.residual_gate_logit).detach().cpu().numpy()
            in_perch = (model.perch_mask > 0.5).cpu().numpy()
            alpha_in = float(alpha_now[in_perch].mean())
            alpha_out = float(alpha_now[~in_perch].mean())
        stats = {
            "epoch": epoch, "train_loss": float(np.mean(losses)),
            "y1": float(np.mean(y1s)), "z_hard": float(np.mean(zhs)), "z_soft": float(np.mean(zss)),
            "L1_A": float(np.mean(A_l1s)), "L1_alpha": float(np.mean(alpha_l1s)),
            "alpha_in_perch": alpha_in, "alpha_not_in_perch": alpha_out,
            "ss_auc": ev["ss_auc"], "ss_ap": ev["ss_ap"], "select": ev["select"],
            "lr": optimizer.param_groups[0]["lr"], "time": time.time() - t0,
        }
        if "full_auc" in ev:
            stats["mosaic_auc"] = ev["mosaic_auc"]; stats["full_auc"] = ev["full_auc"]
        history.append(stats)
        print(f"ep {epoch:03d} loss {stats['train_loss']:.4f} | y1 {stats['y1']:.3f} z+ {stats['z_hard']:.3f} "
              f"zS {stats['z_soft']:.3f} | α_in {alpha_in:.3f} α_out {alpha_out:.3f} | ss_auc {ev['ss_auc']:.4f}"
              + (f" mosaic {ev['mosaic_auc']:.4f} full {ev['full_auc']:.4f} sel {ev['select']:.4f}" if "full_auc" in ev else "")
              + f" | {stats['time']:.0f}s")

        ed = exp_dir / "epochs" / f"epoch_{epoch:03d}"; ed.mkdir(parents=True, exist_ok=True)
        np.savez(ed / "ss_preds.npz", preds=ev["ss_preds"], targets=ev["ss_targs"])
        (ed / "metrics.json").write_text(json.dumps(stats, indent=2))
        (exp_dir / "history.json").write_text(json.dumps(history, indent=2))
        torch.save(model.state_dict(), exp_dir / "last_model.pt")
        if ema is not None: torch.save(ema.shadow, exp_dir / "ema_model.pt")
        if ev["select"] > best:
            best = ev["select"]
            torch.save(ema.shadow if ema is not None else model.state_dict(), exp_dir / "best_model.pt")
            (exp_dir / "best_metric.json").write_text(json.dumps(
                {"epoch": epoch, "select": best, "ss_auc": ev["ss_auc"], "full_auc": ev.get("full_auc"),
                 "alpha_in_perch": alpha_in, "alpha_not_in_perch": alpha_out}, indent=2))
    print(f"[levm] done. best select={best:.4f} -> {exp_dir}/best_model.pt")
    _maybe_diagnose(cfg, store, exp_dir, device)
    return best
