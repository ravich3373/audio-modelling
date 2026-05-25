"""File-MIL trainer. Reuses DLVM model + shared eval; only changes the dataset
(file-grouped) and the loss (file-level MIL).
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
from src.dlvm import DLVMConfig, DLVM
from .dataset import FileBatchDataset, collate_file_batch
from .loss import MILLoss
from .sequence_model import WindowSeqTransformer


def _maybe_diagnose(cfg, store, exp_dir, device):
    if not getattr(cfg, "run_diagnostics", False):
        return
    try:
        best = Path(exp_dir) / "best_model.pt"
        if not best.exists(): return
        model = DLVM(cfg, store.num_sites, store.perch_col).to(device)
        model.load_state_dict(torch.load(best, map_location=device))
        from src.post_train_analysis import write_analysis
        write_analysis(exp_dir, model=model, device=device)
    except Exception as e:
        import traceback; traceback.print_exc(); print(f"[file_mil] diagnostics FAILED: {e}")


def run_file_mil_training(cfg: DLVMConfig, mil_cfg: dict):
    """Train DLVM with file-level MIL loss.

    mil_cfg: dict with keys: agg, lambda_window, label_smoothing, file_batch_size
    """
    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed)
    device = torch.device(f"cuda:{cfg.gpu}" if torch.cuda.is_available() else "cpu")
    exp_dir = Path(cfg.output_dir) / cfg.experiment_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(exp_dir / "config.json")
    (exp_dir / "mil_cfg.json").write_text(json.dumps(mil_cfg, indent=2))

    store = PerchFeatureStore(cfg.feat_dir, preload_logits=cfg.preload_logits)
    train_ds = FileBatchDataset(store, cfg, "train")
    val_ds = PerchWindowDataset(store, cfg, "val")    # standard val (window-level eval)
    file_bs = mil_cfg.get("file_batch_size", 8)
    train_loader = DataLoader(train_ds, batch_size=file_bs, shuffle=True,
                              num_workers=cfg.num_workers, pin_memory=cfg.pin_memory,
                              drop_last=True, persistent_workers=cfg.num_workers > 0,
                              collate_fn=collate_file_batch)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size * 2, shuffle=False, num_workers=cfg.num_workers)
    eval_bundle = _load_eval_bundle(cfg, store)

    model = DLVM(cfg, store.num_sites, store.perch_col).to(device)
    if getattr(cfg, "teacher_ckpt", "") and getattr(cfg, "init_from_teacher", False):
        model.load_state_dict(torch.load(cfg.teacher_ckpt, map_location=device), strict=False)
        print(f"[file_mil] init from teacher_ckpt={cfg.teacher_ckpt} (strict=False)")
    # Optional ProtoSSM-style sequence model over windows
    seq_model = None
    if mil_cfg.get("seq_model", False):
        seq_model = WindowSeqTransformer(
            n_classes=cfg.num_classes,
            d_model=mil_cfg.get("seq_d_model", 192),
            nhead=mil_cfg.get("seq_nhead", 4),
            n_layers=mil_cfg.get("seq_n_layers", 2),
            residual=True,
        ).to(device)
        print(f"[file_mil] sequence model: WindowSeqTransformer "
              f"d={mil_cfg.get('seq_d_model', 192)} L={mil_cfg.get('seq_n_layers', 2)} (residual+gated)")
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_seq = sum(p.numel() for p in seq_model.parameters()) if seq_model else 0
    print(f"[file_mil] {cfg.experiment_name} | DLVM params {n_params/1e6:.2f}M + seq {n_seq/1e6:.2f}M "
          f"| files={len(train_ds)} val_windows={len(val_ds)} | MIL agg={mil_cfg.get('agg', 'linear_softmax')} "
          f"λwin={mil_cfg.get('lambda_window', 0.0)} batch_files={file_bs}")
    criterion = MILLoss(agg=mil_cfg.get("agg", "linear_softmax"),
                         lambda_window=mil_cfg.get("lambda_window", 0.0),
                         label_smoothing=mil_cfg.get("label_smoothing", 0.0)).to(device)
    all_params = list(model.parameters()) + list(criterion.parameters())
    if seq_model is not None: all_params += list(seq_model.parameters())
    optimizer = torch.optim.AdamW(all_params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = _build_scheduler(optimizer, cfg, len(train_loader))
    scaler = GradScaler("cuda", enabled=cfg.mixed_precision)
    ema = ModelEMA(model, decay=cfg.ema_decay, schedule="constant") if cfg.use_ema else None

    history, best, gstep = [], -1.0, 0
    for epoch in range(cfg.epochs):
        t0 = time.time(); model.train()
        losses, file_losses, win_losses = [], [], []
        for b in train_loader:
            sp = b["spatial"].to(device); lg = b["logits"].to(device)
            wl = b["win_label"].to(device); fl = b["file_label"].to(device)
            h = b["hour"].to(device); s = b["site"].to(device); mo = b["month"].to(device)
            valid = b["valid"].to(device)                                # (B, N)
            B, N = valid.shape
            # Flatten (B, N, ...) → (B*N, ...) to push through DLVM (which is window-level)
            sp_flat = sp.view(B * N, *sp.shape[2:])
            lg_flat = lg.view(B * N, lg.shape[-1])
            h_flat = h.view(-1); s_flat = s.view(-1); mo_flat = mo.view(-1)
            optimizer.zero_grad(set_to_none=True)
            with autocast("cuda", enabled=cfg.mixed_precision):
                window_logits_flat = model(sp_flat, lg_flat, h_flat, s_flat, mo_flat)
                window_logits = window_logits_flat.view(B, N, -1)
                # Optional cross-window sequence model (ProtoSSM stand-in)
                if seq_model is not None:
                    window_logits = seq_model(window_logits, valid=valid)
                loss, comp = criterion(window_logits, wl, fl, valid)
            scaler.scale(loss).backward()
            if cfg.clip_grad > 0:
                scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_grad)
            scaler.step(optimizer); scaler.update()
            if ema is not None: ema.step(model, global_step=gstep)
            losses.append(float(loss.detach())); file_losses.append(comp["file_mil"])
            if "window_bce" in comp: win_losses.append(comp["window_bce"])
            gstep += 1
        if scheduler is not None: scheduler.step()

        ev = evaluate_all(model, val_loader, eval_bundle, device, cfg, ema)
        stats = {"epoch": epoch, "train_loss": float(np.mean(losses)),
                 "file_mil": float(np.mean(file_losses)),
                 "ss_auc": ev["ss_auc"], "ss_ap": ev["ss_ap"], "select": ev["select"],
                 "lr": optimizer.param_groups[0]["lr"], "time": time.time() - t0}
        if win_losses: stats["window_bce"] = float(np.mean(win_losses))
        if "full_auc" in ev: stats["mosaic_auc"] = ev["mosaic_auc"]; stats["full_auc"] = ev["full_auc"]
        history.append(stats)
        print(f"ep {epoch:03d} loss {stats['train_loss']:.4f} | file {stats['file_mil']:.4f}"
              + (f" win {stats['window_bce']:.4f}" if win_losses else "")
              + f" | ss_auc {ev['ss_auc']:.4f}"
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
                {"epoch": epoch, "select": best, "ss_auc": ev["ss_auc"], "full_auc": ev.get("full_auc")}, indent=2))
    print(f"[file_mil] done. best select={best:.4f} -> {exp_dir}/best_model.pt")
    _maybe_diagnose(cfg, store, exp_dir, device)
    return best
