"""Phase 3 — Mean Teacher + FixMatch confidence (semi-supervised on labelled + 84k unlabelled ss).

Recipe (canonical from Tarvainen & Valpola 2017 + Sohn et al. 2020):
  - Student (trainable) initialised from a strong checkpoint (e.g. file_mil_v1).
  - Teacher (frozen-via-EMA) initialised from same checkpoint; updated each step as
        θ_teacher ← decay · θ_teacher + (1−decay) · θ_student
  - Per batch (labelled + unlabelled interleaved):
        L_sup  = BCE(student(x_labelled), y_labelled)
        L_cons = BCE(student(x_unlab), σ(teacher(x_unlab))) ·  mask
            where mask = (max_c σ(teacher(x_unlab))_c > τ)   # FixMatch confidence
        L_total = L_sup + λ · L_cons
  - Both streams use the same DLVM forward (single GPU, cached features).
  - We track ss_val every epoch + the first epoch where sel exceeds the teacher's sel
    (so we know when consistency training starts paying off, useful for the external
    "drop the val split + retrain through this epoch" trick).
"""
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler

from src.ema import ModelEMA
from src.perch_decoder.dataset import PerchFeatureStore, PerchWindowDataset
from src.perch_decoder.trainer import _build_scheduler, evaluate_all, _load_eval_bundle
from src.dlvm import DLVMConfig, DLVM
from src.dlvm.data import UnlabeledFeatureStore, UnlabeledWindowDataset


def _cycle(loader):
    while True:
        for b in loader: yield b


@torch.no_grad()
def _ema_update(teacher: torch.nn.Module, student: torch.nn.Module, decay: float):
    for tp, sp in zip(teacher.parameters(), student.parameters()):
        tp.data.mul_(decay).add_(sp.data, alpha=1.0 - decay)
    # Also EMA-update buffers (e.g., batch norm running stats) to keep teacher consistent
    for tb, sb in zip(teacher.buffers(), student.buffers()):
        if tb.dtype == sb.dtype and tb.is_floating_point():
            tb.data.mul_(decay).add_(sb.data, alpha=1.0 - decay)
        else:
            tb.data.copy_(sb.data)


def run_dlvm_phase3_mean_teacher(cfg: DLVMConfig, p3_cfg: dict):
    """
    p3_cfg keys:
        teacher_ckpt          - starting student/teacher state_dict (e.g., file_mil_v1/best_model.pt)
        ema_decay             - teacher EMA decay (default 0.999)
        unlabelled_weight     - λ multiplier on consistency loss (default 0.5)
        confidence_tau        - FixMatch confidence threshold (default 0.6 — multi-label tuned lower
                                than single-label image's 0.95)
        unlabelled_batch_size - per-step unlabelled batch (default 256)
        sup_loss_temp         - temperature on student logits in supervised loss (default 1.0)
        cons_loss_temp        - temperature on student logits in consistency loss (default 1.0)
        sharpen_teacher_temp  - temperature on teacher probs (default 0.5 — sharpens pseudo-labels)
    """
    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed)
    device = torch.device(f"cuda:{cfg.gpu}" if torch.cuda.is_available() else "cpu")
    exp_dir = Path(cfg.output_dir) / cfg.experiment_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(exp_dir / "config.json")
    (exp_dir / "phase3_cfg.json").write_text(json.dumps(p3_cfg, indent=2))

    teacher_ckpt = p3_cfg["teacher_ckpt"]
    ema_decay = p3_cfg.get("ema_decay", 0.999)
    lam = p3_cfg.get("unlabelled_weight", 0.5)
    tau = p3_cfg.get("confidence_tau", 0.6)
    unl_bs = p3_cfg.get("unlabelled_batch_size", 256)
    sharpen = p3_cfg.get("sharpen_teacher_temp", 0.5)

    store = PerchFeatureStore(cfg.feat_dir, preload_logits=cfg.preload_logits)

    # ---- Labelled stream: focal + ss_train per cfg.train_sources ----
    train_ds = PerchWindowDataset(store, cfg, "train")
    val_ds = PerchWindowDataset(store, cfg, "val")
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                              num_workers=cfg.num_workers, pin_memory=cfg.pin_memory,
                              drop_last=True, persistent_workers=cfg.num_workers > 0)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size * 2, shuffle=False, num_workers=cfg.num_workers)

    # ---- Unlabelled stream: 84k ss windows ----
    u_store = UnlabeledFeatureStore(cfg.unlabeled_feat_dir)
    u_loader = DataLoader(UnlabeledWindowDataset(u_store, include_logits=True),
                          batch_size=unl_bs, shuffle=True,
                          num_workers=cfg.num_workers, pin_memory=cfg.pin_memory,
                          drop_last=True, persistent_workers=cfg.num_workers > 0)
    u_iter = _cycle(u_loader)
    print(f"[phase3] labelled: {len(train_ds)} windows ({cfg.train_sources}) | "
          f"unlabelled: {len(u_store)} ss windows")

    eval_bundle = _load_eval_bundle(cfg, store)

    # ---- Student + Teacher (both same arch; teacher is EMA-frozen) ----
    student = DLVM(cfg, store.num_sites, store.perch_col).to(device)
    student.load_state_dict(torch.load(teacher_ckpt, map_location=device), strict=False)
    teacher = copy.deepcopy(student).to(device).eval()
    for p in teacher.parameters(): p.requires_grad = False
    n_params = sum(p.numel() for p in student.parameters() if p.requires_grad)
    print(f"[phase3] {cfg.experiment_name} | DLVM params {n_params/1e6:.2f}M | "
          f"start from {teacher_ckpt} | EMA decay {ema_decay} | λ {lam} | τ {tau} | sharpen {sharpen}")

    # ---- Baseline (teacher's sel before Phase 3) ----
    with torch.no_grad():
        ev0 = evaluate_all(student, val_loader, eval_bundle, device, cfg, None)
    teacher_sel = ev0["select"]
    print(f"[phase3] teacher baseline: ss {ev0['ss_auc']:.4f} sel {teacher_sel:.4f}")

    optimizer = torch.optim.AdamW(student.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = _build_scheduler(optimizer, cfg, len(train_loader))
    scaler = GradScaler("cuda", enabled=cfg.mixed_precision)

    history, best, gstep = [], -1.0, 0
    improving_epoch = None
    for epoch in range(cfg.epochs):
        t0 = time.time(); student.train()
        losses, sup_ls, cons_ls, cons_masks = [], [], [], []
        for b in train_loader:
            # Labelled batch
            sp = b["spatial"].to(device); lg = b["perch_logits"].to(device); y = b["label"].to(device).float()
            h, s, mo = b["hour"].to(device), b["site"].to(device), b["month"].to(device)
            # Unlabelled batch (paired)
            ub = next(u_iter)
            sp_u = ub["spatial"].to(device); lg_u = ub["perch_logits"].to(device)
            h_u, s_u, mo_u = ub["hour"].to(device), ub["site"].to(device), ub["month"].to(device)

            optimizer.zero_grad(set_to_none=True)
            with autocast("cuda", enabled=cfg.mixed_precision):
                # ---- Supervised loss on labelled batch ----
                logits_lab = student(sp, lg, h, s, mo)
                sup_loss = F.binary_cross_entropy_with_logits(logits_lab, y, reduction="mean")

                # ---- Consistency loss on unlabelled batch ----
                with torch.no_grad():
                    t_logits = teacher(sp_u, lg_u, h_u, s_u, mo_u)
                    t_probs = torch.sigmoid(t_logits / sharpen)            # sharpening: lower temp → sharper
                    # FixMatch confidence mask (per-window): require teacher's MAX prob > τ
                    max_p, _ = t_probs.max(dim=-1)
                    conf_mask = (max_p > tau).float()                     # (B,)
                s_logits = student(sp_u, lg_u, h_u, s_u, mo_u)
                # BCE with soft targets; mean over class, then weighted by conf_mask, then mean over batch
                cons_per_window = F.binary_cross_entropy_with_logits(
                    s_logits, t_probs.detach(), reduction="none").mean(dim=-1)   # (B,)
                if conf_mask.sum() > 0:
                    cons_loss = (cons_per_window * conf_mask).sum() / conf_mask.sum().clamp(min=1.0)
                else:
                    cons_loss = cons_per_window.mean() * 0.0               # safe zero

                total = sup_loss + lam * cons_loss

            scaler.scale(total).backward()
            if cfg.clip_grad > 0:
                scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(student.parameters(), cfg.clip_grad)
            scaler.step(optimizer); scaler.update()
            # EMA update teacher AFTER student step
            _ema_update(teacher, student, ema_decay)

            losses.append(float(total.detach())); sup_ls.append(float(sup_loss.detach()))
            cons_ls.append(float(cons_loss.detach())); cons_masks.append(float(conf_mask.mean().detach()))
            gstep += 1

        if scheduler is not None: scheduler.step()

        # ---- Eval ----
        with torch.no_grad():
            ev = evaluate_all(student, val_loader, eval_bundle, device, cfg, None)
        stats = {
            "epoch": epoch, "train_loss": float(np.mean(losses)),
            "sup_loss": float(np.mean(sup_ls)), "cons_loss": float(np.mean(cons_ls)),
            "conf_mask": float(np.mean(cons_masks)),
            "ss_auc": ev["ss_auc"], "select": ev["select"],
            "lr": optimizer.param_groups[0]["lr"], "time": time.time() - t0,
        }
        if "full_auc" in ev: stats["mosaic_auc"] = ev["mosaic_auc"]; stats["full_auc"] = ev["full_auc"]
        history.append(stats)
        if improving_epoch is None and stats["select"] > teacher_sel + 0.001:
            improving_epoch = epoch
            print(f"  >>> IMPROVING EPOCH: ep {epoch} first surpassed teacher sel "
                  f"({teacher_sel:.4f} → {stats['select']:.4f}) <<<")
        print(f"ep {epoch:03d} loss {stats['train_loss']:.4f} | sup {stats['sup_loss']:.4f} "
              f"cons {stats['cons_loss']:.4f} mask {stats['conf_mask']:.2%} | ss_auc {ev['ss_auc']:.4f}"
              + (f" full {ev['full_auc']:.4f} sel {ev['select']:.4f}" if "full_auc" in ev else "")
              + f" | {stats['time']:.0f}s")

        ed = exp_dir / "epochs" / f"epoch_{epoch:03d}"; ed.mkdir(parents=True, exist_ok=True)
        np.savez(ed / "ss_preds.npz", preds=ev["ss_preds"], targets=ev["ss_targs"])
        (ed / "metrics.json").write_text(json.dumps(stats, indent=2))
        (exp_dir / "history.json").write_text(json.dumps(
            {"history": history, "teacher_sel": teacher_sel,
             "improving_epoch": improving_epoch}, indent=2))
        torch.save(student.state_dict(), exp_dir / "last_model.pt")
        torch.save(teacher.state_dict(), exp_dir / "teacher_ema_last.pt")
        if ev["select"] > best:
            best = ev["select"]
            torch.save(student.state_dict(), exp_dir / "best_model.pt")
            (exp_dir / "best_metric.json").write_text(json.dumps(
                {"epoch": epoch, "select": best, "ss_auc": ev["ss_auc"],
                 "full_auc": ev.get("full_auc"), "improving_epoch": improving_epoch,
                 "teacher_sel": teacher_sel}, indent=2))
    print(f"[phase3] done. best select={best:.4f} (teacher baseline {teacher_sel:.4f}) "
          f"improving from ep {improving_epoch}")
    # Run analysis hook
    try:
        from src.post_train_analysis import write_analysis
        write_analysis(exp_dir, model=student, device=device)
    except Exception as e:
        print(f"[phase3] analysis hook failed (non-fatal): {e}")
    return best
