"""Stage 1 trainer — fit the adapted head on cached Perch spatial features.

Tiny network (3.5M params), large cached dataset (137k windows), cached features → super fast.
Plan: 1 GPU, batch 512, ~20 ep with cosine LR.  Should finish in ~10-15 minutes wall.
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader

from .stage1_dataset import CachedSpatialDataset
from .stage1_model import AdaptedProtohead


def macro_auc(probs: np.ndarray, targets: np.ndarray) -> float:
    aucs = []
    for c in range(targets.shape[1]):
        if (targets[:, c] > 0).any() and (targets[:, c] < 1).any():
            aucs.append(roc_auc_score(targets[:, c], probs[:, c]))
    return float(np.mean(aucs)) if aucs else 0.0


def run_stage1(cfg: dict):
    """Stage 1 trainer with 3-metric eval (ss + focal + full, select on full)."""
    import pandas as pd
    torch.manual_seed(cfg.get("seed", 42)); np.random.seed(cfg.get("seed", 42))
    device = torch.device(f"cuda:{cfg.get('gpu', 0)}")
    exp_dir = Path(cfg["exp_dir"]); exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    feat_dir = Path(cfg["feat_dir"])
    # Build training data — EXCLUDE the focal fold designated as val
    val_fold = cfg.get("val_fold", 0)
    win = pd.read_csv(feat_dir / "windows.csv", low_memory=False)
    lab_mask = win.source.isin(["train_audio", "ss_train"]).values.copy()
    if val_fold is not None and val_fold >= 0:
        lab_mask &= ~((win.source == "train_audio").values & (win.fold.values == val_fold))
    train_ds = CachedSpatialDataset(feat_dir, "train")
    train_ds.rows = np.where(lab_mask)[0].astype(np.int64)                     # override after construction
    print(f"[s1] train: {len(train_ds.rows)} (excluded focal fold {val_fold})")
    # ss_val
    ss_ds = CachedSpatialDataset(feat_dir, "val")
    # focal_val from fold {val_fold}
    fo_mask = (win.source == "train_audio").values & (win.fold.values == val_fold)
    focal_ds = CachedSpatialDataset(feat_dir, "train")
    focal_ds.rows = np.where(fo_mask)[0].astype(np.int64)
    print(f"[s1] eval: ss_val={len(ss_ds.rows)} focal_val(fold{val_fold})={len(focal_ds.rows)}")

    bs = cfg.get("batch_size", 512); nw = cfg.get("num_workers", 8)
    train_dl = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=nw, pin_memory=True,
                          drop_last=True, persistent_workers=nw > 0)
    ss_dl    = DataLoader(ss_ds,    batch_size=bs * 2, shuffle=False, num_workers=nw)
    focal_dl = DataLoader(focal_ds, batch_size=bs * 2, shuffle=False, num_workers=nw)

    model = AdaptedProtohead(cfg["perch_protohead_npz"], cfg["class_map_csv"]).to(device)
    if cfg.get("freeze_mapped_W", False):
        model.freeze_mapped_W_rows()
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[s1] params {n_params/1e6:.2f}M | freeze_mapped_W={cfg.get('freeze_mapped_W', False)}")

    n_epochs = cfg.get("epochs", 15); lr = cfg.get("lr", 5e-4); wd = cfg.get("weight_decay", 1e-4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr,
        total_steps=n_epochs * len(train_dl), pct_start=0.05, anneal_strategy="cos")
    scaler = GradScaler("cuda", enabled=True)

    def _predict(dl):
        model.eval(); probs, targs = [], []
        with torch.no_grad():
            for b in dl:
                sp = b["spatial"].to(device, non_blocking=True)
                with autocast("cuda", enabled=True):
                    logits = model(sp)
                probs.append(torch.sigmoid(logits.float()).cpu().numpy())
                targs.append(b["label"].numpy())
        return np.concatenate(probs), np.concatenate(targs)

    # Pre-training baseline (the INIT scores)
    ss_p0, ss_t0 = _predict(ss_dl); fo_p0, fo_t0 = _predict(focal_dl)
    full_p0 = np.concatenate([ss_p0, fo_p0]); full_t0 = np.concatenate([ss_t0, fo_t0])
    print(f"[s1] INIT  ss {macro_auc(ss_p0, ss_t0):.4f}  focal {macro_auc(fo_p0, fo_t0):.4f}  "
          f"full {macro_auc(full_p0, full_t0):.4f}")

    history, best = [], -1.0
    for ep in range(n_epochs):
        t0 = time.time(); model.train()
        losses = []
        for b in train_dl:
            sp = b["spatial"].to(device, non_blocking=True)
            y  = b["label"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast("cuda", enabled=True):
                logits = model(sp)
                loss = F.binary_cross_entropy_with_logits(logits, y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer); scaler.update(); sched.step()
            losses.append(float(loss.detach()))
        ss_p, ss_t = _predict(ss_dl); fo_p, fo_t = _predict(focal_dl)
        full_p = np.concatenate([ss_p, fo_p]); full_t = np.concatenate([ss_t, fo_t])
        ss_auc = macro_auc(ss_p, ss_t); fo_auc = macro_auc(fo_p, fo_t); full_auc = macro_auc(full_p, full_t)
        stats = {"epoch": ep, "train_loss": float(np.mean(losses)),
                 "ss_auc": ss_auc, "focal_auc": fo_auc, "full_auc": full_auc,
                 "lr": optimizer.param_groups[0]["lr"], "time": time.time() - t0}
        history.append(stats)
        print(f"  ep {ep:02d}  loss {stats['train_loss']:.4f}  ss {ss_auc:.4f}  focal {fo_auc:.4f}  "
              f"full {full_auc:.4f}  ({stats['time']:.0f}s)", flush=True)
        (exp_dir / "history.json").write_text(json.dumps(history, indent=2))
        torch.save(model.state_dict(), exp_dir / "last_model.pt")
        if full_auc > best:                                                            # SELECT ON full_auc
            best = full_auc
            torch.save(model.state_dict(), exp_dir / "best_model.pt")
            (exp_dir / "best_metric.json").write_text(json.dumps({
                "epoch": ep, "ss_auc": ss_auc, "focal_auc": fo_auc, "full_auc": full_auc}, indent=2))
    print(f"[s1] DONE.  best full_auc={best:.4f} -> {exp_dir}/best_model.pt")
    return best
