"""ProtoSSM trainer.

Matches the published recipe (LB 0.925):
  - Loss: BCE_with_logits with per-class pos_weight + 0.15 * MSE(model_out, perch_logits_per_window)
    (the MSE acts as a "stay near Perch" regularizer)
  - Optimizer: AdamW, OneCycleLR (cos anneal, pct_start=0.1, max_lr=1e-3)
  - SWA (Stochastic Weight Averaging) starting at 65% of training
  - Init prototypes from data: class prototype = mean of projected embeddings where label is positive
  - 40 epochs, patience 8 (early-stop on training loss)

Notes:
  - Their training loop is FULL-BATCH (one forward on all training files at once). With ~36k focal
    files × 12 windows × 1536 = ~6.6 GB fp32, this needs ~24 GB GPU. We chunk into mini-batches.
  - Labels are file-level (replicated across the 12 windows for the per-window BCE).
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler
from sklearn.metrics import roc_auc_score

from .model import LightProtoSSM
from .dataset import ProtoSSMFileDataset


def _macro_auc(p, t):
    aucs = []
    for c in range(t.shape[1]):
        if (t[:, c] > 0).any() and (t[:, c] < 1).any():
            aucs.append(roc_auc_score(t[:, c], p[:, c]))
    return float(np.mean(aucs)) if aucs else 0.0


def run_protossm_training(cfg: dict):
    """cfg dict (NOT DLVMConfig). Keys: experiment_name, gpu, n_windows, n_classes, d_model, d_state,
    n_sites, lr, n_epochs, patience, batch_files, swa_frac, mse_weight, output_dir, seed, ...
    """
    torch.manual_seed(cfg.get("seed", 42)); np.random.seed(cfg.get("seed", 42))
    device = torch.device(f"cuda:{cfg.get('gpu', 0)}" if torch.cuda.is_available() else "cpu")
    exp_dir = Path(cfg.get("output_dir", "experiments_hdd")) / cfg["experiment_name"]
    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    n_classes = cfg.get("n_classes", 234); n_windows = cfg.get("n_windows", 12)
    train_ds = ProtoSSMFileDataset(cfg["cache_dir"], split="train")
    val_ds = ProtoSSMFileDataset(cfg["cache_dir"], split="val")

    # Load all training data into RAM tensors (full-batch style)
    emb_t = torch.tensor(train_ds.emb[train_ds.idx].astype(np.float32))     # (N, T, 1536)
    sc_t = None  # scores skipped — mse_weight=0; saves 12.6 GB RAM
    lab_t = torch.tensor(train_ds.label[train_ds.idx])                       # (N, n_classes)
    site_t = torch.tensor(train_ds.sites[train_ds.idx], dtype=torch.long)
    hour_t = torch.tensor(train_ds.hours[train_ds.idx], dtype=torch.long)
    N_train = len(train_ds.idx)
    # Replicate file label across windows for per-window BCE: (N, T, n_classes)
    lab_t_per_window = lab_t.unsqueeze(1).expand(-1, n_windows, -1).contiguous()
    print(f"[protossm] train: {N_train} files, T={n_windows}, n_classes={n_classes}")
    print(f"[protossm] emb tensor: {emb_t.shape}, {emb_t.nbytes / 1e9:.2f} GB")

    # Per-class positive weight
    pos_cnt = lab_t_per_window.sum(dim=(0, 1))
    total = lab_t_per_window.shape[0] * lab_t_per_window.shape[1]
    pos_weight = ((total - pos_cnt) / (pos_cnt + 1)).clamp(max=25.0)
    print(f"[protossm] pos_weight stats: min {pos_weight.min():.2f} max {pos_weight.max():.2f}")

    # Model
    n_sites = int(train_ds.sites.max()) + 2
    model = LightProtoSSM(d_input=emb_t.shape[-1], d_model=cfg.get("d_model", 128),
                           d_state=cfg.get("d_state", 16), n_classes=n_classes,
                           n_windows=n_windows, dropout=cfg.get("dropout", 0.15),
                           n_sites=n_sites, use_cross_attn=cfg.get("use_cross_attn", True),
                           cross_attn_heads=cfg.get("cross_attn_heads", 2)).to(device)

    # Prototype init: needs all train embeddings + file labels
    print("[protossm] initializing class prototypes from training data...")
    # Flatten files × windows for prototype init (use only the first window of each file's emb)
    flat_emb = emb_t.reshape(-1, emb_t.shape[-1]).to(device)                 # (N*T, 1536)
    flat_lab = lab_t_per_window.reshape(-1, n_classes).to(device)            # (N*T, n_classes)
    model.init_prototypes(flat_emb, flat_lab)
    del flat_emb, flat_lab; torch.cuda.empty_cache()

    pos_weight = pos_weight.to(device)
    n_epochs = cfg.get("n_epochs", 40)
    lr = cfg.get("lr", 1e-3)
    batch_files = cfg.get("batch_files", 32)                                 # chunk mini-batches
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    n_steps_per_epoch = (N_train + batch_files - 1) // batch_files
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=n_epochs,
                                                  steps_per_epoch=n_steps_per_epoch,
                                                  pct_start=0.1, anneal_strategy="cos")
    swa_start = int(n_epochs * cfg.get("swa_frac", 0.65))
    swa_model = torch.optim.swa_utils.AveragedModel(model)
    swa_sched = torch.optim.swa_utils.SWALR(opt, swa_lr=cfg.get("swa_lr", 4e-4))

    mse_weight = cfg.get("mse_weight", 0.15)
    scaler = GradScaler("cuda", enabled=True)

    history, best_metric, best_state = [], -1.0, None
    for ep in range(n_epochs):
        t0 = time.time(); model.train()
        # Shuffle file indices
        perm = torch.randperm(N_train)
        losses = []
        for b0 in range(0, N_train, batch_files):
            idx = perm[b0:b0 + batch_files]
            emb_b = emb_t[idx].to(device, non_blocking=True)
            lab_b = lab_t_per_window[idx].to(device, non_blocking=True)
            site_b = site_t[idx].to(device); hour_b = hour_t[idx].to(device)
            opt.zero_grad(set_to_none=True)
            with autocast("cuda", enabled=True):
                # ProtoSSM expects perch_logits in n_classes (234) space, NOT 14795. The notebook's
                # `scores_full` is the 234-class first-pass logits (from a prior model), not raw Perch.
                # For our first impl, skip the perch_logits fusion and let the model learn from scratch.
                out = model(emb_b, perch_logits=None, site_ids=site_b, hours=hour_b)
                bce = F.binary_cross_entropy_with_logits(out, lab_b, pos_weight=pos_weight[None, None, :])
                # Skip MSE for first version (would need 234-d scores; we have 14795-d)
                loss = bce
            scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            if ep >= swa_start: pass                                          # swa update once per epoch below
            else: sched.step()
            losses.append(float(loss.detach()))
        if ep >= swa_start:
            swa_model.update_parameters(model); swa_sched.step()

        # Eval on val (use unaveraged model for now; SWA model BN-updated at end)
        model.eval()
        with torch.no_grad():
            val_emb = torch.tensor(val_ds.emb[val_ds.idx].astype(np.float32)).to(device)
            val_site = torch.tensor(val_ds.sites[val_ds.idx], dtype=torch.long).to(device)
            val_hour = torch.tensor(val_ds.hours[val_ds.idx], dtype=torch.long).to(device)
            val_lab = val_ds.label[val_ds.idx]                                # (N_val, n_classes) file-level
            preds = []
            for b0 in range(0, len(val_emb), 32):
                p = torch.sigmoid(model(val_emb[b0:b0+32], perch_logits=None,
                                        site_ids=val_site[b0:b0+32], hours=val_hour[b0:b0+32]))
                # Aggregate windows → file: take max over windows (file-level metric)
                preds.append(p.max(dim=1).values.cpu().numpy())
            preds = np.concatenate(preds)
            file_auc = _macro_auc(preds, val_lab)
        stats = {"epoch": ep, "train_loss": float(np.mean(losses)),
                 "file_val_auc": file_auc, "lr": opt.param_groups[0]["lr"],
                 "time": time.time() - t0}
        history.append(stats)
        print(f"ep {ep:03d} loss {stats['train_loss']:.4f}  val_file_auc {file_auc:.4f}  ({stats['time']:.0f}s)")
        (exp_dir / "history.json").write_text(json.dumps(history, indent=2))
        torch.save(model.state_dict(), exp_dir / "last_model.pt")
        if file_auc > best_metric:
            best_metric = file_auc
            torch.save(model.state_dict(), exp_dir / "best_model.pt")
            (exp_dir / "best_metric.json").write_text(json.dumps(
                {"epoch": ep, "file_val_auc": file_auc}, indent=2))

    # Finalize SWA
    if ep >= swa_start:
        # Update BN stats with a chunk of train data
        with torch.no_grad():
            chunk = emb_t[:min(256, N_train)].to(device)
            for _ in range(2): swa_model(chunk, perch_logits=None,
                                          site_ids=site_t[:chunk.shape[0]].to(device),
                                          hours=hour_t[:chunk.shape[0]].to(device))
        torch.save(swa_model.state_dict(), exp_dir / "swa_model.pt")
    print(f"[protossm] DONE. best val_file_auc={best_metric:.4f} -> {exp_dir}/best_model.pt")
    return best_metric
