"""Stage 2 v2 — EfficientNet-B3 (matching Perch's backbone) with mel-spec native input geometry.

Key architecture change vs Stage 2 v1:
  - Backbone: EfficientNet-B3 (26 MBConv blocks, ~12M params) — matches Perch's actual backbone
    (count derived from saved_model var `MBConv_25`).
  - Input: mel-spec at NATIVE (B, 3, n_mels=128, n_frames=500) — same shape as Perch's spectrogram.
    Channel dimension is 1 (mel-spec) replicated to 3 for ImageNet stem compatibility.
  - Output: B3's last spatial stage naturally yields (B, 384, 4, 16) — EXACTLY Perch's
    (4 mel × 16 time = 64 tokens) layout.  NO bilinear resize needed.
  - Projection: 1x1 conv 384 -> 1536 channels to match Perch's feature dim.

Training:
  - Same cosine-similarity per-spatial-token distillation as v1.
  - ALL data (137k labelled + 84k unlabelled = 221k windows).
  - No supervised loss; pure feature distillation.
  - 100 epochs MAX, early stopping if full_auc doesn't improve for 20 consecutive epochs.
  - Eval per epoch: ALL annotated SS (ss_train + ss_val = 739) + random 5000 focal samples
    (full focal eval at end-of-training).
"""
import glob
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import torchaudio
from sklearn.metrics import roc_auc_score
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset

from .stage2_spatial import (SpatialDistillDataset, FrozenAdaptedHead,
                              cosine_distill_loss, macro_auc, _RowWavValDataset)


# -------------------------- Mel-spec — NATIVE Perch geometry --------------------------
class MelLogNormB3(nn.Module):
    """Waveform -> mel-spec at Perch's native (128, 500) shape, channel-replicated to 3 for ImageNet
    stem compat, dB-normalized + ImageNet mean/std."""
    def __init__(self, sr=32000, n_mels=128, n_fft=2048, win_length=1024, hop_length=320,
                 fmin=60.0, fmax=16000.0):
        super().__init__()
        self.melspec = torchaudio.transforms.MelSpectrogram(
            sample_rate=sr, n_fft=n_fft, win_length=win_length, hop_length=hop_length,
            f_min=fmin, f_max=fmax, n_mels=n_mels, power=2.0, center=True)
        self.register_buffer("inet_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("inet_std",  torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, wav):
        with torch.amp.autocast("cuda", enabled=False):
            wav32 = wav.float()
            mel = self.melspec(wav32)                                          # (B, 128, 500)
            db = 10.0 * torch.log10(mel.clamp_min(1e-10))
            db = ((db + 80.0) / 80.0).clamp(0.0, 1.0)
            x = db.unsqueeze(1)                                                # (B, 1, 128, 500)
            x = x.expand(-1, 3, -1, -1)                                        # replicate to 3 ch
            x = (x - self.inet_mean) / self.inet_std
        return x                                                                # (B, 3, 128, 500)


class B3DistillBackbone(nn.Module):
    """Mel-spec -> EfficientNet-B3 -> 1x1 conv proj -> (B, 64, 1536) matching Perch's spatial."""

    def __init__(self, backbone_name="tf_efficientnet_b3.in1k", pretrained=True, proj_dim=1536):
        super().__init__()
        self.mel = MelLogNormB3()
        self.backbone = timm.create_model(backbone_name, pretrained=pretrained,
                                          features_only=True, out_indices=(4,))
        in_dim = self.backbone.feature_info[-1]["num_chs"]                     # B3 last stage = 384
        self.projection = nn.Conv2d(in_dim, proj_dim, kernel_size=1)
        self._in_dim = in_dim; self._proj_dim = proj_dim

    def encode_spatial(self, wav):
        x = self.mel(wav)                                                      # (B, 3, 128, 500)
        feats = self.backbone(x)[-1]                                           # (B, 384, 4, 16)
        feats = self.projection(feats)                                         # (B, 1536, 4, 16)
        B = feats.shape[0]
        # (B, 1536, 4, 16) -> (B, 4, 16, 1536) -> (B, 64, 1536)
        return feats.permute(0, 2, 3, 1).reshape(B, -1, feats.shape[1])


class PerchB3SpatialDistill(nn.Module):
    """B3 backbone + frozen adapted head (loaded from Stage 1 INIT)."""
    def __init__(self, perch_protohead_npz, stage1_init_pt, pretrained=True):
        super().__init__()
        self.backbone = B3DistillBackbone(pretrained=pretrained)
        self.adapted_head = FrozenAdaptedHead(perch_protohead_npz, stage1_init_pt)

    def forward(self, wav):
        spatial = self.backbone.encode_spatial(wav)
        return spatial, self.adapted_head(spatial)


# -------------------------- Full-data eval helpers --------------------------
def build_full_val_datasets(feat_dir: str, focal_subset: int = 5000, seed: int = 42):
    """All-annotated-SS + random-K focal val datasets for per-epoch monitoring.

    Per-epoch:
        ss_full: ss_train (173) + ss_val (566) = 739 windows
        focal_subset_k: K random focal windows (default 5000) — fast eval
    At-end:
        focal_full: all 137002 focal windows (slow; only call after training stops)
    """
    feat_dir = Path(feat_dir)
    win = pd.read_csv(feat_dir / "windows.csv", low_memory=False)
    wav = np.load(feat_dir / "window_waveforms_f16.npy", mmap_mode="r")
    labels = np.load(feat_dir / "windows_multihot.npy").astype(np.float32)
    ss_rows = np.where(win.source.isin(["ss_train", "ss_val"]))[0].astype(np.int64)
    focal_rows = np.where(win.source == "train_audio")[0].astype(np.int64)
    rng = np.random.default_rng(seed)
    focal_sub = rng.choice(focal_rows, size=min(focal_subset, len(focal_rows)), replace=False)
    return (_RowWavValDataset(ss_rows, wav, labels, "ss_full"),
            _RowWavValDataset(focal_sub, wav, labels, f"focal_sub_{focal_subset}"),
            _RowWavValDataset(focal_rows, wav, labels, "focal_full"))


# -------------------------- Trainer --------------------------
def run_stage2_b3(cfg: dict):
    torch.manual_seed(cfg.get("seed", 42)); np.random.seed(cfg.get("seed", 42))
    device = torch.device(f"cuda:{cfg.get('gpu', 0)}")
    exp_dir = Path(cfg["exp_dir"]); exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    train_ds = SpatialDistillDataset(cfg["feat_dir"], include_unlabelled=True, val_fold=-1)
    ss_full_ds, focal_sub_ds, focal_full_ds = build_full_val_datasets(
        cfg["feat_dir"], focal_subset=cfg.get("focal_subset", 5000))
    train_dl = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True,
                          num_workers=cfg["num_workers"], pin_memory=True, drop_last=True,
                          persistent_workers=cfg["num_workers"] > 0)
    ss_dl       = DataLoader(ss_full_ds,    batch_size=cfg["batch_size"], shuffle=False, num_workers=cfg["num_workers"])
    focal_sub_dl = DataLoader(focal_sub_ds, batch_size=cfg["batch_size"], shuffle=False, num_workers=cfg["num_workers"])

    model = PerchB3SpatialDistill(cfg["perch_protohead_npz"], cfg["stage1_init_pt"],
                                    pretrained=cfg.get("pretrained", True)).to(device)
    trainable = [p for p in model.backbone.parameters() if p.requires_grad]
    print(f"[s2-b3] trainable {sum(p.numel() for p in trainable)/1e6:.2f}M  "
          f"(B3 backbone + 1x1 proj, in_dim={model.backbone._in_dim} -> proj={model.backbone._proj_dim})")

    optimizer = torch.optim.AdamW(trainable, lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 1e-4))
    # Cosine schedule across max 100 epochs; early stopping may cut short.
    sched = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=cfg["lr"],
        total_steps=cfg["epochs_max"] * len(train_dl), pct_start=0.03, anneal_strategy="cos")
    scaler = GradScaler("cuda", enabled=True)

    def _predict(dl):
        model.eval(); probs, targs = [], []
        with torch.no_grad():
            for b in dl:
                wav = b["wav"].to(device, non_blocking=True)
                _, al = model(wav)
                probs.append(torch.sigmoid(al.float()).cpu().numpy())
                targs.append(b["label"].numpy())
        probs = np.concatenate(probs); targs = np.concatenate(targs)
        return np.nan_to_num(probs, nan=0.5, posinf=1.0, neginf=0.0), targs

    ss_p0, ss_t0 = _predict(ss_dl); fo_p0, fo_t0 = _predict(focal_sub_dl)
    full_p0 = np.concatenate([ss_p0, fo_p0]); full_t0 = np.concatenate([ss_t0, fo_t0])
    print(f"[s2-b3] PRE-TRAIN (random init / pretrained)  "
          f"ss {macro_auc(ss_p0, ss_t0):.4f}  focal {macro_auc(fo_p0, fo_t0):.4f}  "
          f"full {macro_auc(full_p0, full_t0):.4f}")

    history, best, patience = [], -1.0, 0
    best_ep = -1
    for ep in range(cfg["epochs_max"]):
        t0 = time.time(); model.train()
        losses = []
        for b in train_dl:
            wav = b["wav"].to(device, non_blocking=True)
            target = b["spatial_target"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast("cuda", enabled=True):
                spatial, _ = model(wav)
                L = cosine_distill_loss(spatial, target)
            scaler.scale(L).backward()
            scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            scaler.step(optimizer); scaler.update(); sched.step()
            losses.append(float(L.detach()))
        ss_p, ss_t = _predict(ss_dl); fo_p, fo_t = _predict(focal_sub_dl)
        full_p = np.concatenate([ss_p, fo_p]); full_t = np.concatenate([ss_t, fo_t])
        ss_auc = macro_auc(ss_p, ss_t); fo_auc = macro_auc(fo_p, fo_t); full_auc = macro_auc(full_p, full_t)
        stats = {"epoch": ep, "distill_loss": float(np.mean(losses)),
                 "ss_auc": ss_auc, "focal_auc_sub": fo_auc, "full_auc": full_auc,
                 "time": time.time() - t0, "patience": patience}
        history.append(stats)
        marker = ""
        if full_auc > best:
            best = full_auc; best_ep = ep; patience = 0; marker = "  *NEW BEST*"
            torch.save(model.state_dict(), exp_dir / "best_model.pt")
            (exp_dir / "best_metric.json").write_text(json.dumps({
                "epoch": ep, "ss_auc": ss_auc, "focal_auc_sub": fo_auc, "full_auc": full_auc}, indent=2))
        else:
            patience += 1
        print(f"  ep {ep:03d}  cos {stats['distill_loss']:.4f}  ss {ss_auc:.4f}  "
              f"focal_sub {fo_auc:.4f}  full {full_auc:.4f}  patience {patience}  ({stats['time']:.0f}s){marker}",
              flush=True)
        (exp_dir / "history.json").write_text(json.dumps(history, indent=2))
        torch.save(model.state_dict(), exp_dir / "last_model.pt")
        if patience >= cfg.get("patience", 20):
            print(f"[s2-b3] Early-stop at ep {ep} (no full_auc improvement for {patience} eps; best ep {best_ep})")
            break
    # Final FULL focal eval on the best ckpt
    print("[s2-b3] running FULL focal eval (137k windows) on best ckpt...", flush=True)
    model.load_state_dict(torch.load(exp_dir / "best_model.pt", map_location=device))
    focal_full_dl = DataLoader(focal_full_ds, batch_size=cfg["batch_size"], shuffle=False, num_workers=cfg["num_workers"])
    fo_full_p, fo_full_t = _predict(focal_full_dl)
    ss_p, ss_t = _predict(ss_dl)
    full_p = np.concatenate([ss_p, fo_full_p]); full_t = np.concatenate([ss_t, fo_full_t])
    print(f"[s2-b3] FINAL  ss {macro_auc(ss_p, ss_t):.4f}  "
          f"focal_FULL {macro_auc(fo_full_p, fo_full_t):.4f}  full {macro_auc(full_p, full_t):.4f}")
    (exp_dir / "final_metric.json").write_text(json.dumps({
        "best_epoch": best_ep,
        "ss_auc": macro_auc(ss_p, ss_t),
        "focal_auc_full": macro_auc(fo_full_p, fo_full_t),
        "full_auc": macro_auc(full_p, full_t)}, indent=2))
    print(f"[s2-b3] DONE.  best ckpt -> {exp_dir}/best_model.pt")
    return best
