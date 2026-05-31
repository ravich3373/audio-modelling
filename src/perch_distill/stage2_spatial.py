"""Stage 2 (spatial distill version) — EfficientNet-B0 spatial-aligned to Perch.

Per the revised plan: distill Perch's spatial embedding directly on BOTH annotated and unannotated
data.  Soundscape alignment is the main signal; the supervised label loss on annotated windows is a
soft regulariser that keeps the adapted head useful.

Loss:
    L_distill = MSE(student_spatial_aligned, perch_spatial_cached)        # all windows
    L_sup     = BCE(adapted_head(student_spatial), labels)                # labelled windows only
    L         = L_distill + lambda_sup * L_sup

Student spatial output is (B, 64, 1536) — natively (1280, 7, 7) reshaped+projected then bilinearly
resampled to Perch's (16 time x 4 mel) grid for token-aligned MSE.

Mel-spec is computed in fp32 even under autocast — the autocast fp16 multiplications inside the
mel filterbank can overflow / NaN for our typical loud-ish soundscapes.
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
from sklearn.metrics import roc_auc_score
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset

import timm
import torchaudio


# -------------------------- Mel + backbone (rewrite of stage2_model.py) --------------------------
class MelLogNormFp32(nn.Module):
    def __init__(self, sr=32000, n_mels=128, n_fft=2048, win_length=1024, hop_length=320,
                 fmin=60.0, fmax=16000.0, img_size=224):
        super().__init__()
        self.melspec = torchaudio.transforms.MelSpectrogram(
            sample_rate=sr, n_fft=n_fft, win_length=win_length, hop_length=hop_length,
            f_min=fmin, f_max=fmax, n_mels=n_mels, power=2.0, center=True)
        self.img_size = img_size
        self.register_buffer("inet_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("inet_std",  torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, wav):
        # Always fp32 here — autocast fp16 mel multiply overflows for many samples
        with torch.amp.autocast("cuda", enabled=False):
            wav32 = wav.float()
            mel = self.melspec(wav32)                                              # (B, 128, 500)
            db = 10.0 * torch.log10(mel.clamp_min(1e-10))
            db = ((db + 80.0) / 80.0).clamp(0.0, 1.0)
            x = db.unsqueeze(1)
            x = F.interpolate(x, size=(self.img_size, self.img_size),
                              mode="bilinear", align_corners=False)
            x = x.expand(-1, 3, -1, -1)
            x = (x - self.inet_mean) / self.inet_std
        return x


class SpatialDistillBackbone(nn.Module):
    """waveform -> mel -> EffNet-B0 -> spatial (B, 64, 1536) aligned to Perch's (16, 4) grid."""

    def __init__(self, backbone_name="tf_efficientnet_b0.in1k", proj_dim=1536):
        super().__init__()
        self.mel = MelLogNormFp32()
        self.backbone = timm.create_model(backbone_name, pretrained=True,
                                          features_only=True, out_indices=(4,))
        in_dim = self.backbone.feature_info[-1]["num_chs"]
        self.projection = nn.Conv2d(in_dim, proj_dim, kernel_size=1)               # 1x1 conv = per-pixel linear

    def encode_spatial(self, wav):
        """waveform (B, T) -> spatial (B, 64, 1536) aligned to Perch's (16, 4) grid."""
        x = self.mel(wav)                                                          # (B, 3, 224, 224)
        feats = self.backbone(x)[-1]                                               # (B, 1280, 7, 7)
        feats = self.projection(feats)                                             # (B, 1536, 7, 7)
        # Resize to Perch's (16, 4) spatial grid (16 time x 4 mel)
        feats = F.interpolate(feats, size=(16, 4), mode="bilinear", align_corners=False)
        # Permute -> (B, 16, 4, 1536) -> (B, 64, 1536)
        B = feats.shape[0]
        return feats.permute(0, 2, 3, 1).reshape(B, -1, feats.shape[1])            # (B, 64, 1536)


# -------------------------- Adapted protohead for supervised side-loss --------------------------
class FrozenAdaptedHead(nn.Module):
    """Loads the Stage 1 INIT adapted head (W, kernel, bias) + frozen Perch prototypes."""

    def __init__(self, perch_protohead_npz: str, stage1_init_pt: str):
        super().__init__()
        data = np.load(perch_protohead_npz)
        P = torch.from_numpy(data["prototypes"]).float()                            # (14795, 1536, 4)
        s1 = torch.load(stage1_init_pt, map_location="cpu")
        W = s1["W"].float()                                                          # (234, 14795)
        ak = s1["adapted_kernel"].float()                                            # (234, 4)
        ab = s1["adapted_bias"].float()                                              # (234,)
        adapted_protos = torch.einsum("ce, exd -> cxd", W, P)                       # (234, 1536, 4)
        # Register as BUFFERS (frozen)
        self.register_buffer("protos", adapted_protos)
        self.register_buffer("kernel", ak)
        self.register_buffer("bias",   ab)

    def forward(self, spatial):
        sp_n = F.normalize(spatial, dim=-1, eps=1e-6)
        pr_n = F.normalize(self.protos, dim=1, eps=1e-6)
        sim = torch.einsum("bsd, cdk -> bsck", sp_n, pr_n)                          # (B, S, 234, 4)
        pooled, _ = sim.max(dim=1)                                                  # (B, 234, 4)
        return (pooled * self.kernel.unsqueeze(0)).sum(dim=-1) + self.bias          # (B, 234)


# -------------------------- Combined model --------------------------
class PerchSpatialDistill(nn.Module):
    def __init__(self, perch_protohead_npz, stage1_init_pt):
        super().__init__()
        self.backbone = SpatialDistillBackbone()
        self.adapted_head = FrozenAdaptedHead(perch_protohead_npz, stage1_init_pt)

    def forward(self, wav):
        spatial = self.backbone.encode_spatial(wav)
        adapted_logits = self.adapted_head(spatial)
        return spatial, adapted_logits


# -------------------------- Dataset (labelled + unlabelled combined) --------------------------
class SpatialDistillDataset(Dataset):
    """Per window: wav (160000 f16), perch_spatial (64, 1536).

    Pure spatial-distillation training set: ALL train_audio + ss_train (labelled) +
    ss_unlabeled (84k unannotated).  Stage 2 is fully unsupervised — labels are not used in
    training, so no rows need to be held out.  ss_val is excluded only because we evaluate on it.
    """

    def __init__(self, feat_dir: str, include_unlabelled: bool = True, val_fold: int = -1,
                 include_perch_logits: bool = False):
        feat_dir = Path(feat_dir)
        win = pd.read_csv(feat_dir / "windows.csv", low_memory=False)
        lab_mask = win.source.isin(["train_audio", "ss_train"]).values.copy()
        # When labels are used in training (Stage 3), exclude val_fold from labelled stream.
        # For pure-distill (Stage 2, val_fold=-1) no exclusion is needed.
        if val_fold is not None and val_fold >= 0:
            lab_mask &= ~((win.source == "train_audio").values & (win.fold.values == val_fold))
        self.lab_rows = np.where(lab_mask)[0].astype(np.int64)
        self.include_perch_logits = include_perch_logits
        self.lab_wav = np.load(feat_dir / "window_waveforms_f16.npy", mmap_mode="r")
        sp_paths = sorted(glob.glob(str(feat_dir / "shards" / "shard_*_spatial.npy")))
        self.lab_sp_mm = [np.load(p, mmap_mode="r") for p in sp_paths]
        sizes = [m.shape[0] for m in self.lab_sp_mm]
        self.lab_sp_offs = np.cumsum([0] + sizes)
        self.lab_labels = np.load(feat_dir / "windows_multihot.npy").astype(np.float32)
        # Perch logits — cached 14795-d per window — needed for Stage 3 perch-head distillation.
        if include_perch_logits:
            lab_shard_npz = sorted(glob.glob(str(feat_dir / "shards" / "shard_*.npz")))
            self.lab_perch_logits = np.concatenate([np.load(s)["logits"] for s in lab_shard_npz], axis=0)
            print(f"  [s2 ds] loaded labelled perch_logits: {self.lab_perch_logits.shape}")
        # Unlabelled
        self.include_unlab = include_unlabelled and (feat_dir / "window_waveforms_unlabeled_f16.npy").exists()
        if self.include_unlab:
            self.unl_wav = np.load(feat_dir / "window_waveforms_unlabeled_f16.npy", mmap_mode="r")
            unl_sp_paths = sorted(glob.glob(str(feat_dir / "shards_unlabeled" / "shard_*_spatial.npy")))
            self.unl_sp_mm = [np.load(p, mmap_mode="r") for p in unl_sp_paths]
            sizes_u = [m.shape[0] for m in self.unl_sp_mm]
            self.unl_sp_offs = np.cumsum([0] + sizes_u)
            self.n_unl = self.unl_sp_offs[-1]
            if include_perch_logits:
                unl_shard_npz = sorted(glob.glob(str(feat_dir / "shards_unlabeled" / "shard_*.npz")))
                self.unl_perch_logits = np.concatenate([np.load(s)["logits"] for s in unl_shard_npz], axis=0)
                print(f"  [s2 ds] loaded unlabelled perch_logits: {self.unl_perch_logits.shape}")
        else:
            self.n_unl = 0
        self.n_lab = len(self.lab_rows)
        self.n = self.n_lab + self.n_unl
        print(f"[SpatialDistillDataset] labelled={self.n_lab}  unlabelled={self.n_unl}  total={self.n}")

    def __len__(self): return self.n

    def _lab_spatial(self, lab_row):
        s = int(np.searchsorted(self.lab_sp_offs, lab_row, side="right") - 1)
        arr = np.asarray(self.lab_sp_mm[s][lab_row - self.lab_sp_offs[s]])
        return arr.reshape(-1, arr.shape[-1])                                       # (64, 1536)

    def _unl_spatial(self, u_idx):
        s = int(np.searchsorted(self.unl_sp_offs, u_idx, side="right") - 1)
        arr = np.asarray(self.unl_sp_mm[s][u_idx - self.unl_sp_offs[s]])
        return arr.reshape(-1, arr.shape[-1])

    def __getitem__(self, i):
        if i < self.n_lab:
            r = int(self.lab_rows[i])
            item = {
                "wav":  torch.from_numpy(np.asarray(self.lab_wav[r]).astype(np.float32)),
                "spatial_target": torch.from_numpy(self._lab_spatial(r).astype(np.float32)),
                "label": torch.from_numpy(self.lab_labels[r]),
                "is_labelled": torch.tensor(1, dtype=torch.bool),
            }
            if self.include_perch_logits:
                item["perch_logits_target"] = torch.from_numpy(self.lab_perch_logits[r].astype(np.float32))
            return item
        u = i - self.n_lab
        item = {
            "wav":  torch.from_numpy(np.asarray(self.unl_wav[u]).astype(np.float32)),
            "spatial_target": torch.from_numpy(self._unl_spatial(u).astype(np.float32)),
            "label": torch.zeros(234, dtype=torch.float32),
            "is_labelled": torch.tensor(0, dtype=torch.bool),
        }
        if self.include_perch_logits:
            item["perch_logits_target"] = torch.from_numpy(self.unl_perch_logits[u].astype(np.float32))
        return item


class _RowWavValDataset(Dataset):
    """Generic per-window val dataset: waveform from a memmap + label.  Used for both ss_val and
    the held-out focal fold."""
    def __init__(self, rows, wav_memmap, labels, name=""):
        self.rows = rows; self.wav = wav_memmap; self.labels = labels; self.name = name
        print(f"[ValDataset:{name}] {len(rows)} windows")
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        r = int(self.rows[i])
        return {"wav": torch.from_numpy(np.asarray(self.wav[r]).astype(np.float32)),
                "label": torch.from_numpy(self.labels[r])}


def build_val_datasets(feat_dir: str, val_fold: int = 0):
    """Return (ss_val_ds, focal_val_ds) — both index into window_waveforms_f16 + windows_multihot."""
    feat_dir = Path(feat_dir)
    win = pd.read_csv(feat_dir / "windows.csv", low_memory=False)
    wav = np.load(feat_dir / "window_waveforms_f16.npy", mmap_mode="r")
    labels = np.load(feat_dir / "windows_multihot.npy").astype(np.float32)
    ss_rows = np.where(win.source == "ss_val")[0].astype(np.int64)
    focal_rows = np.where((win.source == "train_audio") & (win.fold == val_fold))[0].astype(np.int64)
    return (_RowWavValDataset(ss_rows, wav, labels, "ss_val"),
            _RowWavValDataset(focal_rows, wav, labels, f"focal_val_fold{val_fold}"))


# -------------------------- Trainer --------------------------
def macro_auc(p, t):
    aucs = []
    for c in range(t.shape[1]):
        if (t[:, c] > 0).any() and (t[:, c] < 1).any():
            aucs.append(roc_auc_score(t[:, c], p[:, c]))
    return float(np.mean(aucs)) if aucs else 0.0


def cosine_distill_loss(student: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Per-token cosine-similarity loss: 1 - cos(student[b,s,:], target[b,s,:]) averaged over
    batch and spatial tokens.  Aligns direction only (magnitudes irrelevant for the cos-sim
    protohead downstream)."""
    sn = F.normalize(student.float(), dim=-1, eps=1e-6)                                # (B, S, D)
    tn = F.normalize(target.float(),  dim=-1, eps=1e-6)
    sim = (sn * tn).sum(dim=-1)                                                        # (B, S)
    return (1.0 - sim).mean()


def run_stage2_spatial(cfg: dict):
    torch.manual_seed(cfg.get("seed", 42)); np.random.seed(cfg.get("seed", 42))
    device = torch.device(f"cuda:{cfg.get('gpu', 0)}")
    exp_dir = Path(cfg["exp_dir"]); exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    train_ds = SpatialDistillDataset(cfg["feat_dir"], include_unlabelled=cfg.get("include_unlabelled", True))
    ss_val_ds, focal_val_ds = build_val_datasets(cfg["feat_dir"], val_fold=cfg.get("val_fold", 0))
    train_dl = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True,
                          num_workers=cfg["num_workers"], pin_memory=True, drop_last=True,
                          persistent_workers=cfg["num_workers"] > 0)
    ss_dl = DataLoader(ss_val_ds, batch_size=cfg["batch_size"], shuffle=False, num_workers=cfg["num_workers"])
    focal_dl = DataLoader(focal_val_ds, batch_size=cfg["batch_size"], shuffle=False, num_workers=cfg["num_workers"])

    model = PerchSpatialDistill(cfg["perch_protohead_npz"], cfg["stage1_init_pt"]).to(device)
    trainable = [p for p in model.backbone.parameters() if p.requires_grad]
    print(f"[s2sp] trainable {sum(p.numel() for p in trainable)/1e6:.2f}M  (backbone + 1x1 proj only)")

    optimizer = torch.optim.AdamW(trainable, lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 1e-4))
    sched = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=cfg["lr"],
                                                  total_steps=cfg["epochs"] * len(train_dl),
                                                  pct_start=0.03, anneal_strategy="cos")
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

    history, best = [], -1.0
    for ep in range(cfg["epochs"]):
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
        # Eval — pool ss_val + focal_val, compute three metrics, select on full
        ss_p, ss_t = _predict(ss_dl)
        fo_p, fo_t = _predict(focal_dl)
        full_p = np.concatenate([ss_p, fo_p]); full_t = np.concatenate([ss_t, fo_t])
        ss_auc    = macro_auc(ss_p,    ss_t)
        focal_auc = macro_auc(fo_p,    fo_t)
        full_auc  = macro_auc(full_p,  full_t)
        stats = {"epoch": ep, "distill_loss": float(np.mean(losses)),
                 "ss_auc": ss_auc, "focal_auc": focal_auc, "full_auc": full_auc,
                 "time": time.time() - t0}
        history.append(stats)
        print(f"  ep {ep:02d}  cos_distill {stats['distill_loss']:.4f}  "
              f"ss {ss_auc:.4f}  focal {focal_auc:.4f}  full {full_auc:.4f}  ({stats['time']:.0f}s)",
              flush=True)
        (exp_dir / "history.json").write_text(json.dumps(history, indent=2))
        torch.save(model.state_dict(), exp_dir / "last_model.pt")
        if full_auc > best:                                                            # SELECT ON full_auc
            best = full_auc
            torch.save(model.state_dict(), exp_dir / "best_model.pt")
            (exp_dir / "best_metric.json").write_text(json.dumps({
                "epoch": ep, "ss_auc": ss_auc, "focal_auc": focal_auc, "full_auc": full_auc}, indent=2))
    print(f"[s2sp] DONE. best full_auc={best:.4f} -> {exp_dir}/best_model.pt")
    return best
