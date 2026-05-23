"""Dataset over PRECOMPUTED Perch 2.0 features (experiments/perch_eval/).

Row-aligned tensors (windows.csv row i == multihot[i] == shard-concat emb/logits/spatial[i]):
  - spatial: shard_*_spatial.npy (memmap; ~27GB total) -> (16,4,1536) per window
  - logits : shard_*.npz['logits'] (optionally preloaded to RAM; ~4GB) -> (14795,)
  - labels : windows_multihot.npy (137741,234) uint8
  - metadata: site/hour/month columns of windows.csv

Feature-space mosaic (train only): the analog of the codebase's waveform MosaicDataset.
Beta-binomial #sources -> Dirichlet weights -> gain-normalized SUM of spatial tokens,
elementwise-MAX of logits, OR (union) of labels (matches mosaic_label_mode='or').
"""
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import soundfile as sf
import librosa
from torch.utils.data import Dataset
from scipy.stats import betabinom

SR, WINL = 32000, 160000

UNKNOWN_SITE = 0      # site idx 0 reserved for unknown/focal (train_audio has no site)
UNKNOWN_HOUR = 24     # hour idx 24 = unknown
UNKNOWN_MONTH = 0     # month idx 0 = unknown


def load_eval_exclude(cfg):
    """Rows held out for the all-234-class eval split (build_eval_split.py) -> excluded from
    training to avoid leakage. Returns an int64 array of row ids, or None if disabled/absent."""
    if not getattr(cfg, "use_eval_split", False):
        return None
    p = Path(cfg.eval_split) if getattr(cfg, "eval_split", "") else Path(cfg.feat_dir) / "eval_split.json"
    if not p.exists():
        return None
    rows = json.loads(p.read_text()).get("train_exclude_rows", [])
    return np.array(rows, dtype=np.int64) if rows else None


class PerchFeatureStore:
    """Shared, read-only access to the extracted Perch tensors (built once, before
    DataLoader workers fork so it is shared copy-on-write / via mmap)."""

    def __init__(self, feat_dir: str, preload_logits: bool = True):
        ed = Path(feat_dir)
        self.win = pd.read_csv(ed / "windows.csv", low_memory=False)
        self.MH = np.load(ed / "windows_multihot.npy")                       # (N,234) uint8
        self.cmap = pd.read_csv(ed / "class_map.csv")
        self.perch_col = self.cmap.sort_values("our_id").perch_class_id.values.astype(np.int64)

        shard_npz = sorted(glob.glob(str(ed / "shards/shard_*.npz")))
        spatial_files = sorted(glob.glob(str(ed / "shards/shard_*_spatial.npy")))
        self.sizes = [np.load(s)["row_id"].shape[0] for s in shard_npz]
        self.offs = np.cumsum([0] + self.sizes)
        self.spat_mm = [np.load(p, mmap_mode="r") for p in spatial_files]    # memmap
        self._shard_npz = shard_npz
        if preload_logits:
            self.logits = np.concatenate([np.load(s)["logits"] for s in shard_npz])  # (N,14795) fp16
            self.logits_mm = None
        else:
            self.logits = None
            self.logits_mm = shard_npz                                        # lazy per-shard
            self._logit_cache = {}                                            # shard_idx -> full logits array

        # metadata vocab / indices (precompute for all rows)
        sites = sorted(s for s in self.win.site.dropna().astype(str).unique()
                       if s not in ("", "nan"))
        self.sites = sites
        self.site2idx = {s: i + 1 for i, s in enumerate(sites)}               # 0 = unknown
        self.num_sites = len(sites) + 1
        site_s = self.win.site.astype(str)
        self.site_idx = site_s.map(self.site2idx).fillna(UNKNOWN_SITE).astype(np.int64).values
        h = self.win.hour.values
        self.hour_idx = np.where((h >= 0) & (h <= 23), h, UNKNOWN_HOUR).astype(np.int64)
        m = self.win.month.values
        self.month_idx = np.where((m >= 1) & (m <= 12), m, UNKNOWN_MONTH).astype(np.int64)

    def _shard_of(self, row):
        return int(np.searchsorted(self.offs, row, side="right") - 1)

    def spatial(self, row):                                   # (16,4,1536) -> (64,1536) fp32
        s = self._shard_of(row)
        sp = np.asarray(self.spat_mm[s][row - self.offs[s]])
        return sp.reshape(-1, sp.shape[-1]).astype(np.float32)

    def logit(self, row):                                     # (14795,) fp32
        if self.logits is not None:
            return self.logits[row].astype(np.float32)
        s = self._shard_of(row)
        if s not in self._logit_cache:            # npz can't memmap; load the shard's logits once
            self._logit_cache[s] = np.load(self.logits_mm[s])["logits"]
        return self._logit_cache[s][row - self.offs[s]].astype(np.float32)

    def label(self, row):                                     # (234,) fp32
        return self.MH[row].astype(np.float32)


class PerchWindowDataset(Dataset):
    def __init__(self, store: PerchFeatureStore, cfg, split: str):
        self.s = store
        self.cfg = cfg
        self.is_train = split == "train"
        win = store.win
        if self.is_train:
            mask = win.source.isin(cfg.train_sources).values.copy()
            if cfg.val_fold is not None and cfg.val_fold >= 0:               # optionally hold out a focal fold
                mask &= ~((win.source == "train_audio").values & (win.fold.values == cfg.val_fold))
            ex = load_eval_exclude(cfg)                                      # held-out all-class eval rows
            if ex is not None:
                mask[ex] = False
        else:
            mask = (win.source == cfg.val_source).values
        self.rows = np.where(mask)[0].astype(np.int64)
        self._nsrc = betabinom(max(cfg.mosaic_max_sources - 1, 0),
                               cfg.mosaic_beta_binomial_alpha, cfg.mosaic_beta_binomial_beta)

    def __len__(self):
        return len(self.rows)

    def _combine(self, rows):
        if len(rows) == 1:
            r = rows[0]
            return self.s.spatial(r), self.s.logit(r), self.s.label(r)
        n = len(rows)
        w = np.random.dirichlet([self.cfg.mosaic_dirichlet_concentration] * n).astype(np.float32)
        sp = np.stack([self.s.spatial(r) for r in rows])      # (n,64,1536)
        lg = np.stack([self.s.logit(r) for r in rows])        # (n,14795)
        lb = np.stack([self.s.label(r) for r in rows])        # (n,234)
        sp = (w[:, None, None] * sp).sum(0) / np.sqrt((w ** 2).sum())   # gain-normalized sum
        lg = lg.max(0)                                        # presence: max logit
        lb = np.clip(lb.sum(0), 0.0, 1.0)                     # OR (union) labels
        return sp, lg, lb

    def __getitem__(self, i):
        r0 = int(self.rows[i])
        rows = [r0]
        if self.is_train and self.cfg.mosaic_prob > 0 and np.random.random() < self.cfg.mosaic_prob:
            n = 1 + int(self._nsrc.rvs())
            if n > 1:
                others = np.random.choice(self.rows, size=n - 1, replace=False)
                rows += [int(x) for x in others]
        sp, lg, lb = self._combine(rows)
        return {
            "spatial": torch.from_numpy(sp),                  # (64,1536)
            "perch_logits": torch.from_numpy(lg),             # (14795,)
            "hour": int(self.s.hour_idx[r0]),
            "site": int(self.s.site_idx[r0]),
            "month": int(self.s.month_idx[r0]),
            "label": torch.from_numpy(lb),                    # (234,)
        }


class MosaicWaveformDataset(Dataset):
    """REAL audio-mosaic: mixes window WAVEFORMS (codebase recipe) so the mix can be run
    through Perch 2.0. HYBRID: unmixed windows (n=1) return CACHED Perch features (no Perch
    needed); genuinely-mixed windows (n>=2) return the mixed waveform for the Perch actor
    pool. Validated load path: soundfile segment -> resample -> pad (matches the cached
    extraction to fp16). Optional wav_cache memmap (N,160000) f16 avoids per-item decode."""

    def __init__(self, store: PerchFeatureStore, cfg, split: str, wav_cache=None,
                 audio_aug=None):
        self.s = store; self.cfg = cfg; self.is_train = split == "train"
        win = store.win
        if self.is_train:
            mask = win.source.isin(cfg.train_sources).values.copy()
            if cfg.val_fold is not None and cfg.val_fold >= 0:
                mask &= ~((win.source == "train_audio").values & (win.fold.values == cfg.val_fold))
            ex = load_eval_exclude(cfg)                                      # held-out all-class eval rows
            if ex is not None:
                mask[ex] = False
        else:
            mask = (win.source == cfg.val_source).values
        self.rows = np.where(mask)[0].astype(np.int64)
        self.fp = win["filepath"].values
        self.start = win["start_sec"].values
        # Per-row source flag for source-conditional augmentation.
        # Soundscape rows (ss_train, ss_val) pass through UNAUGMENTED — we need the model to adapt
        # to the actual soundscape distribution. Only focal (train_audio) rows are mosaic-mixed and
        # run through `audio_aug` (BNM/noise/EQ). Mosaic-mixing candidates are also restricted to
        # focal so we never contaminate a clean ss anchor with focal noise.
        self._is_focal = (win["source"].values == "train_audio")
        self._nsrc = betabinom(max(cfg.mosaic_max_sources - 1, 0),
                               cfg.mosaic_beta_binomial_alpha, cfg.mosaic_beta_binomial_beta)
        self.wav_cache = wav_cache
        # When `audio_aug` is set, it is applied to every FOCAL window's waveform AFTER mosaic
        # mixing. ss windows skip it regardless (see __getitem__ short-circuit). Eval split also
        # passes through unaugmented and uses the cached path.
        self.audio_aug = audio_aug if self.is_train else None
        # Candidate pool for mosaic peers — focal-only when training (None for val).
        self._focal_rows = (self.rows[self._is_focal[self.rows]].astype(np.int64)
                            if self.is_train else self.rows)

    def __len__(self):
        return len(self.rows)

    def _wav(self, row):
        if self.wav_cache is not None:
            return np.asarray(self.wav_cache[row]).astype(np.float32)
        fp, st = self.fp[row], float(self.start[row])
        fsr = sf.info(fp).samplerate
        y, _ = sf.read(fp, start=int(st * fsr), frames=int(5 * fsr), dtype="float32")
        if y.ndim > 1: y = y.mean(1)
        if fsr != SR: y = librosa.resample(y, orig_sr=fsr, target_sr=SR)
        return np.pad(y, (0, max(0, WINL - len(y))))[:WINL]

    def _gain(self, y):                                       # per-source peak-normalize (Perch style)
        g = np.random.uniform(self.cfg.perch_gain_min, self.cfg.perch_gain_max)
        return y * (g / (np.abs(y).max() + 0.01))

    def __getitem__(self, i):
        r0 = int(self.rows[i])
        meta = {"hour": int(self.s.hour_idx[r0]), "site": int(self.s.site_idx[r0]),
                "month": int(self.s.month_idx[r0])}
        # SS rows short-circuit: ALWAYS clean cached features (no mosaic, no audio aug). This is the
        # core of the "let the model adapt to the real ss distribution" rule.
        anchor_is_focal = bool(self._is_focal[r0]) if self.is_train else False
        if self.is_train and not anchor_is_focal:
            return {"needs_perch": False, "spatial": self.s.spatial(r0),
                    "perch_logits": self.s.logit(r0), "label": self.s.label(r0), **meta}
        # Focal path: optional mosaic mixing + audio aug.
        n = 1
        if (self.is_train and anchor_is_focal and self.cfg.mosaic_prob > 0
                and np.random.random() < self.cfg.mosaic_prob):
            n = 1 + int(self._nsrc.rvs())
        if n == 1 and self.audio_aug is None:                 # cached path (no Perch, no augs)
            return {"needs_perch": False, "spatial": self.s.spatial(r0),
                    "perch_logits": self.s.logit(r0), "label": self.s.label(r0), **meta}
        if n == 1:                                            # solo waveform path (augs enabled)
            mix = self._gain(self._wav(r0))                   # gain-normalized single source
            lb = self.s.label(r0).astype(np.float32)
        else:                                                  # multi-source mosaic path (focal-only peers)
            others = np.random.choice(self._focal_rows, size=n - 1, replace=False)
            rows = [r0] + [int(x) for x in others]
            w = np.random.dirichlet([self.cfg.mosaic_dirichlet_concentration] * n).astype(np.float32)
            mix = sum(w[j] * self._gain(self._wav(r)) for j, r in enumerate(rows))
            mix = mix / np.sqrt((w ** 2).sum())               # gain-normalized sum
            lb = np.clip(np.sum([self.s.label(r) for r in rows], 0), 0, 1).astype(np.float32)
        # Apply audio augmentations (BNM + noise + EQ + pitch + time shift) post-mosaic.  Focal only
        # — ss anchors already returned above without ever touching this branch.
        if self.audio_aug is not None:
            mix = self.audio_aug(mix)
        return {"needs_perch": True, "wav": mix.astype(np.float32), "label": lb, **meta}


def collate_mosaic(items, n_classes=234, spatial_tokens=64, spatial_dim=1536, perch_dim=14795):
    """Hybrid collate: cached samples fill (spatial, perch_logits) now; mixed samples carry
    a waveform in `wavs` (+ position `wav_pos`) to be filled by the Perch actor pool."""
    B = len(items)
    label = torch.from_numpy(np.stack([it["label"] for it in items]))
    hour = torch.tensor([it["hour"] for it in items], dtype=torch.long)
    site = torch.tensor([it["site"] for it in items], dtype=torch.long)
    month = torch.tensor([it["month"] for it in items], dtype=torch.long)
    # f16 batch tensors: the worker->main IPC ships ~half the bytes (the dense f32 spatial was 100MB/batch
    # and the single main process could only receive ~3.5 batch/s). The model runs under autocast; the
    # mixed wav is recast to f32 inside the Perch actor.
    spatial = torch.zeros(B, spatial_tokens, spatial_dim, dtype=torch.float16)
    perch_logits = torch.zeros(B, perch_dim, dtype=torch.float16)
    wavs, pos = [], []
    for i, it in enumerate(items):
        if it["needs_perch"]:
            wavs.append(it["wav"]); pos.append(i)
        else:
            spatial[i] = torch.from_numpy(it["spatial"]).half()
            perch_logits[i] = torch.from_numpy(it["perch_logits"]).half()
    wavs = np.stack(wavs).astype(np.float16) if wavs else np.zeros((0, WINL), np.float16)
    return {"spatial": spatial, "perch_logits": perch_logits, "wavs": wavs,
            "wav_pos": torch.tensor(pos, dtype=torch.long),
            "label": label, "hour": hour, "site": site, "month": month}
