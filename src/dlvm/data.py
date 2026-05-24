"""Unlabelled-soundscape feature access for DLVM Phase 2b (semi-supervised domain alignment).

The 10,592 unlabelled `train_soundscapes` (84,736 windows) were run through frozen Perch into
`experiments/perch_eval/shards_unlabeled/` (same layout as the labelled shards: per-shard
`shard_NN_spatial.npy` memmap of (n,16,4,1536) f16). For Phase 2b we only need the spatial tokens as a
RECONSTRUCTION target — no labels, no protohead logits — so this store is intentionally minimal and does
NOT touch `src/perch_decoder/`. Metadata is UNKNOWN (soundscape provenance not parsed yet; Phase 4 iVAE can
add it). Mirrors `PerchFeatureStore.spatial`'s (16,4,1536)->(64,1536) reshape so the encoder sees identical
token geometry to the labelled path.
"""
import glob
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from src.perch_decoder.dataset import UNKNOWN_SITE, UNKNOWN_HOUR, UNKNOWN_MONTH


class UnlabeledFeatureStore:
    """Read-only memmap access to the unlabelled-soundscape Perch spatial tokens (recon target only)."""

    def __init__(self, feat_dir: str):
        ed = Path(feat_dir)
        spatial_files = sorted(glob.glob(str(ed / "shard_*_spatial.npy")))
        if not spatial_files:
            raise FileNotFoundError(f"no shard_*_spatial.npy under {ed}")
        self.spat_mm = [np.load(p, mmap_mode="r") for p in spatial_files]      # memmap, (n,16,4,1536) f16
        self.sizes = [m.shape[0] for m in self.spat_mm]
        self.offs = np.cumsum([0] + self.sizes)
        self.N = int(self.offs[-1])
        # logits live in the per-shard .npz (can't memmap) -> lazy-load + cache per shard (order matches spatial)
        self._shard_npz = sorted(glob.glob(str(ed / "shard_*.npz")))
        self._logit_cache = {}

    def __len__(self):
        return self.N

    def _shard_of(self, row):
        return int(np.searchsorted(self.offs, row, side="right") - 1)

    def spatial(self, row):                                   # (16,4,1536) -> (64,1536) fp32
        s = self._shard_of(row)
        sp = np.asarray(self.spat_mm[s][row - self.offs[s]])
        return sp.reshape(-1, sp.shape[-1]).astype(np.float32)

    def logit(self, row):                                     # (14795,) fp32 — for the model's Perch prior
        s = self._shard_of(row)
        if s not in self._logit_cache:
            self._logit_cache[s] = np.load(self._shard_npz[s])["logits"]
        return self._logit_cache[s][row - self.offs[s]].astype(np.float32)


class UnlabeledWindowDataset(Dataset):
    """Yields {spatial, perch_logits, hour, site, month} for an unlabelled soundscape window (UNKNOWN metadata).
    perch_logits are needed for the model's additive Perch-prior at forward (both teacher and student in E3)."""

    def __init__(self, store: UnlabeledFeatureStore, include_logits: bool = True):
        self.s = store
        self.include_logits = include_logits

    def __len__(self):
        return len(self.s)

    def __getitem__(self, i):
        item = {
            "spatial": torch.from_numpy(self.s.spatial(i)),                          # (64,1536)
            "hour": UNKNOWN_HOUR,
            "site": UNKNOWN_SITE,
            "month": UNKNOWN_MONTH,
        }
        if self.include_logits:
            item["perch_logits"] = torch.from_numpy(self.s.logit(i))                # (14795,)
        return item


class PseudoLabelDataset(Dataset):
    """Perch-teacher mined unlabelled windows (scripts/dlvm_mine_pseudolabels.py) for tail balancing.
    Same item schema as PerchWindowDataset so it ConcatDataset-es with the labelled set under the default
    collate. NO mosaic — these are single, confident soundscape windows added to diversify the rare tail."""

    def __init__(self, store: UnlabeledFeatureStore, pl_path: str):
        self.s = store
        d = np.load(pl_path)
        self.positions = d["positions"].astype(np.int64)      # index into the UnlabeledFeatureStore
        self.multihot = d["multihot"].astype(np.float32)      # (n,234) Perch-confident classes
        self.logits = d["logits"]                             # (n,14795) f16 — for the model's Perch prior

    def __len__(self):
        return len(self.positions)

    def __getitem__(self, i):
        return {
            "spatial": torch.from_numpy(self.s.spatial(int(self.positions[i]))),   # (64,1536)
            "perch_logits": torch.from_numpy(self.logits[i].astype(np.float32)),   # (14795,)
            "hour": UNKNOWN_HOUR,
            "site": UNKNOWN_SITE,
            "month": UNKNOWN_MONTH,
            "label": torch.from_numpy(self.multihot[i]),                           # (234,)
        }
