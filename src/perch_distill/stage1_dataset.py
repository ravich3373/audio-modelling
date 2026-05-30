"""Stage 1 dataset — yields (cached Perch spatial feature, multi-hot label) per window.

Reuses the existing `experiments/perch_eval/` cache (shards/*.npy spatial memmaps,
windows.csv manifest, windows_multihot.npy labels).
"""
import glob
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class CachedSpatialDataset(Dataset):
    """Per-window: spatial (64, 1536) + multi-hot label (234)."""

    def __init__(self, feat_dir: str, split: str, train_sources=("train_audio", "ss_train")):
        feat_dir = Path(feat_dir)
        win = pd.read_csv(feat_dir / "windows.csv", low_memory=False)
        if split == "train":
            mask = win.source.isin(train_sources).values
        elif split == "val":
            mask = (win.source == "ss_val").values
        else:
            raise ValueError(split)
        self.rows = np.where(mask)[0].astype(np.int64)
        # Memmap spatial shards in row-order
        sp_paths = sorted(glob.glob(str(feat_dir / "shards" / "shard_*_spatial.npy")))
        self.sp_mm = [np.load(p, mmap_mode="r") for p in sp_paths]            # each (n, 16, 4, 1536)
        sizes = [m.shape[0] for m in self.sp_mm]
        self.sp_offs = np.cumsum([0] + sizes)
        # Multi-hot labels (N_win, 234)
        self.MH = np.load(feat_dir / "windows_multihot.npy").astype(np.float32)
        print(f"[CachedSpatialDataset {split}] {len(self.rows)} windows  ; "
              f"sources={sorted(win.loc[mask, 'source'].unique())} ; "
              f"shards={[m.shape for m in self.sp_mm]}")

    def __len__(self):
        return len(self.rows)

    def _spatial(self, row: int) -> np.ndarray:
        """Load spatial (16, 4, 1536) -> flattened (64, 1536)."""
        s = int(np.searchsorted(self.sp_offs, row, side="right") - 1)
        arr = np.asarray(self.sp_mm[s][row - self.sp_offs[s]])                # (16, 4, 1536)
        return arr.reshape(-1, arr.shape[-1])                                  # (64, 1536)

    def __getitem__(self, i):
        r = int(self.rows[i])
        return {
            "spatial": torch.from_numpy(self._spatial(r).astype(np.float32)),  # (64, 1536)
            "label":   torch.from_numpy(self.MH[r]),                           # (234,)
            "row":     r,
        }
