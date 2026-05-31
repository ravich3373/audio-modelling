"""Stage 2 dataset — yields waveform + cached Perch logits (distill target) + multi-hot label.

Uses the existing `experiments/perch_eval/window_waveforms_f16.npy` (44 GB memmap) for waveforms,
shards/*.npz for Perch logits, and windows_multihot.npy for labels.
"""
import glob
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class WavPerchLabelDataset(Dataset):
    """Per window: waveform (160000 f16), perch_logits (14795 f32), label (234 f32)."""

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

        # Waveform memmap (N_total, 160000) f16
        self.wav = np.load(feat_dir / "window_waveforms_f16.npy", mmap_mode="r")
        # Perch logits — concat across shards (in row order)
        shard_files = sorted(glob.glob(str(feat_dir / "shards" / "shard_*.npz")))
        parts = [np.load(s)["logits"] for s in shard_files]
        self.perch_logits = np.concatenate(parts, axis=0)                        # (N_total, 14795)
        # Labels (multi-hot)
        self.MH = np.load(feat_dir / "windows_multihot.npy").astype(np.float32)  # (N_total, 234)
        print(f"[WavPerchLabelDataset {split}] {len(self.rows)} windows | "
              f"wav {self.wav.shape} {self.wav.dtype} | perch_logits {self.perch_logits.shape} | "
              f"labels {self.MH.shape}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = int(self.rows[i])
        wav = np.asarray(self.wav[r]).astype(np.float32)                         # f16 -> f32
        pl  = self.perch_logits[r].astype(np.float32)
        y   = self.MH[r]
        return {
            "wav": torch.from_numpy(wav),
            "perch_logits": torch.from_numpy(pl),
            "label": torch.from_numpy(y),
            "row": r,
        }
