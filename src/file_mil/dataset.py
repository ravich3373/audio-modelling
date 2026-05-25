"""FileBatchDataset: yields one FILE at a time (all its windows + file-level multi-hot label).

The file-level label is the union of primary (windows_multihot) and secondary labels
(parsed from manifest's `secondary_labels_raw`), so it captures all species the
annotator marked as present in the recording — not just the primary at the slicing.

For batching, files have varying numbers of windows (typically 3-10 for focal, 60+ for
ss). We collate via padding to max within batch and a `valid_mask` to exclude padding
from aggregation.
"""
import ast
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.perch_decoder.dataset import (PerchFeatureStore, load_eval_exclude,
                                       UNKNOWN_HOUR, UNKNOWN_SITE, UNKNOWN_MONTH)


def _parse_sec(s):
    if pd.isna(s) or not s: return []
    try: return ast.literal_eval(s)
    except (ValueError, SyntaxError): return []


def build_file_multihot(manifest_path: str, class_map_path: str, n_classes: int = 234):
    """For each manifest row (file), build (primary OR secondary) multi-hot (n_classes,).
    Returns: dict row_id -> np.array shape (n_classes,) uint8."""
    cmap = pd.read_csv(class_map_path).sort_values("our_id").reset_index(drop=True)
    label_to_ourid = {str(lab): i for i, lab in enumerate(cmap["primary_label"].astype(str))}
    mfst = pd.read_csv(manifest_path, low_memory=False)
    out = {}
    for _, row in mfst.iterrows():
        mh = np.zeros(n_classes, dtype=np.uint8)
        # Primary
        prim = str(row["labels"])
        if prim in label_to_ourid:
            mh[label_to_ourid[prim]] = 1
        # Secondary tokens
        for tok in _parse_sec(row["secondary_labels_raw"]):
            j = label_to_ourid.get(str(tok))
            if j is not None: mh[j] = 1
        out[int(row["row_id"])] = mh
    return out


class FileBatchDataset(Dataset):
    """Each item = one file (all its windows + file-level label).

    Item dict keys:
        spatial:   (N, 64, 1536) float32
        logits:    (N, 14795) float32 (Perch protohead outputs per window)
        win_label: (N, 234) float32 — original per-window primary multi-hot (for hybrid loss)
        file_label:(234,) float32 — primary OR secondary multi-hot (the MIL target)
        hour/site/month: (N,) int64 (per-window metadata, all same for a file)
        n_windows: int (= N)
        file_id:   int — manifest row_id
    """

    def __init__(self, store: PerchFeatureStore, cfg, split: str,
                 manifest_path: str = "experiments/perch_eval/manifest.csv",
                 class_map_path: str = "experiments/perch_eval/class_map.csv"):
        self.s = store; self.cfg = cfg; self.is_train = split == "train"
        win = store.win
        # ---- Filter windows by split ----
        if self.is_train:
            mask = win.source.isin(cfg.train_sources).values.copy()
            if cfg.val_fold is not None and cfg.val_fold >= 0:
                mask &= ~((win.source == "train_audio").values & (win.fold.values == cfg.val_fold))
            ex = load_eval_exclude(cfg)
            if ex is not None: mask[ex] = False
        else:
            mask = (win.source == cfg.val_source).values

        rows_global = np.where(mask)[0].astype(np.int64)
        # Group by (file = manifest row_id)
        row_ids = win["row_id"].values[rows_global]                          # (N_win,)
        order = np.argsort(row_ids, kind="stable")
        sorted_rows = rows_global[order]
        sorted_file_ids = row_ids[order]
        # Build file -> list of window global row ids
        self.files = []                                                       # list of (file_id, [window_rows])
        prev_fid = -1
        for fid, wrow in zip(sorted_file_ids, sorted_rows):
            if int(fid) != prev_fid:
                self.files.append((int(fid), [int(wrow)]))
                prev_fid = int(fid)
            else:
                self.files[-1][1].append(int(wrow))

        # File-level multi-hot (primary OR secondary)
        self.file_labels = build_file_multihot(manifest_path, class_map_path, cfg.num_classes)
        # Per-window primary multi-hot already in store.MH

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        fid, wrows = self.files[i]
        # Load all windows of this file
        sp = np.stack([self.s.spatial(int(r)) for r in wrows]).astype(np.float32)   # (N, 64, 1536)
        lg = np.stack([self.s.logit(int(r))   for r in wrows]).astype(np.float32)   # (N, 14795)
        win_label = np.stack([self.s.label(int(r)) for r in wrows]).astype(np.float32)  # (N, 234)
        # File label — primary OR secondary
        file_label = self.file_labels.get(fid, np.zeros(self.cfg.num_classes, dtype=np.uint8)).astype(np.float32)
        # Metadata — use the first window's (all should be same for a file)
        hour = np.full(len(wrows), int(self.s.hour_idx[wrows[0]]), dtype=np.int64)
        site = np.full(len(wrows), int(self.s.site_idx[wrows[0]]), dtype=np.int64)
        month = np.full(len(wrows), int(self.s.month_idx[wrows[0]]), dtype=np.int64)
        return {
            "spatial": sp, "logits": lg, "win_label": win_label,
            "file_label": file_label,
            "hour": hour, "site": site, "month": month,
            "n_windows": len(wrows), "file_id": fid,
        }


def collate_file_batch(items, pad_to_max: bool = True, max_windows_cap: int = 64):
    """Collate variable-sized files. Pads spatial/logits/win_label/meta to max(N) within
    batch and returns a `valid_mask` (B, N_max) so the model/loss can ignore padding.

    `max_windows_cap`: hard cap on N per file (drops extra windows for very long ss files);
    keeps memory bounded. 64 is plenty (most files have ≤ 10 windows; ss files can have 60+)."""
    B = len(items)
    Ns = [min(it["n_windows"], max_windows_cap) for it in items]
    N_max = max(Ns)
    spatial = np.zeros((B, N_max, items[0]["spatial"].shape[1], items[0]["spatial"].shape[2]), dtype=np.float32)
    logits = np.zeros((B, N_max, items[0]["logits"].shape[1]), dtype=np.float32)
    win_label = np.zeros((B, N_max, items[0]["win_label"].shape[1]), dtype=np.float32)
    file_label = np.zeros((B, items[0]["file_label"].shape[0]), dtype=np.float32)
    hour = np.zeros((B, N_max), dtype=np.int64)
    site = np.zeros((B, N_max), dtype=np.int64)
    month = np.zeros((B, N_max), dtype=np.int64)
    valid = np.zeros((B, N_max), dtype=np.float32)
    file_ids = np.zeros(B, dtype=np.int64)
    for b, it in enumerate(items):
        n = Ns[b]
        spatial[b, :n] = it["spatial"][:n]
        logits[b, :n] = it["logits"][:n]
        win_label[b, :n] = it["win_label"][:n]
        file_label[b] = it["file_label"]
        hour[b, :n] = it["hour"][:n]
        site[b, :n] = it["site"][:n]
        month[b, :n] = it["month"][:n]
        valid[b, :n] = 1.0
        file_ids[b] = it["file_id"]
    return {
        "spatial": torch.from_numpy(spatial),
        "logits": torch.from_numpy(logits),
        "win_label": torch.from_numpy(win_label),
        "file_label": torch.from_numpy(file_label),
        "hour": torch.from_numpy(hour),
        "site": torch.from_numpy(site),
        "month": torch.from_numpy(month),
        "valid": torch.from_numpy(valid),
        "file_ids": torch.from_numpy(file_ids),
        "n_windows": torch.from_numpy(np.array(Ns, dtype=np.int64)),
    }
