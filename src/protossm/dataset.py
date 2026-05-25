"""Dataset for ProtoSSM training.

Per file:
  - Mean-pool spatial Perch features (64, 1536) → (1536,) per window
  - Stack windows of the file → (N_window, 1536)
  - Pad/truncate to fixed N_WINDOWS (12, matching the published notebook)
  - File-level label = primary OR secondary multi-hot
  - Per-window labels = replicate file-level label across windows (for the windowed BCE loss
    in the published recipe — they treat all windows of a file as positive for file species)

Inputs are precomputed and cached so training is just feature shuffling.
"""
import ast
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


def _parse_sec(s):
    if pd.isna(s) or not s: return []
    try: return ast.literal_eval(s)
    except (ValueError, SyntaxError): return []


def build_protossm_cache(feat_dir: str, manifest_path: str, class_map_path: str,
                          n_windows: int = 12, out_dir: str = "experiments/perch_eval/protossm_cache"):
    """One-time pre-compute: for each file in our manifest, build (emb, scores, label, meta) arrays
    suitable for ProtoSSM training.

    emb[file]:    (n_windows, 1536) — mean-pooled spatial Perch features per window, padded/truncated
    scores[file]: (n_windows, 14795) — Perch protohead logits per window, padded/truncated
    label[file]:  (n_windows, 234) — file-level multi-hot replicated across windows (primary+secondary)
    site/hour:    per-file site index + hour (used by ProtoSSM)

    Output: protossm_cache/{emb, scores, label, sites, hours, filenames}.npy
    """
    import glob
    feat_dir = Path(feat_dir)
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    # Load class map
    cmap = pd.read_csv(class_map_path).sort_values("our_id").reset_index(drop=True)
    label_to_ourid = {str(lab): i for i, lab in enumerate(cmap["primary_label"].astype(str))}
    n_classes = len(cmap)

    # Load manifest + windows
    manifest = pd.read_csv(manifest_path, low_memory=False)
    # Build fast lookup: (source, basename) -> first matching manifest row index
    manifest["__basename"] = manifest["filepath"].apply(lambda p: Path(p).name)
    manifest_lookup = {(s, b): i for i, (s, b) in enumerate(zip(manifest["source"], manifest["__basename"]))}
    win = pd.read_csv(feat_dir / "windows.csv", low_memory=False)

    # Cache Perch features (concatenated shards, in window-row order)
    shards = sorted(glob.glob(str(feat_dir / "shards" / "shard_*.npz")))
    sp_shards = sorted(glob.glob(str(feat_dir / "shards" / "shard_*_spatial.npy")))
    parts_logits = []
    for s in shards: parts_logits.append(np.load(s)["logits"])
    all_logits = np.concatenate(parts_logits, axis=0)                       # (N_win, 14795)
    print(f"all_logits: {all_logits.shape}")
    # Spatial: memmap concatenation
    sp_mm = [np.load(p, mmap_mode="r") for p in sp_shards]                  # each (n_shard, 16, 4, 1536)
    sp_sizes = [m.shape[0] for m in sp_mm]
    sp_offs = np.cumsum([0] + sp_sizes)

    def get_spatial(row):
        s = int(np.searchsorted(sp_offs, row, side="right") - 1)
        arr = np.asarray(sp_mm[s][row - sp_offs[s]])
        return arr.reshape(-1, arr.shape[-1])                                # (64, 1536)

    # Per-window primary multi-hot (for adding ss per-window labels to file label)
    mh_lookup = np.load(feat_dir / "windows_multihot.npy").astype(np.uint8)   # (N_win, 234)

    # Per-file: group by (source, filename). manifest's row_id is per-recording for focal but
    # per-WINDOW for ss sources (each ss window has its own manifest row), so grouping by row_id
    # gives single-window "files" for ss — BUG. Grouping by (source, filename) yields the correct
    # per-recording grouping for focal AND multi-window groups for ss files. After grouping, sort
    # within each group by start_sec/win_idx so the SSM sees windows in temporal order.
    win = win.sort_values(["source", "filename", "win_idx" if "win_idx" in win.columns else "start_sec"]).reset_index(drop=True)
    files_to_process = list(win.groupby(["source", "filename"], sort=False))
    n_files = len(files_to_process)
    print(f"caching {n_files} files into ProtoSSM format (n_windows={n_windows}) — grouped by (source, filename)")
    # Distribution by source
    by_src = win.groupby("source").apply(lambda g: len(g.groupby("filename")))
    print(f"  files per source: {by_src.to_dict()}")
    avg_win = win.groupby(["source", "filename"]).size().groupby(level=0).mean()
    print(f"  avg windows/file: {avg_win.to_dict()}")
    emb_out = np.zeros((n_files, n_windows, 1536), dtype=np.float16)
    scores_out = None   # skipped — saved 12.6 GB; we use mse_weight=0 anyway
    label_out = np.zeros((n_files, n_classes), dtype=np.uint8)
    sites_out = np.zeros(n_files, dtype=np.int32)
    hours_out = np.zeros(n_files, dtype=np.int32)
    fnames_out = np.empty(n_files, dtype=object)
    sources_out = np.empty(n_files, dtype=object)
    for fidx, ((src, fname), grp) in enumerate(files_to_process):
        rows = grp["row"].values
        n_real = min(len(rows), n_windows)
        for k in range(n_real):
            sp = get_spatial(int(rows[k])).astype(np.float32)
            emb_out[fidx, k] = sp.mean(axis=0).astype(np.float16)
        # File label: primary + secondary from manifest via fast dict lookup
        mkey = (src, fname)
        if mkey in manifest_lookup:
            mi = manifest_lookup[mkey]
            prim = str(manifest["labels"].iloc[mi])
            if prim in label_to_ourid:
                label_out[fidx, label_to_ourid[prim]] = 1
            for tok in _parse_sec(manifest["secondary_labels_raw"].iloc[mi]):
                j = label_to_ourid.get(str(tok))
                if j is not None: label_out[fidx, j] = 1
        # For ss sources, the per-window labels in windows.csv carry the actual species annotations
        # (since ss labels are per-window in our setup). Add those to the file label too.
        for r in rows:
            mhrow = mh_lookup[int(r)] if int(r) < len(mh_lookup) else None
            if mhrow is not None: label_out[fidx] |= mhrow
        # Meta
        site_raw = grp["site"].iloc[0]
        if isinstance(site_raw, str) and site_raw.startswith("S"):
            try: sites_out[fidx] = int(site_raw[1:])
            except ValueError: sites_out[fidx] = 0
        else:
            sites_out[fidx] = 0
        try: hr = int(grp["hour"].iloc[0])
        except (ValueError, TypeError): hr = -1
        hours_out[fidx] = max(0, min(23, hr)) if hr >= 0 else 0
        fnames_out[fidx] = fname
        sources_out[fidx] = src

    np.save(out_dir / "emb.npy", emb_out)
    # scores.npy SKIPPED (mse_weight=0; uncomment to enable Perch-logits fusion)
    np.save(out_dir / "label.npy", label_out)
    np.save(out_dir / "sites.npy", sites_out)
    np.save(out_dir / "hours.npy", hours_out)
    np.save(out_dir / "filenames.npy", fnames_out)
    np.save(out_dir / "sources.npy", sources_out)
    print(f"saved -> {out_dir}/  ({emb_out.nbytes / 1e9:.2f} GB emb)  "
          f"file sources distribution: {dict(zip(*np.unique(sources_out, return_counts=True)))}")


class ProtoSSMFileDataset(Dataset):
    """Yields {emb, scores, label, site, hour} per file. All preloaded into RAM at init.

    split: 'train' uses train_audio + ss_train sources (exclude eval split); 'val' uses ss_val.
    """
    def __init__(self, cache_dir: str = "experiments/perch_eval/protossm_cache",
                 split: str = "train", eval_split_path: str = None):
        cache_dir = Path(cache_dir)
        self.emb = np.load(cache_dir / "emb.npy")                            # (N, T, 1536)
        # scores skipped — fusion disabled (mse_weight=0)
        self.scores = None
        self.label = np.load(cache_dir / "label.npy").astype(np.float32)     # (N, n_classes) file-level
        self.sites = np.load(cache_dir / "sites.npy").astype(np.int64)
        self.hours = np.load(cache_dir / "hours.npy").astype(np.int64)
        self.filenames = np.load(cache_dir / "filenames.npy", allow_pickle=True)
        sources = np.load(cache_dir / "sources.npy", allow_pickle=True)
        if split == "train":
            mask = np.isin(sources, ["train_audio", "ss_train"])
        elif split == "val":
            mask = sources == "ss_val"
        else:
            raise ValueError(f"unknown split {split}")
        self.idx = np.where(mask)[0]
        print(f"ProtoSSMFileDataset[{split}]: {len(self.idx)} files (sources: {np.unique(sources[mask])})")

    def __len__(self): return len(self.idx)

    def __getitem__(self, i):
        k = int(self.idx[i])
        return {
            "emb": torch.from_numpy(self.emb[k].astype(np.float32)),         # (T, 1536)
            "scores": torch.from_numpy(self.scores[k].astype(np.float32)),   # (T, 14795)
            "label": torch.from_numpy(self.label[k]),                        # (n_classes,)
            "site": torch.tensor(self.sites[k], dtype=torch.long),
            "hour": torch.tensor(self.hours[k], dtype=torch.long),
        }
