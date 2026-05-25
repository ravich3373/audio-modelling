#!/usr/bin/env python3
"""Local-machine DLVM inference for a soundscape file (or set of files).

Uses CACHED Perch features (experiments/perch_eval/shards) for our held-out ss_val files —
purpose is to (1) verify the inference pipeline produces same per-class AUC as analysis.md
(sanity check), (2) test temporal-smoothing post-processing, (3) generate the structured CSV
that mirrors external's submission format.

For external submission we'd run Perch online, but that requires the TF SavedModel and is what
notebooks/perch_decoder_submit_updated.ipynb does — that's the deployment-time path.

Usage:
  python scripts/dlvm_local_inference.py \\
    --checkpoint experiments_hdd/dlvm_audioaug_v1/best_model.pt \\
    --config configs/dlvm_audioaug_v1.json \\
    --out experiments_hdd/dlvm_audioaug_v1/local_submission_ssval.csv
"""
import os, sys, json, argparse, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from sklearn.metrics import roc_auc_score

from src.dlvm import DLVMConfig, DLVM
from src.perch_decoder.dataset import PerchFeatureStore
from src.post_process import temporal_smooth, power_scale


@torch.no_grad()
def infer_dlvm(model, store, row_ids, device, bs=256):
    """Run DLVM on given window row indices using cached Perch features."""
    model.eval()
    preds = []
    for i in range(0, len(row_ids), bs):
        batch_rows = row_ids[i:i + bs]
        sp = np.stack([store.spatial(int(r)) for r in batch_rows]).astype(np.float32)
        lg = np.stack([store.logit(int(r)) for r in batch_rows]).astype(np.float32)
        h = torch.as_tensor(store.hour_idx[batch_rows], dtype=torch.long, device=device)
        s = torch.as_tensor(store.site_idx[batch_rows], dtype=torch.long, device=device)
        mo = torch.as_tensor(store.month_idx[batch_rows], dtype=torch.long, device=device)
        spi = torch.as_tensor(sp, dtype=torch.float32, device=device)
        lgi = torch.as_tensor(lg, dtype=torch.float32, device=device)
        p = torch.sigmoid(model(spi, lgi, h, s, mo)).float().cpu().numpy()
        preds.append(p)
    return np.concatenate(preds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default=None, help="Output submission CSV")
    ap.add_argument("--source", default="ss_val", help="Window source to run on (ss_val for local test)")
    ap.add_argument("--temporal_window", type=int, default=3, help="Temporal smoothing window (1=off)")
    ap.add_argument("--power", type=float, default=1.0, help="Power scale (1.0=off)")
    ap.add_argument("--verify_auc", action="store_true",
                    help="If true, compute per-class AUC vs ground truth")
    args = ap.parse_args()

    cfg = DLVMConfig.load(args.config); cfg.gpu = 0
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    store = PerchFeatureStore(cfg.feat_dir, preload_logits=cfg.preload_logits)

    # Build model + load checkpoint
    model = DLVM(cfg, store.num_sites, store.perch_col).to(device)
    sd = torch.load(args.checkpoint, map_location=device)
    # strict=False to ignore extra heads (e.g. perch_distill)
    miss, unexp = model.load_state_dict(sd, strict=False)
    if unexp: print(f"[infer] unexpected keys: {unexp[:3]}{'...' if len(unexp)>3 else ''}")
    print(f"[infer] loaded {args.checkpoint}")

    # Select windows by source (file)
    win = store.win
    source_mask = (win["source"] == args.source).values
    rows = np.where(source_mask)[0].astype(np.int64)
    files = win.loc[source_mask, "filename"].values
    starts = win.loc[source_mask, "start_sec"].values
    print(f"[infer] running on {len(rows)} {args.source} windows from {len(set(files))} files")

    t0 = time.time()
    preds_raw = infer_dlvm(model, store, rows, device, bs=256)            # (N, 234)
    print(f"[infer] raw inference done in {time.time() - t0:.1f}s, shape {preds_raw.shape}")

    # Per-file temporal smoothing
    if args.temporal_window > 1:
        preds_smoothed = np.zeros_like(preds_raw)
        for f in np.unique(files):
            mask = files == f
            order = np.argsort(starts[mask])                                # within-file chronological
            idx_in_full = np.where(mask)[0][order]
            file_preds = preds_raw[idx_in_full]
            smoothed = temporal_smooth(file_preds, window=args.temporal_window)
            preds_smoothed[idx_in_full] = smoothed
        print(f"[infer] temporal smoothing (window={args.temporal_window}) applied across files")
    else:
        preds_smoothed = preds_raw

    # Power scale (sharpen / dull)
    if args.power != 1.0:
        preds_final = power_scale(preds_smoothed, p=args.power)
        print(f"[infer] power scale p={args.power} applied")
    else:
        preds_final = preds_smoothed

    # Build CSV (external format: row_id + 234 species columns)
    cmap = pd.read_csv(Path(cfg.feat_dir) / "class_map.csv").sort_values("our_id").reset_index(drop=True)
    species_cols = cmap["primary_label"].astype(str).tolist()
    # row_id = filename_stem_<end_sec_5_aligned>
    row_ids = [f"{Path(f).stem}_{int(s + 5)}" for f, s in zip(files, starts)]
    sub = pd.DataFrame(preds_final, columns=species_cols)
    sub.insert(0, "row_id", row_ids)

    if args.out:
        sub.to_csv(args.out, index=False)
        print(f"[infer] saved -> {args.out} (shape {sub.shape})")

    # Verify against ground truth
    if args.verify_auc:
        mh = np.load(Path(cfg.feat_dir) / "windows_multihot.npy")
        targs = mh[rows].astype(np.float32)
        # Per-class AUC on raw and smoothed
        def per_class_auc(p, t):
            aucs = []
            for c in range(t.shape[1]):
                if (t[:, c] > 0).any() and (t[:, c] < 1).any():
                    aucs.append(roc_auc_score(t[:, c], p[:, c]))
            return float(np.mean(aucs))
        macro_raw = per_class_auc(preds_raw, targs)
        macro_smoothed = per_class_auc(preds_smoothed, targs)
        macro_final = per_class_auc(preds_final, targs)
        print(f"\n[verify] macro-AUC on {args.source}:")
        print(f"  raw:                  {macro_raw:.4f}")
        print(f"  + temporal smooth({args.temporal_window}): {macro_smoothed:.4f}  (Δ {macro_smoothed - macro_raw:+.4f})")
        print(f"  + power({args.power}):              {macro_final:.4f}  (Δ {macro_final - macro_raw:+.4f})")
    return preds_final


if __name__ == "__main__":
    main()
