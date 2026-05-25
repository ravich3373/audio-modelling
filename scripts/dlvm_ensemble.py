#!/usr/bin/env python3
"""Ensemble several DLVM checkpoints on ss_val (or any source) — verifies whether
averaging predictions beats any single model. Uses our cached Perch features.

Strategies tried:
  - mean of sigmoid probabilities
  - rank-average
  - quantile-mix (α=0.5) — recommended by audio dataset 2025 top-2%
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
from src.post_process import rank_average, quantile_mix, power_scale


@torch.no_grad()
def infer_model(model, store, row_ids, device, bs=256):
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


def macro_auc(p, t):
    aucs = []
    for c in range(t.shape[1]):
        if (t[:, c] > 0).any() and (t[:, c] < 1).any():
            aucs.append(roc_auc_score(t[:, c], p[:, c]))
    return float(np.mean(aucs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", nargs="+", required=True,
                    help="List of paths to best_model.pt files (each with sibling config.json)")
    ap.add_argument("--source", default="ss_val")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    # Pick the first checkpoint's config as the canonical (they should agree on most fields)
    cfg = DLVMConfig.load(str(Path(args.checkpoints[0]).parent / "config.json")); cfg.gpu = 0
    store = PerchFeatureStore(cfg.feat_dir, preload_logits=cfg.preload_logits)

    win = store.win
    source_mask = (win["source"] == args.source).values
    rows = np.where(source_mask)[0].astype(np.int64)
    print(f"Running on {len(rows)} {args.source} windows")

    # Inference per model
    all_preds = []
    individual_aucs = []
    mh = np.load(Path(cfg.feat_dir) / "windows_multihot.npy")
    targs = mh[rows].astype(np.float32)

    for ckpt in args.checkpoints:
        ckpt = Path(ckpt)
        c = DLVMConfig.load(str(ckpt.parent / "config.json")); c.gpu = 0
        model = DLVM(c, store.num_sites, store.perch_col).to(device)
        sd = torch.load(ckpt, map_location=device)
        model.load_state_dict(sd, strict=False)
        t0 = time.time()
        p = infer_model(model, store, rows, device)
        dt = time.time() - t0
        a = macro_auc(p, targs)
        print(f"  {ckpt.parent.name:35s}  AUC {a:.4f}  ({dt:.1f}s)")
        all_preds.append(p)
        individual_aucs.append(a)
        del model
        torch.cuda.empty_cache()

    if len(all_preds) < 2:
        print("Need ≥2 models for ensemble; skipping ensemble step")
        return

    # Ensemble methods
    print(f"\nEnsemble methods (compared to best single {max(individual_aucs):.4f}):")
    mean_p = np.mean(all_preds, axis=0)
    print(f"  mean(σ):             AUC {macro_auc(mean_p, targs):.4f}")
    rank_p = rank_average(all_preds)
    print(f"  rank-avg:            AUC {macro_auc(rank_p, targs):.4f}")
    for alpha in [0.25, 0.5, 0.75]:
        qm = quantile_mix(all_preds, alpha=alpha)
        print(f"  quantile-mix(α={alpha:.2f}):  AUC {macro_auc(qm, targs):.4f}")

    # Save the best
    if args.out:
        # use mean for now
        cmap = pd.read_csv(Path(cfg.feat_dir) / "class_map.csv").sort_values("our_id").reset_index(drop=True)
        species_cols = cmap["primary_label"].astype(str).tolist()
        files = win.loc[source_mask, "filename"].values
        starts = win.loc[source_mask, "start_sec"].values
        row_ids = [f"{Path(f).stem}_{int(s + 5)}" for f, s in zip(files, starts)]
        sub = pd.DataFrame(mean_p, columns=species_cols)
        sub.insert(0, "row_id", row_ids)
        sub.to_csv(args.out, index=False)
        print(f"saved ensemble (mean) -> {args.out}")


if __name__ == "__main__":
    main()
