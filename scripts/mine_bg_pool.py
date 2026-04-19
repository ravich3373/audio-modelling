#!/usr/bin/env python3
"""Mine the background-only pool from 84k unlabelled soundscape windows using calibrated
per-class Perch thresholds (from scripts/calibrate_perch_thresholds.py).

A window enters the bg pool iff NO Perch class fires above its calibrated τ_c.
Also save a "near-bg" pool (1-5 weak firings) as a less-aggressive alternative.

Outputs:
  experiments/perch_eval/bg_pool.npz                       indices + stats
  experiments/perch_eval/bg_pool_audit.md                  human-readable audit
"""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
from pathlib import Path

ED = Path("experiments/perch_eval")


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x.astype(np.float32)))


def main():
    t0 = time.time()

    # Load calibrated thresholds
    tau = np.load(ED / "perch_thresholds.npy")
    assert tau.shape == (14795,)
    print(f"[1] loaded τ: shape {tau.shape}, range [{tau.min():.3f}, {tau.max():.3f}]")
    print(f"    τ at MIN_TAU (0.10): {(tau == 0.10).sum()} / 14795 classes")
    print(f"    τ > 0.10: {(tau > 0.10).sum()} / 14795 classes")

    # Load unlabelled soundscape logits
    import glob
    shards = sorted(glob.glob(str(ED / "shards_unlabeled" / "shard_*.npz")))
    parts = []
    for s in shards:
        d = np.load(s)
        parts.append(d["logits"])
    s_lg = np.concatenate(parts, axis=0)
    print(f"[2] soundscape logits: {s_lg.shape}")

    # Compute per-window firing count: how many classes exceed τ_c?
    print("[3] computing per-window class firings (vectorized over (84736, 14795))...")
    scores = sigmoid(s_lg)
    above = scores >= tau[None, :]                                # (84k, 14795)
    n_firing = above.sum(axis=1)                                   # (84k,)
    print(f"    n_firing stats: min {n_firing.min()}, "
          f"p25 {np.quantile(n_firing, 0.25):.0f}, "
          f"median {np.median(n_firing):.0f}, "
          f"p75 {np.quantile(n_firing, 0.75):.0f}, "
          f"max {n_firing.max()}")

    # Bg pool: 0 firings
    is_bg = n_firing == 0
    bg_indices = np.where(is_bg)[0]
    near_bg_indices = np.where((n_firing >= 1) & (n_firing <= 5))[0]
    moderate_indices = np.where((n_firing >= 6) & (n_firing <= 20))[0]
    print(f"\n[4] Bg pool sizes:")
    print(f"    Strict (0 firings):   {len(bg_indices)} / 84736 ({100*len(bg_indices)/84736:.1f}%)")
    print(f"    Near-bg (1-5 firings): {len(near_bg_indices)} / 84736 ({100*len(near_bg_indices)/84736:.1f}%)")
    print(f"    Moderate (6-20):      {len(moderate_indices)} / 84736 ({100*len(moderate_indices)/84736:.1f}%)")

    if len(bg_indices) < 500:
        print("⚠️  Strict bg pool < 500 — thresholds too tight. Consider loosening q (currently 0.999).")
        print("   Falling back to use near-bg (1-5 firings) as the effective bg pool.")
    elif len(bg_indices) > 20000:
        print("⚠️  Strict bg pool > 20000 — thresholds too loose. Could tighten q.")

    # Histogram of n_firing
    print(f"\n[5] n_firing histogram (binned):")
    bins = [0, 1, 5, 10, 25, 50, 100, 250, 500, 1000, 2500, 14796]
    h, _ = np.histogram(n_firing, bins=bins)
    for i in range(len(bins)-1):
        print(f"    [{bins[i]:>5}, {bins[i+1]:>5}): {h[i]:>6} windows  ({100*h[i]/84736:5.1f}%)")

    # Save
    np.savez(ED / "bg_pool.npz",
             bg_indices=bg_indices.astype(np.int64),
             near_bg_indices=near_bg_indices.astype(np.int64),
             moderate_indices=moderate_indices.astype(np.int64),
             n_firing=n_firing.astype(np.int32))
    print(f"\n[6] saved -> {ED / 'bg_pool.npz'}")

    # Write audit
    lines = ["# Background pool mining — audit\n\n",
             f"Calibration: q=0.999, MIN_TAU=0.10\n",
             f"Runtime: {time.time() - t0:.1f}s\n\n",
             f"## Pool sizes\n",
             f"- **Strict bg** (0 firings): {len(bg_indices)} / 84736 windows ({100*len(bg_indices)/84736:.1f}%)\n",
             f"- **Near-bg** (1-5 firings): {len(near_bg_indices)} / 84736 windows ({100*len(near_bg_indices)/84736:.1f}%)\n",
             f"- **Moderate** (6-20 firings): {len(moderate_indices)} / 84736 windows ({100*len(moderate_indices)/84736:.1f}%)\n\n",
             f"## n_firing histogram\n",
             f"| bin | count | % |\n|---|---:|---:|\n"]
    for i in range(len(bins)-1):
        lines.append(f"| [{bins[i]}, {bins[i+1]}) | {h[i]} | {100*h[i]/84736:.1f}% |\n")
    lines.append("\n## Recommendation\n")
    if len(bg_indices) >= 1000:
        lines.append(f"Use **strict bg pool** ({len(bg_indices)} windows) for BNM augmentation. "
                     f"Sample at SNR 0-15 dB.\n")
    else:
        lines.append(f"Strict bg pool too small ({len(bg_indices)}); use **near-bg pool** "
                     f"({len(near_bg_indices)} windows) at higher SNR (10-20 dB) instead.\n")

    (ED / "bg_pool_audit.md").write_text("".join(lines))
    print(f"     -> {ED / 'bg_pool_audit.md'}")


if __name__ == "__main__":
    main()
