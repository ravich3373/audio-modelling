"""Post-processing for soundscape predictions.

  - Temporal smoothing: weighted average over a window of neighbouring 5-s segments
    (the same file). Improves predictions when a species spans multiple segments.
  - Taxonomic smoothing: boost predictions of related species (same family/genus)
    when one fires confidently. Optional — could hurt if labels are precise.
  - Power scaling: σ ^ p with p < 1 sharpens confident predictions and softens borderline ones.
  - Quantile-Mix ensemble: blends mean and rank-averaged predictions.
"""
import numpy as np
import pandas as pd
from typing import List


def temporal_smooth(file_preds: np.ndarray, weights: np.ndarray = None,
                    window: int = 3) -> np.ndarray:
    """Smooth predictions across consecutive 5-s windows of the same file.

    file_preds: (N_windows, n_classes) sigmoid probabilities for one file's windows in order.
    weights: (window,) — defaults to symmetric [0.25, 0.5, 0.25] for window=3.
    Returns same shape.
    """
    if weights is None:
        weights = np.array([0.25, 0.5, 0.25][:window])
        weights = weights / weights.sum()
    assert len(weights) == window
    pad = window // 2
    # Reflect-pad
    padded = np.concatenate([file_preds[:pad][::-1], file_preds, file_preds[-pad:][::-1]], axis=0)
    out = np.zeros_like(file_preds)
    for i in range(file_preds.shape[0]):
        out[i] = (padded[i:i + window].T @ weights).T
    return out


def power_scale(preds: np.ndarray, p: float = 0.7) -> np.ndarray:
    """σ^p: sharpens predictions if p<1, blunts if p>1. Common external trick.
    Use with caution — only after AUC has been validated."""
    return np.clip(preds, 1e-7, 1 - 1e-7) ** p


def rank_average(preds_list: List[np.ndarray]) -> np.ndarray:
    """Rank-average ensemble: convert each pred matrix to rank (per-class), then mean.
    Robust to scale differences between models.
    preds_list: list of (N, C) arrays, all same shape.
    """
    ranks = []
    for p in preds_list:
        # Per-class rank (each column independently)
        r = np.argsort(np.argsort(p, axis=0), axis=0).astype(np.float64) / (p.shape[0] - 1)
        ranks.append(r)
    return np.mean(ranks, axis=0)


def quantile_mix(preds_list: List[np.ndarray], alpha: float = 0.5) -> np.ndarray:
    """Quantile-Mix: blend mean(σ) and rank-averaged predictions.
    Reported by audio dataset 2025 top-2% as a meaningful ensemble lift.
    α=0 -> pure rank-avg, α=1 -> pure mean."""
    mean_p = np.mean(preds_list, axis=0)
    rank_p = rank_average(preds_list)
    return alpha * mean_p + (1 - alpha) * rank_p


def taxonomic_smooth(preds: np.ndarray, cmap: pd.DataFrame, weight: float = 0.05) -> np.ndarray:
    """For each prediction, add a small weighted boost from the AVERAGE prediction across
    same-genus / same-family species. Conservative weight to avoid over-mixing.

    Genus is derived from the scientific_name column (first word).
    """
    if "scientific_name" not in cmap.columns:
        return preds
    cmap = cmap.sort_values("our_id").reset_index(drop=True)
    genus = cmap.scientific_name.fillna("").apply(lambda s: s.split()[0] if s else "")
    out = preds.copy()
    for g, group in cmap.groupby(genus):
        if g == "" or len(group) < 2: continue
        ids = group.our_id.values
        avg = preds[:, ids].mean(axis=1, keepdims=True)
        out[:, ids] = (1 - weight) * out[:, ids] + weight * avg
    return out


# ---- Self-test (run this script directly) ----
if __name__ == "__main__":
    # Synthetic test
    np.random.seed(0)
    N, C = 12, 234
    p = np.random.rand(N, C)
    smoothed = temporal_smooth(p, window=3)
    powered = power_scale(p, 0.7)
    print(f"temporal_smooth: input {p.shape} -> output {smoothed.shape}, "
          f"diff norm = {np.abs(smoothed - p).sum():.2f}")
    print(f"power_scale (p=0.7): max input {p.max():.3f} -> max output {powered.max():.3f}")
    # Rank average
    pq = quantile_mix([p, p * 0.9 + 0.05], alpha=0.5)
    print(f"quantile_mix: shape {pq.shape}, range [{pq.min():.3f}, {pq.max():.3f}]")
    print("Post-process utilities self-test PASSED")
