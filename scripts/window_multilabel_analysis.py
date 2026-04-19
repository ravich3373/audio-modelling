#!/usr/bin/env python3
"""Window-level multi-label prediction analysis on soundscape_val.

For each 5s window: which species are PRESENT (ground truth), what PROBABILITY the
model assigned each, and whether it was PREDICTED (prob > threshold) — plus the
false positives. Aggregates to precision/recall/F1, a threshold sweep, and
per-class recall@threshold. This is the task-relevant view (the project scores
per-window multi-label), unlike per-class embedding analysis.

Default: our EffNet soundscape preds (ss_preds.npz: preds,targets (N,234)).
Run in the `audio dataset` env.
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import sys; sys.path.insert(0, ".")
from src.utils import get_label_mapping

ap = argparse.ArgumentParser()
ap.add_argument("--preds", default="experiments_hdd/ablation_r5_v2init_vad/epochs/epoch_022/ss_preds.npz")
ap.add_argument("--val_csv", default="data/soundscape_val.csv")
ap.add_argument("--threshold", type=float, default=0.5)
ap.add_argument("--output", default="reports/window_multilabel")
args = ap.parse_args()
OUT = Path(args.output); OUT.mkdir(parents=True, exist_ok=True); thr = args.threshold

label2idx, idx2label = get_label_mapping("data")
tax = pd.read_csv("data/taxonomy.csv", dtype={"primary_label": str}).set_index("primary_label")
def code(c): return idx2label.get(c, str(c))
def common(c):
    l = code(c); return tax.loc[l, "common_name"] if l in tax.index else l
def taxon(c):
    l = code(c); return tax.loc[l, "class_name"] if l in tax.index else "?"

z = np.load(args.preds); P, T = z["preds"], z["targets"]; N, C = P.shape
try:
    ssl = pd.read_csv(args.val_csv).drop_duplicates().reset_index(drop=True)
    fn = ssl.filename.values if len(ssl) == N else None
    st = ssl.start.values if len(ssl) == N else None
    if fn is None: print(f"WARN: val_csv has {len(ssl)} rows != {N} preds; window names omitted")
except Exception:
    fn = st = None

pred, pres = P > thr, T > 0.5

# ---- per-window report ----
rows = []
for i in range(N):
    present = np.where(pres[i])[0]
    missed = [c for c in present if not pred[i, c]]
    fps = sorted(np.where(pred[i] & ~pres[i])[0], key=lambda c: -P[i, c])
    rows.append({
        "file": fn[i] if fn is not None else "", "start": st[i] if st is not None else "",
        "n_present": len(present),
        "present_probs": " ".join(f"{code(c)}:{P[i,c]:.2f}{'*' if pred[i,c] else ''}" for c in present),
        "recall": float(sum(pred[i, c] for c in present)) / max(len(present), 1),
        "missed": " ".join(code(c) for c in missed),
        "n_fp": len(fps),
        "top_false_pos": " ".join(f"{code(c)}:{P[i,c]:.2f}" for c in fps[:5]),
    })
df = pd.DataFrame(rows); df.to_csv(OUT / "per_window.csv", index=False)

# ---- aggregate + threshold sweep ----
def prf(pr):
    tp = (pr & pres).sum(); fp = (pr & ~pres).sum(); fn_ = (~pr & pres).sum()
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn_, 1)
    return p, r, 2 * p * r / max(p + r, 1e-9)
mp, mr, mf = prf(pred)
sweep = np.array([(t, *prf(P > t)) for t in np.arange(0.05, 0.95, 0.05)])
fig, ax = plt.subplots(figsize=(8, 5))
for k, lb in [(1, "precision"), (2, "recall"), (3, "F1")]:
    ax.plot(sweep[:, 0], sweep[:, k], marker="o", ms=3, label=lb)
ax.axvline(thr, ls="--", c="gray"); ax.set_xlabel("threshold"); ax.legend()
ax.set_title("Micro precision / recall / F1 vs threshold (soundscape_val)")
fig.savefig(OUT / "threshold_sweep.png", dpi=140, bbox_inches="tight"); plt.close(fig)

# ---- per-class recall@thr when present ----
pc = []
for c in range(C):
    n = int(pres[:, c].sum())
    if n == 0: continue
    pc.append({"code": code(c), "common": common(c), "taxon": taxon(c), "n_present": n,
               "recall@thr": float((pred[:, c] & pres[:, c]).sum() / n),
               "mean_prob_when_present": float(P[pres[:, c], c].mean())})
pcdf = pd.DataFrame(pc).sort_values("recall@thr"); pcdf.to_csv(OUT / "per_class.csv", index=False)

# ---- summary ----
best = sweep[sweep[:, 3].argmax()]
print(f"=== window-level multi-label analysis (thr={thr}) — {Path(args.preds).parent.name} ===")
print(f"windows={N}  present species-slots={int(pres.sum())}  (avg {pres.sum()/N:.1f} species/window)")
print(f"micro  precision={mp:.3f}  recall={mr:.3f}  F1={mf:.3f}")
print(f"mean per-window recall (present species caught): {df.recall.mean():.3f}")
print(f"windows with ALL present caught: {(df.missed=='').mean()*100:.0f}%  | "
      f"windows with >=1 false-positive: {(df.n_fp>0).mean()*100:.0f}%")
print(f"best-F1 threshold ~{best[0]:.2f}  (P={best[1]:.2f} R={best[2]:.2f} F1={best[3]:.2f})")
print("\nper-class recall@thr — worst 10 present classes (we assign low prob despite presence):")
print(pcdf.head(10)[["code", "common", "taxon", "n_present", "recall@thr", "mean_prob_when_present"]].to_string(index=False))
print("\nexample windows (present species:prob, * = predicted > thr):")
for i in [0, N // 4, N // 2, 3 * N // 4]:
    r = df.iloc[i]
    print(f"  [{r['file']} {r['start']}] present({r['n_present']}): {r['present_probs']}")
    if r["missed"]: print(f"      MISSED: {r['missed']}")
    if r["top_false_pos"]: print(f"      false-pos: {r['top_false_pos']}")
print(f"\nwrote per_window.csv, per_class.csv, threshold_sweep.png -> {OUT}/")
