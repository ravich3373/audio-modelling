#!/usr/bin/env python3
"""Visualize Perch 2.0 embeddings of the insect sonotypes.

Question: do the 25 insect sonotypes form distinct clusters in Perch's embedding
space, or do some collapse together (i.e. our sonotypes are finer than Perch's
species resolution — the hypothesis from the eval)?

Produces (reports/perch_insect/):
  taxon_tsne.png              soundscape + subsampled train_audio, colored by taxon
  sonotype_windows_tsne.png   single-sonotype soundscape windows, colored by sonotype
  sonotype_centroid_cosine.png  25x25 cosine sim between sonotype centroids (clustered)
  sonotype_centroid_2d.png    PCA of the 25 centroids, labeled + dominant Perch species
and prints: silhouette score, tightest sonotype pairs, and how many sonotypes
share a dominant Perch top-1 species. Run in the `audio dataset` env.
"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import linkage, leaves_list
import sys
sys.path.insert(0, ".")
from src.utils import get_label_mapping

ED = Path("experiments/perch_eval"); OUT = Path("reports/perch_insect"); OUT.mkdir(parents=True, exist_ok=True)
label2idx, idx2label = get_label_mapping("data")
tax = pd.read_csv("data/taxonomy.csv", dtype={"primary_label": str}).set_index("primary_label")
SON = [f"47158son{n:02d}" for n in range(1, 26)]
son_set = set(SON)

# ---- load embeddings + logits + manifest ----
emb, logits, rid = [], [], []
for s in sorted(ED.glob("shards/shard_*.npz")):
    z = np.load(s); emb.append(z["emb"]); logits.append(z["logits"]); rid.append(z["row_id"])
emb = np.concatenate(emb).astype(np.float32); logits = np.concatenate(logits); rid = np.concatenate(rid)
embn = emb / np.linalg.norm(emb, axis=1, keepdims=True).clip(1e-8)
man = pd.read_csv(ED / "manifest.csv").set_index("row_id")
src = man.loc[rid, "source"].values
labsets = [set(str(l).split(";")) for l in man.loc[rid, "labels"].astype(str).values]
perch_cls = np.load(ED / "perch_classes.npy", allow_pickle=True)
ss = np.isin(src, ["ss_train", "ss_val"])

def taxon_of(lab):
    cls = [tax.loc[l, "class_name"] for l in lab if l in tax.index]
    if any(c == "Insecta" for c in cls): return "Insecta"
    if any(c == "Amphibia" for c in cls): return "Amphibia"
    if any(c == "Aves" for c in cls): return "Aves"
    if cls: return "other"
    return "none"

# ---- Panel 1: taxon-level t-SNE (soundscape + subsample of train_audio) ----
ta = np.where(src == "train_audio")[0]
sub = np.random.RandomState(0).choice(ta, min(3000, len(ta)), replace=False)
sel = np.concatenate([np.where(ss)[0], sub])
taxa = np.array([taxon_of(labsets[i]) for i in sel])
X50 = PCA(n_components=50, random_state=0).fit_transform(embn[sel])
xy = TSNE(n_components=2, init="pca", random_state=42, perplexity=30).fit_transform(X50)
fig, ax = plt.subplots(figsize=(9, 8))
for t, c in [("Aves", "#1f77b4"), ("Amphibia", "#2ca02c"), ("other", "#aaaaaa"),
             ("none", "#dddddd"), ("Insecta", "#d62728")]:
    m = taxa == t
    ax.scatter(xy[m, 0], xy[m, 1], s=6, c=c, label=f"{t} ({m.sum()})", alpha=0.6)
ax.legend(markerscale=2); ax.set_title("Perch embeddings by taxon (soundscape + train_audio subsample)")
fig.savefig(OUT / "taxon_tsne.png", dpi=140, bbox_inches="tight"); plt.close(fig)

# ---- sonotype membership among soundscape windows ----
ss_idx = np.where(ss)[0]
win_sons = [son_set & labsets[i] for i in ss_idx]
n_present = {s: sum(s in ws for ws in win_sons) for s in SON}
single = [(ss_idx[j], next(iter(ws))) for j, ws in enumerate(win_sons) if len(ws) == 1]
print(f"soundscape windows: {len(ss_idx)} | insect-containing: {sum(len(w)>0 for w in win_sons)} "
      f"| single-sonotype: {len(single)}")

# ---- Panel 2: single-sonotype windows t-SNE colored by sonotype ----
if len(single) >= 30:
    si = np.array([i for i, _ in single]); slab = np.array([s for _, s in single])
    Xs = PCA(n_components=min(50, len(si) - 1), random_state=0).fit_transform(embn[si])
    xy2 = TSNE(n_components=2, init="pca", random_state=42,
               perplexity=min(30, len(si) // 4)).fit_transform(Xs)
    uniq = sorted(set(slab)); cmap = plt.cm.tab20(np.linspace(0, 1, 20))
    fig, ax = plt.subplots(figsize=(10, 9))
    for k, s in enumerate(uniq):
        m = slab == s
        ax.scatter(xy2[m, 0], xy2[m, 1], s=18, color=cmap[k % 20], label=f"{s[-5:]} ({m.sum()})")
    ax.legend(ncol=2, fontsize=7, markerscale=1.5)
    ax.set_title(f"Single-sonotype soundscape windows ({len(si)}) — do they separate?")
    fig.savefig(OUT / "sonotype_windows_tsne.png", dpi=140, bbox_inches="tight"); plt.close(fig)
    sil = silhouette_score(Xs, slab) if len(uniq) > 1 else float("nan")
    print(f"silhouette of single-sonotype windows in Perch space: {sil:.3f}  "
          f"(>0.3 = well-separated; ~0 = overlapping)")

# ---- centroids of the 25 sonotypes (mean over ALL windows containing each) ----
cents, names, dom_perch = [], [], []
for s in SON:
    rows = [ss_idx[j] for j, ws in enumerate(win_sons) if s in ws]
    if not rows: continue
    c = embn[rows].mean(0); c /= np.linalg.norm(c) + 1e-8
    cents.append(c); names.append(s[-5:])
    top1 = perch_cls[logits[rows].argmax(1)]              # Perch top-1 per window
    vals, cnts = np.unique(top1, return_counts=True)
    dom_perch.append(vals[cnts.argmax()])
cents = np.stack(cents)
sim = cents @ cents.T

# ---- Panel 3: clustered cosine-sim heatmap ----
order = leaves_list(linkage(1 - sim, method="average"))
fig, ax = plt.subplots(figsize=(10, 9))
im = ax.imshow(sim[np.ix_(order, order)], cmap="viridis", vmin=0, vmax=1)
ax.set_xticks(range(len(names))); ax.set_xticklabels([names[o] for o in order], rotation=90, fontsize=7)
ax.set_yticks(range(len(names))); ax.set_yticklabels([names[o] for o in order], fontsize=7)
ax.set_title("Cosine similarity between sonotype centroids (clustered)")
plt.colorbar(im, ax=ax); fig.savefig(OUT / "sonotype_centroid_cosine.png", dpi=140, bbox_inches="tight"); plt.close(fig)

# ---- Panel 4: 2D of centroids, labeled with dominant Perch species ----
xy3 = PCA(n_components=2, random_state=0).fit_transform(cents)
fig, ax = plt.subplots(figsize=(11, 9))
ax.scatter(xy3[:, 0], xy3[:, 1], s=40, c="#d62728")
for i, nm in enumerate(names):
    ax.annotate(f"{nm}\n{dom_perch[i][:14]}", (xy3[i, 0], xy3[i, 1]), fontsize=6)
ax.set_title("Sonotype centroids (PCA) — labeled with dominant Perch top-1 species")
fig.savefig(OUT / "sonotype_centroid_2d.png", dpi=140, bbox_inches="tight"); plt.close(fig)

# ---- quantitative summary ----
print("\ntightest sonotype centroid pairs (cosine > 0.9 -> likely the same acoustic type):")
pairs = [(names[i], names[j], sim[i, j]) for i in range(len(names)) for j in range(i + 1, len(names))]
for a, b, v in sorted(pairs, key=lambda x: -x[2])[:10]:
    print(f"   {a} ~ {b}: {v:.3f}")
print("\ndominant Perch top-1 species per sonotype:")
for nm, dp in sorted(zip(names, dom_perch)):
    print(f"   {nm}: {dp}")
n_shared = len(dom_perch) - len(set(dom_perch))
print(f"\n{len(set(dom_perch))} distinct Perch species cover {len(names)} sonotypes "
      f"-> {n_shared} sonotypes collapse onto an already-used Perch species")
print(f"\nplots -> {OUT}/")
