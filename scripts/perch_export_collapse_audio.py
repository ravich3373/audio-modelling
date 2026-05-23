#!/usr/bin/env python3
"""Export the soundscape clips for sonotypes that COLLAPSE together in Perch's
embedding space, grouped so you can listen and judge if they really sound alike.

Groups = hierarchical clusters of the 25 sonotype centroids (cosine >= --thresh).
For each multi-sonotype group, exports up to --per_sonotype cleanest 5s clips per
member (prefers single-label, then group-only windows), named with the sonotype so
within a group folder you can A/B different sonotypes by ear.

Output: reports/perch_insect/collapse_audio/group_NN_<perchspecies>/<sonotype>__<file>_<t>s.wav
        + clips.csv (file, group, sonotype, dominant_perch_species, co_present, src, start_s)
Run in the `audio dataset` env.
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf, librosa
from scipy.cluster.hierarchy import linkage, fcluster
import sys; sys.path.insert(0, ".")
from src.utils import get_label_mapping

ap = argparse.ArgumentParser()
ap.add_argument("--thresh", type=float, default=0.85, help="min centroid cosine to group")
ap.add_argument("--per_sonotype", type=int, default=3)
ap.add_argument("--sr", type=int, default=32000)
args = ap.parse_args()

ED = Path("experiments/perch_eval")
OUT = Path("reports/perch_insect/collapse_audio"); OUT.mkdir(parents=True, exist_ok=True)
SR, WIN = args.sr, args.sr * 5
SON = [f"47158son{n:02d}" for n in range(1, 26)]; son_set = set(SON)
label2idx, _ = get_label_mapping("data")

# ---- load embeddings + logits + manifest ----
emb, logits, rid = [], [], []
for s in sorted(ED.glob("shards/shard_*.npz")):
    z = np.load(s); emb.append(z["emb"]); logits.append(z["logits"]); rid.append(z["row_id"])
emb = np.concatenate(emb).astype(np.float32); logits = np.concatenate(logits); rid = np.concatenate(rid)
embn = emb / np.linalg.norm(emb, axis=1, keepdims=True).clip(1e-8)
man = pd.read_csv(ED / "manifest.csv").set_index("row_id")
src = man.loc[rid, "source"].values
fp = man.loc[rid, "filepath"].values
start = man.loc[rid, "start_sec"].values
labsets = [set(str(l).split(";")) for l in man.loc[rid, "labels"].astype(str).values]
perch_cls = np.load(ED / "perch_classes.npy", allow_pickle=True)
ss_idx = np.where(np.isin(src, ["ss_train", "ss_val"]))[0]
win_sons = {i: (son_set & labsets[i]) for i in ss_idx}

# ---- sonotype centroids -> cosine -> collapse groups ----
present = [s for s in SON if any(s in win_sons[i] for i in ss_idx)]
cents, dom = {}, {}
for s in present:
    rows = [i for i in ss_idx if s in win_sons[i]]
    c = embn[rows].mean(0); cents[s] = c / (np.linalg.norm(c) + 1e-8)
    top1 = perch_cls[logits[rows].argmax(1)]
    v, ct = np.unique(top1, return_counts=True); dom[s] = v[ct.argmax()]
M = np.stack([cents[s] for s in present]); sim = M @ M.T
clab = fcluster(linkage(1 - sim, method="average"), t=1 - args.thresh, criterion="distance")
groups = {}
for s, cl in zip(present, clab):
    groups.setdefault(cl, []).append(s)
multi = {cl: sons for cl, sons in groups.items() if len(sons) >= 2}
print(f"{len(present)} sonotypes -> {len(groups)} clusters; {len(multi)} are multi-sonotype (collapsing):")
for cl, sons in sorted(multi.items(), key=lambda x: -len(x[1])):
    print(f"  group: {sorted(s[-5:] for s in sons)}  dominant Perch: {sorted(set(dom[s] for s in sons))}")

# ---- export cleanest clips per sonotype in each collapsing group ----
rows_csv = []
for gi, (cl, sons) in enumerate(sorted(multi.items(), key=lambda x: -len(x[1]))):
    pname = sorted(set(dom[s] for s in sons))[0].replace(" ", "_")[:20]
    gdir = OUT / f"group_{gi:02d}_{pname}"; gdir.mkdir(parents=True, exist_ok=True)
    for s in sorted(sons):
        cand = [i for i in ss_idx if s in win_sons[i]]
        # cleanliness: prefer single-label, then fewest non-group labels
        cand.sort(key=lambda i: (len(labsets[i]), len(labsets[i] - {x for x in sons})))
        for i in cand[:args.per_sonotype]:
            try:
                fsr = sf.info(fp[i]).samplerate
            except Exception:
                continue
            y, _ = sf.read(fp[i], start=int(start[i] * fsr), frames=int(5 * fsr), dtype="float32")
            if y.ndim > 1: y = y.mean(1)
            if fsr != SR: y = librosa.resample(y, orig_sr=fsr, target_sr=SR)
            if len(y) < WIN: y = np.pad(y, (0, WIN - len(y)))
            stem = Path(fp[i]).stem
            co = sorted(labsets[i] - {s})
            fn = f"{s[-5:]}__{stem}_{int(start[i])}s.wav"
            sf.write(gdir / fn, y[:WIN], SR)
            rows_csv.append({"file": str(gdir / fn), "group": gi, "sonotype": s,
                             "dominant_perch_species": dom[s], "co_present": ";".join(co),
                             "src_file": stem, "start_s": float(start[i])})

pd.DataFrame(rows_csv).to_csv(OUT / "clips.csv", index=False)
(OUT / "README.txt").write_text(
    "Each group_NN_<species> folder holds sonotypes that COLLAPSE to ~one point in\n"
    "Perch's embedding space (centroid cosine >= %.2f). Filenames: <sonotype>__<file>_<t>s.wav.\n"
    "Listen within a folder: do the different sonotypes sound the same? clips.csv has\n"
    "co_present labels (other species in that 5s window) so you know what else is audible.\n" % args.thresh)
print(f"\nwrote {len(rows_csv)} clips across {len(multi)} groups -> {OUT}/  (see clips.csv)")
