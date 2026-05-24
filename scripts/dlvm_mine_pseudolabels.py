"""Round-1 pseudo-label mining (Perch teacher) for tail balancing — replaces oversampling.

Instead of resampling the same few labelled windows of a rare class (-> memorisation, see the cb overfit),
we mine NEW, diverse windows of that class from the 84,736 UNLABELLED soundscapes using frozen Perch as the
teacher. Per-class threshold is CALIBRATED from the Perch logit Perch assigns to that class's known labelled
positives (so "as confident as on real positives"), then per-file dedup (diversity) + a cap to a target count.

Perch only has a column for 203/234 classes -> Round 1 can only help the in-Perch tail; the 31 not-in-Perch
classes (which are also the rarest/worst) are left for Round 2 (cautious self-training).

Out: experiments/perch_eval/pseudolabels_round1.npz  {positions, multihot (n,234), logits (n,14795)}
where `positions` index the UnlabeledFeatureStore (shard-concat order) for the spatial tokens.
"""
import argparse, glob, json
from pathlib import Path
import numpy as np, pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat_dir", default="experiments/perch_eval")
    ap.add_argument("--unlabeled_dir", default="experiments/perch_eval/shards_unlabeled")
    ap.add_argument("--manifest", default="experiments/perch_eval/manifest_unlabeled.csv")
    ap.add_argument("--target", type=int, default=150, help="top up rare classes toward this many windows")
    ap.add_argument("--tau_pctile", type=float, default=25.0, help="per-class thresh = this pctile of Perch logit on labelled positives")
    ap.add_argument("--max_per_file", type=int, default=2, help="<= this many windows per soundscape file per class (diversity)")
    ap.add_argument("--out", default="experiments/perch_eval/pseudolabels_round1.npz")
    a = ap.parse_args()
    ED = Path(a.feat_dir)

    win = pd.read_csv(ED / "windows.csv", low_memory=False)
    MH = np.load(ED / "windows_multihot.npy")
    cmap = pd.read_csv(ED / "class_map.csv")
    perch_col = cmap.sort_values("our_id").perch_class_id.values.astype(np.int64)
    in_perch = perch_col >= 0
    ex = json.load(open(ED / "eval_split.json")).get("train_exclude_rows", [])
    mask = win.source.isin(["train_audio", "ss_train"]).values.copy()
    mask[np.array(ex, dtype=np.int64)] = False
    train_rows = np.where(mask)[0]
    counts = MH[train_rows].sum(0).astype(int)

    def g234(L):
        U = np.full((L.shape[0], 234), -1e9, np.float32)
        U[:, in_perch] = L[:, perch_col[in_perch]].astype(np.float32)
        return U

    print("loading labelled logits (for per-class calibration)...")
    Llab = np.concatenate([np.load(f)["logits"] for f in sorted(glob.glob(str(ED / "shards/shard_*.npz")))])
    Ulab = g234(Llab); del Llab
    tau = np.full(234, np.inf, np.float32)
    for j in range(234):
        if not in_perch[j]:
            continue
        pr = train_rows[MH[train_rows, j] == 1]
        if len(pr) >= 3:
            tau[j] = np.percentile(Ulab[pr, j], a.tau_pctile)
    del Ulab

    print("loading unlabelled logits + provenance...")
    nz = sorted(glob.glob(str(Path(a.unlabeled_dir) / "shard_*.npz")))
    Lunl = np.concatenate([np.load(f)["logits"] for f in nz])
    Uunl = g234(Lunl)
    rid2fn = dict(zip(pd.read_csv(a.manifest).row_id, pd.read_csv(a.manifest).filename))
    pos_fn = np.array([rid2fn.get(int(r), f"unk{r}") for f in nz for r in np.load(f)["row_id"]])
    assert len(pos_fn) == Uunl.shape[0]

    # mine: per rare in-Perch class, confident + diverse + capped
    pl = {}                                                          # position -> set(classes)
    rare = [j for j in range(234) if in_perch[j] and counts[j] < a.target and np.isfinite(tau[j])]
    per_class_added = {}
    for j in rare:
        sc = Uunl[:, j]
        cand = np.where(sc >= tau[j])[0]
        cand = cand[np.argsort(-sc[cand])]                          # highest Perch confidence first
        need = a.target - int(counts[j]); seen = {}; got = 0
        for p in cand:
            fn = pos_fn[p]
            if seen.get(fn, 0) >= a.max_per_file:
                continue
            seen[fn] = seen.get(fn, 0) + 1
            pl.setdefault(int(p), set()).add(j); got += 1
            if got >= need:
                break
        per_class_added[j] = got

    positions = np.array(sorted(pl.keys()), dtype=np.int64)
    multihot = np.zeros((len(positions), 234), np.float32)
    for i, p in enumerate(positions):
        for j in pl[p]:
            multihot[i, j] = 1.0
    # gather the mined windows' full Perch logits (for the model's additive Perch prior at train time)
    pos_set = set(positions.tolist()); logits_out = np.zeros((len(positions), Lunl.shape[1]), np.float16)
    p2i = {int(p): i for i, p in enumerate(positions)}
    off = 0
    for f in nz:
        Lsh = np.load(f)["logits"]; n = Lsh.shape[0]
        for local in range(n):
            gp = off + local
            if gp in pos_set:
                logits_out[p2i[gp]] = Lsh[local]
        off += n
    np.savez(a.out, positions=positions, multihot=multihot, logits=logits_out)

    rare_arr = np.array(rare)
    added = np.array([per_class_added[j] for j in rare])
    topped = int((added >= (a.target - counts[rare_arr])).sum())
    print(f"\nmined {len(positions)} unique windows -> {int(multihot.sum())} pseudo-positives "
          f"across {len(rare)} in-Perch rare classes (target {a.target})")
    print(f"  per-class added: median {int(np.median(added))}, min {int(added.min())}, max {int(added.max())}, "
          f"reached target: {topped}/{len(rare)} classes")
    print(f"  classes that got 0 (Perch never confident on unlabelled): {int((added == 0).sum())}")
    print(f"  saved -> {a.out}")


if __name__ == "__main__":
    main()
