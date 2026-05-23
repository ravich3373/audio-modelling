#!/usr/bin/env python3
"""Compare the downstream classifiers Perch 2.0 recommends, on our data.

The paper recommends linear probing BUT also prototypical classifiers ("improve
detection tasks") and nearest-neighbor / query-by-example for few-shot/low-data.
Our insects + long-tail are exactly the low-data regime, so this script scores
all three on the frozen embeddings and compares them on the slices that matter.

Reference (train) set = train_audio(fold!=0) + soundscape_train  (== probe B2).
Eval = soundscape_val. Also reports train_audio fold0. Run in `audio dataset` env.
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import roc_auc_score
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils import get_label_mapping

ED = Path("experiments/perch_eval")
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def macro_auc(scores, targets, class_idxs, row_mask):
    t_all, s_all = targets[row_mask], scores[row_mask]
    aucs = []
    for c in class_idxs:
        t = t_all[:, c]
        if 0 < t.sum() < len(t):
            s = s_all[:, c]
            if not np.isnan(s).any():
                aucs.append(roc_auc_score(t, s))
    return (float(np.mean(aucs)) if aucs else float("nan")), len(aucs)


def linear_probe(emb, tgt, train_mask, C, max_iter=200, l2=1e-3):
    """Logistic-regression probe trained TO CONVERGENCE with full-batch LBFGS.
    The objective is convex, so the optimum (and thus the AUC) is seed-independent
    once converged — earlier Adam/few-epoch versions stalled far short and swung
    wildly with the seed. Standardize features on train; small L2 for conditioning."""
    mu = emb[train_mask].mean(0, keepdims=True); sd = emb[train_mask].std(0, keepdims=True) + 1e-6
    Xa = ((emb - mu) / sd).astype(np.float32)
    Xtr = torch.from_numpy(Xa[train_mask]).to(DEV)
    Ytr = torch.from_numpy(tgt[train_mask].astype(np.float32)).to(DEV)
    head = nn.Linear(emb.shape[1], C).to(DEV)
    opt = torch.optim.LBFGS(head.parameters(), lr=1.0, max_iter=max_iter,
                            line_search_fn="strong_wolfe", history_size=10)
    bce = nn.BCEWithLogitsLoss()

    def closure():
        opt.zero_grad()
        loss = bce(head(Xtr), Ytr) + l2 * head.weight.pow(2).sum()
        loss.backward(); return loss
    opt.step(closure)

    Xall = torch.from_numpy(Xa).to(DEV); out = []
    with torch.no_grad():
        for i in range(0, len(Xall), 16384):
            out.append(torch.sigmoid(head(Xall[i:i + 16384])).cpu().numpy())
    return np.concatenate(out)


def prototype(embn, tgt, train_mask, C):
    """Cosine similarity to per-class mean (normalized) of train positives."""
    Xtr = torch.from_numpy(embn[train_mask]).to(DEV)
    Ytr = torch.from_numpy(tgt[train_mask].astype(np.float32)).to(DEV)
    protos = (Ytr.T @ Xtr)                       # (C,D) sum of member embeddings
    cnt = Ytr.sum(0).clamp(min=1)[:, None]
    protos = protos / cnt
    protos = protos / protos.norm(dim=1, keepdim=True).clamp(min=1e-8)
    X = torch.from_numpy(embn).to(DEV)
    out = []
    for i in range(0, len(X), 16384):
        out.append((X[i:i + 16384] @ protos.T).cpu().numpy())
    return np.concatenate(out)


def learned_prototype(embn, tgt, train_mask, C, K=4, epochs=20, bs=8192, lr=1e-3, temp=10.0):
    """Perch's §2.2 prototypical head, retrained on frozen embeddings:
    K learned prototypes per class, logit_c = temp * max_k cosine(x, p_ck),
    multi-label BCE, warm-started from class means and gently refined.
    (temp is a fixed scalar — it doesn't change per-class AUC ranking but lets BCE
    fit; a learnable per-prototype scale destabilized training, so it's dropped.)"""
    D = embn.shape[1]
    X = torch.from_numpy(embn.astype(np.float32))
    Y = torch.from_numpy(tgt.astype(np.float32))
    idx = np.where(train_mask)[0]
    Xtr = torch.from_numpy(embn[train_mask]).to(DEV)
    Ytr = torch.from_numpy(tgt[train_mask].astype(np.float32)).to(DEV)
    means = (Ytr.T @ Xtr) / Ytr.sum(0).clamp(min=1)[:, None]                  # (C,D)
    p0 = means[:, None, :].repeat(1, K, 1) + 0.02 * torch.randn(C, K, D, device=DEV)
    protos = nn.Parameter(p0)
    opt = torch.optim.Adam([protos], lr=lr)
    # counter extreme class imbalance (≈tens of positives vs 131k negatives), else the
    # negative term dominates and prototypes anti-align -> AUC inverts below 0.5.
    pos = Ytr.sum(0); pw = ((len(idx) - pos) / pos.clamp(min=1)).clamp(max=300.0)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw)

    def logits(xb):
        pn = protos / protos.norm(dim=2, keepdim=True).clamp(min=1e-8)        # (C,K,D)
        sim = torch.einsum("bd,ckd->bck", xb, pn)                            # (B,C,K) cosine
        return temp * sim.max(dim=2).values                                  # (B,C)

    for _ in range(epochs):
        perm = idx[torch.randperm(len(idx)).numpy()]
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            opt.zero_grad(); lossf(logits(X[b].to(DEV)), Y[b].to(DEV)).backward(); opt.step()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 16384):
            out.append(torch.sigmoid(logits(X[i:i + 16384].to(DEV))).cpu().numpy())
    return np.concatenate(out)


def knn(embn, tgt, train_mask, C, k=20):
    """Similarity-weighted soft multi-label vote over k nearest train windows."""
    Xtr = torch.from_numpy(embn[train_mask]).to(DEV)
    Ytr = torch.from_numpy(tgt[train_mask].astype(np.float32)).to(DEV)
    X = torch.from_numpy(embn).to(DEV)
    out = []
    for i in range(0, len(X), 2048):
        sim = X[i:i + 2048] @ Xtr.T                       # (b, Ntr) cosine
        w, idx = sim.topk(k, dim=1)                       # (b,k)
        w = w.clamp(min=0)
        nb = Ytr[idx]                                     # (b,k,C)
        sc = (nb * w[:, :, None]).sum(1) / w.sum(1, keepdim=True).clamp(min=1e-8)
        out.append(sc.cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0); args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)  # linear/learned probes are stochastic

    label2idx, idx2label = get_label_mapping("data"); C = len(label2idx)
    tax = pd.read_csv("data/taxonomy.csv", dtype={"primary_label": str}).set_index("primary_label")
    df = pd.read_csv("data/train_folds.csv", dtype={"primary_label": str})
    n_rec = df.primary_label.value_counts(); present = set(df.primary_label.unique())

    emb, rid = [], []
    for s in sorted(ED.glob("shards/shard_*.npz")):
        z = np.load(s); emb.append(z["emb"]); rid.append(z["row_id"])
    emb = np.concatenate(emb).astype(np.float32); rid = np.concatenate(rid)
    embn = emb / np.linalg.norm(emb, axis=1, keepdims=True).clip(1e-8)

    man = pd.read_csv(ED / "manifest.csv").set_index("row_id")
    src = man.loc[rid, "source"].values; fold = man.loc[rid, "fold"].values
    labels = man.loc[rid, "labels"].astype(str).values
    tgt = np.zeros((len(rid), C), np.float32)
    for i, lab in enumerate(labels):
        for sp in lab.split(";"):
            if sp in label2idx: tgt[i, label2idx[sp]] = 1.0

    ta_f0 = (src == "train_audio") & (fold == 0)
    ref = ((src == "train_audio") & (fold != 0)) | (src == "ss_train")
    ssv = src == "ss_val"
    allc = list(range(C))
    def taxon(name): return [label2idx[l] for l in label2idx
                             if l in tax.index and tax.loc[l, "class_name"] == name]
    insect, birds = taxon("Insecta"), taxon("Aves")
    amph, mamm, rept = taxon("Amphibia"), taxon("Mammalia"), taxon("Reptilia")
    tail = [label2idx[l] for l in label2idx if 0 < n_rec.get(l, 0) < 20]
    zero_data = [label2idx[l] for l in label2idx if l not in set(df.primary_label.unique())]

    print("scoring linear / prototype-mean / proto-learned / knn ...")
    P = {"linear": linear_probe(emb, tgt, ref, C, epochs=args.epochs),
         "proto-mean": prototype(embn, tgt, ref, C),
         "proto-learned": learned_prototype(embn, tgt, ref, C, K=4),
         f"knn(k={args.k})": knn(embn, tgt, ref, C, k=args.k)}

    slices = {"ss_val ALL": (allc, ssv), "ss_val Aves": (birds, ssv),
              "ss_val Amphibia": (amph, ssv), "ss_val Mammalia": (mamm, ssv),
              "ss_val Reptilia": (rept, ssv), "ss_val Insecta": (insect, ssv),
              "ss_val tail<20": (tail, ssv), "ss_val zero-data": (zero_data, ssv),
              "train_audio f0 ALL": (allc, ta_f0)}
    res = {}
    hdr = f"{'slice':<22}" + "".join(f"{m:>16}" for m in P)
    print("\n" + hdr); print("-" * len(hdr))
    for sname, (idxs, mask) in slices.items():
        row = f"{sname:<22}"; res[sname] = {}
        for m, sc in P.items():
            a, n = macro_auc(sc, tgt, idxs, mask)
            res[sname][m] = {"macro_auc": a, "n": n}
            row += f"{a:>11.3f}(n={n})" if not np.isnan(a) else f"{'nan':>16}"
        print(row)
    (ED / "perch_methods_results.json").write_text(json.dumps(res, indent=2))
    print("\nwrote", ED / "perch_methods_results.json")
    print("\nNote: prototype/knn need no training and use cosine over L2-normalized "
          "embeddings — the paper's recommended low-data methods.")


if __name__ == "__main__":
    main()
