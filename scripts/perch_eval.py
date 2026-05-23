#!/usr/bin/env python3
"""Consolidated Perch 2.0 usability evaluation for audio dataset-2026.

Six methods for turning frozen Perch into our 234-class predictions:
  1 native        — Perch's own logits, name-mapped (no training)          [logits]
  2 logit-remap   — LBFGS linear: Perch 14795 logits -> 234                 [logits]
  3 linear        — LBFGS linear: pooled 1536-d embedding -> 234            [emb]
  4 proto-mean    — cosine to per-class centroid (no training)              [emb]
  5 knn           — cosine kNN soft vote (no training)                      [emb]
  6a proto-head   — spatial ProtoPNet head, RANDOM init, fine-tuned         [spatial]
  6b proto-head+  — same, but prototypes WARM-STARTED from Perch (your exp) [spatial]

Reference (train) sets: B1 = train_audio(fold!=0); B2 = + soundscape_train.
Eval: Q1 train_audio fold0 (in-domain), Q2 soundscape_val (cross-domain, the proxy).

Every number carries train/val support counts. Classes are stratified into
trainable (>=K train positives) vs zero-train. A SANITY CHECK reports trained-probe
AUC over zero-train classes — it must be ~0.5; otherwise leakage/misalignment.

Run in the `audio dataset` env (needs torch + GPU + sklearn). Reads experiments/perch_eval/.
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import roc_auc_score
from tqdm import tqdm
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils import get_label_mapping
from src.heads import ProtoPNetHead

ED = Path("experiments/perch_eval")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
MIN_TRAIN_POS = 5     # "trainable" threshold for stratified reporting


# ----------------------------------------------------------------------------- metrics
def per_class_auc(scores, targets, row_mask):
    """AUC per class on row_mask rows; None where unscorable. (C,) list."""
    t, s = targets[row_mask], scores[row_mask]
    out = [None] * targets.shape[1]
    for c in range(targets.shape[1]):
        tc = t[:, c]
        if 0 < tc.sum() < len(tc) and not np.isnan(s[:, c]).any():
            out[c] = float(roc_auc_score(tc, s[:, c]))
    return out


def macro(aucs, idxs):
    v = [aucs[c] for c in idxs if aucs[c] is not None]
    return (float(np.mean(v)) if v else float("nan")), len(v)


# ----------------------------------------------------------------------------- probes (pooled / logits)
def lbfgs_linear(X, tgt, train_mask, C, max_iter=200, l2=1e-3, desc="linear"):
    """Converged (seed-independent) logistic-regression probe on feature matrix X."""
    mu = X[train_mask].mean(0, keepdims=True); sd = X[train_mask].std(0, keepdims=True) + 1e-6
    Xn = ((X - mu) / sd).astype(np.float32)
    Xtr = torch.from_numpy(Xn[train_mask]).to(DEV)
    Ytr = torch.from_numpy(tgt[train_mask].astype(np.float32)).to(DEV)
    head = nn.Linear(X.shape[1], C).to(DEV)
    opt = torch.optim.LBFGS(head.parameters(), lr=1.0, max_iter=max_iter,
                            line_search_fn="strong_wolfe", history_size=10)
    bce = nn.BCEWithLogitsLoss()
    bar = tqdm(total=max_iter, desc=desc, unit="it", dynamic_ncols=True, leave=False)
    def closure():
        opt.zero_grad(); loss = bce(head(Xtr), Ytr) + l2 * head.weight.pow(2).sum()
        loss.backward()
        bar.update(1); bar.set_postfix(loss=f"{float(loss):.4f}", refresh=False)
        return loss
    opt.step(closure); bar.close()
    out = []
    with torch.no_grad():
        for i in range(0, len(Xn), 16384):
            out.append(torch.sigmoid(head(torch.from_numpy(Xn[i:i+16384]).to(DEV))).cpu().numpy())
    return np.concatenate(out)


def proto_mean(embn, tgt, train_mask, C):
    Xtr = torch.from_numpy(embn[train_mask]).to(DEV)
    Ytr = torch.from_numpy(tgt[train_mask].astype(np.float32)).to(DEV)
    protos = (Ytr.T @ Xtr) / Ytr.sum(0).clamp(min=1)[:, None]
    protos = protos / protos.norm(dim=1, keepdim=True).clamp(min=1e-8)
    X = torch.from_numpy(embn).to(DEV); out = []
    for i in range(0, len(X), 16384):
        out.append((X[i:i+16384] @ protos.T).cpu().numpy())
    return np.concatenate(out)


def knn(embn, tgt, train_mask, C, k=20):
    Xtr = torch.from_numpy(embn[train_mask]).to(DEV)
    Ytr = torch.from_numpy(tgt[train_mask].astype(np.float32)).to(DEV)
    X = torch.from_numpy(embn).to(DEV); out = []
    for i in range(0, len(X), 2048):
        sim = X[i:i+2048] @ Xtr.T
        w, ix = sim.topk(k, dim=1); w = w.clamp(min=0)
        sc = (Ytr[ix] * w[:, :, None]).sum(1) / w.sum(1, keepdim=True).clamp(min=1e-8)
        out.append(sc.cpu().numpy())
    return np.concatenate(out)


# ----------------------------------------------------------------------------- spatial proto-head (6a/6b)
class SpatialStore:
    """Memmap per-shard spatial .npy (n,16,4,1536) fp16, gather rows by global index."""
    def __init__(self, files):
        self.mm = [np.load(p, mmap_mode="r") for p in files]
        self.off = np.cumsum([0] + [len(m) for m in self.mm])

def materialize(store, mask):
    """Bulk-load masked rows' spatial grids into a RAM array (per-shard fancy-index,
    fast). Returns (X (N,16,4,1536) fp16, global_idx)."""
    idx = np.where(mask)[0]
    X = np.empty((len(idx), 16, 4, 1536), np.float16)
    pos = 0
    for s, mm in enumerate(store.mm):
        lo, hi = int(store.off[s]), int(store.off[s + 1])
        sel = idx[(idx >= lo) & (idx < hi)] - lo
        if len(sel):
            X[pos:pos + len(sel)] = mm[sel]; pos += len(sel)
    return X, idx


def train_proto_head(ref_X, ref_Y, ev_X, C, warm_protos=None, warm_mask=None, freeze_protos=False,
                     epochs=12, bs=512, lr=1e-3, ortho_weight=1.0, desc="proto-head"):
    """ProtoPNet head (src.heads) on in-RAM Perch spatial grids — fast, no per-batch
    disk I/O. pos-weighted sigmoid BCE (Perch uses sigmoid BCE) + orthogonality reg.
    warm_protos/(warm_mask): copy Perch prototypes for matched classes.
    freeze_protos: train ONLY protop_kernel+bias (test Perch prototypes as fixed detectors)."""
    head = ProtoPNetHead(in_features=1536, num_classes=C, num_prototypes=4,
                         ortho_loss_weight=ortho_weight).to(DEV)
    if warm_protos is not None:
        with torch.no_grad():
            wp = torch.from_numpy(warm_protos).to(DEV)
            m = (torch.ones(C, dtype=torch.bool, device=DEV) if warm_mask is None
                 else torch.from_numpy(warm_mask).to(DEV))
            head.prototypes[m] = wp[m]
    if freeze_protos:
        head.prototypes.requires_grad_(False)
    opt = torch.optim.Adam([p for p in head.parameters() if p.requires_grad], lr=lr)
    pos = torch.from_numpy(ref_Y.sum(0)).to(DEV)
    pw = ((len(ref_Y) - pos) / pos.clamp(min=1)).clamp(max=300.0)
    bce = nn.BCEWithLogitsLoss(pos_weight=pw)
    Y = torch.from_numpy(ref_Y.astype(np.float32))
    order = np.arange(len(ref_X)); nb = (len(order) + bs - 1) // bs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * nb, eta_min=lr * 0.01)
    head.train()
    bar = tqdm(total=epochs * nb, desc=desc, unit="batch", dynamic_ncols=True)
    for ep in range(epochs):
        np.random.shuffle(order)
        for i in range(0, len(order), bs):
            b = order[i:i + bs]
            x = torch.from_numpy(ref_X[b].astype(np.float32)).permute(0, 3, 1, 2).to(DEV)
            opt.zero_grad()
            loss = bce(head(x), Y[b].to(DEV)) + (0.0 if freeze_protos else head.ortho_loss())
            loss.backward(); opt.step(); sched.step()
            bar.update(1); bar.set_postfix(ep=ep, lr=f"{sched.get_last_lr()[0]:.1e}",
                                           loss=f"{float(loss):.3f}", refresh=False)
    bar.close()
    head.eval()
    ev_preds = np.empty((len(ev_X), C), np.float32)
    with torch.no_grad():
        for i in range(0, len(ev_X), bs):
            x = torch.from_numpy(ev_X[i:i + bs].astype(np.float32)).permute(0, 3, 1, 2).to(DEV)
            ev_preds[i:i + bs] = torch.sigmoid(head(x)).cpu().numpy()
    return ev_preds


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline_ss_preds", default="")
    ap.add_argument("--proto_epochs", type=int, default=15)
    ap.add_argument("--proto_lr", type=float, default=1e-3, help="proto-head Adam start LR (cosine-decayed to 1%)")
    ap.add_argument("--ortho_weight", type=float, default=1.0, help="prototype-diversity reg weight")
    ap.add_argument("--skip_spatial", action="store_true", help="skip 6a/6b (no spatial shards)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    label2idx, idx2label = get_label_mapping("data"); C = len(label2idx)
    tax = pd.read_csv("data/taxonomy.csv", dtype={"primary_label": str}).set_index("primary_label")
    df = pd.read_csv("data/train_folds.csv", dtype={"primary_label": str})
    n_rec = df.primary_label.value_counts(); present = set(df.primary_label.unique())

    # ---- load shards (pooled emb + full logits) ----
    npz_files = sorted(ED.glob("shards/shard_*.npz"))
    assert npz_files, "no shards; run perch_extract_all.sh"
    emb, logits, rid = [], [], []
    for s in npz_files:
        z = np.load(s); emb.append(z["emb"]); logits.append(z["logits"]); rid.append(z["row_id"])
    emb = np.concatenate(emb).astype(np.float32)
    logits = np.concatenate(logits).astype(np.float32)
    rid = np.concatenate(rid)
    embn = emb / np.linalg.norm(emb, axis=1, keepdims=True).clip(1e-8)
    print(f"loaded {len(emb)} windows; emb{emb.shape} logits{logits.shape}")

    # ---- manifest join -> targets / masks ----
    man = pd.read_csv(ED / "manifest.csv").set_index("row_id")
    src = man.loc[rid, "source"].values; fold = man.loc[rid, "fold"].values
    labels = man.loc[rid, "labels"].astype(str).values
    tgt = np.zeros((len(rid), C), np.float32)
    for i, lab in enumerate(labels):
        for sp in lab.split(";"):
            if sp in label2idx: tgt[i, label2idx[sp]] = 1.0
    ta_f0 = (src == "train_audio") & (fold == 0)
    B1 = (src == "train_audio") & (fold != 0)
    B2 = B1 | (src == "ss_train")
    ssv = src == "ss_val"

    # ---- class groups + alignment guard ----
    keep_species = list(np.load(ED / "keep_species.npy", allow_pickle=True))
    perch_col = {label2idx[s]: j for j, s in enumerate(keep_species) if s in label2idx}
    # ALIGNMENT GUARD: logit_keep cols were saved in keep_species order; here we use the
    # FULL logits, so map our covered class -> its Perch column via perch_label_map.csv.
    lmap = pd.read_csv(ED / "perch_label_map.csv", dtype={"primary_label": str})
    perch_logit_col = {label2idx[r.primary_label]: int(r.perch_col)
                       for r in lmap.itertuples() if r.perch_col >= 0 and r.primary_label in label2idx}
    def taxon(name): return [label2idx[l] for l in label2idx
                             if l in tax.index and tax.loc[l, "class_name"] == name]
    groups = {t: taxon(t) for t in ["Aves", "Amphibia", "Mammalia", "Reptilia", "Insecta"]}
    groups["tail<20"] = [label2idx[l] for l in label2idx if 0 < n_rec.get(l, 0) < 20]
    groups["zero-data"] = [label2idx[l] for l in label2idx if l not in present]
    groups["ALL"] = list(range(C))
    son_idx = {f"47158son{n:02d}": label2idx[f"47158son{n:02d}"]
               for n in range(1, 26) if f"47158son{n:02d}" in label2idx}

    # ---- support counts ----
    train_pos = tgt[B2].sum(0).astype(int)     # B2 is the richest reference
    val_pos = tgt[ssv].sum(0).astype(int)
    zero_train = [c for c in range(C) if train_pos[c] == 0]
    trainable = [c for c in range(C) if train_pos[c] >= MIN_TRAIN_POS]

    # ---- run methods ----
    preds = {}
    scoresA = np.full((len(emb), C), np.nan, np.float32)
    for c, j in perch_logit_col.items():
        scoresA[:, c] = logits[:, j]
    preds["1_native"] = scoresA
    preds["2_logit_remap_B2"] = lbfgs_linear(logits, tgt, B2, C, desc="2 logit-remap (14795->234)")
    preds["3_linear_B2"] = lbfgs_linear(emb, tgt, B2, C, desc="3 linear (1536->234)")
    preds["4_proto_mean_B2"] = proto_mean(embn, tgt, B2, C)
    preds["5_knn_B2"] = knn(embn, tgt, B2, C)

    spatial_files = sorted(ED.glob("shards/shard_*_spatial.npy"))
    if not args.skip_spatial and len(spatial_files) == len(npz_files):
        store = SpatialStore(spatial_files)
        assert store.off[-1] == len(emb), "spatial rows != npz rows (re-extract aligned)"
        print("loading reference + eval spatial into RAM (one-time) ...")
        ref_X, ref_idx = materialize(store, B2); ref_Y = tgt[ref_idx]
        ev_X, ev_idx = materialize(store, ssv | ta_f0)
        # warm-start prototypes from Perch for name-matched species
        pp = np.load(ED / "perch_prototypes.npy").astype(np.float32)        # (14795,1536,4)
        pcls = {s: i for i, s in enumerate(np.load(ED / "perch_classes.npy", allow_pickle=True))}
        warm = np.zeros((C, 1536, 4), np.float32); warm_mask = np.zeros(C, bool); n_warm = 0
        for sp, c in label2idx.items():
            sci = tax.loc[sp, "scientific_name"].strip() if sp in tax.index else None
            if sci in pcls:
                warm[c] = pp[pcls[sci]]; warm_mask[c] = True; n_warm += 1
        print(f"proto-head: {len(ref_X)} train / {len(ev_X)} eval windows; "
              f"{n_warm} classes warm-started from Perch")
        def scatter(ev_preds):
            p = np.full((len(emb), C), np.nan, np.float32); p[ev_idx] = ev_preds; return p
        preds["6a_protohead_rand_B2"] = scatter(train_proto_head(
            ref_X, ref_Y, ev_X, C, epochs=args.proto_epochs, lr=args.proto_lr,
            ortho_weight=args.ortho_weight, desc="6a proto-head (rand init)"))
        preds["6b_protohead_perch_B2"] = scatter(train_proto_head(
            ref_X, ref_Y, ev_X, C, warm_protos=warm, warm_mask=warm_mask,
            epochs=args.proto_epochs, lr=args.proto_lr, ortho_weight=args.ortho_weight,
            desc="6b proto-head (Perch warm-start)"))
        preds["6c_protohead_frozen_B2"] = scatter(train_proto_head(
            ref_X, ref_Y, ev_X, C, warm_protos=warm, warm_mask=warm_mask, freeze_protos=True,
            epochs=args.proto_epochs, lr=args.proto_lr, ortho_weight=args.ortho_weight,
            desc="6c proto-head (Perch frozen)"))
        del ref_X, ev_X
    else:
        print("(spatial shards missing -> skipping 6a/6b/6c)")

    TRAINED = {"2_logit_remap_B2", "3_linear_B2",
               "6a_protohead_rand_B2", "6b_protohead_perch_B2", "6c_protohead_frozen_B2"}

    # ---- score everything, with support + stratification ----
    res = {"support": {"n_zero_train": len(zero_train), "n_trainable": len(trainable),
                       "MIN_TRAIN_POS": MIN_TRAIN_POS}}
    for mname, sc in preds.items():
        aucs_ssv = per_class_auc(sc, tgt, ssv)
        aucs_f0 = per_class_auc(sc, tgt, ta_f0)
        entry = {"ss_val": {}, "train_audio_f0": {}}
        for g, idxs in groups.items():
            m, n = macro(aucs_ssv, idxs); entry["ss_val"][g] = {"auc": m, "n": n}
        for g in ["ALL", "Aves"]:
            m, n = macro(aucs_f0, groups[g]); entry["train_audio_f0"][g] = {"auc": m, "n": n}
        # stratified ss_val
        m_tr, n_tr = macro(aucs_ssv, trainable)
        m_zt, n_zt = macro(aucs_ssv, zero_train)
        entry["ss_val_trainable"] = {"auc": m_tr, "n": n_tr}
        entry["ss_val_zero_train"] = {"auc": m_zt, "n": n_zt}
        res[mname] = entry

    # ---- baseline (our EffNet ss_preds) with alignment check ----
    if args.baseline_ss_preds and Path(args.baseline_ss_preds).exists():
        z = np.load(args.baseline_ss_preds)
        bp, bt = z["preds"], z["targets"]
        assert bp.shape[1] == C, f"baseline has {bp.shape[1]} cols != {C}"
        ab = per_class_auc(bp, bt, np.ones(len(bp), bool))
        res["0_baseline_effnet"] = {"ss_val": {g: dict(zip(("auc", "n"), macro(ab, ix)))
                                               for g, ix in groups.items()}}

    (ED / "perch_eval_results.json").write_text(json.dumps(res, indent=2, default=float))

    # ---- console: sanity check FIRST, then the table ----
    print("\n================ PERCH 2.0 EVALUATION ================")
    print(f"\n★ SANITY CHECK — trained probes on {len(zero_train)} zero-train classes "
          f"(must be ~0.5; else leakage/misalignment):")
    for mn in preds:
        if mn in TRAINED:
            d = res[mn]["ss_val_zero_train"]
            flag = "" if (np.isnan(d["auc"]) or 0.42 <= d["auc"] <= 0.58) else "  <-- WARNING"
            print(f"    {mn:24s} {d['auc']:.3f} (n={d['n']}){flag}")

    print("\nss_val macro-AUC by method (trainable classes only, n>=%d train pos):" % MIN_TRAIN_POS)
    print(f"  {'method':26s}{'ALL':>10}{'trainable':>12}{'Aves':>9}{'Insecta':>10}{'tail<20':>10}")
    for mn in preds:
        e = res[mn]
        def g(x): a = x["auc"]; return f"{a:.3f}" if not np.isnan(a) else "  -"
        print(f"  {mn:26s}{g(e['ss_val']['ALL']):>10}{g(e['ss_val_trainable']):>12}"
              f"{g(e['ss_val']['Aves']):>9}{g(e['ss_val']['Insecta']):>10}{g(e['ss_val']['tail<20']):>10}")
    if "0_baseline_effnet" in res:
        e = res["0_baseline_effnet"]["ss_val"]
        def g(x): a = x["auc"]; return f"{a:.3f}" if not np.isnan(a) else "  -"
        print(f"  {'0_baseline_effnet':26s}{g(e['ALL']):>10}{'-':>12}{g(e['Aves']):>9}"
              f"{g(e['Insecta']):>10}{g(e['tail<20']):>10}")

    if "6a_protohead_rand_B2" in preds:
        print("\nYour experiment — proto-head prototype init (ss_val ALL / Aves / Insecta):")
        for mn in ["6a_protohead_rand_B2", "6b_protohead_perch_B2", "6c_protohead_frozen_B2"]:
            if mn in res:
                e = res[mn]["ss_val"]
                print(f"    {mn:26s} ALL={e['ALL']['auc']:.3f}  Aves={e['Aves']['auc']:.3f}  "
                      f"Insecta={e['Insecta']['auc']:.3f}")
        print("    (6a random init · 6b Perch warm-start+finetune · 6c Perch prototypes FROZEN)")

    print("\nwrote", ED / "perch_eval_results.json")


if __name__ == "__main__":
    main()
