#!/usr/bin/env python3
"""Compute per-class AUC on THREE domains using the best baseline checkpoint:
  - train_probe: focal-mosaic from rows IN the train pool (in-distribution focal)
  - focal eval:  focal-mosaic from rows held-out from train (out-of-train focal)
  - soundscape:  ss_val (real soundscape audio)

For the 3 anomaly classes (Striated Heron 206, Red Junglefowl 165, Buff-necked Ibis 94)
+ a control set of "easy" classes + a "well-trained but lower-AUC" set.

This directly tests: is the per-class failure DOMAIN SHIFT (focal high, soundscape low)
or LABEL NOISE / capability (focal also low)?
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd, torch
from pathlib import Path
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from src.dlvm import DLVMConfig, DLVM
from src.perch_decoder.dataset import (PerchFeatureStore, PerchWindowDataset,
                                       UNKNOWN_HOUR, UNKNOWN_SITE, UNKNOWN_MONTH)


@torch.no_grad()
def infer_feats(model, sp, lg, hour, site, month, device, bs=512):
    model.eval()
    h = torch.as_tensor(hour, dtype=torch.long, device=device)
    s = torch.as_tensor(site, dtype=torch.long, device=device)
    m = torch.as_tensor(month, dtype=torch.long, device=device)
    preds = []
    for i in range(0, len(sp), bs):
        j = min(len(sp), i + bs)
        spi = torch.as_tensor(np.asarray(sp[i:j]), dtype=torch.float32, device=device)
        lgi = torch.as_tensor(np.asarray(lg[i:j]), dtype=torch.float32, device=device)
        preds.append(torch.sigmoid(model(spi, lgi, h[i:j], s[i:j], m[i:j])).float().cpu().numpy())
    return np.concatenate(preds)


@torch.no_grad()
def infer_ssval(model, val_loader, device):
    model.eval()
    pp, tt = [], []
    for b in val_loader:
        sp = b["spatial"].to(device); lg = b["perch_logits"].to(device)
        h, s, mo = b["hour"].to(device), b["site"].to(device), b["month"].to(device)
        p = torch.sigmoid(model(sp, lg, h, s, mo)).float().cpu().numpy()
        pp.append(p); tt.append(b["label"].numpy().astype(np.float32))
    return np.concatenate(pp), np.concatenate(tt)


def per_class_auc(preds, targs, classes):
    """AUC per requested class id; NaN where targs has only one class."""
    out = {}
    for c in classes:
        if (targs[:, c] > 0).any() and (targs[:, c] < 1).any():
            out[c] = float(roc_auc_score(targs[:, c], preds[:, c]))
        else:
            out[c] = float("nan")
    return out


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cmap = pd.read_csv("experiments/perch_eval/class_map.csv").sort_values("our_id").reset_index(drop=True)

    # Use the strongest baseline as the representative model (dlvm_e0_vae50, both seeds, take EMA)
    checkpoints = [
        ("vae_e0_s42", "experiments_hdd/dlvm_e0_vae50/ema_model.pt"),
        ("vae_e0_s43", "experiments_hdd/dlvm_e0_vae50_s43/ema_model.pt"),
        # Also include e2_perchdistill (strongest paired result)
        ("e2_perchdistill_s42", "experiments_hdd/dlvm_e2_perchdistill/ema_model.pt"),
        ("e2_perchdistill_s43", "experiments_hdd/dlvm_e2_perchdistill_s43/ema_model.pt"),
    ]
    cfg = DLVMConfig.load("configs/dlvm_e0_vae50.json"); cfg.gpu = 0
    store = PerchFeatureStore(cfg.feat_dir, preload_logits=cfg.preload_logits)

    # Two focal-domain bundles + soundscape:
    #   focal_eval = held-out focal-mosaic (v1 split, the bundle the baselines were eval'd against)
    #   focal_train = v2 train_probe (in-distribution focal-mosaic; small overlap with v1-eval for ~60 rows
    #                                  added back to v2-train, accepted as caveat)
    md_v1 = Path("experiments/perch_eval/mosaic_eval")
    md_v2 = Path("experiments/perch_eval/mosaic_eval_v2")
    bundles = {
        "focal_train_probe": {                                            # v2 train_probe = mostly in-train focal-mosaic
            "sp": np.load(md_v2 / "train_probe_spatial.npy", mmap_mode="r"),
            "lg": np.load(md_v2 / "train_probe_logits.npy", mmap_mode="r"),
            "lb": np.load(md_v2 / "train_probe_labels.npy").astype(np.float32),
        },
        "focal_eval": {                                                   # v1 held-out focal-mosaic
            "sp": np.load(md_v1 / "spatial.npy", mmap_mode="r"),
            "lg": np.load(md_v1 / "logits.npy", mmap_mode="r"),
            "lb": np.load(md_v1 / "labels.npy").astype(np.float32),
        },
    }

    val_ds = PerchWindowDataset(store, cfg, "val")
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False, num_workers=8)

    # Classes to probe:
    # - The 3 anomaly classes (high train, low ss_val): Striated Heron 206, Red Junglefowl 165, Buff-necked Ibis 94
    # - 3 well-trained easy controls: Great Kiskadee 123, White-tipped Dove 225, Limpkin 136
    # - 3 well-trained mid-tier (control): Mato Grosso Antbird 141, Fuscous Flycatcher 115, Silver-beaked Tanager 190
    # - 3 rare/in-Perch frogs: Cuyaba Dwarf Frog 55, Black-tailed Marmoset 70, Pointedbelly Frog 8
    PROBE = [206, 165, 94, 8, 29, 69,   # anomalies + amphibian/mammal
             123, 225, 136, 141, 115, 190,   # easy controls
             55, 70]                     # rare frog/marmoset
    # Build a result table per checkpoint
    rows = []
    for name, ckpt in checkpoints:
        if not Path(ckpt).exists():
            print(f"missing: {ckpt}"); continue
        print(f"[{name}] loading {ckpt}...")
        model = DLVM(cfg, store.num_sites, store.perch_col).to(device)
        # strict=False to ignore checkpoint-only keys (e.g. e2_perchdistill's distill_head, which
        # the base DLVMConfig doesn't construct — we only need the classifier path for AUC).
        model.load_state_dict(torch.load(ckpt, map_location=device), strict=False)

        # 3 domains
        out_per_dom = {}
        for dom_name, B in bundles.items():
            M = len(B["lb"])
            unk_h = np.full(M, UNKNOWN_HOUR, np.int64); unk = np.zeros(M, np.int64)
            preds = infer_feats(model, B["sp"], B["lg"], unk_h, unk, unk, device)
            aucs = per_class_auc(preds, B["lb"], PROBE)
            out_per_dom[dom_name] = aucs
            # Also stash positives count for context
            out_per_dom[f"{dom_name}_npos"] = {c: int(B["lb"][:, c].sum()) for c in PROBE}

        # ss_val
        ss_p, ss_t = infer_ssval(model, val_loader, device)
        out_per_dom["ss_val"] = per_class_auc(ss_p, ss_t, PROBE)
        out_per_dom["ss_val_npos"] = {c: int(ss_t[:, c].sum()) for c in PROBE}

        rows.append({"ckpt": name, **out_per_dom})

    # Pretty-print: for each class, table across checkpoints x domains
    print()
    print("=" * 110)
    print("PER-CLASS AUC across DOMAINS (train_probe = in-train focal mosaic, focal_eval = held-out focal mosaic, ss_val = real soundscape)")
    print("=" * 110)

    def pretty(c):
        name = cmap.iloc[c]["common_name"]
        taxon = cmap.iloc[c]["class_name"]
        v1_train = int(json.load(open("experiments/perch_eval/eval_split.json"))["per_class_train_windows"].get(str(c), 0))
        print(f"\n## class {c}: {name} ({taxon}) — {v1_train} v1-train windows")
        print(f"{'ckpt':22s} {'tr_probe':>10s} {'(n+)':>5s}  {'focal':>8s} {'(n+)':>5s}  {'ss_val':>8s} {'(n+)':>5s}  GAP focal->ss")
        for r in rows:
            tp = r["focal_train_probe"][c]; fe = r["focal_eval"][c]; ss = r["ss_val"][c]
            tp_n = r["focal_train_probe_npos"][c]; fe_n = r["focal_eval_npos"][c]; ss_n = r["ss_val_npos"][c]
            gap = (fe - ss) if (not np.isnan(fe) and not np.isnan(ss)) else float("nan")
            tp_s = f"{tp:.3f}" if not np.isnan(tp) else "  -  "
            fe_s = f"{fe:.3f}" if not np.isnan(fe) else "  -  "
            ss_s = f"{ss:.3f}" if not np.isnan(ss) else "  -  "
            gap_s = f"{gap:+.3f}" if not np.isnan(gap) else "  -  "
            print(f"  {r['ckpt']:20s}  {tp_s:>8s}  {tp_n:>4d}   {fe_s:>8s}  {fe_n:>4d}   {ss_s:>8s}  {ss_n:>4d}   {gap_s}")

    for c in PROBE:
        pretty(c)

    # Save raw to JSON
    OUT = Path("experiments_hdd/_domain_gap_audit.json")
    # Cleanup nan to None for JSON
    def clean(o):
        if isinstance(o, dict): return {k: clean(v) for k, v in o.items()}
        if isinstance(o, float) and np.isnan(o): return None
        return o
    OUT.write_text(json.dumps(clean(rows), indent=2))
    print(f"\nsaved -> {OUT}")


if __name__ == "__main__":
    main()
