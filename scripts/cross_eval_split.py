#!/usr/bin/env python3
"""Cross-eval the v1 and v2 split-trained DLVMs on BOTH eval bundles + ss_val.

The honest test of the split hypothesis: train on v2 split (giving rare classes more train signal),
then eval on the v1 mosaic bundle (which has those rare-class positives). Apples-to-apples per-class
comparison vs the v1-trained baseline. ss_val is the same in both, included for completeness.

LEAKAGE NOTE: v1 mosaic bundle is built from v1's held-out FILES; v2 split moved some of those rows
into v2's train pool. So v2-model has SEEN some rows that compose v1's mosaic eval mixtures (not the
mixtures themselves). Bounded at ~3% of v1 eval rows. Reported as a caveat with the numbers.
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


def macro_auc(preds, targs):
    """Macro-AUC over classes that have both pos and neg in targs."""
    aucs = []
    for c in range(targs.shape[1]):
        if (targs[:, c] > 0).any() and (targs[:, c] < 1).any():
            aucs.append(roc_auc_score(targs[:, c], preds[:, c]))
    return float(np.mean(aucs)), aucs


@torch.no_grad()
def infer_features(model, sp, lg, hour, site, month, device, bs=512):
    """Run the model on numpy arrays of (B,64,1536) spatial + (B,14795) logits + meta indices."""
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
def infer_ssval(model, val_loader, device, num_classes=234):
    model.eval()
    pp, tt = [], []
    for b in val_loader:
        sp = b["spatial"].to(device); lg = b["perch_logits"].to(device)
        h = b["hour"].to(device); s = b["site"].to(device); mo = b["month"].to(device)
        p = torch.sigmoid(model(sp, lg, h, s, mo)).float().cpu().numpy()
        pp.append(p); tt.append(b["label"].numpy().astype(np.float32))
    return np.concatenate(pp), np.concatenate(tt)


def load_bundle(d):
    """Return (m_sp, m_lg, m_lb) for a mosaic eval bundle directory."""
    return (np.load(d / "spatial.npy", mmap_mode="r"),
            np.load(d / "logits.npy", mmap_mode="r"),
            np.load(d / "labels.npy").astype(np.float32))


def load_orphan(store, split_path):
    """The class-23 orphan window-split eval rows (ss_train-source, real metadata)."""
    sp = json.loads(Path(split_path).read_text())
    orow = np.array(sp.get("orphan_eval_rows", []), dtype=np.int64)
    if not len(orow):
        return None
    return (np.stack([store.spatial(int(r)) for r in orow]).astype(np.float32),
            np.stack([store.logit(int(r)) for r in orow]).astype(np.float32),
            np.stack([store.label(int(r)) for r in orow]).astype(np.float32),
            store.hour_idx[orow], store.site_idx[orow], store.month_idx[orow])


def load_model(ckpt_path, cfg, store, device):
    m = DLVM(cfg, store.num_sites, store.perch_col).to(device)
    sd = torch.load(ckpt_path, map_location=device)
    m.load_state_dict(sd)
    return m


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cfg = DLVMConfig.load("configs/dlvm_30ep_bce.json")          # base config (overridden per-eval)
    cfg.gpu = 0
    cfg.use_eval_split = True
    store = PerchFeatureStore(cfg.feat_dir, preload_logits=cfg.preload_logits)

    # All four model checkpoints (2 v1, 2 v2). All ema_model.pt to match the baseline best practice.
    runs = {
        "v1_train": [
            ("dlvm_30ep_bce",     "experiments_hdd/dlvm_30ep_bce/ema_model.pt"),
            ("dlvm_30ep_bce_s43", "experiments_hdd/dlvm_30ep_bce_s43/ema_model.pt"),
        ],
        "v2_train": [
            ("dlvm_v2split_bce",     "experiments_hdd/dlvm_v2split_bce/ema_model.pt"),
            ("dlvm_v2split_bce_s43", "experiments_hdd/dlvm_v2split_bce_s43/ema_model.pt"),
        ],
    }

    # Two mosaic eval bundles (build_eval_split v1 and v2)
    bundles = {
        "v1_bundle": Path("experiments/perch_eval/mosaic_eval"),
        "v2_bundle": Path("experiments/perch_eval/mosaic_eval_v2"),
    }
    split_paths = {
        "v1_bundle": "experiments/perch_eval/eval_split.json",
        "v2_bundle": "experiments/perch_eval/eval_split_v2.json",
    }

    # ss_val loader (same across all evals — 566 windows from 50 soundscape files)
    cfg_for_val = DLVMConfig.load("configs/dlvm_30ep_bce.json")    # v1 cfg ensures val_source="ss_val"
    cfg_for_val.gpu = 0
    val_ds = PerchWindowDataset(store, cfg_for_val, "val")
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False, num_workers=8)

    # Build the cross-eval matrix
    print("=" * 110)
    print(f"{'train':>10s} | {'eval bundle':>14s} | {'mosaic AUC':>12s} | {'ss_auc':>8s} | {'full_auc':>10s}")
    print("-" * 110)

    full_results = {}
    ssval_preds_cache = {}

    for train_label, train_runs in runs.items():
        for bundle_label, bundle_dir in bundles.items():
            m_sp, m_lg, m_lb = load_bundle(bundle_dir)
            orph = load_orphan(store, split_paths[bundle_label])
            M = len(m_lb)
            unk_h = np.full(M, UNKNOWN_HOUR, np.int64); unk = np.zeros(M, np.int64)

            seed_mosaic, seed_full, seed_ss = [], [], []
            ssval_preds_per_seed = []
            for run_name, ckpt in train_runs:
                model = load_model(ckpt, cfg, store, device)
                # 1) mosaic eval
                m_preds = infer_features(model, m_sp, m_lg, unk_h, unk, unk, device, bs=512)
                m_auc, _ = macro_auc(m_preds, m_lb)
                # 2) ss_val (cached per train_label so we don't redo across bundles)
                key = (train_label, run_name)
                if key not in ssval_preds_cache:
                    ssval_preds_cache[key] = infer_ssval(model, val_loader, device)
                ss_preds, ss_targs = ssval_preds_cache[key]
                ss_auc, _ = macro_auc(ss_preds, ss_targs)
                # 3) full_auc = stack (mosaic + ss_val + orphan)
                preds_all = [m_preds, ss_preds]; targs_all = [m_lb, ss_targs]
                if orph is not None:
                    o_sp, o_lg, o_lb, o_h, o_s, o_m = orph
                    o_preds = infer_features(model, o_sp, o_lg, o_h, o_s, o_m, device)
                    preds_all.append(o_preds); targs_all.append(o_lb)
                full_auc, _ = macro_auc(np.concatenate(preds_all), np.concatenate(targs_all))
                seed_mosaic.append(m_auc); seed_full.append(full_auc); seed_ss.append(ss_auc)
                ssval_preds_per_seed.append(ss_preds)

            mm = float(np.mean(seed_mosaic)); ff = float(np.mean(seed_full)); sf = float(np.mean(seed_ss))
            full_results[(train_label, bundle_label)] = {
                "mosaic_auc": mm, "ss_auc": sf, "full_auc": ff,
                "seeds_mosaic": seed_mosaic, "seeds_full": seed_full, "seeds_ss": seed_ss,
            }
            print(f"{train_label:>10s} | {bundle_label:>14s} | "
                  f"{seed_mosaic[0]:.3f}/{seed_mosaic[1]:.3f} ({mm:.4f}) | "
                  f"{sf:.4f}  | {seed_full[0]:.3f}/{seed_full[1]:.3f} ({ff:.4f})")

    print("=" * 110)

    # The headline comparison: v2_train evaluated on v1_bundle vs v1_train on v1_bundle
    a = full_results[("v1_train", "v1_bundle")]
    b = full_results[("v2_train", "v1_bundle")]
    print(f"\n*** HEADLINE: how does the v2-trained model fare on the v1 eval bundle? ***")
    print(f"  v1_train -> v1_bundle: mosaic {a['mosaic_auc']:.4f}, full {a['full_auc']:.4f}")
    print(f"  v2_train -> v1_bundle: mosaic {b['mosaic_auc']:.4f}, full {b['full_auc']:.4f}")
    print(f"  Δ mosaic: {b['mosaic_auc'] - a['mosaic_auc']:+.4f}")
    print(f"  Δ full:   {b['full_auc']   - a['full_auc']:+.4f}")
    print(f"  (mild leakage caveat: v2_train saw ~3% of v1 eval rows during training; bounded)")

    # Per-class AUC on the 17 v1-worst classes (those targeted by the split fix), on the v1 mosaic bundle
    v1 = json.loads(Path("experiments/perch_eval/eval_split.json").read_text())
    worst = []
    for cid in range(234):
        t1 = v1["per_class_train_windows"].get(str(cid), 0)
        e1 = v1["per_class_eval_windows"].get(str(cid), 0)
        if t1 + e1 > 0 and t1 / (t1 + e1) < 0.60:
            worst.append(cid)
    cmap = pd.read_csv("experiments/perch_eval/class_map.csv").sort_values("our_id").reset_index(drop=True)

    # Compute per-class AUC on the v1 mosaic for both train regimes
    m_sp, m_lg, m_lb = load_bundle(bundles["v1_bundle"])
    M = len(m_lb); unk_h = np.full(M, UNKNOWN_HOUR, np.int64); unk = np.zeros(M, np.int64)

    print(f"\n=== Per-class AUC on v1 MOSAIC bundle for the 17 v1-worst classes (split-targeted) ===")
    print(f"{'cid':>4s} {'name':30s} {'v1_train':>10s} {'v2_train':>10s} {'Δ':>8s}  pos_count")
    for cid in worst:
        if not (m_lb[:, cid] > 0).any(): continue
        a1, a2 = [], []
        for train_label, train_runs in runs.items():
            for run_name, ckpt in train_runs:
                model = load_model(ckpt, cfg, store, device)
                preds = infer_features(model, m_sp, m_lg, unk_h, unk, unk, device, bs=512)
                if (m_lb[:, cid] > 0).any() and (m_lb[:, cid] < 1).any():
                    auc = roc_auc_score(m_lb[:, cid], preds[:, cid])
                else:
                    auc = np.nan
                if train_label == "v1_train": a1.append(auc)
                else: a2.append(auc)
        nm = cmap.iloc[cid]["common_name"][:30]
        a1m, a2m = np.mean(a1), np.mean(a2)
        print(f"{cid:>4d} {nm:30s} {a1m:>10.3f} {a2m:>10.3f} {a2m-a1m:>+8.3f}  {int(m_lb[:, cid].sum()):>4d}")

    Path("experiments_hdd/_cross_eval_split.json").write_text(json.dumps({
        "matrix": {f"{k[0]}_{k[1]}": v for k, v in full_results.items()},
        "split_worst_classes": worst,
    }, indent=2))
    print("\nsaved -> experiments_hdd/_cross_eval_split.json")


if __name__ == "__main__":
    main()
