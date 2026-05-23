#!/usr/bin/env python3
"""Per-class Perch threshold calibration for background-pool mining.

See research_reports/perch_threshold_calibration.md for the full methodology.

Algorithm:
  - For each of 203 audio dataset-in-Perch classes: negative-distribution calibration using
    out-of-class focal windows (primary AND secondary labels both exclude class c) +
    presumed-negative soundscape windows (each class is rare in any single ss window).
    τ_c = max(MIN_TAU, quantile(neg_distribution, q=0.999)).
  - For each of 14592 uncalibrated Perch classes: empirical-quantile calibration on the
    combined focal + soundscape pool. τ_c = max(MIN_TAU, quantile(all_scores, q=0.999)).

Outputs:
  - experiments/perch_eval/perch_thresholds.npy           (14795,) float32
  - experiments/perch_eval/perch_calibration_audit.json   per-class statistics for audit
"""
import os, sys, json, ast, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
from pathlib import Path

ED = Path("experiments/perch_eval")
Q = 0.999                # high-percentile cutoff: only the top 0.1% of negative outputs count
MIN_TAU = 0.10           # absolute floor — Perch never crossing this for class c → ignore

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x.astype(np.float32)))


def parse_secondary(s):
    """secondary_labels_raw is a string like "['compau', '25092']"; return list of token strings."""
    if pd.isna(s) or not s: return []
    try: return ast.literal_eval(s)
    except (ValueError, SyntaxError): return []


def main():
    t0 = time.time()

    # 1. Load class map; build primary_label_str -> our_id reverse map
    cmap = pd.read_csv(ED / "class_map.csv").sort_values("our_id").reset_index(drop=True)
    label_to_ourid = {str(lab): i for i, lab in enumerate(cmap["primary_label"].astype(str))}
    perch_col = cmap["perch_class_id"].values.astype(np.int64)
    print(f"[1] class_map: 234 classes, {(perch_col >= 0).sum()} in Perch")

    # 2. Build secondary-labels multihot for focal windows
    manifest = pd.read_csv(ED / "manifest.csv", low_memory=False)
    # Each manifest row is a recording (one filepath); windows.csv expands these per 5-s.
    win = pd.read_csv(ED / "windows.csv", low_memory=False)
    # Map window row -> recording row (manifest's row_id)
    win_to_mrow = win["row_id"].values                                     # (N_win,)
    # Build secondary multihot per RECORDING then expand to per-window
    n_focal_rec = manifest[manifest["source"] == "train_audio"].shape[0]
    sec_rec = np.zeros((len(manifest), 234), dtype=np.uint8)
    for r_idx, sec_str in enumerate(manifest["secondary_labels_raw"].values):
        if manifest.iloc[r_idx]["source"] != "train_audio": continue
        for tok in parse_secondary(sec_str):
            j = label_to_ourid.get(tok)
            if j is not None: sec_rec[r_idx, j] = 1
    # Expand per-window
    sec_win = sec_rec[win_to_mrow]                                          # (N_win, 234)
    print(f"[2] secondary multihot: {sec_win.sum()} secondary positives over {len(win)} windows")

    # 3. Load all logits — concatenate shards in their natural order. The labelled shards
    #    are aligned row-by-row with windows.csv (137741 windows total = sum of shard sizes).
    import glob
    def load_logits_in_order(shard_glob):
        parts = []
        for s in sorted(glob.glob(shard_glob)):
            d = np.load(s)
            parts.append(d["logits"])
        return np.concatenate(parts, axis=0)
    print("[3] loading labelled shard logits (in natural shard order = window-row order)...")
    all_lg = load_logits_in_order(str(ED / "shards" / "shard_*.npz"))
    print(f"    labelled logits: {all_lg.shape}  (expect 137741)")
    print("    loading unlabelled soundscape shards...")
    s_lg = load_logits_in_order(str(ED / "shards_unlabeled" / "shard_*.npz"))
    print(f"    soundscape logits: {s_lg.shape}  (expect 84736)")
    assert all_lg.shape[0] == len(win), f"labeled shard size {all_lg.shape[0]} != windows.csv {len(win)}"

    # 4. Restrict focal to source=='train_audio'
    focal_mask = (win["source"].values == "train_audio")
    f_lg = all_lg[focal_mask]
    MH = np.load(ED / "windows_multihot.npy").astype(np.uint8)
    MH_focal = MH[focal_mask]
    sec_focal = sec_win[focal_mask]
    print(f"    focal-only: logits {f_lg.shape}, multihot {MH_focal.shape}, secondary {sec_focal.shape}")

    # 5. Calibrate
    tau = np.full(14795, MIN_TAU, dtype=np.float32)
    audit = {"q": Q, "min_tau": MIN_TAU, "n_focal": int(f_lg.shape[0]),
             "n_soundscape": int(s_lg.shape[0]), "classes": {}, "perch_col": perch_col.tolist()}

    f_scores = sigmoid(f_lg)                                                 # (N_focal, 14795)
    s_scores = sigmoid(s_lg)                                                 # (N_ss, 14795)

    # Path A: 203 calibrated classes
    print("[5a] Path A: 203 student-in-Perch classes (negative-distribution calibration)")
    calibrated_pcs = set()
    for j in range(234):
        pc = int(perch_col[j])
        if pc < 0: continue
        # Negative pool: focal windows where class j is NOT primary AND NOT secondary
        neg_mask = (MH_focal[:, j] == 0) & (sec_focal[:, j] == 0)
        n_neg = int(neg_mask.sum())
        if n_neg < 1000:
            audit["classes"][int(pc)] = {"path": "B_fallback_few_negatives", "n_neg": n_neg}
            continue
        neg_focal = f_scores[neg_mask, pc]
        # Presumed-negative soundscape (each class rare in any single ss window)
        neg_combined = np.concatenate([neg_focal, s_scores[:, pc]])
        tau_c = float(np.quantile(neg_combined, Q))
        tau[pc] = max(MIN_TAU, tau_c)
        calibrated_pcs.add(pc)
        audit["classes"][int(pc)] = {
            "path": "A_negative_distribution", "our_id": int(j),
            "common_name": str(cmap.iloc[j]["common_name"]),
            "n_neg_focal": n_neg, "n_neg_soundscape": int(s_lg.shape[0]),
            "tau_raw": tau_c, "tau_final": float(tau[pc]),
            "max_score_in_pool": float(neg_combined.max()),
        }
    print(f"     calibrated {len(calibrated_pcs)} classes via Path A")

    # Path B: empirical-quantile on combined for the other 14592 classes
    print("[5b] Path B: 14592 uncalibrated classes (empirical-quantile)")
    # For memory efficiency, concatenate scores in chunks across columns
    n_total = f_scores.shape[0] + s_scores.shape[0]
    for pc in range(14795):
        if pc in calibrated_pcs: continue
        all_c = np.concatenate([f_scores[:, pc], s_scores[:, pc]])
        tau_c = float(np.quantile(all_c, Q))
        tau[pc] = max(MIN_TAU, tau_c)
        # Only record audit for classes where tau ended up meaningfully > MIN_TAU (or for sample)
        if tau_c > MIN_TAU + 0.05 or pc % 1000 == 0:
            audit["classes"][int(pc)] = {
                "path": "B_empirical_quantile", "n_total": n_total,
                "tau_raw": tau_c, "tau_final": float(tau[pc]),
                "max_score": float(all_c.max()),
            }
    print(f"     calibrated {14795 - len(calibrated_pcs)} classes via Path B")

    # 6. Save
    np.save(ED / "perch_thresholds.npy", tau)
    audit["summary"] = {
        "tau_floor_count": int((tau == MIN_TAU).sum()),
        "tau_above_floor_count": int((tau > MIN_TAU).sum()),
        "tau_min": float(tau.min()),
        "tau_p10": float(np.quantile(tau, 0.10)),
        "tau_median": float(np.median(tau)),
        "tau_p90": float(np.quantile(tau, 0.90)),
        "tau_max": float(tau.max()),
        "runtime_sec": time.time() - t0,
    }
    (ED / "perch_calibration_audit.json").write_text(json.dumps(audit, indent=2))
    print(f"[6] Saved -> {ED / 'perch_thresholds.npy'}  +  {ED / 'perch_calibration_audit.json'}")
    print(f"\nThreshold summary:")
    for k, v in audit["summary"].items(): print(f"  {k}: {v}")

    # Per-class summary for the 203 calibrated
    print(f"\n[7] Sample of calibrated thresholds (203 student-in-Perch classes):")
    by_tau = sorted([(int(pc), audit["classes"][pc]) for pc in audit["classes"]
                     if audit["classes"][pc].get("path") == "A_negative_distribution"],
                    key=lambda x: -x[1]["tau_final"])
    print(f"   Top 5 tightest thresholds (Perch very confident on these):")
    for pc, a in by_tau[:5]:
        print(f"     τ={a['tau_final']:.3f}  pc={pc}  ourid={a['our_id']:>3} {a['common_name']}")
    print(f"   Bottom 5 loosest thresholds (Perch noisy on these):")
    for pc, a in by_tau[-5:]:
        print(f"     τ={a['tau_final']:.3f}  pc={pc}  ourid={a['our_id']:>3} {a['common_name']}")


if __name__ == "__main__":
    main()
