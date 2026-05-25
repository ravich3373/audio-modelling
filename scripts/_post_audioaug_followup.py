#!/usr/bin/env python3
"""Decision-tree script: read dlvm_audioaug_v1 results and recommend next experiment.

Returns one of: PROMOTE / ABLATE / FALLBACK with config name to launch next.
"""
import json
from pathlib import Path

EXP = Path("experiments_hdd/dlvm_audioaug_v1")
BASELINE_FULL = 0.8956     # dlvm_e0_vae50 full_auc
BASELINE_SS = 0.8774       # dlvm_e0_vae50 ss_auc
PD_RT_FULL = 0.929         # pd_rt_alleval — the real-mosaic high-water mark on full_auc

if not (EXP / "best_metric.json").exists():
    print("audioaug_v1 not yet finished. Run after training completes.")
    raise SystemExit(1)

bm = json.loads((EXP / "best_metric.json").read_text())
ss = bm.get("ss_auc", 0)
fa = bm.get("full_auc", 0)
sel = bm.get("select", 0)
ep = bm.get("epoch", -1)

print(f"\naudioaug_v1 best metric:")
print(f"  ss_auc:   {ss:.4f}  (baseline 0.8774, pd_rt 0.864)")
print(f"  full_auc: {fa:.4f}  (baseline 0.8956, pd_rt 0.929)")
print(f"  select:   {sel:.4f}")
print(f"  best ep:  {ep}")
print()

# Read analysis if available (per-class info)
analysis_path = EXP / "analysis.json"
domain_gap_closed = None
if analysis_path.exists():
    A = json.loads(analysis_path.read_text())
    ss_pc = A.get("ss_per_class_auc", [])
    fm_pc = A.get("fm_per_class_auc", [])
    if ss_pc and fm_pc:
        # The 3 anomaly classes: 165 (Red Junglefowl), 94 (Buff-necked Ibis), 206 (Striated Heron)
        anomalies = []
        for cid, nm in [(165, "Red Junglefowl"), (94, "Buff-necked Ibis"), (206, "Striated Heron")]:
            ss_c = ss_pc[cid]; fm_c = fm_pc[cid]
            if ss_c is not None and fm_c is not None:
                gap = fm_c - ss_c
                anomalies.append((cid, nm, fm_c, ss_c, gap))
                print(f"  {nm} (cls {cid}): focal {fm_c:.3f}  ss {ss_c:.3f}  gap {gap:+.3f}")
        gaps = [g for _, _, _, _, g in anomalies]
        domain_gap_closed = sum(gaps) / len(gaps) if gaps else None
        print(f"  Mean anomaly gap: {domain_gap_closed:+.3f}  (baseline ~+0.28, target <+0.15)")

print()
# DECISION
if ss > BASELINE_SS + 0.005 and fa > BASELINE_FULL + 0.005:
    print("[DECISION] PROMOTE — augmentations help on both ss_auc and full_auc.")
    print("  Next: run seed-pair s43 for confirmation + Phase 2 self-distill.")
    decision = "PROMOTE"
elif (domain_gap_closed is not None and domain_gap_closed < 0.20) or fa > BASELINE_FULL + 0.005:
    print("[DECISION] PARTIAL — full_auc and/or per-class gap improved but ss_auc didn't move.")
    print("  Next: launch Phase 2 distillation; ss_auc may catch up after Stage-2.")
    decision = "PARTIAL"
elif ss > BASELINE_SS - 0.02 and fa > BASELINE_FULL - 0.02:
    print("[DECISION] NEUTRAL — augmentations didn't break things but didn't help.")
    print("  Next: ablate (drop BNM only, drop pink only) to find the issue.")
    decision = "NEUTRAL"
else:
    print("[DECISION] REGRESSION — augmentations hurt aggregate metrics.")
    print("  Next: drop bnm_snr_min to higher value (e.g. 5dB), retry without strict mixing.")
    decision = "REGRESSION"

# Save decision for the runner
(EXP / "_decision.json").write_text(json.dumps({"decision": decision,
                                                  "ss_auc": ss, "full_auc": fa,
                                                  "anomaly_gap": domain_gap_closed}, indent=2))
print(f"  decision saved -> {EXP / '_decision.json'}")
