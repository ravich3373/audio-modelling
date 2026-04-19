#!/usr/bin/env python3
"""Print the per-epoch metrics table for one or more experiments_hdd runs.

  python scripts/show_metrics.py pd_rt_realmosaic
  python scripts/show_metrics.py pd_rt_realmosaic pd_rank000        # compare runs
  watch -n 20 python scripts/show_metrics.py pd_rt_realmosaic       # live, refreshes each epoch
"""
import json, sys
from pathlib import Path

runs = sys.argv[1:] or ["pd_rt_realmosaic"]
for r in runs:
    p = Path("experiments_hdd") / r / "history.json"
    if not p.exists():
        print(f"{r}: no history.json yet"); continue
    h = json.load(open(p))
    has_full = any("full_auc" in e for e in h)             # all-234-class eval (build_eval_split.py)
    has_ema = any("ema_ss_auc" in e for e in h)
    cfg_p = Path("experiments_hdd") / r / "config.json"    # show ranking columns only if a ranking weight is on
    cfg = json.load(open(cfg_p)) if cfg_p.exists() else {}
    show_rank = (cfg.get("rank_weight", 0) or 0) > 0 or (cfg.get("auc_rank_weight", 0) or 0) > 0
    hdr = f"{'ep':>3} {'loss':>9} {'clf':>8}" + (f" {'rank':>7} {'auc_rk':>7}" if show_rank else "") + f" {'ss_auc':>7}"
    hdr += (f" {'mosaic':>7} {'full':>7} {'select':>7}" if has_full else f" {'ss_ap':>7}" + (f" {'ema_auc':>8}" if has_ema else ""))
    hdr += f" {'sec':>5}"
    print(f"\n=== {r}  ({len(h)}/{cfg.get('epochs',30)} epochs) ===")
    print(hdr); print("-" * len(hdr))
    for e in h:
        line = f"{e['epoch']:>3} {e.get('train_loss',0):>9.4f} {e.get('train_clf',0):>8.4f}"
        if show_rank:
            line += f" {e.get('train_rank',0):>7.4f} {e.get('train_auc_rank',0):>7.4f}"
        line += f" {e['ss_auc']:>7.4f}"
        if has_full:
            line += f" {e.get('mosaic_auc',0):>7.4f} {e.get('full_auc',0):>7.4f} {e.get('select',0):>7.4f}"
        else:
            line += f" {e.get('ss_ap',0):>7.4f}" + (f" {e.get('ema_ss_auc', float('nan')):>8.4f}" if has_ema else "")
        line += f" {e.get('time',0):>5.0f}"
        print(line)
    key = (lambda e: e.get("select", e["ss_auc"])) if has_full else (lambda e: e.get("ema_ss_auc", e["ss_auc"]))
    best = max(h, key=key)
    label = "select" if has_full else "ss_auc"
    print(f"-> best {label} {key(best):.4f} @ ep{best['epoch']}"
          + (f"  (ss_auc {best['ss_auc']:.4f}, full {best.get('full_auc',0):.4f})" if has_full else ""))
