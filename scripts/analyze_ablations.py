#!/usr/bin/env python3
"""Analyze ablation experiment results.

Reads history.json from all ablation experiments, computes deltas,
ranks features by importance, detects interaction effects.

Usage:
    python scripts/analyze_ablations.py
    python scripts/analyze_ablations.py --metric ss_auc   # use soundscape AUC
    python scripts/analyze_ablations.py --output report.md
"""

import argparse
import json
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np

# Ablation pairs: (feature_name, on_config, off_config)
ABLATION_PAIRS = [
    ("Focal loss",       "loss_focal",           "loss_bce"),
    ("EMA",              "ema_on",               "ema_off"),
    ("Perch mel",        "preproc_perch_mel",    "preproc_legacy_mel"),
    ("Mosaic aug",       "aug_full",             "aug_no_mosaic"),
    ("Mixup",            "aug_full",             "aug_no_mixup"),
    ("OR label mode",    "aug_full",             "aug_mixup_interpolate"),
    ("Perch gain",       "aug_full",             "aug_db_gain"),
]

# Backbone ranking: compare all against each other
BACKBONE_CONFIGS = [
    "backbone_effnetv2s", "backbone_effnetb3",
    "backbone_vit_s14_imagenet", "backbone_vit_s14_dino",
]

HEAD_CONFIGS = [
    "head_attention_pool", "head_protopnet", "head_dense",
]

INIT_CONFIGS = [
    "init_vit_dinov2_pretrained", "init_vit_our_dino", "init_vit_scratch",
]

BEST_CONFIGS = [
    "best_effnet_protopnet", "best_effnetb3_protopnet", "best_vit_dino_init",
]


def load_best_metric(exp_name: str, metric: str = "val_ap",
                     exp_dirs=None) -> float:
    """Load the best value of a metric from an experiment's history."""
    if exp_dirs is None:
        exp_dirs = [Path("experiments"), Path("experiments_hdd")]

    for exp_dir in exp_dirs:
        history_path = exp_dir / exp_name / "history.json"
        if history_path.exists():
            with open(history_path) as f:
                history = json.load(f)
            values = [h.get(metric, None) for h in history]
            values = [v for v in values if v is not None]
            if values:
                return max(values)

    return None


def analyze_pairs(metric: str = "val_ap"):
    """Compute deltas for ablation pairs."""
    results = []
    for name, on_cfg, off_cfg in ABLATION_PAIRS:
        on_val = load_best_metric(on_cfg, metric)
        off_val = load_best_metric(off_cfg, metric)

        if on_val is not None and off_val is not None:
            delta = on_val - off_val
            results.append({
                "feature": name,
                "on_config": on_cfg,
                "off_config": off_cfg,
                "on_value": on_val,
                "off_value": off_val,
                "delta": delta,
                "abs_delta": abs(delta),
            })
        else:
            results.append({
                "feature": name,
                "on_config": on_cfg,
                "off_config": off_cfg,
                "on_value": on_val,
                "off_value": off_val,
                "delta": None,
                "abs_delta": None,
            })

    # Sort by absolute delta (most important first)
    results.sort(key=lambda x: x["abs_delta"] or 0, reverse=True)
    return results


def analyze_group(config_names: list, metric: str = "val_ap"):
    """Rank configs within a group."""
    results = []
    for name in config_names:
        val = load_best_metric(name, metric)
        results.append({"config": name, "value": val})

    results.sort(key=lambda x: x["value"] or 0, reverse=True)
    return results


def detect_interactions(metric: str = "val_ap"):
    """Check if combined features have synergy or redundancy.

    Compares individual feature deltas to the combined config delta.
    Synergy: combined > sum of individual deltas
    Redundancy: combined < sum of individual deltas
    """
    results = []

    # Get individual deltas
    pair_deltas = {}
    for name, on_cfg, off_cfg in ABLATION_PAIRS:
        on_val = load_best_metric(on_cfg, metric)
        off_val = load_best_metric(off_cfg, metric)
        if on_val is not None and off_val is not None:
            pair_deltas[name] = on_val - off_val

    # Check best combos against sum of parts
    for best_cfg in BEST_CONFIGS:
        best_val = load_best_metric(best_cfg, metric)
        if best_val is None:
            continue

        # Compare to simplest baseline
        baseline_val = load_best_metric("backbone_effnetv2s", metric)
        if baseline_val is None:
            continue

        actual_gain = best_val - baseline_val
        expected_sum = sum(pair_deltas.values())

        interaction = actual_gain - expected_sum
        results.append({
            "config": best_cfg,
            "actual_gain": actual_gain,
            "sum_of_parts": expected_sum,
            "interaction": interaction,
            "type": "synergy" if interaction > 0 else "redundancy",
        })

    return results


def generate_report(metric: str = "val_ap"):
    """Generate full ablation analysis report."""
    lines = []
    lines.append(f"# Ablation Analysis Report")
    lines.append(f"**Metric:** `{metric}`\n")

    # 1. Feature importance ranking
    lines.append("## Feature Importance (ranked by delta)")
    lines.append("")
    pairs = analyze_pairs(metric)
    lines.append("| Rank | Feature | On | Off | Delta | Config (on) | Config (off) |")
    lines.append("|------|---------|-----|-----|-------|-------------|-------------|")
    for i, r in enumerate(pairs):
        if r["delta"] is not None:
            lines.append(
                f"| {i+1} | **{r['feature']}** | "
                f"{r['on_value']:.4f} | {r['off_value']:.4f} | "
                f"{r['delta']:+.4f} | `{r['on_config']}` | `{r['off_config']}` |"
            )
        else:
            lines.append(
                f"| {i+1} | {r['feature']} | "
                f"{'N/A' if r['on_value'] is None else f\"{r['on_value']:.4f}\"} | "
                f"{'N/A' if r['off_value'] is None else f\"{r['off_value']:.4f}\"} | "
                f"N/A | `{r['on_config']}` | `{r['off_config']}` |"
            )

    # 2. Backbone comparison
    lines.append("\n## Backbone Comparison")
    backbone_results = analyze_group(BACKBONE_CONFIGS, metric)
    lines.append(f"| Rank | Backbone | {metric} |")
    lines.append("|------|----------|--------|")
    for i, r in enumerate(backbone_results):
        val = f"{r['value']:.4f}" if r['value'] is not None else "N/A"
        lines.append(f"| {i+1} | `{r['config']}` | {val} |")

    # 3. Head comparison
    lines.append("\n## Head Comparison")
    head_results = analyze_group(HEAD_CONFIGS, metric)
    lines.append(f"| Rank | Head | {metric} |")
    lines.append("|------|------|--------|")
    for i, r in enumerate(head_results):
        val = f"{r['value']:.4f}" if r['value'] is not None else "N/A"
        lines.append(f"| {i+1} | `{r['config']}` | {val} |")

    # 4. Init comparison
    lines.append("\n## ViT Init Comparison")
    init_results = analyze_group(INIT_CONFIGS, metric)
    lines.append(f"| Rank | Init | {metric} |")
    lines.append("|------|------|--------|")
    for i, r in enumerate(init_results):
        val = f"{r['value']:.4f}" if r['value'] is not None else "N/A"
        lines.append(f"| {i+1} | `{r['config']}` | {val} |")

    # 5. Best combos
    lines.append("\n## Best Combinations")
    best_results = analyze_group(BEST_CONFIGS, metric)
    lines.append(f"| Rank | Combo | {metric} |")
    lines.append("|------|-------|--------|")
    for i, r in enumerate(best_results):
        val = f"{r['value']:.4f}" if r['value'] is not None else "N/A"
        lines.append(f"| {i+1} | `{r['config']}` | {val} |")

    # 6. Interaction effects
    lines.append("\n## Interaction Effects")
    interactions = detect_interactions(metric)
    if interactions:
        lines.append("| Config | Actual Gain | Sum of Parts | Interaction | Type |")
        lines.append("|--------|------------|-------------|-------------|------|")
        for r in interactions:
            lines.append(
                f"| `{r['config']}` | {r['actual_gain']:+.4f} | "
                f"{r['sum_of_parts']:+.4f} | {r['interaction']:+.4f} | "
                f"**{r['type']}** |"
            )
    else:
        lines.append("No interaction data available yet.")

    # 7. Recommendations
    lines.append("\n## Recommendations")
    if pairs and pairs[0]["delta"] is not None:
        top = [p for p in pairs if p["delta"] is not None and p["delta"] > 0]
        if top:
            lines.append("**Keep these features (positive delta, ranked):**")
            for p in top:
                lines.append(f"1. {p['feature']} ({p['delta']:+.4f})")
        bottom = [p for p in pairs if p["delta"] is not None and p["delta"] < 0]
        if bottom:
            lines.append("\n**Consider removing (negative delta):**")
            for p in bottom:
                lines.append(f"- {p['feature']} ({p['delta']:+.4f})")
    else:
        lines.append("Run ablations first: `make ablation-run`")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metric", default="val_ap",
                        choices=["val_ap", "val_auc", "ss_auc", "ss_ap",
                                 "ema_val_ap", "ema_val_auc"],
                        help="Metric to compare")
    parser.add_argument("--output", default=None, help="Save report to file")
    args = parser.parse_args()

    report = generate_report(args.metric)
    print(report)

    if args.output:
        with open(args.output, "w") as f:
            f.write(report)
        print(f"\nReport saved to {args.output}")


if __name__ == "__main__":
    main()
