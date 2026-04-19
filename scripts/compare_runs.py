#!/usr/bin/env python3
"""Compare two experiments side-by-side for ablation analysis.

Usage:
    python scripts/compare_runs.py --exp_a ablation_baseline --exp_b ablation_r1_bce
    python scripts/compare_runs.py --exp_a ablation_baseline --exp_b ablation_r1_bce --metric ss_auc
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils import get_label_mapping
from scripts.analyze_run import load_epoch_data


def compare_metrics(data_a, data_b, name_a, name_b, output_dir):
    """Compare training curves between two experiments."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    for data, name, color in [(data_a, name_a, "C0"), (data_b, name_b, "C1")]:
        epochs = data["epochs"]
        metrics = data["metrics"]

        axes[0, 0].plot(epochs, [m.get("val_auc", 0) for m in metrics],
                        label=name, color=color, marker="o", markersize=3)
        axes[0, 1].plot(epochs, [m.get("val_ap", 0) for m in metrics],
                        label=name, color=color, marker="o", markersize=3)
        axes[1, 0].plot(epochs, [m.get("train_loss", 0) for m in metrics],
                        label=name, color=color, marker="o", markersize=3)
        axes[1, 1].plot(epochs, [m.get("val_loss", 0) for m in metrics],
                        label=name, color=color, marker="o", markersize=3)

    for ax, title in zip(axes.flat, ["Val AUC", "Val AP", "Train Loss", "Val Loss"]):
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_xlabel("Epoch")

    fig.suptitle(f"Comparison: {name_a} vs {name_b}", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_dir / "metric_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def compare_per_class_auc(data_a, data_b, name_a, name_b, idx2label, output_dir):
    """Scatter plot: per-class AUC of A vs B."""
    # Get last epoch predictions for both
    def get_last_preds(data):
        for i in range(len(data["epochs"]) - 1, -1, -1):
            if data["val_preds"][i] is not None:
                return data["val_preds"][i], data["val_targets"][i]
        return None, None

    preds_a, targets_a = get_last_preds(data_a)
    preds_b, targets_b = get_last_preds(data_b)

    if preds_a is None or preds_b is None:
        return

    n_classes = preds_a.shape[1]
    aucs_a, aucs_b, labels = [], [], []

    for c in range(n_classes):
        auc_a = auc_b = np.nan
        if targets_a[:, c].sum() > 0 and targets_a[:, c].sum() < len(targets_a):
            try:
                auc_a = roc_auc_score(targets_a[:, c], preds_a[:, c])
            except ValueError:
                pass
        if targets_b[:, c].sum() > 0 and targets_b[:, c].sum() < len(targets_b):
            try:
                auc_b = roc_auc_score(targets_b[:, c], preds_b[:, c])
            except ValueError:
                pass

        if not np.isnan(auc_a) and not np.isnan(auc_b):
            aucs_a.append(auc_a)
            aucs_b.append(auc_b)
            labels.append(idx2label.get(c, str(c)))

    aucs_a = np.array(aucs_a)
    aucs_b = np.array(aucs_b)
    deltas = aucs_b - aucs_a

    # Scatter plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    ax = axes[0]
    colors = ["green" if d > 0.01 else "red" if d < -0.01 else "gray" for d in deltas]
    ax.scatter(aucs_a, aucs_b, c=colors, alpha=0.6, s=20)
    ax.plot([0.5, 1], [0.5, 1], "k--", alpha=0.5)
    ax.set_xlabel(f"{name_a} AUC")
    ax.set_ylabel(f"{name_b} AUC")
    ax.set_title(f"Per-Class AUC: {name_a} vs {name_b}")
    improved = (deltas > 0.01).sum()
    degraded = (deltas < -0.01).sum()
    ax.text(0.05, 0.95, f"Improved: {improved}\nDegraded: {degraded}\nMean Δ: {deltas.mean():+.4f}",
            transform=ax.transAxes, va="top", fontsize=9,
            bbox=dict(boxstyle="round", facecolor="wheat"))

    # Top improved / degraded
    sort_idx = np.argsort(deltas)
    for i in sort_idx[:3]:  # worst degraded
        ax.annotate(labels[i], (aucs_a[i], aucs_b[i]), fontsize=6, color="red")
    for i in sort_idx[-3:]:  # most improved
        ax.annotate(labels[i], (aucs_a[i], aucs_b[i]), fontsize=6, color="green")

    # Delta histogram
    ax = axes[1]
    ax.hist(deltas, bins=30, edgecolor="black", alpha=0.7)
    ax.axvline(0, color="k", linestyle="--")
    ax.axvline(deltas.mean(), color="r", linestyle="--", label=f"Mean: {deltas.mean():+.4f}")
    ax.set_xlabel(f"AUC Delta ({name_b} - {name_a})")
    ax.set_ylabel("Count")
    ax.set_title("Per-Class AUC Change Distribution")
    ax.legend()

    fig.tight_layout()
    fig.savefig(output_dir / "per_class_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Save table
    df = pd.DataFrame({
        "species": labels,
        f"auc_{name_a}": aucs_a,
        f"auc_{name_b}": aucs_b,
        "delta": deltas,
    }).sort_values("delta")
    df.to_csv(output_dir / "per_class_delta.csv", index=False)


def generate_comparison_summary(data_a, data_b, name_a, name_b, output_dir):
    """Generate markdown comparison summary."""
    m_a = data_a["metrics"][-1] if data_a["metrics"] else {}
    m_b = data_b["metrics"][-1] if data_b["metrics"] else {}

    lines = [f"# Comparison: {name_a} vs {name_b}\n"]
    lines.append("| Metric | {} | {} | Delta |".format(name_a, name_b))
    lines.append("|--------|------|------|-------|")

    for key in ["val_auc", "val_ap", "train_loss", "val_loss", "ss_auc", "ss_ap",
                "ema_val_auc", "ema_val_ap"]:
        va = m_a.get(key)
        vb = m_b.get(key)
        if va is not None and vb is not None:
            delta = vb - va
            winner = "B" if delta > 0 and "loss" not in key else ("A" if delta < 0 and "loss" not in key else "")
            if "loss" in key:
                winner = "B" if delta < 0 else "A" if delta > 0 else ""
            lines.append(f"| {key} | {va:.4f} | {vb:.4f} | {delta:+.4f} {'**' + winner + '**' if winner else ''} |")
        elif va is not None:
            lines.append(f"| {key} | {va:.4f} | N/A | |")
        elif vb is not None:
            lines.append(f"| {key} | N/A | {vb:.4f} | |")

    lines.append("\n## Plots")
    for f in sorted(output_dir.glob("*.png")):
        lines.append(f"![{f.stem}]({f.name})")

    with open(output_dir / "comparison.md", "w") as f:
        f.write("\n".join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_a", required=True, help="Experiment A (baseline)")
    parser.add_argument("--exp_b", required=True, help="Experiment B (variant)")
    parser.add_argument("--exp_dir", default="experiments_hdd")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    path_a = Path(args.exp_dir) / args.exp_a
    path_b = Path(args.exp_dir) / args.exp_b

    for p, n in [(path_a, args.exp_a), (path_b, args.exp_b)]:
        if not p.exists():
            print(f"ERROR: {p} not found")
            sys.exit(1)

    output_dir = Path(args.output) if args.output else Path("reports") / f"compare_{args.exp_a}_vs_{args.exp_b}"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Comparing: {args.exp_a} vs {args.exp_b}")
    print(f"Output: {output_dir}")

    data_a = load_epoch_data(path_a)
    data_b = load_epoch_data(path_b)
    data_a["_exp_dir"] = str(path_a)
    data_b["_exp_dir"] = str(path_b)

    label2idx, idx2label = get_label_mapping("data")

    print("  Metric comparison")
    compare_metrics(data_a, data_b, args.exp_a, args.exp_b, output_dir)

    print("  Per-class AUC comparison")
    compare_per_class_auc(data_a, data_b, args.exp_a, args.exp_b, idx2label, output_dir)

    print("  Summary")
    generate_comparison_summary(data_a, data_b, args.exp_a, args.exp_b, output_dir)

    print(f"\nDone! Report at: {output_dir}")


if __name__ == "__main__":
    main()
