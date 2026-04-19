#!/usr/bin/env python3
"""Offline analysis of a training run from saved epoch artifacts.

Usage:
    python scripts/analyze_run.py --experiment ablation_baseline
    python scripts/analyze_run.py --experiment ablation_baseline --output reports/baseline/

Reads from: experiments_hdd/{experiment}/epochs/epoch_NNN/
Produces: plots, tables, and a summary report.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils import get_label_mapping


def load_epoch_data(exp_dir: str):
    """Load all epoch artifacts into a structured dict."""
    exp_dir = Path(exp_dir)
    epoch_dirs = sorted((exp_dir / "epochs").glob("epoch_*"))

    data = {"epochs": [], "metrics": [], "val_preds": [], "val_targets": [],
            "ss_preds": [], "ss_targets": [], "train_losses": [],
            "gradient_norms": []}

    for d in epoch_dirs:
        epoch = int(d.name.split("_")[1])
        data["epochs"].append(epoch)

        # Metrics
        metrics_path = d / "metrics.json"
        if metrics_path.exists():
            with open(metrics_path) as f:
                data["metrics"].append(json.load(f))
        else:
            data["metrics"].append({})

        # Val predictions
        vp = d / "val_preds.npz"
        if vp.exists():
            npz = np.load(vp)
            data["val_preds"].append(npz["preds"])
            data["val_targets"].append(npz["targets"])
        else:
            data["val_preds"].append(None)
            data["val_targets"].append(None)

        # Soundscape predictions
        sp = d / "ss_preds.npz"
        if sp.exists():
            npz = np.load(sp)
            data["ss_preds"].append(npz["preds"])
            data["ss_targets"].append(npz["targets"])
        else:
            data["ss_preds"].append(None)
            data["ss_targets"].append(None)

        # Train losses
        tl = d / "train_losses.npy"
        if tl.exists():
            data["train_losses"].append(np.load(tl))
        else:
            data["train_losses"].append(None)

        # Gradient norms
        gn = d / "gradient_norms.json"
        if gn.exists():
            with open(gn) as f:
                data["gradient_norms"].append(json.load(f))
        else:
            data["gradient_norms"].append(None)

    return data


# ============================================================
# 2.1 Training Dynamics
# ============================================================

def plot_loss_curves(data, output_dir):
    """Plot training and validation loss over epochs."""
    epochs = data["epochs"]
    train_loss = [m.get("train_loss") for m in data["metrics"]]
    val_loss = [m.get("val_loss") for m in data["metrics"]]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(epochs, train_loss, label="Train", marker="o", markersize=3)
    ax.plot(epochs, val_loss, label="Val", marker="o", markersize=3)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Loss Curves")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.savefig(output_dir / "loss_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_gradient_norms(data, output_dir):
    """Heatmap of gradient norms per layer per epoch."""
    norms_list = [g for g in data["gradient_norms"] if g is not None]
    if not norms_list:
        return

    # Get all layer names
    all_layers = sorted(norms_list[0].keys())
    # Filter to major layers only (skip individual weight/bias)
    major_layers = [l for l in all_layers if ".weight" in l and "bn" not in l.lower()]
    if len(major_layers) > 30:
        major_layers = major_layers[::len(major_layers) // 30]

    matrix = np.zeros((len(major_layers), len(norms_list)))
    for j, norms in enumerate(norms_list):
        for i, layer in enumerate(major_layers):
            matrix[i, j] = norms.get(layer, 0)

    fig, ax = plt.subplots(figsize=(12, max(6, len(major_layers) * 0.3)))
    im = ax.imshow(matrix, aspect="auto", cmap="viridis")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Layer")
    ax.set_yticks(range(len(major_layers)))
    ax.set_yticklabels([l.replace(".weight", "") for l in major_layers], fontsize=6)
    ax.set_title("Gradient Norms per Layer")
    plt.colorbar(im, ax=ax)
    fig.savefig(output_dir / "gradient_norms.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_metrics_overview(data, output_dir):
    """Plot AUC, AP, lr, EMA decay over epochs."""
    epochs = data["epochs"]
    metrics = data["metrics"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # AUC
    ax = axes[0, 0]
    ax.plot(epochs, [m.get("val_auc", 0) for m in metrics], label="Val AUC", marker="o", markersize=3)
    ema_auc = [m.get("ema_val_auc") for m in metrics]
    if any(v is not None for v in ema_auc):
        ax.plot(epochs, [v or 0 for v in ema_auc], label="EMA Val AUC", marker="s", markersize=3)
    ss_auc = [m.get("ss_auc") for m in metrics]
    if any(v is not None for v in ss_auc):
        valid = [(e, v) for e, v in zip(epochs, ss_auc) if v is not None]
        if valid:
            ax.plot(*zip(*valid), label="SS AUC", marker="^", markersize=5)
    ax.set_title("AUC")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # AP
    ax = axes[0, 1]
    ax.plot(epochs, [m.get("val_ap", 0) for m in metrics], label="Val AP", marker="o", markersize=3)
    ema_ap = [m.get("ema_val_ap") for m in metrics]
    if any(v is not None for v in ema_ap):
        ax.plot(epochs, [v or 0 for v in ema_ap], label="EMA Val AP", marker="s", markersize=3)
    ax.set_title("Average Precision")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # LR
    ax = axes[1, 0]
    ax.plot(epochs, [m.get("lr", 0) for m in metrics], marker="o", markersize=3)
    ax.set_title("Learning Rate")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)

    # EMA decay
    ax = axes[1, 1]
    ema_decay = [m.get("ema_decay") for m in metrics]
    if any(v is not None for v in ema_decay):
        ax.plot(epochs, [v or 0 for v in ema_decay], marker="o", markersize=3)
    ax.set_title("EMA Decay")
    ax.grid(True, alpha=0.3)

    fig.suptitle("Training Overview", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_dir / "metrics_overview.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# 2.2 Per-Class Performance
# ============================================================

def compute_per_class_auc(data, label2idx, idx2label, output_dir):
    """Per-class AUC heatmap and learning curves."""
    n_classes = len(label2idx)
    epochs_with_preds = [(i, e) for i, e in enumerate(data["epochs"])
                         if data["val_preds"][i] is not None]
    if not epochs_with_preds:
        return

    auc_matrix = np.full((n_classes, len(epochs_with_preds)), np.nan)

    for col, (idx, epoch) in enumerate(epochs_with_preds):
        preds = data["val_preds"][idx]
        targets = data["val_targets"][idx]
        for c in range(n_classes):
            if targets[:, c].sum() > 0 and targets[:, c].sum() < len(targets):
                try:
                    auc_matrix[c, col] = roc_auc_score(targets[:, c], preds[:, c])
                except ValueError:
                    pass

    # Heatmap
    fig, ax = plt.subplots(figsize=(12, 20))
    # Sort by last epoch AUC
    last_auc = auc_matrix[:, -1]
    sort_idx = np.argsort(np.nan_to_num(last_auc, nan=0))
    sorted_matrix = auc_matrix[sort_idx]
    sorted_labels = [idx2label.get(i, str(i)) for i in sort_idx]

    im = ax.imshow(sorted_matrix, aspect="auto", cmap="RdYlGn", vmin=0.5, vmax=1.0)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Species")
    ax.set_xticks(range(len(epochs_with_preds)))
    ax.set_xticklabels([e for _, e in epochs_with_preds])
    ax.set_title("Per-Class AUC Over Training")
    plt.colorbar(im, ax=ax)
    fig.savefig(output_dir / "per_class_auc_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Worst/best 10 learning curves
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    epoch_list = [e for _, e in epochs_with_preds]

    # Worst 10
    ax = axes[0]
    for i in sort_idx[:10]:
        aucs = auc_matrix[i]
        label_name = idx2label.get(i, str(i))
        ax.plot(epoch_list, aucs, label=label_name, marker="o", markersize=3)
    ax.set_title("Worst 10 Species (by final AUC)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("AUC")
    ax.legend(fontsize=6)
    ax.grid(True, alpha=0.3)

    # Best 10
    ax = axes[1]
    for i in sort_idx[-10:]:
        aucs = auc_matrix[i]
        label_name = idx2label.get(i, str(i))
        ax.plot(epoch_list, aucs, label=label_name, marker="o", markersize=3)
    ax.set_title("Best 10 Species")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("AUC")
    ax.legend(fontsize=6)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_dir / "per_class_auc_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    return auc_matrix, sort_idx


# ============================================================
# 2.3 Error Analysis
# ============================================================

def find_confused_pairs(data, idx2label, output_dir):
    """Find most confused species pairs from val predictions."""
    # Use last epoch
    last_idx = -1
    while data["val_preds"][last_idx] is None and abs(last_idx) < len(data["epochs"]):
        last_idx -= 1

    preds = data["val_preds"][last_idx]
    targets = data["val_targets"][last_idx]
    if preds is None:
        return

    n_classes = preds.shape[1]
    confusion = np.zeros((n_classes, n_classes))

    # For each sample, if true class is i, accumulate predicted probs in row i
    for sample_idx in range(len(preds)):
        true_classes = np.where(targets[sample_idx] > 0.5)[0]
        for tc in true_classes:
            confusion[tc] += preds[sample_idx]

    # Normalize rows
    row_sums = confusion.sum(axis=1, keepdims=True)
    confusion = confusion / (row_sums + 1e-8)

    # Remove diagonal
    np.fill_diagonal(confusion, 0)

    # Find top confused pairs
    pairs = []
    for i in range(n_classes):
        for j in range(n_classes):
            if confusion[i, j] > 0.1:
                pairs.append((idx2label.get(i, str(i)), idx2label.get(j, str(j)),
                              float(confusion[i, j])))
    pairs.sort(key=lambda x: x[2], reverse=True)

    # Save table
    if pairs:
        df = pd.DataFrame(pairs[:50], columns=["True", "Predicted", "Confusion"])
        df.to_csv(output_dir / "confused_pairs.csv", index=False)

    # Plot top 30 species confusion submatrix
    active = np.where(row_sums.flatten() > 0)[0]
    if len(active) > 5:
        top_confused = active[np.argsort(confusion[active].max(axis=1))[-30:]]
        sub = confusion[np.ix_(top_confused, top_confused)]
        labels = [idx2label.get(i, str(i)) for i in top_confused]

        fig, ax = plt.subplots(figsize=(12, 10))
        im = ax.imshow(sub, cmap="Reds", vmin=0, vmax=0.5)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=90, fontsize=6)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=6)
        ax.set_title("Most Confused Species Pairs")
        plt.colorbar(im, ax=ax)
        fig.savefig(output_dir / "confusion_matrix.png", dpi=150, bbox_inches="tight")
        plt.close(fig)


def find_persistent_errors(data, output_dir):
    """Find val samples that are wrong across most epochs."""
    epochs_with_preds = [(i, e) for i, e in enumerate(data["epochs"])
                         if data["val_preds"][i] is not None]
    if len(epochs_with_preds) < 3:
        return

    n_samples = data["val_preds"][epochs_with_preds[0][0]].shape[0]
    error_counts = np.zeros(n_samples)

    for idx, epoch in epochs_with_preds:
        preds = data["val_preds"][idx]
        targets = data["val_targets"][idx]
        # Sample is "wrong" if max predicted class != any true class
        pred_classes = set(np.where(preds > 0.5)[1]) if preds.ndim > 1 else set()
        for s in range(n_samples):
            true_classes = set(np.where(targets[s] > 0.5)[0])
            pred_classes_s = set(np.where(preds[s] > 0.5)[0])
            if not true_classes.intersection(pred_classes_s) and true_classes:
                error_counts[s] += 1

    error_rate = error_counts / len(epochs_with_preds)
    persistent = np.where(error_rate > 0.8)[0]

    np.save(output_dir / "persistent_error_indices.npy", persistent)
    print(f"  Persistent errors (>80% wrong): {len(persistent)} / {n_samples} samples")


# ============================================================
# 2.4 Calibration
# ============================================================

def plot_calibration(data, output_dir):
    """Reliability diagram and confidence histogram."""
    last_idx = -1
    while data["val_preds"][last_idx] is None and abs(last_idx) < len(data["epochs"]):
        last_idx -= 1
    preds = data["val_preds"][last_idx]
    targets = data["val_targets"][last_idx]
    if preds is None:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Reliability diagram
    ax = axes[0]
    n_bins = 10
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_accs = []
    bin_confs = []
    bin_counts = []

    flat_preds = preds.flatten()
    flat_targets = targets.flatten()

    for i in range(n_bins):
        mask = (flat_preds >= bin_edges[i]) & (flat_preds < bin_edges[i + 1])
        if mask.sum() > 0:
            bin_accs.append(flat_targets[mask].mean())
            bin_confs.append(flat_preds[mask].mean())
            bin_counts.append(mask.sum())
        else:
            bin_accs.append(0)
            bin_confs.append((bin_edges[i] + bin_edges[i + 1]) / 2)
            bin_counts.append(0)

    ax.bar(bin_confs, bin_accs, width=0.08, alpha=0.7, label="Actual")
    ax.plot([0, 1], [0, 1], "k--", label="Perfect")
    ax.set_xlabel("Predicted Probability")
    ax.set_ylabel("Actual Frequency")
    ax.set_title("Reliability Diagram")
    ax.legend()

    # ECE
    total = sum(bin_counts)
    ece = sum(c * abs(a - f) for a, f, c in zip(bin_accs, bin_confs, bin_counts)) / max(total, 1)
    ax.text(0.05, 0.9, f"ECE = {ece:.4f}", transform=ax.transAxes)

    # Confidence histogram
    ax = axes[1]
    correct_mask = flat_targets > 0.5
    ax.hist(flat_preds[correct_mask], bins=50, alpha=0.6, label="Positive", density=True)
    ax.hist(flat_preds[~correct_mask], bins=50, alpha=0.6, label="Negative", density=True)
    ax.set_xlabel("Predicted Probability")
    ax.set_ylabel("Density")
    ax.set_title("Confidence Distribution")
    ax.legend()

    fig.tight_layout()
    fig.savefig(output_dir / "calibration.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# 2.5 Domain Gap
# ============================================================

def plot_domain_gap(data, idx2label, output_dir):
    """Compare val audio AUC vs soundscape AUC per species."""
    # Find last epoch with both val and ss predictions
    for i in range(len(data["epochs"]) - 1, -1, -1):
        if data["val_preds"][i] is not None and data["ss_preds"][i] is not None:
            break
    else:
        return

    val_preds = data["val_preds"][i]
    val_targets = data["val_targets"][i]
    ss_preds = data["ss_preds"][i]
    ss_targets = data["ss_targets"][i]

    n_classes = val_preds.shape[1]
    val_aucs = []
    ss_aucs = []
    labels = []

    for c in range(n_classes):
        v_auc, s_auc = np.nan, np.nan
        if val_targets[:, c].sum() > 0 and val_targets[:, c].sum() < len(val_targets):
            try:
                v_auc = roc_auc_score(val_targets[:, c], val_preds[:, c])
            except ValueError:
                pass
        if ss_targets[:, c].sum() > 0 and ss_targets[:, c].sum() < len(ss_targets):
            try:
                s_auc = roc_auc_score(ss_targets[:, c], ss_preds[:, c])
            except ValueError:
                pass
        if not (np.isnan(v_auc) and np.isnan(s_auc)):
            val_aucs.append(v_auc)
            ss_aucs.append(s_auc)
            labels.append(idx2label.get(c, str(c)))

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(val_aucs, ss_aucs, alpha=0.5, s=20)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="No gap")
    ax.set_xlabel("Val Audio AUC")
    ax.set_ylabel("Soundscape AUC")
    ax.set_title("Domain Gap: Audio vs Soundscape per Species")
    ax.legend()
    ax.set_xlim(0.4, 1.05)
    ax.set_ylim(0.4, 1.05)
    ax.grid(True, alpha=0.3)

    # Annotate biggest gaps
    gaps = [(abs(v - s), l, v, s) for v, s, l in zip(val_aucs, ss_aucs, labels)
            if not np.isnan(v) and not np.isnan(s)]
    gaps.sort(reverse=True)
    for _, label, v, s in gaps[:5]:
        ax.annotate(label, (v, s), fontsize=7)

    fig.savefig(output_dir / "domain_gap.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# 2.6 Train Loss by Source
# ============================================================

def plot_loss_by_source(data, output_dir):
    """Plot training loss broken down by data source."""
    source_map = {0: "train_audio", 1: "mosaic", 2: "soundscape"}

    epoch_losses = {}
    for epoch_idx, epoch in enumerate(data["epochs"]):
        d = Path(data["_exp_dir"]) / "epochs" / f"epoch_{epoch:03d}"
        losses_path = d / "train_losses.npy"
        preds_path = d / "train_preds.npz"

        if not losses_path.exists():
            continue

        losses = np.load(losses_path)

        # Try to load sources from train_preds
        sources = None
        if preds_path.exists():
            npz = np.load(preds_path)
            if "sources" in npz:
                sources = npz["sources"]

        if sources is not None and len(sources) == len(losses):
            for sid, sname in source_map.items():
                mask = sources == sid
                if mask.sum() > 0:
                    if sname not in epoch_losses:
                        epoch_losses[sname] = {"epochs": [], "losses": []}
                    epoch_losses[sname]["epochs"].append(epoch)
                    epoch_losses[sname]["losses"].append(float(losses[mask].mean()))
        else:
            if "all" not in epoch_losses:
                epoch_losses["all"] = {"epochs": [], "losses": []}
            epoch_losses["all"]["epochs"].append(epoch)
            epoch_losses["all"]["losses"].append(float(losses.mean()))

    if not epoch_losses:
        return

    fig, ax = plt.subplots(figsize=(10, 5))
    for source, vals in epoch_losses.items():
        ax.plot(vals["epochs"], vals["losses"], label=source, marker="o", markersize=3)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean Loss")
    ax.set_title("Training Loss by Data Source")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.savefig(output_dir / "loss_by_source.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# Summary
# ============================================================

def generate_summary(data, output_dir):
    """Generate a markdown summary."""
    metrics = data["metrics"]
    lines = [f"# Analysis Report: {data.get('_exp_name', 'unknown')}\n"]

    if metrics:
        last = metrics[-1]
        lines.append("## Final Epoch Metrics\n")
        for k, v in sorted(last.items()):
            if isinstance(v, float):
                lines.append(f"- **{k}**: {v:.4f}")
            else:
                lines.append(f"- **{k}**: {v}")

    lines.append("\n## Plots Generated\n")
    for f in sorted(output_dir.glob("*.png")):
        lines.append(f"- ![{f.stem}]({f.name})")

    lines.append("\n## CSV Tables\n")
    for f in sorted(output_dir.glob("*.csv")):
        lines.append(f"- [{f.name}]({f.name})")

    with open(output_dir / "summary.md", "w") as f:
        f.write("\n".join(lines))


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True,
                        help="Experiment name (folder under experiments_hdd/)")
    parser.add_argument("--exp_dir", default="experiments_hdd",
                        help="Base experiments directory")
    parser.add_argument("--output", default=None,
                        help="Output directory (default: reports/{experiment}/)")
    args = parser.parse_args()

    exp_path = Path(args.exp_dir) / args.experiment
    if not exp_path.exists():
        print(f"ERROR: {exp_path} not found")
        sys.exit(1)

    output_dir = Path(args.output) if args.output else Path("reports") / args.experiment
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Analyzing: {exp_path}")
    print(f"Output: {output_dir}")

    # Load data
    data = load_epoch_data(exp_path)
    data["_exp_dir"] = str(exp_path)
    data["_exp_name"] = args.experiment

    if not data["epochs"]:
        print("No epoch data found")
        sys.exit(1)

    print(f"Found {len(data['epochs'])} epochs")

    # Label mapping
    label2idx, idx2label = get_label_mapping("data")

    # Run analyses
    print("Generating plots...")

    print("  Loss curves")
    plot_loss_curves(data, output_dir)

    print("  Metrics overview")
    plot_metrics_overview(data, output_dir)

    print("  Gradient norms")
    plot_gradient_norms(data, output_dir)

    print("  Per-class AUC")
    compute_per_class_auc(data, label2idx, idx2label, output_dir)

    print("  Confused pairs")
    find_confused_pairs(data, idx2label, output_dir)

    print("  Persistent errors")
    find_persistent_errors(data, output_dir)

    print("  Calibration")
    plot_calibration(data, output_dir)

    print("  Domain gap")
    plot_domain_gap(data, idx2label, output_dir)

    print("  Loss by source")
    plot_loss_by_source(data, output_dir)

    print("  Summary")
    generate_summary(data, output_dir)

    print(f"\nDone! Reports at: {output_dir}")


if __name__ == "__main__":
    main()
