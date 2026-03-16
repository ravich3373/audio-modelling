#!/usr/bin/env python3
"""Evaluate trained model on train_soundscapes with ground truth labels."""

import sys
import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    average_precision_score, roc_auc_score, classification_report
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import TrainConfig
from src.dataset import SoundscapeDataset
from src.model import build_model
from src.utils import get_label_mapping


@torch.no_grad()
def run_eval(cfg, model_path, data_dir="data"):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Label mapping
    label2idx, idx2label = get_label_mapping(data_dir)

    # Load soundscape labels
    ssl = pd.read_csv(Path(data_dir) / "train_soundscapes_labels.csv")
    print(f"Soundscape segments: {len(ssl)}, files: {ssl.filename.nunique()}")

    # Dataset
    ds = SoundscapeDataset(
        ssl, cfg, label2idx,
        audio_dir=str(Path(data_dir) / "train_soundscapes"),
    )
    loader = DataLoader(
        ds, batch_size=cfg.batch_size * 2, shuffle=False,
        num_workers=16, pin_memory=True,
    )

    # Load model
    cfg.pretrained = False
    model = build_model(cfg)
    state = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model = model.to(device)
    model.eval()

    # Inference
    all_preds = []
    all_targets = []

    for waveform, target in loader:
        waveform = waveform.to(device, non_blocking=True)
        logits = model(waveform, apply_mel=True)
        preds = torch.sigmoid(logits).cpu().numpy()
        all_preds.append(preds)
        all_targets.append(target.numpy())

    all_preds = np.concatenate(all_preds, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)

    print(f"\nPredictions shape: {all_preds.shape}")
    print(f"Targets shape: {all_targets.shape}")
    print(f"Positive labels per segment: {all_targets.sum(axis=1).mean():.1f} avg")

    # Overall metrics (only classes with positive samples)
    col_mask = all_targets.sum(axis=0) > 0
    n_active = col_mask.sum()
    print(f"Species with positive labels in soundscapes: {n_active}/{cfg.num_classes}")

    if n_active > 0:
        macro_auc = roc_auc_score(
            all_targets[:, col_mask], all_preds[:, col_mask], average="macro"
        )
        macro_ap = average_precision_score(
            all_targets[:, col_mask], all_preds[:, col_mask], average="macro"
        )
        # Row-wise macro AUC (closer to project metric)
        row_aucs = []
        for i in range(len(all_targets)):
            row_pos = all_targets[i].sum()
            if 0 < row_pos < cfg.num_classes:
                try:
                    row_aucs.append(roc_auc_score(all_targets[i], all_preds[i]))
                except ValueError:
                    pass
        row_macro_auc = np.mean(row_aucs) if row_aucs else 0.0

        print(f"\n=== SOUNDSCAPE EVALUATION ===")
        print(f"Column-wise macro AUC:  {macro_auc:.4f}")
        print(f"Column-wise macro AP:   {macro_ap:.4f}")
        print(f"Row-wise macro AUC:     {row_macro_auc:.4f} ({len(row_aucs)} rows)")

        # Per-class breakdown for active species
        print(f"\n--- Per-class AUC (top 20 and bottom 10) ---")
        per_class_auc = {}
        for j in range(cfg.num_classes):
            if all_targets[:, j].sum() > 0 and all_targets[:, j].sum() < len(all_targets):
                try:
                    auc = roc_auc_score(all_targets[:, j], all_preds[:, j])
                    per_class_auc[idx2label[j]] = auc
                except ValueError:
                    pass

        sorted_auc = sorted(per_class_auc.items(), key=lambda x: x[1], reverse=True)
        print("Top 20:")
        for name, auc in sorted_auc[:20]:
            print(f"  {name:20s}: {auc:.4f}")
        print("Bottom 10:")
        for name, auc in sorted_auc[-10:]:
            print(f"  {name:20s}: {auc:.4f}")

        # Save results
        results = {
            "macro_auc": macro_auc,
            "macro_ap": macro_ap,
            "row_macro_auc": row_macro_auc,
            "per_class_auc": per_class_auc,
            "n_segments": len(all_targets),
            "n_active_species": int(n_active),
        }
        return results

    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", type=str, required=True,
                        help="Experiment name (folder under experiments/)")
    parser.add_argument("--model", type=str, default="best_model.pt",
                        help="Model filename (best_model.pt or last_model.pt)")
    args = parser.parse_args()

    exp_dir = Path("experiments") / args.experiment
    cfg = TrainConfig.load(exp_dir / "config.json")
    model_path = exp_dir / args.model

    print(f"Evaluating: {model_path}")
    results = run_eval(cfg, model_path)

    if results:
        out_path = exp_dir / "soundscape_eval.json"
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
