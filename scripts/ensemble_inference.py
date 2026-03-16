#!/usr/bin/env python3
"""Ensemble inference with TTA for audio classification.

Loads N fold models, runs inference with optional time-shift TTA,
and averages predictions. For local evaluation on train_soundscapes.
"""

import sys
import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import soundfile as sf
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import TrainConfig
from src.model import build_model
from src.utils import get_label_mapping


def load_fold_models(experiment_prefix, n_folds, device, exp_dir="experiments"):
    """Load N fold models for ensembling."""
    models = []
    for fold in range(n_folds):
        fold_dir = Path(exp_dir) / f"{experiment_prefix}_fold{fold}"
        cfg = TrainConfig.load(fold_dir / "config.json")
        cfg.pretrained = False

        model = build_model(cfg)
        state = torch.load(fold_dir / "best_model.pt", map_location=device,
                           weights_only=True)
        model.load_state_dict(state)
        model = model.to(device)
        model.eval()
        models.append(model)
        print(f"Loaded fold {fold}: {fold_dir / 'best_model.pt'}")

    return models, cfg


def predict_waveforms(models, waveforms, device, batch_size=64):
    """Run ensemble prediction on a batch of waveforms. Returns averaged sigmoid probs."""
    all_preds = []

    for model in models:
        model_preds = []
        for i in range(0, len(waveforms), batch_size):
            batch = waveforms[i:i + batch_size].to(device)
            with torch.no_grad():
                logits = model(batch, apply_mel=True)
                probs = torch.sigmoid(logits).cpu().numpy()
            model_preds.append(probs)
        model_preds = np.concatenate(model_preds, axis=0)
        all_preds.append(model_preds)

    # Average across fold models
    ensemble_preds = np.mean(all_preds, axis=0)
    return ensemble_preds


def predict_with_tta(models, waveforms, device, sr=32000, shift_sec=2.5,
                     batch_size=64):
    """Predict with TTA: original + time-shifted version, averaged.

    2nd place audio dataset 2025 got +0.012 AUC from 2.5s shift TTA alone.
    """
    # Original predictions
    preds_orig = predict_waveforms(models, waveforms, device, batch_size)

    # Time-shifted predictions: shift by shift_sec
    shift_samples = int(shift_sec * sr)
    n_samples = waveforms.shape[1]

    # Circular shift: move samples from end to beginning
    shifted = torch.roll(waveforms, shifts=shift_samples, dims=1)
    preds_shifted = predict_waveforms(models, shifted, device, batch_size)

    # Average original and shifted
    return (preds_orig + preds_shifted) / 2.0


def process_soundscape_file(filepath, models, device, cfg, use_tta=True,
                            batch_size=64):
    """Process one soundscape OGG file → dict of {end_sec: predictions}."""
    sr = cfg.audio.sample_rate
    duration = cfg.audio.duration
    segment_samples = int(sr * duration)

    y, file_sr = sf.read(str(filepath), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    if file_sr != sr:
        import librosa
        y = librosa.resample(y, orig_sr=file_sr, target_sr=sr)

    total_samples = len(y)
    total_duration = total_samples / sr

    # Segment into 5s windows
    waveforms = []
    end_seconds = []
    for start in range(0, total_samples, segment_samples):
        segment = y[start:start + segment_samples]
        if len(segment) < segment_samples:
            segment = np.pad(segment, (0, segment_samples - len(segment)))
        waveforms.append(segment)
        end_sec = min((start + segment_samples) // sr, int(np.ceil(total_duration)))
        end_seconds.append(end_sec)

    waveforms = torch.tensor(np.stack(waveforms), dtype=torch.float32)

    if use_tta:
        preds = predict_with_tta(models, waveforms, device, sr=sr,
                                 batch_size=batch_size)
    else:
        preds = predict_waveforms(models, waveforms, device, batch_size)

    return {end_sec: preds[i] for i, end_sec in enumerate(end_seconds)}


def evaluate_on_soundscapes(models, cfg, device, label2idx, idx2label,
                            use_tta=True, power=1.0):
    """Evaluate ensemble on train_soundscapes with ground truth."""
    ssl = pd.read_csv(Path(cfg.data_dir) / "train_soundscapes_labels.csv")
    ss_dir = Path(cfg.data_dir) / "train_soundscapes"
    sr = cfg.audio.sample_rate
    segment_samples = int(sr * cfg.audio.duration)

    all_preds = []
    all_targets = []

    for _, row in ssl.iterrows():
        # Load segment
        filepath = ss_dir / row.filename
        start_sec = _time_to_sec(row.start)
        end_sec = _time_to_sec(row.end)

        y, file_sr = sf.read(str(filepath),
                             start=int(start_sec * 32000),
                             stop=int(end_sec * 32000),
                             dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        if len(y) > segment_samples:
            y = y[:segment_samples]
        elif len(y) < segment_samples:
            y = np.pad(y, (0, segment_samples - len(y)))

        waveform = torch.tensor(y, dtype=torch.float32).unsqueeze(0)

        if use_tta:
            pred = predict_with_tta(models, waveform, device, sr=sr, batch_size=1)
        else:
            pred = predict_waveforms(models, waveform, device, batch_size=1)

        if power != 1.0:
            pred = pred ** power

        all_preds.append(pred[0])

        # Encode target
        target = np.zeros(cfg.num_classes, dtype=np.float32)
        for lbl in str(row.primary_label).split(";"):
            lbl = lbl.strip()
            if lbl in label2idx:
                target[label2idx[lbl]] = 1.0
        all_targets.append(target)

    all_preds = np.stack(all_preds)
    all_targets = np.stack(all_targets)

    col_mask = all_targets.sum(axis=0) > 0
    n_active = col_mask.sum()

    macro_auc = roc_auc_score(
        all_targets[:, col_mask], all_preds[:, col_mask], average="macro"
    )
    macro_ap = average_precision_score(
        all_targets[:, col_mask], all_preds[:, col_mask], average="macro"
    )

    # Row-wise AUC
    row_aucs = []
    for i in range(len(all_targets)):
        row_pos = all_targets[i].sum()
        if 0 < row_pos < cfg.num_classes:
            try:
                row_aucs.append(roc_auc_score(all_targets[i], all_preds[i]))
            except ValueError:
                pass
    row_macro_auc = np.mean(row_aucs) if row_aucs else 0.0

    print(f"\n=== ENSEMBLE EVALUATION (TTA={'on' if use_tta else 'off'}, power={power}) ===")
    print(f"Models: {len(models)} folds")
    print(f"Segments: {len(all_targets)}, Active species: {n_active}")
    print(f"Column-wise macro AUC:  {macro_auc:.4f}")
    print(f"Column-wise macro AP:   {macro_ap:.4f}")
    print(f"Row-wise macro AUC:     {row_macro_auc:.4f}")

    return {
        "macro_auc": macro_auc,
        "macro_ap": macro_ap,
        "row_macro_auc": row_macro_auc,
        "n_segments": len(all_targets),
        "n_active_species": int(n_active),
        "n_models": len(models),
        "use_tta": use_tta,
        "power": power,
    }


def _time_to_sec(t: str) -> float:
    parts = t.split(":")
    return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])


def main():
    parser = argparse.ArgumentParser(description="Ensemble inference with TTA")
    parser.add_argument("--experiment_prefix", type=str, required=True,
                        help="Prefix for fold experiments (e.g. v2_sed_focal)")
    parser.add_argument("--n_folds", type=int, default=5)
    parser.add_argument("--no_tta", action="store_true")
    parser.add_argument("--power", type=float, default=1.0,
                        help="Post-processing power scaling (< 1 boosts confident preds)")
    parser.add_argument("--batch_size", type=int, default=64)
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    models, cfg = load_fold_models(args.experiment_prefix, args.n_folds,
                                   device)
    label2idx, idx2label = get_label_mapping(cfg.data_dir)

    results = evaluate_on_soundscapes(
        models, cfg, device, label2idx, idx2label,
        use_tta=not args.no_tta,
        power=args.power,
    )

    # Save results
    out_dir = Path("experiments") / f"{args.experiment_prefix}_ensemble"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "ensemble_eval.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {out_dir / 'ensemble_eval.json'}")


if __name__ == "__main__":
    main()
