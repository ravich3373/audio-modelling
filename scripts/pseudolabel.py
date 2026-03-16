#!/usr/bin/env python3
"""Pseudolabel generation for audio classification.

Uses ensemble + TTA to predict on unlabeled soundscape files,
then creates pseudolabel CSV for re-training.

All top-5 audio dataset 2025 solutions used pseudolabeling as their
biggest single technique.
"""

import sys
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import TrainConfig
from src.utils import get_label_mapping
from scripts.ensemble_inference import load_fold_models, predict_with_tta, predict_waveforms


def generate_pseudolabels(models, cfg, device, label2idx, idx2label,
                          soundscape_dir, use_tta=True, threshold=0.5,
                          max_labels_per_segment=5, batch_size=64):
    """Generate pseudolabels for all soundscape files in a directory.

    Args:
        threshold: minimum probability to accept a pseudolabel
        max_labels_per_segment: maximum number of species per 5s segment
    """
    sr = cfg.audio.sample_rate
    segment_samples = int(sr * cfg.audio.duration)
    soundscape_dir = Path(soundscape_dir)

    ogg_files = sorted(soundscape_dir.glob("*.ogg"))
    print(f"Found {len(ogg_files)} soundscape files in {soundscape_dir}")

    rows = []
    total_segments = 0
    total_labeled = 0

    for file_idx, filepath in enumerate(ogg_files):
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
        segment_times = []
        for start_sample in range(0, total_samples, segment_samples):
            segment = y[start_sample:start_sample + segment_samples]
            if len(segment) < segment_samples:
                segment = np.pad(segment, (0, segment_samples - len(segment)))
            waveforms.append(segment)

            start_sec = start_sample / sr
            end_sec = min((start_sample + segment_samples) / sr, total_duration)
            segment_times.append((start_sec, end_sec))

        waveforms = torch.tensor(np.stack(waveforms), dtype=torch.float32)

        # Predict
        if use_tta:
            preds = predict_with_tta(models, waveforms, device, sr=sr,
                                     batch_size=batch_size)
        else:
            preds = predict_waveforms(models, waveforms, device, batch_size)

        # Create pseudolabels
        for seg_idx, (start_sec, end_sec) in enumerate(segment_times):
            total_segments += 1
            probs = preds[seg_idx]

            # Get labels above threshold, limited to max_labels_per_segment
            top_indices = np.argsort(probs)[::-1]
            labels = []
            for idx in top_indices[:max_labels_per_segment]:
                if probs[idx] >= threshold:
                    labels.append(idx2label[idx])

            if labels:
                total_labeled += 1
                start_str = _sec_to_time(start_sec)
                end_str = _sec_to_time(end_sec)
                rows.append({
                    "filename": filepath.name,
                    "start": start_str,
                    "end": end_str,
                    "primary_label": ";".join(labels),
                })

        if (file_idx + 1) % 100 == 0:
            print(f"  Processed {file_idx + 1}/{len(ogg_files)} files, "
                  f"{total_labeled}/{total_segments} segments labeled")

    df = pd.DataFrame(rows)
    print(f"\nPseudolabeling complete:")
    print(f"  Files: {len(ogg_files)}")
    print(f"  Total segments: {total_segments}")
    print(f"  Labeled segments: {total_labeled} ({100*total_labeled/max(total_segments,1):.1f}%)")
    if len(df) > 0:
        avg_labels = df["primary_label"].apply(lambda x: len(x.split(";"))).mean()
        print(f"  Avg labels/segment: {avg_labels:.1f}")

    return df


def _sec_to_time(seconds: float) -> str:
    """Convert seconds to HH:MM:SS format."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:01d}:{m:02d}:{s:02d}"


def main():
    parser = argparse.ArgumentParser(description="Generate pseudolabels")
    parser.add_argument("--experiment_prefix", type=str, required=True,
                        help="Prefix for fold experiments (e.g. v2_sed_focal)")
    parser.add_argument("--n_folds", type=int, default=5)
    parser.add_argument("--soundscape_dir", type=str,
                        default="data/train_soundscapes",
                        help="Directory with unlabeled soundscape OGG files")
    parser.add_argument("--output", type=str, default="data/pseudolabels.csv")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Min probability to accept pseudolabel")
    parser.add_argument("--max_labels", type=int, default=5,
                        help="Max labels per segment")
    parser.add_argument("--no_tta", action="store_true")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--round", type=int, default=1,
                        help="Pseudolabeling round number (for tracking)")
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    models, cfg = load_fold_models(args.experiment_prefix, args.n_folds, device)
    label2idx, idx2label = get_label_mapping(cfg.data_dir)

    print(f"\n=== Pseudolabeling Round {args.round} ===")
    print(f"Threshold: {args.threshold}, Max labels: {args.max_labels}")
    print(f"TTA: {'on' if not args.no_tta else 'off'}")

    df = generate_pseudolabels(
        models, cfg, device, label2idx, idx2label,
        soundscape_dir=args.soundscape_dir,
        use_tta=not args.no_tta,
        threshold=args.threshold,
        max_labels_per_segment=args.max_labels,
        batch_size=args.batch_size,
    )

    # Save
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"\nPseudolabels saved to {output_path} ({len(df)} rows)")


if __name__ == "__main__":
    main()
