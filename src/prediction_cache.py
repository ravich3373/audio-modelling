"""Per-class, per-frame prediction cache using EMA model.

Replaces binary VAD with rich per-species temporal predictions.
Used to:
1. Select 5s crops from regions where the target species is active
2. Assign per-crop labels based on what's actually in the crop
3. Guide mosaic augmentation — only mix where species are present

Precomputed at epoch start on GPU, consumed by DataLoader workers on CPU.

Cache format:
    filename → {
        "preds": np.ndarray (n_5s_segments, T_frames_per_segment, 234),
        "segment_preds": np.ndarray (n_5s_segments, 234),  # max-pooled per segment
    }
"""

import time
import threading
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import soundfile as sf
import librosa

from .config import TrainConfig


@torch.no_grad()
def _predict_full_file(model, waveform: np.ndarray, sr: int, duration: float,
                       device: torch.device, batch_size: int = 32):
    """Run model on an entire audio file in 5s segments.

    Returns:
        segment_preds: (n_segments, 234) — max-pooled sigmoid per 5s segment
        frame_preds: (n_segments, T_frames, 234) — per-frame sigmoid (for SED models)
    """
    num_samples = int(sr * duration)
    n_segments = max(1, len(waveform) // num_samples)

    # Build all segments
    segments = []
    for i in range(n_segments):
        start = i * num_samples
        seg = waveform[start:start + num_samples]
        if len(seg) < num_samples:
            seg = np.pad(seg, (0, num_samples - len(seg)))
        segments.append(seg)

    segments_tensor = torch.tensor(np.stack(segments), dtype=torch.float32)

    # Batch inference
    all_preds = []
    for i in range(0, len(segments_tensor), batch_size):
        batch = segments_tensor[i:i + batch_size].to(device)
        logits = model(batch, apply_mel=True)
        probs = torch.sigmoid(logits).cpu().numpy()
        all_preds.append(probs)

    # (n_segments, 234) — per-segment predictions
    segment_preds = np.concatenate(all_preds, axis=0)
    return segment_preds


def precompute_predictions(model, filenames: list, audio_dir: str,
                           cfg: TrainConfig, device: torch.device,
                           audio_cache=None, n_workers_gpu: int = 1,
                           batch_log: int = 2000) -> dict:
    """Precompute per-segment predictions for all files using the model.

    Args:
        model: SED model with EMA weights applied (eval mode)
        filenames: list of audio filenames
        audio_dir: path to audio directory
        cfg: training config
        device: GPU device
        audio_cache: AudioCache for fast waveform access

    Returns:
        dict: filename → np.ndarray (n_segments, 234) of sigmoid predictions
    """
    model.eval()
    audio_dir = Path(audio_dir)
    sr = cfg.audio.sample_rate
    duration = cfg.audio.duration

    cache = {}
    t0 = time.time()

    for i, filename in enumerate(filenames):
        # Load waveform
        y = None
        if audio_cache is not None:
            y = audio_cache.get(filename)

        if y is None:
            path = audio_dir / filename
            if not path.exists():
                continue
            y, file_sr = sf.read(str(path), dtype="float32")
            if y.ndim > 1:
                y = y.mean(axis=1)
            if file_sr != sr:
                y = librosa.resample(y, orig_sr=file_sr, target_sr=sr)

        segment_preds = _predict_full_file(model, y, sr, duration, device)
        cache[filename] = segment_preds

        if (i + 1) % batch_log == 0:
            elapsed = time.time() - t0
            print(f"  PredCache: {i+1}/{len(filenames)} files, {elapsed:.0f}s")

    elapsed = time.time() - t0
    print(f"PredCache: {len(cache)} files, {elapsed:.0f}s")
    return cache


def select_crop_by_species(pred_cache: dict, filename: str, species_idx: int,
                           sr: int, duration: float, threshold: float = 0.3,
                           full_length: int = None):
    """Select a 5s crop from a file where the target species is most likely present.

    Args:
        pred_cache: filename → (n_segments, 234) predictions
        filename: audio filename
        species_idx: index of target species in the 234-class vector
        sr: sample rate
        duration: crop duration in seconds
        threshold: minimum probability to consider species present
        full_length: total length of the audio file in samples

    Returns:
        (crop_start_sample, crop_labels):
            crop_start_sample: starting sample index for the 5s crop
            crop_labels: (234,) array — species detected by EMA in this segment
    """
    num_samples = int(sr * duration)

    if filename not in pred_cache:
        # No predictions — fall back to random crop, use file-level label
        return None, None

    preds = pred_cache[filename]  # (n_segments, 234)

    # Find segments where target species is above threshold
    species_probs = preds[:, species_idx]
    active_segments = np.where(species_probs >= threshold)[0]

    if len(active_segments) > 0:
        # Pick random segment where species is active
        seg_idx = np.random.choice(active_segments)
    else:
        # Species not confidently detected anywhere — pick highest prob segment
        seg_idx = int(np.argmax(species_probs))

    crop_start = seg_idx * num_samples

    # Labels for this crop = what the EMA model detects in this segment
    crop_labels = preds[seg_idx]  # (234,) soft predictions

    return crop_start, crop_labels


def get_crop_hard_labels(soft_preds: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Convert soft EMA predictions to hard multi-hot labels for a crop.

    Args:
        soft_preds: (234,) sigmoid predictions from EMA model
        threshold: probability threshold for positive label

    Returns:
        (234,) binary multi-hot label
    """
    return (soft_preds >= threshold).astype(np.float32)
