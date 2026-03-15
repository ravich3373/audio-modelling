"""ML-based Vocal Activity Detection using EMA model weights.

NOTE on sample tracking:
  We track VAD results for a fixed set of representative files across
  training to visualize how the VAD evolves as the model improves.
  See select_vad_samples() and compute_sample_metrics().

The EMA model IS the VAD model — no separate copy needed.
Every N epochs, we temporarily apply EMA weights to a model,
precompute frame-level vocal regions for all training files,
and cache the results for the MosaicDataset.

Detection logic: if ANY class of the SED model fires above threshold
at a given temporal frame, that frame contains a vocalization.
"""

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import soundfile as sf
import librosa

import pandas as pd

from .config import TrainConfig
from .model import build_model


@torch.no_grad()
def extract_frame_activity(model, waveform: np.ndarray, sr: int, duration: float,
                           device: torch.device) -> np.ndarray:
    """Run SED model on waveform, return per-frame max sigmoid probability.

    Batches all 5s segments together for efficient GPU utilization.
    """
    num_samples = int(sr * duration)
    n_segments = max(1, len(waveform) // num_samples)

    # Build batch of all segments at once
    segments = []
    for seg_idx in range(n_segments):
        start = seg_idx * num_samples
        segment = waveform[start:start + num_samples]
        if len(segment) < num_samples:
            segment = np.pad(segment, (0, num_samples - len(segment)))
        segments.append(segment)

    batch = torch.tensor(np.stack(segments), dtype=torch.float32).to(device)

    # Single batched forward pass using the model's actual API
    mel = model.mel_transform(batch)
    spatial = model._get_spatial_features(mel)  # (B, C, H, W)

    # Pool over frequency, get per-time-step activity
    # Take max class probability at each spatial position
    logits = model.head(spatial)  # (B, num_classes) — clip-level, not frame-level

    # For frame-level activity, we need spatial predictions
    # Use global-pooled features → single prediction per segment
    frame_probs = torch.sigmoid(logits)
    frame_activity = frame_probs.max(dim=-1).values  # (B,) — max species prob per segment

    return frame_activity.cpu().numpy().ravel()


@torch.no_grad()
def extract_frame_activity_batch(model, waveforms: list, sr: int, duration: float,
                                 device: torch.device, batch_size: int = 64) -> list:
    """Run VAD on multiple files at once, batching 5s segments across files.

    Much faster than per-file processing: packs segments from multiple files
    into GPU batches.
    """
    num_samples = int(sr * duration)

    # Collect all segments across all files with file index tracking
    all_segments = []
    file_indices = []  # (file_idx, n_segments_for_file)

    for file_idx, wav in enumerate(waveforms):
        n_seg = max(1, len(wav) // num_samples)
        for seg_idx in range(n_seg):
            start = seg_idx * num_samples
            segment = wav[start:start + num_samples]
            if len(segment) < num_samples:
                segment = np.pad(segment, (0, num_samples - len(segment)))
            all_segments.append(segment)
        file_indices.append((file_idx, n_seg))

    if not all_segments:
        return [np.array([0.0]) for _ in waveforms]

    all_segments = torch.tensor(np.stack(all_segments), dtype=torch.float32)

    # Process in GPU batches
    all_activity = []
    for i in range(0, len(all_segments), batch_size):
        batch = all_segments[i:i + batch_size].to(device)
        mel = model.mel_transform(batch)
        spatial = model._get_spatial_features(mel)
        logits = model.head(spatial)
        frame_probs = torch.sigmoid(logits)
        frame_activity = frame_probs.max(dim=-1).values  # (batch,)
        all_activity.append(frame_activity.cpu().numpy())

    all_activity = np.concatenate(all_activity, axis=0)  # (total_segments, T')

    # Split back into per-file activity arrays
    results = []
    offset = 0
    for file_idx, n_seg in file_indices:
        file_activity = all_activity[offset:offset + n_seg].ravel()
        results.append(file_activity)
        offset += n_seg

    return results


def precompute_vad_regions(model, cfg: TrainConfig, filenames: list,
                           audio_dir: str, device: torch.device,
                           threshold: float = 0.3,
                           min_dur_sec: float = 0.1,
                           batch_log: int = 2000,
                           audio_cache=None) -> dict:
    """Precompute VAD regions for all files using the given model.

    When audio_cache is provided, reads waveforms from RAM (fast).
    Otherwise falls back to loading from disk.

    Args:
        model: SED model (with EMA weights applied)
        filenames: list of audio filenames relative to audio_dir
        threshold: sigmoid probability threshold for vocal detection
        min_dur_sec: minimum vocal region duration
        audio_cache: AudioCache instance (optional, for fast access)

    Returns:
        (cache, metrics): cache maps filename -> [(start_sample, end_sample), ...]
    """
    from .dataset import _active_to_regions

    model.eval()
    audio_dir = Path(audio_dir)
    sr = cfg.audio.sample_rate
    duration = cfg.audio.duration
    num_samples = int(sr * duration)

    cache = {}
    t0 = time.time()
    n_total_regions = 0
    total_vocal_sec = 0.0
    total_audio_sec = 0.0

    for i, filename in enumerate(filenames):
        # Load waveform: cache first, disk fallback
        y = None
        if audio_cache is not None:
            y = audio_cache.get(filename)

        if y is None:
            path = audio_dir / filename
            if not path.exists():
                cache[filename] = [(0, num_samples)]
                continue
            y, file_sr = sf.read(str(path), dtype="float32")
            if y.ndim > 1:
                y = y.mean(axis=1)
            if file_sr != sr:
                y = librosa.resample(y, orig_sr=file_sr, target_sr=sr)

        activity = extract_frame_activity(model, y, sr, duration, device)

        active = activity > threshold

        # Convert frame mask to sample regions
        samples_per_frame = max(1, len(y) // len(active)) if len(active) > 0 else 1
        min_dur_frames = max(1, int(min_dur_sec * sr / samples_per_frame))

        regions = _active_to_regions(
            active, hop=samples_per_frame, frame_len=samples_per_frame,
            waveform_len=len(y), sr=sr, min_dur_frames=min_dur_frames,
        )

        cache[filename] = regions

        total_audio_sec += len(y) / sr
        vocal_sec = sum(e - s for s, e in regions) / sr
        total_vocal_sec += vocal_sec
        n_total_regions += len(regions)

        if (i + 1) % batch_log == 0:
            elapsed = time.time() - t0
            print(f"  VAD: {i+1}/{len(filenames)} files, "
                  f"{elapsed:.0f}s, {n_total_regions} regions")

    elapsed = time.time() - t0
    vocal_pct = 100 * total_vocal_sec / total_audio_sec if total_audio_sec > 0 else 0

    metrics = {
        "vad_n_files": len(filenames),
        "vad_n_regions": n_total_regions,
        "vad_regions_per_file": n_total_regions / max(len(filenames), 1),
        "vad_vocal_pct": vocal_pct,
        "vad_total_vocal_sec": total_vocal_sec,
        "vad_precompute_sec": elapsed,
    }

    print(f"VAD done: {len(filenames)} files, {elapsed:.0f}s, "
          f"{vocal_pct:.1f}% vocal, {n_total_regions} regions")

    return cache, metrics


def _worker_precompute(rank: int, device_id: int, file_chunk: list,
                       model_state: dict, cfg_dict: dict,
                       audio_cache, threshold: float, min_dur_sec: float,
                       result_dict, files_per_batch: int = 32):
    """Worker function for multi-GPU parallel VAD precompute.

    Processes files in mini-batches for high GPU utilization.
    """
    import torch
    import torch.nn.functional as F
    from .dataset import _active_to_regions
    from .config import TrainConfig, AudioConfig, AugmentConfig

    device = torch.device(f"cuda:{device_id}")

    cfg = TrainConfig()
    cfg.model_name = cfg_dict["model_name"]
    cfg.num_classes = cfg_dict["num_classes"]
    cfg.use_sed = True
    cfg.pretrained = False
    cfg.audio = AudioConfig(**cfg_dict["audio"])

    model = build_model(cfg).to(device)
    model.load_state_dict(model_state)
    model.eval()

    sr = cfg.audio.sample_rate
    duration = cfg.audio.duration
    num_samples = int(sr * duration)

    # Process in mini-batches of files for GPU efficiency
    done = 0
    for batch_start in range(0, len(file_chunk), files_per_batch):
        batch_files = file_chunk[batch_start:batch_start + files_per_batch]

        # Load waveforms for this mini-batch
        waveforms = []
        valid_files = []
        for filename in batch_files:
            y = audio_cache.get(filename) if audio_cache is not None else None
            if y is not None:
                waveforms.append(y)
                valid_files.append(filename)

        if not waveforms:
            continue

        # Batched GPU inference across all segments of all files
        activities = extract_frame_activity_batch(
            model, waveforms, sr, duration, device, batch_size=64
        )

        # Convert to regions
        for filename, y, activity in zip(valid_files, waveforms, activities):
            active = activity > threshold
            n_active = len(active)
            samples_per_frame = max(1, len(y) // n_active) if n_active > 0 else 1
            min_dur_frames = max(1, int(min_dur_sec * sr / samples_per_frame))
            regions = _active_to_regions(
                active, hop=samples_per_frame, frame_len=samples_per_frame,
                waveform_len=len(y), sr=sr, min_dur_frames=min_dur_frames,
            )
            result_dict[filename] = regions

        done += len(valid_files)
        if done % 2000 < files_per_batch:
            print(f"  VAD GPU {device_id}: {done}/{len(file_chunk)} files")

    del model
    torch.cuda.empty_cache()


def precompute_vad_parallel(ema_state: dict, cfg: TrainConfig, filenames: list,
                            train_gpu: int, audio_cache=None,
                            threshold: float = 0.3,
                            min_dur_sec: float = 0.1) -> tuple:
    """Precompute VAD regions using ALL available GPUs except the training GPU.

    Splits filenames evenly across GPUs, runs in parallel with threading
    (GIL released during CUDA ops), merges results.

    With audio cached in RAM + 3 GPUs: ~5 min for 28K files.
    """
    import threading
    from dataclasses import asdict

    n_gpus = torch.cuda.device_count()
    vad_gpus = [i for i in range(n_gpus) if i != train_gpu]
    if not vad_gpus:
        vad_gpus = [train_gpu]

    n_workers = len(vad_gpus)
    print(f"VAD parallel: {n_workers} GPUs {vad_gpus}, {len(filenames)} files")

    # Split files across workers
    chunks = [[] for _ in range(n_workers)]
    for i, f in enumerate(filenames):
        chunks[i % n_workers].append(f)

    # Shared result dict (regular dict, threads share memory)
    result_dict = {}
    lock = threading.Lock()

    # Thread-safe wrapper
    class ThreadResult:
        def __init__(self):
            self.data = {}
        def __setitem__(self, k, v):
            with lock:
                self.data[k] = v
        def __getitem__(self, k):
            return self.data[k]
        def get(self, k, default=None):
            return self.data.get(k, default)

    shared = ThreadResult()

    cfg_dict = {
        "model_name": cfg.model_name,
        "num_classes": cfg.num_classes,
        "audio": asdict(cfg.audio),
    }

    t0 = time.time()
    threads = []

    for rank, gpu_id in enumerate(vad_gpus):
        t = threading.Thread(
            target=_worker_precompute,
            args=(rank, gpu_id, chunks[rank], ema_state, cfg_dict,
                  audio_cache, threshold, min_dur_sec, shared),
        )
        t.start()
        threads.append(t)

    for t in threads:
        t.join()

    cache = shared.data
    elapsed = time.time() - t0

    # Compute metrics
    n_regions = sum(len(r) for r in cache.values())
    sr = cfg.audio.sample_rate
    total_vocal = sum(sum(e - s for s, e in r) / sr for r in cache.values())
    total_audio = sum(len(audio_cache.get(f)) / sr for f in cache if audio_cache and audio_cache.get(f) is not None)
    vocal_pct = 100 * total_vocal / total_audio if total_audio > 0 else 0

    metrics = {
        "vad_n_files": len(cache),
        "vad_n_regions": n_regions,
        "vad_regions_per_file": n_regions / max(len(cache), 1),
        "vad_vocal_pct": vocal_pct,
        "vad_precompute_sec": elapsed,
    }

    print(f"VAD done: {len(cache)} files, {elapsed:.0f}s, "
          f"{vocal_pct:.1f}% vocal, {n_regions} regions, "
          f"{n_workers} GPUs")

    return cache, metrics


def select_vad_samples(train_df: pd.DataFrame, taxonomy_path: str = "data/taxonomy.csv"):
    """Select representative files for per-sample VAD tracking.

    Picks files covering: common bird, rare bird, mid-frequency bird,
    amphibian, named insect, mammal, reptile.
    Returns list of dicts with 'filename', 'label', 'role', 'scientific_name'.
    """
    tax = pd.read_csv(taxonomy_path)
    counts = train_df.groupby("primary_label").size()

    def _pick(class_name, mode="max", exclude_pattern=None):
        class_labels = tax[tax.class_name == class_name].primary_label
        if exclude_pattern:
            class_labels = class_labels[~class_labels.str.contains(exclude_pattern)]
        valid = counts[counts.index.isin(class_labels)].sort_values()
        if len(valid) == 0:
            return None
        if mode == "max":
            return valid.idxmax()
        elif mode == "min":
            return valid.idxmin()
        elif mode == "mid":
            return valid.index[len(valid) // 2]
        return None

    roles = {
        "bird_common": _pick("Aves", "max"),
        "bird_rare": _pick("Aves", "min"),
        "bird_mid": _pick("Aves", "mid"),
        "amphibian": _pick("Amphibia", "max"),
        "insect": _pick("Insecta", "max", exclude_pattern="son"),
        "mammal": _pick("Mammalia", "max"),
        "reptile": _pick("Reptilia", "max"),
    }

    samples = []
    for role, label in roles.items():
        if label is None:
            continue
        row = train_df[train_df.primary_label == label].iloc[0]
        tax_row = tax[tax.primary_label == label].iloc[0]
        samples.append({
            "filename": row.filename,
            "label": label,
            "role": role,
            "scientific_name": tax_row.scientific_name,
            "n_recordings": int(counts.get(label, 0)),
        })

    return samples


def compute_sample_metrics(cache: dict, samples: list, sr: int = 32000) -> dict:
    """Compute per-sample VAD metrics for the tracked samples.

    Returns dict of wandb-loggable metrics like:
        vad_sample/bird_common_vocal_pct, vad_sample/bird_common_n_regions, etc.
    """
    metrics = {}
    for s in samples:
        filename = s["filename"]
        role = s["role"]
        regions = cache.get(filename, [])

        n_regions = len(regions)
        vocal_samples = sum(e - s_ for s_, e in regions)
        total_samples = max(sum(e for _, e in regions), 1)  # approximate
        vocal_sec = vocal_samples / sr
        # Get total duration from regions (approximate)
        if regions:
            total_sec = max(e for _, e in regions) / sr
        else:
            total_sec = 0.0
        vocal_pct = 100 * vocal_sec / total_sec if total_sec > 0 else 0.0

        metrics[f"vad_sample/{role}_n_regions"] = n_regions
        metrics[f"vad_sample/{role}_vocal_sec"] = vocal_sec
        metrics[f"vad_sample/{role}_vocal_pct"] = vocal_pct

    return metrics


@torch.no_grad()
def compute_sample_predictions(model, samples: list, label2idx: dict,
                               audio_dir: str, cfg: TrainConfig,
                               device: torch.device) -> dict:
    """Run model on sample files and log prediction scores.

    For each sample, logs:
      - pred_sample/{role}_correct: sigmoid probability for the true class
      - pred_sample/{role}_max_other: highest sigmoid for any wrong class
      - pred_sample/{role}_rank: rank of true class among all 234

    This tracks whether the model is learning each class over training.
    """
    model.eval()
    audio_dir = Path(audio_dir)
    sr = cfg.audio.sample_rate
    num_samples = int(sr * cfg.audio.duration)
    metrics = {}

    for s in samples:
        path = audio_dir / s["filename"]
        if not path.exists():
            continue

        y, file_sr = sf.read(str(path), dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        if file_sr != sr:
            y = librosa.resample(y, orig_sr=file_sr, target_sr=sr)

        # Take first 5s
        if len(y) > num_samples:
            y = y[:num_samples]
        elif len(y) < num_samples:
            y = np.pad(y, (0, num_samples - len(y)))

        x = torch.tensor(y, dtype=torch.float32).unsqueeze(0).to(device)
        logits = model(x, apply_mel=True)
        probs = torch.sigmoid(logits).squeeze(0).cpu().numpy()

        role = s["role"]
        label = s["label"]

        if label in label2idx:
            true_idx = label2idx[label]
            true_prob = float(probs[true_idx])

            # Max probability for any other class
            other_probs = np.delete(probs, true_idx)
            max_other = float(other_probs.max())

            # Rank of true class (1 = highest)
            rank = int((probs >= true_prob).sum())

            metrics[f"pred_sample/{role}_correct"] = true_prob
            metrics[f"pred_sample/{role}_max_other"] = max_other
            metrics[f"pred_sample/{role}_rank"] = rank

    return metrics
