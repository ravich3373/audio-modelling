"""Dataset classes for audio classification.

Datasets return raw waveform tensors. Mel spectrogram computation
is done on GPU inside the model for maximum throughput.
"""

import numpy as np
import pandas as pd
import torch
import soundfile as sf
import librosa
from pathlib import Path
from torch.utils.data import Dataset, ConcatDataset, WeightedRandomSampler

from .config import TrainConfig, AugmentConfig
from .augmentations import WaveformAugment


class AudioWindowDataset(Dataset):
    """Dataset for individual bird call recordings (train_audio).

    Returns a uniform format for GPU-side processing:
      sources: (N_max, num_samples) — waveforms (N=1 for single, rest zero-padded)
      labels:  (N_max, num_classes) — per-source file-level labels
      n_sources: int — number of real sources (1 for this dataset)
      meta: dict
    """

    N_MAX = 4  # matches mosaic max sources — uniform batch shape

    def __init__(self, df: pd.DataFrame, cfg: TrainConfig, label2idx: dict,
                 is_train: bool = True, audio_cache=None):
        self.df = df.reset_index(drop=True)
        self.cfg = cfg
        self.label2idx = label2idx
        self.is_train = is_train
        self.audio_dir = Path(cfg.data_dir) / "train_audio"
        self.sr = cfg.audio.sample_rate
        self.num_samples = int(self.sr * cfg.audio.duration)
        self.augment = WaveformAugment(cfg.augment) if is_train else None
        self.audio_cache = audio_cache
        self.N_MAX = cfg.augment.mosaic_max_sources
        self.vad_crop_prob = cfg.augment.vad_crop_prob
        self.vocal_method = cfg.augment.mosaic_vocal_detector
        self.vocal_kwargs = dict(cfg.augment.mosaic_vocal_detector_kwargs)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        primary_label = str(row.primary_label)

        meta = {
            "source": "train_audio",
            "n_sources": 1,
            "components": [{
                "filename": row.filename,
                "primary_label": primary_label,
            }],
            "idx": int(idx),
        }

        y = self._load_full_audio(row.filename)

        # VAD-guided crop (vad_crop_prob) or pure random (1 - vad_crop_prob)
        if self.is_train and np.random.random() < self.vad_crop_prob:
            waveform, crop_start = self._vad_crop(y)
            meta["components"][0]["crop_method"] = "vad"
        else:
            waveform, crop_start = self._crop_or_pad(y)
            meta["components"][0]["crop_method"] = "random"

        meta["components"][0]["crop_start"] = crop_start

        if self.augment is not None:
            waveform = self.augment(waveform, meta=meta["components"][0])

        # Pack into uniform (N_MAX, num_samples) format
        sources = np.zeros((self.N_MAX, self.num_samples), dtype=np.float32)
        sources[0] = waveform

        labels = torch.zeros(self.N_MAX, self.cfg.num_classes)
        if primary_label in self.label2idx:
            labels[0, self.label2idx[primary_label]] = 1.0

        return torch.from_numpy(sources), labels, meta

    def _load_full_audio(self, filename: str) -> np.ndarray:
        if self.audio_cache is not None:
            cached = self.audio_cache.get(filename)
            if cached is not None:
                return cached

        path = self.audio_dir / filename
        y, sr = sf.read(str(path), dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        if sr != self.sr:
            y = librosa.resample(y, orig_sr=sr, target_sr=self.sr)
        return y

    def _vad_crop(self, y: np.ndarray):
        """Crop from a vocal region detected by signal-processing VAD.

        Falls back to random crop if no vocal regions found.
        """
        if len(y) <= self.num_samples:
            pad = self.num_samples - len(y)
            return np.pad(y, (0, pad), mode="constant"), 0

        regions = detect_vocal_regions(y, sr=self.sr,
                                        method=self.vocal_method,
                                        **self.vocal_kwargs)
        if regions:
            # Pick a random vocal region
            start_s, end_s = regions[np.random.randint(0, len(regions))]
            # Center a 5s crop on this region
            region_center = (start_s + end_s) // 2
            crop_start = max(0, region_center - self.num_samples // 2)
            crop_start = min(crop_start, len(y) - self.num_samples)
            return y[crop_start:crop_start + self.num_samples], int(crop_start)

        # Fallback: random crop
        start = np.random.randint(0, len(y) - self.num_samples)
        return y[start:start + self.num_samples], int(start)

    def _crop_or_pad(self, y: np.ndarray):
        """Random crop or pad. Returns (waveform, crop_start)."""
        if len(y) > self.num_samples:
            if self.is_train:
                start = np.random.randint(0, len(y) - self.num_samples)
            else:
                start = 0
            return y[start:start + self.num_samples], int(start)
        else:
            pad = self.num_samples - len(y)
            return np.pad(y, (0, pad), mode="constant"), 0


class SoundscapeDataset(Dataset):
    """Dataset for labeled soundscape audio segments.

    Returns the same (N_MAX, num_samples) format as AudioWindowDataset.
    """

    def __init__(self, df: pd.DataFrame, cfg: TrainConfig, label2idx: dict,
                 audio_dir: str, is_train: bool = False):
        self.df = df.reset_index(drop=True)
        self.cfg = cfg
        self.label2idx = label2idx
        self.audio_dir = Path(audio_dir)
        self.sr = cfg.audio.sample_rate
        self.num_samples = int(self.sr * cfg.audio.duration)
        self.augment = WaveformAugment(cfg.augment) if is_train else None
        self.N_MAX = cfg.augment.mosaic_max_sources

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        meta = {
            "source": "soundscape",
            "n_sources": 1,
            "components": [{
                "filename": row.filename,
                "start": row.start,
                "end": row.end,
                "primary_label": str(row.primary_label),
            }],
            "idx": int(idx),
        }

        waveform = self._load_segment(row.filename, row.start, row.end)

        if self.augment is not None:
            waveform = self.augment(waveform, meta=meta["components"][0])

        # Pack into uniform format
        sources = np.zeros((self.N_MAX, self.num_samples), dtype=np.float32)
        sources[0] = waveform

        labels = torch.zeros(self.N_MAX, self.cfg.num_classes)
        for lbl in str(row.primary_label).split(";"):
            lbl = lbl.strip()
            if lbl in self.label2idx:
                labels[0, self.label2idx[lbl]] = 1.0

        return torch.from_numpy(sources), labels, meta

    def _load_segment(self, filename, start, end) -> np.ndarray:
        path = self.audio_dir / filename
        start_sec = self._time_to_sec(start)
        end_sec = self._time_to_sec(end)

        y, sr = sf.read(str(path), start=int(start_sec * self.sr),
                        stop=int(end_sec * self.sr), dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)

        if sr != self.sr:
            y = librosa.resample(y, orig_sr=sr, target_sr=self.sr)

        if len(y) > self.num_samples:
            y = y[:self.num_samples]
        elif len(y) < self.num_samples:
            y = np.pad(y, (0, self.num_samples - len(y)), mode="constant")

        return y

    @staticmethod
    def _time_to_sec(t: str) -> float:
        parts = t.split(":")
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])

    def _encode_label(self, primary_label) -> torch.Tensor:
        label = torch.zeros(self.cfg.num_classes, dtype=torch.float32)
        for lbl in str(primary_label).split(";"):
            lbl = lbl.strip()
            if lbl in self.label2idx:
                label[self.label2idx[lbl]] = 1.0
        return label


# ============================================================
# Vocal Activity Detection — pluggable detector system
# ============================================================
# Add new detectors by:
#   1. Implement a function: (waveform, sr, **kwargs) -> list[(start, end)]
#   2. Register it: VOCAL_DETECTORS["my_method"] = my_function
#   3. Use it: mosaic_vocal_detector: "my_method" in config
# ============================================================

def _active_to_regions(active: np.ndarray, hop: int, frame_len: int,
                       waveform_len: int, sr: int,
                       min_dur_frames: int = 3, merge_gap_sec: float = 0.1) -> list:
    """Convert a boolean frame-level activity mask to sample-level regions.

    Shared post-processing for all detectors: filter short blips, merge nearby regions.
    """
    regions = []
    in_region = False
    start_frame = 0

    for i in range(len(active)):
        if active[i] and not in_region:
            start_frame = i
            in_region = True
        elif not active[i] and in_region:
            if i - start_frame >= min_dur_frames:
                regions.append((start_frame * hop, min(i * hop + frame_len, waveform_len)))
            in_region = False

    if in_region and len(active) - start_frame >= min_dur_frames:
        regions.append((start_frame * hop, waveform_len))

    # Merge close regions
    merge_gap = int(merge_gap_sec * sr)
    merged = []
    for start, end in regions:
        if merged and start - merged[-1][1] < merge_gap:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))

    return merged if merged else [(0, waveform_len)]


def _detect_energy(waveform: np.ndarray, sr: int = 32000, *,
                   threshold_db: float = -20.0,
                   frame_len: int = 1024, hop: int = 512) -> list:
    """Detect vocal regions via frame-level RMS energy relative to peak."""
    n_frames = 1 + (len(waveform) - frame_len) // hop
    if n_frames <= 0:
        return [(0, len(waveform))]

    energies = np.zeros(n_frames)
    for i in range(n_frames):
        s = i * hop
        energies[i] = np.sqrt(np.mean(waveform[s:s + frame_len] ** 2) + 1e-10)

    peak = energies.max()
    if peak < 1e-8:
        return []

    energy_db = 20 * np.log10(energies / peak + 1e-10)
    active = energy_db > threshold_db
    return _active_to_regions(active, hop, frame_len, len(waveform), sr)


def _detect_spectral_flux(waveform: np.ndarray, sr: int = 32000, *,
                          threshold_db: float = -20.0,
                          n_fft: int = 1024, hop: int = 512) -> list:
    """Detect vocal regions via spectral flux (rate of spectral change).

    Better than energy for separating vocalizations from constant noise
    (e.g., wind, rain) since vocalizations have rapid spectral changes.
    """
    # STFT magnitude
    n_frames = 1 + (len(waveform) - n_fft) // hop
    if n_frames <= 1:
        return [(0, len(waveform))]

    window = np.hanning(n_fft)
    mags = np.zeros((n_frames, n_fft // 2 + 1))
    for i in range(n_frames):
        s = i * hop
        frame = waveform[s:s + n_fft] * window
        mags[i] = np.abs(np.fft.rfft(frame))

    # Spectral flux: L2 norm of positive magnitude differences between frames
    flux = np.zeros(n_frames)
    for i in range(1, n_frames):
        diff = mags[i] - mags[i - 1]
        diff[diff < 0] = 0  # only positive changes (onsets)
        flux[i] = np.sqrt(np.sum(diff ** 2) + 1e-10)

    peak = flux.max()
    if peak < 1e-8:
        return []

    flux_db = 20 * np.log10(flux / peak + 1e-10)
    active = flux_db > threshold_db
    return _active_to_regions(active, hop, n_fft, len(waveform), sr)


def _detect_pcen(waveform: np.ndarray, sr: int = 32000, *,
                 threshold: float = 0.5,
                 n_fft: int = 1024, hop: int = 512,
                 n_mels: int = 64) -> list:
    """Detect vocal regions using PCEN (Per-Channel Energy Normalization).

    PCEN is robust to varying noise floors and recording gain — commonly
    used in bioacoustics for exactly this reason (Lostanlen et al., 2019).
    """
    # Mel spectrogram (power)
    mel_basis = librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=n_mels)
    n_frames = 1 + (len(waveform) - n_fft) // hop
    if n_frames <= 0:
        return [(0, len(waveform))]

    window = np.hanning(n_fft)
    mel_power = np.zeros((n_mels, n_frames))
    for i in range(n_frames):
        s = i * hop
        frame = waveform[s:s + n_fft] * window
        spec = np.abs(np.fft.rfft(frame)) ** 2
        mel_power[:, i] = mel_basis @ spec

    # PCEN: adaptive gain control
    # Simplified PCEN: smooth, normalize, compress
    eps = 1e-6
    smooth_coef = 0.025
    smoothed = np.zeros_like(mel_power)
    smoothed[:, 0] = mel_power[:, 0]
    for i in range(1, n_frames):
        smoothed[:, i] = (1 - smooth_coef) * smoothed[:, i - 1] + smooth_coef * mel_power[:, i]

    pcen = (mel_power / (smoothed + eps) ** 0.8 + eps) ** 0.25 - eps ** 0.25

    # Activity: mean PCEN across frequency bands per frame
    activity = pcen.mean(axis=0)
    active = activity > threshold
    return _active_to_regions(active, hop, n_fft, len(waveform), sr)


# Registry of vocal detectors
VOCAL_DETECTORS = {
    "energy": _detect_energy,
    "spectral_flux": _detect_spectral_flux,
    "pcen": _detect_pcen,
}


def detect_vocal_regions(waveform: np.ndarray, sr: int = 32000,
                         method: str = "energy", **kwargs) -> list:
    """Detect vocal regions using the specified method.

    Args:
        method: one of "energy", "spectral_flux", "pcen"
        **kwargs: passed to the detector (e.g., threshold_db=-20.0)

    Returns:
        list of (start_sample, end_sample) tuples
    """
    if method not in VOCAL_DETECTORS:
        raise ValueError(f"Unknown vocal detector '{method}'. "
                         f"Available: {list(VOCAL_DETECTORS.keys())}")
    return VOCAL_DETECTORS[method](waveform, sr, **kwargs)


def extract_vocal(waveform: np.ndarray, sr: int = 32000,
                  method: str = "energy", **kwargs) -> np.ndarray:
    """Extract vocal-only portion from a waveform.

    Returns the concatenated vocal regions. If no vocal detected,
    returns the full waveform (fallback).
    """
    regions = detect_vocal_regions(waveform, sr=sr, method=method, **kwargs)
    if not regions:
        return waveform

    parts = [waveform[s:e] for s, e in regions]
    return np.concatenate(parts)


class MosaicDataset(Dataset):
    """Creates synthetic multi-species soundscapes (Perch 2.0 GeneralizedMixup).

    For each sample:
    1. Beta-binomial selects number of sources (1 to max_sources)
    2. Each source: load, random crop, per-source augmentation (normalize gain)
    3. Dirichlet weights for mixing proportions
    4. Mix with gain normalization: sum(w_i * x_i) / sqrt(sum(w_i^2))
    5. Labels via OR (union) of all source labels

    Differences from simple mosaic:
    - Per-source gain normalization (peak → random [0.15, 0.25]) BEFORE mixing
    - Dirichlet-weighted mixing (not equal mixing)
    - Gain-preserving normalization (sqrt of sum of squared weights)
    - Beta-binomial distribution for number of sources
    """

    def __init__(self, df: pd.DataFrame, cfg: TrainConfig, label2idx: dict,
                 audio_cache=None, vad_cache: dict = None):
        self.df = df.reset_index(drop=True)
        self.cfg = cfg
        self.label2idx = label2idx
        self.audio_dir = Path(cfg.data_dir) / "train_audio"
        self.sr = cfg.audio.sample_rate
        self.num_samples = int(self.sr * cfg.audio.duration)
        self.augment = WaveformAugment(cfg.augment)
        self.audio_cache = audio_cache

        # Group files by species
        self.species_indices = {}
        for idx, row in self.df.iterrows():
            label = str(row.primary_label)
            if label not in self.species_indices:
                self.species_indices[label] = []
            self.species_indices[label].append(idx)
        self.species_list = list(self.species_indices.keys())

        # Perch 2.0 mixing parameters
        from scipy import stats
        self.max_sources = cfg.augment.mosaic_max_sources
        self._num_sources_dist = stats.betabinom(
            self.max_sources - 1,
            cfg.augment.mosaic_beta_binomial_alpha,
            cfg.augment.mosaic_beta_binomial_beta,
        )
        self.dirichlet_concentration = cfg.augment.mosaic_dirichlet_concentration
        self.vocal_method = cfg.augment.mosaic_vocal_detector
        self.vocal_kwargs = dict(cfg.augment.mosaic_vocal_detector_kwargs)

        # VAD cache (signal-processing)
        self.vad_cache = vad_cache

        # Mosaic size as fraction of train_audio
        self._size = max(1, int(len(self.df) * cfg.augment.mosaic_ratio))

    def __len__(self):
        return self._size

    def __getitem__(self, idx):
        """Returns unmixed individual sources for GPU-side mixing.

        Returns:
            sources: (N_MAX, num_samples) — individual waveforms, zero-padded
            labels:  (N_MAX, num_classes) — per-source file-level labels
            meta: dict with n_sources, components, etc.
        """
        # 1. Beta-binomial: how many sources
        n_sources = int(self._num_sources_dist.rvs()) + 1
        n_sources = min(n_sources, len(self.species_list))

        chosen_species = np.random.choice(
            self.species_list, size=n_sources, replace=False
        )

        meta = {
            "source": "mosaic",
            "idx": int(idx),
            "n_sources": n_sources,
            "components": [],
        }

        sources = np.zeros((self.max_sources, self.num_samples), dtype=np.float32)
        labels = torch.zeros(self.max_sources, self.cfg.num_classes)

        vad_crop_prob = getattr(self.cfg.augment, "vad_crop_prob", 0.7)

        # 2. Load each source: VAD/random crop + per-source augmentation
        for i, species in enumerate(chosen_species):
            file_idx = np.random.choice(self.species_indices[species])
            row = self.df.iloc[file_idx]
            species_class_idx = self.label2idx.get(species, -1)

            comp_meta = {
                "species": species,
                "filename": row.filename,
                "file_idx": int(file_idx),
            }

            waveform = self._load_full_audio(row.filename)

            # VAD-guided or random crop
            if np.random.random() < vad_crop_prob and len(waveform) > self.num_samples:
                waveform, crop_start = self._vad_crop(waveform, filename=row.filename)
                comp_meta["crop_method"] = "vad"
            elif len(waveform) > self.num_samples:
                crop_start = np.random.randint(0, len(waveform) - self.num_samples)
                waveform = waveform[crop_start:crop_start + self.num_samples]
                comp_meta["crop_method"] = "random"
            else:
                waveform = np.pad(waveform, (0, self.num_samples - len(waveform)))
                crop_start = 0
                comp_meta["crop_method"] = "pad"

            comp_meta["crop_start"] = int(crop_start)

            # Per-source waveform augmentation (noise, gain normalization)
            waveform = self.augment(waveform, meta=comp_meta)

            sources[i] = waveform
            if species_class_idx >= 0:
                labels[i, species_class_idx] = 1.0

            meta["components"].append(comp_meta)

        # No mixing here — GPU does it after teacher evaluation
        return torch.from_numpy(sources), labels, meta

    def _vad_crop(self, y: np.ndarray, filename: str = None):
        """Crop from a vocal region. Falls back to random.

        Uses vad_cache if available (precomputed regions), otherwise computes on-the-fly.
        """
        # Try cache first
        if filename and self.vad_cache is not None and filename in self.vad_cache:
            regions = self.vad_cache[filename]
        else:
            regions = detect_vocal_regions(y, sr=self.sr,
                                            method=self.vocal_method,
                                            **self.vocal_kwargs)
        if regions:
            start_s, end_s = regions[np.random.randint(0, len(regions))]
            region_center = (start_s + end_s) // 2
            crop_start = max(0, region_center - self.num_samples // 2)
            crop_start = min(crop_start, len(y) - self.num_samples)
            return y[crop_start:crop_start + self.num_samples], int(crop_start)

        start = np.random.randint(0, len(y) - self.num_samples)
        return y[start:start + self.num_samples], int(start)

    def _load_full_audio(self, filename: str) -> np.ndarray:
        if self.audio_cache is not None:
            cached = self.audio_cache.get(filename)
            if cached is not None:
                return cached  # no copy needed — we only read, never mutate

        path = self.audio_dir / filename
        y, sr = sf.read(str(path), dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        if sr != self.sr:
            y = librosa.resample(y, orig_sr=sr, target_sr=self.sr)
        return y


class UnlabeledSoundscapeDataset(Dataset):
    """Unlabeled soundscape files — teacher provides all supervision.

    Each 60s soundscape is split into random 5s crops.
    Labels are all zeros — the online teacher assigns soft labels on GPU.

    Returns the same (N_MAX, num_samples) format as AudioWindowDataset.
    """

    def __init__(self, audio_dir: str, cfg: TrainConfig, label2idx: dict,
                 exclude_files: set = None):
        """
        Args:
            audio_dir: path to train_soundscapes/
            exclude_files: filenames to skip (e.g., labeled soundscapes)
        """
        self.audio_dir = Path(audio_dir)
        self.sr = cfg.audio.sample_rate
        self.num_samples = int(self.sr * cfg.audio.duration)
        self.num_classes = cfg.num_classes
        self.N_MAX = cfg.augment.mosaic_max_sources

        # Find all unlabeled soundscape files
        all_files = sorted(self.audio_dir.glob("*.ogg"))
        if exclude_files:
            self.files = [f for f in all_files if f.name not in exclude_files]
        else:
            self.files = all_files

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        filepath = self.files[idx]

        y, sr = sf.read(str(filepath), dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        if sr != self.sr:
            y = librosa.resample(y, orig_sr=sr, target_sr=self.sr)

        # Random 5s crop from the 60s file
        if len(y) > self.num_samples:
            start = np.random.randint(0, len(y) - self.num_samples)
            waveform = y[start:start + self.num_samples]
        else:
            waveform = np.pad(y, (0, self.num_samples - len(y)))
            start = 0

        # Pack into uniform (N_MAX, num_samples) format
        sources = np.zeros((self.N_MAX, self.num_samples), dtype=np.float32)
        sources[0] = waveform

        # Zero labels — teacher provides supervision
        labels = torch.zeros(self.N_MAX, self.num_classes)

        meta = {
            "source": "unlabeled_soundscape",
            "n_sources": 1,
            "components": [{
                "filename": filepath.name,
                "crop_start": int(start),
            }],
            "idx": int(idx),
        }

        return torch.from_numpy(sources), labels, meta


def collate_with_meta(batch):
    """Custom collate for uniform (sources, labels, meta) format.

    sources: (B, N_MAX, num_samples) — individual source waveforms
    labels:  (B, N_MAX, num_classes) — per-source file-level labels
    metas:   list of B metadata dicts
    """
    sources = torch.stack([b[0] for b in batch])
    labels = torch.stack([b[1] for b in batch])
    metas = [b[2] for b in batch]
    return sources, labels, metas


def build_species_weights(df: pd.DataFrame, label2idx: dict) -> np.ndarray:
    """Compute sqrt-based sampling weights for class rebalancing.

    Rare species get sampled more: weight_i = (count_i / total)^(-0.5)
    """
    counts = df["primary_label"].astype(str).value_counts()
    total = len(df)
    weights = np.ones(len(df), dtype=np.float64)

    for idx in range(len(df)):
        label = str(df.iloc[idx]["primary_label"])
        count = counts.get(label, 1)
        weights[idx] = (count / total) ** (-0.5)

    # Normalize so weights sum to len(df)
    weights = weights / weights.sum() * len(df)
    return weights


def build_sampler(df: pd.DataFrame, label2idx: dict, num_samples: int = None):
    """Build WeightedRandomSampler with sqrt-based class weights."""
    weights = build_species_weights(df, label2idx)
    if num_samples is None:
        num_samples = len(df)
    return WeightedRandomSampler(
        weights=weights,
        num_samples=num_samples,
        replacement=True,
    )


def build_train_dataset(cfg: TrainConfig, trn_df: pd.DataFrame, label2idx: dict,
                        pseudolabel_path: str = None, audio_cache=None):
    """Build training dataset, optionally combining train_audio + soundscapes + pseudolabels + mosaic."""
    train_ds = AudioWindowDataset(trn_df, cfg, label2idx, is_train=True,
                                audio_cache=audio_cache)

    datasets = [train_ds]
    sizes = [f"{len(trn_df)} train_audio"]

    # Mosaic: synthetic multi-species soundscapes from train_audio
    if cfg.augment.mosaic_prob > 0:
        mosaic_ds = MosaicDataset(trn_df, cfg, label2idx, audio_cache=audio_cache)
        datasets.append(mosaic_ds)
        sizes.append(f"{len(mosaic_ds)} mosaic")

    if cfg.use_soundscapes:
        # Use train split to keep val soundscapes held out
        ssl_path = Path(cfg.data_dir) / "soundscape_train.csv"
        if not ssl_path.exists():
            ssl_path = Path(cfg.data_dir) / "train_soundscapes_labels.csv"
        if ssl_path.exists():
            ssl = pd.read_csv(ssl_path).drop_duplicates()
            # Repeat soundscape data to upsample it
            n_repeats = max(1, int(cfg.soundscape_weight))
            ssl_repeated = pd.concat([ssl] * n_repeats, ignore_index=True)

            ss_ds = SoundscapeDataset(
                ssl_repeated, cfg, label2idx,
                audio_dir=str(Path(cfg.data_dir) / "train_soundscapes"),
                is_train=True,
            )
            datasets.append(ss_ds)
            sizes.append(f"{len(ssl_repeated)} soundscape segments")

    # Unlabeled soundscapes — teacher provides supervision
    if cfg.use_unlabeled_soundscapes:
        ss_dir = str(Path(cfg.data_dir) / "train_soundscapes")
        # Exclude labeled files from unlabeled set
        labeled_files = set()
        for csv_name in ["soundscape_train.csv", "soundscape_val.csv"]:
            csv_path = Path(cfg.data_dir) / csv_name
            if csv_path.exists():
                labeled_files.update(pd.read_csv(csv_path)["filename"].unique())

        unlabeled_ds = UnlabeledSoundscapeDataset(
            ss_dir, cfg, label2idx, exclude_files=labeled_files,
        )
        if len(unlabeled_ds) > 0:
            datasets.append(unlabeled_ds)
            sizes.append(f"{len(unlabeled_ds)} unlabeled soundscapes")

    if len(datasets) > 1:
        train_ds = ConcatDataset(datasets)
        print(f"Joint training: {' + '.join(sizes)}")

    return train_ds
