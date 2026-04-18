"""Multi-crop dataset for DINO pre-training.

Each sample produces N views of the same audio:
  - 2 global crops (full 5s, different augmentations)
  - K local crops (short 1-2s segments)

Teacher sees only global crops. Student sees all crops.
No labels needed — this is self-supervised.
"""

import numpy as np
import pandas as pd
import torch
import soundfile as sf
import librosa
from pathlib import Path
from torch.utils.data import Dataset, ConcatDataset

from .augmentations import (
    AudioGlobalCrop, AudioLocalCrop,
    StudentWaveformAugment, TeacherWaveformAugment,
)


class MultiCropAudioDataset(Dataset):
    """Produces multi-crop views of each audio file for DINO.

    Returns a list of tensors: [global1, global2, local1, ..., localK]
    Each tensor is a raw waveform (mel computed on GPU).
    """

    def __init__(self, df, cfg, audio_cache=None):
        """
        Args:
            df: DataFrame with 'filename' column (all train.csv, no fold split)
            cfg: DINOConfig
            audio_cache: AudioCache instance (optional)
        """
        self.df = df.reset_index(drop=True)
        self.audio_dir = Path(cfg.data_dir) / "train_audio"
        self.sr = cfg.sample_rate
        self.audio_cache = audio_cache

        self.global_crop = AudioGlobalCrop(sr=cfg.sample_rate, duration=cfg.duration)
        self.local_crop = AudioLocalCrop(
            sr=cfg.sample_rate,
            crop_duration=cfg.local_crop_duration,
            full_duration=cfg.duration,
        )

        self.n_global = cfg.n_global_crops
        self.n_local = cfg.n_local_crops

        # Asymmetric waveform augmentation
        self.student_aug = StudentWaveformAugment(
            noise_snr_min=cfg.student_noise_snr_min,
            noise_snr_max=cfg.student_noise_snr_max,
            gain_min_db=cfg.student_gain_min_db,
            gain_max_db=cfg.student_gain_max_db,
        )
        self.teacher_aug = TeacherWaveformAugment(
            noise_snr_min=cfg.teacher_noise_snr_min,
            noise_snr_max=cfg.teacher_noise_snr_max,
            gain_min_db=cfg.teacher_gain_min_db,
            gain_max_db=cfg.teacher_gain_max_db,
        )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        waveform = self._load_audio(row.filename)

        crops = []

        # Global crops (teacher sees these with weak aug, student with strong)
        for i in range(self.n_global):
            crop = self.global_crop(waveform)
            if i == 0:
                # First global crop: teacher-style (weak augmentation)
                crop = self.teacher_aug(crop)
            else:
                # Second global crop: student-style (strong augmentation)
                crop = self.student_aug(crop)
            crops.append(torch.from_numpy(crop))

        # Local crops (student only, strong augmentation)
        for _ in range(self.n_local):
            crop = self.local_crop(waveform)
            crop = self.student_aug(crop)
            crops.append(torch.from_numpy(crop))

        return crops

    def _load_audio(self, filename: str) -> np.ndarray:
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


class MultiCropSoundscapeDataset(Dataset):
    """Multi-crop views from soundscape files (60s each, no labels needed).

    Each 60s soundscape is treated as a long recording — global crops
    sample 5s windows, local crops sample 1-2s windows. This exposes
    DINO to the target domain's acoustic characteristics.
    """

    def __init__(self, audio_dir: str, cfg, audio_cache=None):
        self.audio_dir = Path(audio_dir)
        self.files = sorted(self.audio_dir.glob("*.ogg"))
        self.sr = cfg.sample_rate
        self.audio_cache = audio_cache

        self.global_crop = AudioGlobalCrop(sr=cfg.sample_rate, duration=cfg.duration)
        self.local_crop = AudioLocalCrop(
            sr=cfg.sample_rate, crop_duration=cfg.local_crop_duration,
            full_duration=cfg.duration,
        )
        self.n_global = cfg.n_global_crops
        self.n_local = cfg.n_local_crops

        self.student_aug = StudentWaveformAugment(
            noise_snr_min=cfg.student_noise_snr_min,
            noise_snr_max=cfg.student_noise_snr_max,
            gain_min_db=cfg.student_gain_min_db,
            gain_max_db=cfg.student_gain_max_db,
        )
        self.teacher_aug = TeacherWaveformAugment(
            noise_snr_min=cfg.teacher_noise_snr_min,
            noise_snr_max=cfg.teacher_noise_snr_max,
            gain_min_db=cfg.teacher_gain_min_db,
            gain_max_db=cfg.teacher_gain_max_db,
        )

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        filepath = self.files[idx]
        waveform = self._load_audio(filepath)

        crops = []
        for i in range(self.n_global):
            crop = self.global_crop(waveform)
            crop = self.teacher_aug(crop) if i == 0 else self.student_aug(crop)
            crops.append(torch.from_numpy(crop))

        for _ in range(self.n_local):
            crop = self.local_crop(waveform)
            crop = self.student_aug(crop)
            crops.append(torch.from_numpy(crop))

        return crops

    def _load_audio(self, filepath) -> np.ndarray:
        # Try cache by filename (relative path)
        if self.audio_cache is not None:
            cached = self.audio_cache.get(filepath.name)
            if cached is not None:
                return cached

        y, sr = sf.read(str(filepath), dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        if sr != self.sr:
            y = librosa.resample(y, orig_sr=sr, target_sr=self.sr)
        return y


def build_dino_dataset(cfg, audio_cache=None):
    """Build the full DINO pre-training dataset (train_audio + soundscapes)."""
    train_df = pd.read_csv(Path(cfg.data_dir) / "train.csv")
    train_df["primary_label"] = train_df["primary_label"].astype(str)

    datasets = []
    train_audio_ds = MultiCropAudioDataset(train_df, cfg, audio_cache=audio_cache)
    datasets.append(train_audio_ds)
    sizes = [f"{len(train_audio_ds)} train_audio"]

    if cfg.use_soundscapes:
        ss_dir = str(Path(cfg.data_dir) / "train_soundscapes")
        ss_ds = MultiCropSoundscapeDataset(ss_dir, cfg, audio_cache=audio_cache)
        if len(ss_ds) > 0:
            datasets.append(ss_ds)
            sizes.append(f"{len(ss_ds)} soundscapes")

    if len(datasets) > 1:
        combined = ConcatDataset(datasets)
        print(f"DINO data: {' + '.join(sizes)} = {len(combined)} total")
        return combined

    print(f"DINO data: {sizes[0]}")
    return datasets[0]


def dino_collate_fn(batch):
    """Custom collate for multi-crop: stack each crop position across batch.

    Input: list of [crop0, crop1, ..., cropN] per sample
    Output: list of tensors, each (B, num_samples)
    """
    n_crops = len(batch[0])
    return [torch.stack([sample[i] for sample in batch]) for i in range(n_crops)]
