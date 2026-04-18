"""Audio augmentations for DINO self-distillation.

Key principle: student sees STRONGER augmentation than teacher.
This forces the student to learn invariances that the teacher
already captures, driving representation learning.

Vision DINO uses color jitter, blur, solarization.
Audio DINO uses noise injection, gain variation, SpecAugment, time stretch.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class AudioGlobalCrop:
    """Extract a random 5s crop from a full-length recording (waveform level)."""

    def __init__(self, sr: int = 32000, duration: float = 5.0):
        self.num_samples = int(sr * duration)

    def __call__(self, waveform: np.ndarray) -> np.ndarray:
        if len(waveform) > self.num_samples:
            start = np.random.randint(0, len(waveform) - self.num_samples)
            return waveform[start:start + self.num_samples]
        else:
            pad = self.num_samples - len(waveform)
            return np.pad(waveform, (0, pad), mode="constant")


class AudioLocalCrop:
    """Extract a short random crop (1-2s) and pad to full duration."""

    def __init__(self, sr: int = 32000, crop_duration: float = 1.5,
                 full_duration: float = 5.0):
        self.crop_samples = int(sr * crop_duration)
        self.full_samples = int(sr * full_duration)

    def __call__(self, waveform: np.ndarray) -> np.ndarray:
        # Random crop length (0.5x to 1.0x of crop_duration)
        crop_len = np.random.randint(self.crop_samples // 2, self.crop_samples + 1)
        crop_len = min(crop_len, len(waveform))

        if len(waveform) > crop_len:
            start = np.random.randint(0, len(waveform) - crop_len)
            crop = waveform[start:start + crop_len]
        else:
            crop = waveform

        # Pad to full duration
        if len(crop) < self.full_samples:
            # Random offset within the full duration
            offset = np.random.randint(0, self.full_samples - len(crop) + 1)
            padded = np.zeros(self.full_samples, dtype=np.float32)
            padded[offset:offset + len(crop)] = crop
            return padded
        return crop[:self.full_samples]


class StudentAugment(nn.Module):
    """Strong augmentation for DINO student (applied to mel spectrograms on GPU).

    Aggressive SpecAugment + RandomResizeCrop.
    """

    def __init__(self, freq_mask_max: int = 40, time_mask_max: int = 80,
                 num_freq_masks: int = 2, num_time_masks: int = 2,
                 resize_crop_min: float = 0.6):
        super().__init__()
        self.freq_mask_max = freq_mask_max
        self.time_mask_max = time_mask_max
        self.num_freq_masks = num_freq_masks
        self.num_time_masks = num_time_masks
        self.resize_crop_min = resize_crop_min

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        """Apply strong augmentation to mel spectrogram (B, 1, F, T)."""
        x = mel.clone()
        _, _, freq_bins, time_steps = x.shape

        # Aggressive SpecAugment
        for _ in range(self.num_freq_masks):
            f = np.random.randint(0, min(self.freq_mask_max, freq_bins))
            f0 = np.random.randint(0, freq_bins - f)
            x[:, :, f0:f0 + f, :] = 0

        for _ in range(self.num_time_masks):
            t = np.random.randint(0, min(self.time_mask_max, time_steps))
            t0 = np.random.randint(0, time_steps - t)
            x[:, :, :, t0:t0 + t] = 0

        # RandomResizeCrop
        scale = np.random.uniform(self.resize_crop_min, 1.0)
        crop_f = int(freq_bins * scale)
        crop_t = int(time_steps * scale)
        f_start = np.random.randint(0, freq_bins - crop_f + 1)
        t_start = np.random.randint(0, time_steps - crop_t + 1)
        cropped = x[:, :, f_start:f_start + crop_f, t_start:t_start + crop_t]
        x = F.interpolate(cropped, size=(freq_bins, time_steps),
                          mode="bilinear", align_corners=False)

        return x


class TeacherAugment(nn.Module):
    """Weak augmentation for DINO teacher (applied to mel spectrograms on GPU).

    No SpecAugment, no crop — just the mel spectrogram as-is.
    Waveform-level noise/gain is handled in the dataset (weaker for teacher).
    """

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        return mel


class StudentWaveformAugment:
    """Strong waveform augmentation for student views (CPU side)."""

    def __init__(self, noise_snr_min: float = 3.0, noise_snr_max: float = 20.0,
                 gain_min_db: float = -15.0, gain_max_db: float = 15.0):
        self.noise_snr_min = noise_snr_min
        self.noise_snr_max = noise_snr_max
        self.gain_min_db = gain_min_db
        self.gain_max_db = gain_max_db

    def __call__(self, waveform: np.ndarray) -> np.ndarray:
        # Strong noise
        snr_db = np.random.uniform(self.noise_snr_min, self.noise_snr_max)
        signal_power = np.mean(waveform ** 2) + 1e-10
        noise_power = signal_power / (10 ** (snr_db / 10))
        noise = np.random.randn(len(waveform)) * np.sqrt(noise_power)
        waveform = waveform + noise.astype(np.float32)

        # Strong gain
        gain_db = np.random.uniform(self.gain_min_db, self.gain_max_db)
        waveform = waveform * (10 ** (gain_db / 20))

        return waveform


class TeacherWaveformAugment:
    """Weak waveform augmentation for teacher views (CPU side)."""

    def __init__(self, noise_snr_min: float = 15.0, noise_snr_max: float = 30.0,
                 gain_min_db: float = -6.0, gain_max_db: float = 6.0):
        self.noise_snr_min = noise_snr_min
        self.noise_snr_max = noise_snr_max
        self.gain_min_db = gain_min_db
        self.gain_max_db = gain_max_db

    def __call__(self, waveform: np.ndarray) -> np.ndarray:
        # Light noise (50% chance)
        if np.random.random() < 0.5:
            snr_db = np.random.uniform(self.noise_snr_min, self.noise_snr_max)
            signal_power = np.mean(waveform ** 2) + 1e-10
            noise_power = signal_power / (10 ** (snr_db / 10))
            noise = np.random.randn(len(waveform)) * np.sqrt(noise_power)
            waveform = waveform + noise.astype(np.float32)

        # Mild gain
        gain_db = np.random.uniform(self.gain_min_db, self.gain_max_db)
        waveform = waveform * (10 ** (gain_db / 20))

        return waveform
