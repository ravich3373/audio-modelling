"""Audio and spectrogram augmentations for audio classification.

All augmentations support metadata logging: pass a dict as `meta` and
the augmentation records its random parameters into it. This enables
exact reconstruction of augmented samples offline.

Usage:
    meta = {}
    waveform = augment(waveform, meta=meta)
    # meta now contains: {"noise_snr_db": 12.3, "gain_db": -4.2, ...}
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SpecAugment(nn.Module):
    """SpecAugment: time and frequency masking on mel spectrograms."""

    def __init__(self, freq_mask_max: int = 20, time_mask_max: int = 30,
                 num_freq_masks: int = 2, num_time_masks: int = 2):
        super().__init__()
        self.freq_mask_max = freq_mask_max
        self.time_mask_max = time_mask_max
        self.num_freq_masks = num_freq_masks
        self.num_time_masks = num_time_masks

    def forward(self, x, meta: dict = None):
        if not self.training:
            return x

        cloned = x.clone()
        _, _, freq_bins, time_steps = cloned.shape

        freq_masks = []
        for _ in range(self.num_freq_masks):
            f = np.random.randint(0, min(self.freq_mask_max, freq_bins))
            f0 = np.random.randint(0, freq_bins - f)
            cloned[:, :, f0:f0 + f, :] = 0
            freq_masks.append([int(f0), int(f0 + f)])

        time_masks = []
        for _ in range(self.num_time_masks):
            t = np.random.randint(0, min(self.time_mask_max, time_steps))
            t0 = np.random.randint(0, time_steps - t)
            cloned[:, :, :, t0:t0 + t] = 0
            time_masks.append([int(t0), int(t0 + t)])

        if meta is not None:
            meta["specaug_freq_masks"] = freq_masks
            meta["specaug_time_masks"] = time_masks

        return cloned


class RandomResizeCrop(nn.Module):
    """Random crop 80-100% of the spectrogram then resize back."""

    def __init__(self, prob: float = 0.5, min_scale: float = 0.8):
        super().__init__()
        self.prob = prob
        self.min_scale = min_scale

    def forward(self, x, meta: dict = None):
        if not self.training or np.random.random() > self.prob:
            if meta is not None:
                meta["resize_crop"] = None
            return x

        _, _, freq_bins, time_steps = x.shape
        scale = np.random.uniform(self.min_scale, 1.0)

        crop_freq = int(freq_bins * scale)
        crop_time = int(time_steps * scale)

        f_start = np.random.randint(0, freq_bins - crop_freq + 1)
        t_start = np.random.randint(0, time_steps - crop_time + 1)

        cropped = x[:, :, f_start:f_start + crop_freq, t_start:t_start + crop_time]
        resized = F.interpolate(cropped, size=(freq_bins, time_steps),
                                mode="bilinear", align_corners=False)

        if meta is not None:
            meta["resize_crop"] = {
                "scale": float(scale),
                "f_start": int(f_start), "t_start": int(t_start),
                "crop_freq": int(crop_freq), "crop_time": int(crop_time),
            }

        return resized


def mixup(x, y, alpha=0.5, label_mode="or", meta: dict = None):
    """Mixup augmentation on batch level.

    label_mode:
        "interpolate": mixed_y = lam * y + (1-lam) * y[perm] (standard mixup)
        "or": mixed_y = max(y, y[perm]) — union of labels (Perch style)
    """
    if alpha <= 0:
        return x, y

    lam = np.random.beta(alpha, alpha)
    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)

    mixed_x = lam * x + (1 - lam) * x[index]

    if label_mode == "or":
        mixed_y = torch.max(y, y[index])
    else:
        mixed_y = lam * y + (1 - lam) * y[index]

    if meta is not None:
        meta["mixup"] = {
            "lambda": float(lam),
            "label_mode": label_mode,
            "partner_indices": index.cpu().tolist(),
        }

    return mixed_x, mixed_y


class WaveformAugment:
    """Waveform-level augmentations applied in the dataset (CPU side).

    Supports two gain modes:
    - "perch": normalize peak amplitude to random target (Perch 2.0 style)
    - "db": random gain in dB (legacy)
    """

    def __init__(self, cfg):
        self.noise_prob = cfg.noise_prob
        self.noise_snr_min = cfg.noise_snr_min
        self.noise_snr_max = cfg.noise_snr_max
        self.gain_mode = getattr(cfg, "gain_mode", "perch")
        self.gain_prob = cfg.gain_prob
        self.gain_min_db = cfg.gain_min_db
        self.gain_max_db = cfg.gain_max_db
        self.perch_gain_min = getattr(cfg, "perch_gain_min", 0.15)
        self.perch_gain_max = getattr(cfg, "perch_gain_max", 0.25)
        self.perch_gain_eps = getattr(cfg, "perch_gain_eps", 0.01)

    def __call__(self, waveform: np.ndarray, meta: dict = None) -> np.ndarray:
        noise_snr_db = None
        gain_info = None

        # Gaussian noise at random SNR
        if np.random.random() < self.noise_prob:
            noise_snr_db = float(np.random.uniform(self.noise_snr_min, self.noise_snr_max))
            signal_power = np.mean(waveform ** 2) + 1e-10
            noise_power = signal_power / (10 ** (noise_snr_db / 10))
            noise = np.random.randn(len(waveform)) * np.sqrt(noise_power)
            waveform = waveform + noise.astype(np.float32)

        # Gain normalization
        if np.random.random() < self.gain_prob:
            if self.gain_mode == "perch":
                # Perch 2.0: normalize peak to random target in [0.15, 0.25]
                target_gain = float(np.random.uniform(self.perch_gain_min,
                                                       self.perch_gain_max))
                max_amp = np.abs(waveform).max()
                scalar = target_gain / (max_amp + self.perch_gain_eps)
                waveform = waveform * scalar
                gain_info = {"mode": "perch", "target": target_gain,
                             "scalar": float(scalar)}
            else:
                # Legacy: random dB gain
                gain_db = float(np.random.uniform(self.gain_min_db, self.gain_max_db))
                waveform = waveform * (10 ** (gain_db / 20))
                gain_info = {"mode": "db", "gain_db": gain_db}

        if meta is not None:
            meta["waveform_noise_snr_db"] = noise_snr_db
            meta["waveform_gain"] = gain_info

        return waveform
