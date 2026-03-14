"""Model definitions for audio classification.

Two architectures:
1. AudioClassifier — simple global pooling classifier (baseline)
2. SEDModel — Sound Event Detection with pluggable heads
"""

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.transforms as T

from .config import AudioConfig
from .heads import build_head


class GPUMelSpectrogram(nn.Module):
    """Compute mel spectrograms on GPU using torchaudio.

    Supports two scaling modes:
    - "perch": 0.1 * log(max(x, 0.01)) — matches Google Perch 2.0
    - "db_zscore": AmplitudeToDB + per-sample z-score normalization
    """

    def __init__(self, cfg: AudioConfig):
        super().__init__()
        self.mel_spec = T.MelSpectrogram(
            sample_rate=cfg.sample_rate,
            n_fft=cfg.n_fft,
            hop_length=cfg.hop_length,
            n_mels=cfg.n_mels,
            f_min=cfg.fmin,
            f_max=cfg.fmax,
            power=getattr(cfg, "power", 1.0),
        )
        self.scaling = getattr(cfg, "mel_scaling", "perch")
        self.log_floor = getattr(cfg, "mel_log_floor", 1e-2)
        self.log_scalar = getattr(cfg, "mel_log_scalar", 0.1)

        if self.scaling == "db_zscore":
            self.amp_to_db = T.AmplitudeToDB(stype="power", top_db=80)

    @torch.no_grad()
    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        mel = self.mel_spec(waveform)

        if self.scaling == "perch":
            # Perch 2.0: scalar * log(max(x, floor))
            mel = self.log_scalar * torch.log(torch.clamp(mel, min=self.log_floor))
        else:
            # Legacy: dB + z-score
            mel = self.amp_to_db(mel)
            mel = mel - mel.mean(dim=(-2, -1), keepdim=True)
            mel = mel / (mel.std(dim=(-2, -1), keepdim=True) + 1e-6)

        return mel.unsqueeze(1)  # (B, 1, n_mels, T)


class AttentionPool(nn.Module):
    """Attention-weighted pooling over time dimension for SED."""

    def __init__(self, in_features: int, num_classes: int):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(in_features, in_features),
            nn.Tanh(),
            nn.Linear(in_features, num_classes),
        )
        self.classifier = nn.Linear(in_features, num_classes)

    def forward(self, x):
        # x: (B, T, C) — frame-level features
        att_weights = torch.softmax(self.attention(x), dim=1)  # (B, T, num_classes)
        # Weighted sum: each class has its own attention
        clip_logits = (att_weights * self.classifier(x)).sum(dim=1)  # (B, num_classes)
        return clip_logits


class SEDModel(nn.Module):
    """Sound Event Detection model with attention pooling.

    Instead of global average pooling (which loses temporal info),
    this model keeps frame-level features and uses per-class attention
    to aggregate them. Much better for multi-label soundscapes.

    Supports both CNN backbones (EfficientNet) and ViT backbones (DINOv2).
    """

    def __init__(self, model_name: str, num_classes: int, audio_cfg: AudioConfig,
                 pretrained: bool = True, head_type: str = "attention_pool",
                 head_kwargs: dict = None):
        super().__init__()
        self.mel_transform = GPUMelSpectrogram(audio_cfg)

        self.is_vit = "vit" in model_name.lower()

        if self.is_vit:
            mel_time = int(audio_cfg.sample_rate * audio_cfg.duration / audio_cfg.hop_length) + 1
            patch_size = 14
            # Round UP to nearest multiple of patch_size (matches DINO pretraining)
            mel_time = ((mel_time + patch_size - 1) // patch_size) * patch_size
            self.mel_width = mel_time

            self.backbone = timm.create_model(
                model_name, pretrained=pretrained, in_chans=1,
                num_classes=0, img_size=(audio_cfg.n_mels, mel_time),
            )
        else:
            self.backbone = timm.create_model(
                model_name, pretrained=pretrained, in_chans=1,
                num_classes=0, global_pool="",
            )

        self.feat_dim = self.backbone.num_features

        # Pluggable classification head
        hk = head_kwargs or {}
        self.head = build_head(head_type, self.feat_dim, num_classes, **hk)
        self.head_type = head_type

    def _pad_mel_width(self, mel: torch.Tensor) -> torch.Tensor:
        """Pad mel spectrogram time dim to match ViT expected width."""
        if self.is_vit and mel.shape[-1] != self.mel_width:
            diff = self.mel_width - mel.shape[-1]
            if diff > 0:
                mel = F.pad(mel, (0, diff))
            elif diff < 0:
                mel = mel[..., :self.mel_width]
        return mel

    def _get_spatial_features(self, x):
        """Get (B, C, H, W) spatial features from backbone."""
        if self.is_vit:
            x = self._pad_mel_width(x)
            features = self.backbone.forward_features(x)  # (B, N+1, D)
            features = features[:, 1:, :]  # drop CLS token

            n_freq = self.backbone.patch_embed.img_size[0] // self.backbone.patch_embed.patch_size[0]
            n_time = self.backbone.patch_embed.img_size[1] // self.backbone.patch_embed.patch_size[1]
            features = features.reshape(-1, n_freq, n_time, self.feat_dim)
            features = features.permute(0, 3, 1, 2)  # (B, C, H, W)
        else:
            features = self.backbone(x)  # (B, C, H, W)

        return features

    def extract_features(self, x, apply_mel: bool = True):
        """Extract backbone features before classification head.

        Returns global-pooled embedding (B, feat_dim).
        """
        if apply_mel:
            x = self.mel_transform(x)

        features = self._get_spatial_features(x)  # (B, C, H, W)
        return features.mean(dim=(2, 3))  # (B, C)

    def forward(self, x, apply_mel: bool = True, return_features: bool = False):
        if apply_mel:
            x = self.mel_transform(x)

        # Backbone → spatial features (B, C, H, W)
        features = self._get_spatial_features(x)

        # Head: (B, C, H, W) → (B, num_classes)
        logits = self.head(features)

        if return_features:
            return logits, features
        return logits


class AudioClassifier(nn.Module):
    """Simple global-pooling classifier (baseline)."""

    def __init__(self, model_name: str, num_classes: int, audio_cfg: AudioConfig,
                 pretrained: bool = True):
        super().__init__()
        self.mel_transform = GPUMelSpectrogram(audio_cfg)
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            in_chans=1,
            num_classes=0,
        )
        self.feat_dim = self.backbone.num_features
        self.head = nn.Sequential(
            nn.Linear(self.feat_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes),
        )

    def forward(self, x, apply_mel: bool = True):
        if apply_mel:
            x = self.mel_transform(x)
        features = self.backbone(x)
        logits = self.head(features)
        return logits


def build_model(cfg) -> nn.Module:
    """Factory: build model based on config."""
    head_type = getattr(cfg, "head_type", "attention_pool")
    head_kwargs = dict(getattr(cfg, "head_kwargs", {}))  # copy to avoid mutation
    head_dropout = getattr(cfg, "head_dropout", 0.3)
    head_kwargs.setdefault("dropout", head_dropout)

    if cfg.use_sed:
        return SEDModel(cfg.model_name, cfg.num_classes, cfg.audio, cfg.pretrained,
                           head_type=head_type, head_kwargs=head_kwargs)
    else:
        return AudioClassifier(cfg.model_name, cfg.num_classes, cfg.audio, cfg.pretrained)
