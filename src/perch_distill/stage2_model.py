"""Stage 2 — EfficientNet-B0 + frozen Perch head + frozen adapted head.

Audio (B, 160000) at 32 kHz
        │
        ▼ MelSpec (n_mels=128, hop=320, win=1024, n_fft=2048)  →  (B, 128, 500)
        │ log-compress, [-80, 0] dB → normalised to ~[-1, 1]
        │ duplicate to 3 channels, resize bilinear to 224×224  →  (B, 3, 224, 224)
        ▼
   EfficientNet-B0 (timm, ImageNet init)  →  spatial features (B, 1280, 7, 7)
        │
        ▼ reshape to (B, 49, 1280), project Linear(1280 → 1536)
        ▼ spatial (B, 49, 1536) ← input to BOTH heads
        │
        ├────────────────────────────┐
        ▼                            ▼
  Perch head (frozen):       Adapted head (frozen):
    use perch_protos             use adapted_protos = einsum(W, perch_protos)
    cos-sim + max + K-combine    same path, output (B, 234)
    output (B, 14795)            ↑                          ↑
        │                        │ distill target           │ supervised target
        ▼                        │   = sigmoid(cached_perch_logits)
   BCE_logits vs sigmoid(cached) │   = multi-hot labels
                                 │
   Gradient flows to:            ▼
     EffNet + projection only.   EffNet + projection only (heads frozen).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import timm
import torchaudio


class MelLogNorm(nn.Module):
    """Waveform (B, T) -> log-mel image (B, 3, H, W) suitable for ImageNet-trained EffNet."""

    def __init__(self, sr: int = 32000, n_mels: int = 128, n_fft: int = 2048,
                 win_length: int = 1024, hop_length: int = 320,
                 fmin: float = 60.0, fmax: float = 16000.0,
                 img_size: int = 224):
        super().__init__()
        self.melspec = torchaudio.transforms.MelSpectrogram(
            sample_rate=sr, n_fft=n_fft, win_length=win_length, hop_length=hop_length,
            f_min=fmin, f_max=fmax, n_mels=n_mels, power=2.0, center=True,
        )
        self.img_size = img_size
        # ImageNet normalisation (per channel) — apply to dB-normalised mel mapped to [0,1]
        self.register_buffer("inet_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("inet_std",  torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        # wav (B, T)
        mel = self.melspec(wav)                                                # (B, n_mels, n_frames)
        db = 10.0 * torch.log10(mel.clamp_min(1e-10))                          # power -> dB
        # Per-sample normalise to ~[0, 1] using a [-80, 0] dB window
        db = ((db + 80.0) / 80.0).clamp(0.0, 1.0)
        # (B, 1, H, W) -> resize -> repeat 3 channels -> ImageNet normalise
        x = db.unsqueeze(1)                                                    # (B, 1, n_mels, n_frames)
        x = F.interpolate(x, size=(self.img_size, self.img_size),
                          mode="bilinear", align_corners=False)                # (B, 1, 224, 224)
        x = x.expand(-1, 3, -1, -1)                                            # (B, 3, 224, 224)
        return (x - self.inet_mean) / self.inet_std


class FrozenProtohead(nn.Module):
    """Cos-sim protohead with FROZEN prototypes/kernel/bias.  Used as the Perch teacher head."""

    def __init__(self, protos: torch.Tensor, kernel: torch.Tensor, bias: torch.Tensor):
        super().__init__()
        self.register_buffer("protos", protos)                                  # (C, D, K)
        self.register_buffer("kernel", kernel)                                  # (C, K)
        self.register_buffer("bias",   bias)                                    # (C,)

    def forward(self, spatial: torch.Tensor) -> torch.Tensor:
        """spatial (B, S, D) -> logits (B, C)"""
        sp_n = F.normalize(spatial, dim=-1, eps=1e-6)
        pr_n = F.normalize(self.protos, dim=1, eps=1e-6)
        sim = torch.einsum("bsd, cdk -> bsck", sp_n, pr_n)                      # (B, S, C, K)
        pooled, _ = sim.max(dim=1)                                              # (B, C, K)
        return (pooled * self.kernel.unsqueeze(0)).sum(dim=-1) + self.bias      # (B, C)


class PerchDistillEfficientNet(nn.Module):
    """EfficientNet-B0 backbone + 1280→1536 projection + two FROZEN protoheads (Perch + adapted)."""

    def __init__(self, perch_protohead_npz: str, stage1_ckpt: str,
                 backbone_name: str = "tf_efficientnet_b0.in1k",
                 in_dim: int = 1280, proj_dim: int = 1536, n_classes: int = 234):
        super().__init__()
        self.mel = MelLogNorm()
        # Backbone: features_only=True gives a list of feature maps; we take the last.
        self.backbone = timm.create_model(backbone_name, pretrained=True,
                                          features_only=True, out_indices=(4,))
        feat_info = self.backbone.feature_info[-1]
        in_dim = feat_info["num_chs"]
        self.projection = nn.Linear(in_dim, proj_dim)

        # Frozen Perch head (raw weights from saved_model)
        data = np.load(perch_protohead_npz)
        P = torch.from_numpy(data["prototypes"]).float()                        # (14795, 1536, 4)
        K = torch.from_numpy(data["protop_kernel"]).float()                     # (14795, 4)
        B_ = torch.from_numpy(data["bias"]).float()                              # (14795,)
        self.perch_head = FrozenProtohead(P, K, B_)
        for p in self.perch_head.parameters(): p.requires_grad = False
        for b in self.perch_head.buffers(): b.requires_grad = False

        # Frozen adapted head (load Stage 1 W + adapted_kernel + adapted_bias)
        s1 = torch.load(stage1_ckpt, map_location="cpu")
        W = s1["W"].float()                                                      # (234, 14795)
        ak = s1["adapted_kernel"].float()                                        # (234, 4)
        ab = s1["adapted_bias"].float()                                          # (234,)
        adapted_protos = torch.einsum("ce, exd -> cxd", W, P)                    # (234, 1536, 4)
        self.adapted_head = FrozenProtohead(adapted_protos, ak, ab)
        for p in self.adapted_head.parameters(): p.requires_grad = False
        # Stash W in case Stage 3 wants to re-derive prototypes from updated W
        self.register_buffer("stage1_W", W)
        self.n_classes = n_classes; self.proj_dim = proj_dim

    def freeze_backbone(self, freeze: bool):
        for p in self.backbone.parameters(): p.requires_grad = not freeze
        for p in self.projection.parameters(): p.requires_grad = not freeze

    def unfreeze_adapted_head(self):
        """Stage 3: turn the adapted head trainable.  Rebuild it as a learnable module from
        the current frozen buffers (prototypes, kernel, bias)."""
        ap = self.adapted_head.protos.clone()
        ak = self.adapted_head.kernel.clone()
        ab = self.adapted_head.bias.clone()
        new_head = FrozenProtohead(ap, ak, ab)
        # Promote buffers to Parameters
        new_head.protos = nn.Parameter(ap)
        new_head.kernel = nn.Parameter(ak)
        new_head.bias   = nn.Parameter(ab)
        # Detach _buffers entries to avoid name collision
        for nm in list(new_head._buffers.keys()):
            if nm in ("protos", "kernel", "bias"):
                del new_head._buffers[nm]
        self.adapted_head = new_head
        for p in self.adapted_head.parameters(): p.requires_grad = True

    def encode(self, wav: torch.Tensor) -> torch.Tensor:
        """waveform (B, T) -> spatial features (B, S, 1536)"""
        x = self.mel(wav)                                                       # (B, 3, 224, 224)
        feats = self.backbone(x)[-1]                                            # (B, in_dim, 7, 7)
        B, C, H, W = feats.shape
        feats = feats.permute(0, 2, 3, 1).reshape(B, H * W, C)                  # (B, 49, in_dim)
        return self.projection(feats)                                           # (B, 49, 1536)

    def forward(self, wav: torch.Tensor):
        spatial = self.encode(wav)
        return self.perch_head(spatial), self.adapted_head(spatial), spatial    # (B,14795), (B,234), spatial
