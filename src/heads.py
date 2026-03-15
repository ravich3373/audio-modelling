"""Classification heads for audio classification.

All heads take spatial backbone features and produce per-class logits.
They are interchangeable — swap via config without changing the backbone.

Input:  (B, C, H, W) spatial features from backbone (no global pooling)
Output: (B, num_classes) logits

Available heads:
    - AttentionPoolHead: pools freq, per-class temporal attention (our SED head)
    - ProtoPNetHead: per-class prototypes, MAX over 2D spatial grid (Perch 2.0)
    - DenseHead: global average pool → linear (simple baseline)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionPoolHead(nn.Module):
    """SED-style head: pool frequency, per-class attention over time.

    Flow: (B, C, H, W) → mean over H → (B, W, C) → attention pool → (B, num_classes)

    Good for temporal localization but loses frequency resolution.
    """

    def __init__(self, in_features: int, num_classes: int, hidden_dim: int = 512,
                 dropout: float = 0.3):
        super().__init__()
        self.fc = nn.Linear(in_features, hidden_dim)
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, num_classes),
        )
        self.classifier = nn.Linear(hidden_dim, num_classes)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, C, H, W) spatial features
        returns: (B, num_classes) logits
        """
        # Pool frequency, keep time
        x = x.mean(dim=2)           # (B, C, W)
        x = x.permute(0, 2, 1)      # (B, W, C) — time first

        x = F.relu(self.fc(x))      # (B, W, hidden_dim)
        x = self.dropout(x)

        att = torch.softmax(self.attention(x), dim=1)  # (B, W, num_classes)
        logits = (att * self.classifier(x)).sum(dim=1)  # (B, num_classes)
        return logits


class ProtoPNetHead(nn.Module):
    """Prototype-based head: per-class prototypes matched against spatial features.

    Flow: (B, C, H, W) → cosine similarity at every position → MAX over H×W → logits

    Each class has K learned prototype vectors. At each spatial position,
    we compute cosine similarity to all prototypes. The MAX operation finds
    the best matching location — no information is lost to averaging.

    Better than attention pool for:
    - Weak labels (finds the one location where the bird calls)
    - Multi-species (different species at different freq-time locations)
    - Narrow-band signals (no frequency pooling)

    Reference: Perch 2.0 (google-research/perch), ProtoPNet (Chen et al. 2019)
    """

    def __init__(self, in_features: int, num_classes: int,
                 num_prototypes: int = 8, dropout: float = 0.3,
                 non_negative_kernel: bool = True,
                 ortho_loss_weight: float = 1.0):
        super().__init__()
        self.in_features = in_features
        self.num_classes = num_classes
        self.num_prototypes = num_prototypes
        self.non_negative_kernel = non_negative_kernel
        self.ortho_loss_weight = ortho_loss_weight
        self.eps = 1e-5

        # Learnable prototypes: (num_classes, in_features, num_prototypes)
        # Perch 2.0 init: truncated_normal(lower=1e-5, upper=2.0)
        proto_init = torch.empty(num_classes, in_features, num_prototypes)
        nn.init.trunc_normal_(proto_init, mean=1.0, std=0.5, a=1e-5, b=2.0)
        self.prototypes = nn.Parameter(proto_init)

        # Per-prototype scoring weights (Perch 2.0: init=2.0)
        self.proto_kernel = nn.Parameter(
            torch.full((num_classes, num_prototypes), 2.0)
        )
        # Per-class bias (Perch 2.0: init=-2.0)
        self.bias = nn.Parameter(
            torch.full((num_classes,), -2.0)
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, C, H, W) spatial features
        returns: (B, num_classes) logits
        """
        B, C, H, W = x.shape
        HW = H * W
        K = self.num_classes
        P = self.num_prototypes

        # Dropout on spatial features (Perch 2.0: dropout_rate=0.3)
        if self.training:
            x = self.dropout(x)

        # L2 normalize features along channel dim
        x_flat = x.reshape(B, C, HW)                          # (B, C, HW)
        x_norm = x_flat / (x_flat.norm(dim=1, keepdim=True) + self.eps)

        # L2 normalize prototypes along embedding dim
        proto_norm = self.prototypes / (
            self.prototypes.norm(dim=1, keepdim=True) + self.eps
        )  # (K, C, P)

        # Cosine similarity at every spatial position
        x_t = x_norm.permute(0, 2, 1)                         # (B, HW, C)
        proto_flat = proto_norm.permute(0, 2, 1).reshape(K * P, C)  # (K*P, C)

        sims = torch.matmul(x_t, proto_flat.t())               # (B, HW, K*P)
        sims = sims.reshape(B, HW, K, P)                       # (B, HW, K, P)

        # MAX over spatial positions
        sims_max = sims.max(dim=1).values                       # (B, K, P)

        # Weighted sum of prototype similarities
        kernel = self.proto_kernel
        if self.non_negative_kernel:
            kernel = torch.clamp(kernel, min=0)

        scores = (sims_max * kernel).sum(dim=-1) + self.bias    # (B, K)
        return scores

    def ortho_loss(self) -> torch.Tensor:
        """Orthogonality regularization: prototypes within a class should be diverse."""
        proto_norm = F.normalize(self.prototypes, dim=1, p=2)  # (K_cls, C, K_proto)
        # Per-class prototype similarity matrix
        # proto_norm: (K_cls, C, K_proto) → (K_cls, K_proto, K_proto)
        proto_sim = torch.bmm(
            proto_norm.permute(0, 2, 1), proto_norm
        )                                                       # (K_cls, K_proto, K_proto)
        # Remove diagonal (self-similarity)
        eye = torch.eye(self.num_prototypes, device=proto_sim.device)
        proto_sim = proto_sim - eye.unsqueeze(0)
        # Squared Frobenius norm, normalized
        loss = (proto_sim ** 2).sum() / (
            self.num_prototypes ** 2 * self.num_classes
        )
        return self.ortho_loss_weight * loss


class DenseHead(nn.Module):
    """Simple baseline: global average pool → dropout → linear.

    Flow: (B, C, H, W) → mean over H,W → (B, C) → linear → (B, num_classes)
    """

    def __init__(self, in_features: int, num_classes: int, dropout: float = 0.3):
        super().__init__()
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.mean(dim=(2, 3))  # (B, C)
        return self.head(x)


# Registry for building heads from config
HEAD_REGISTRY = {
    "attention_pool": AttentionPoolHead,
    "protopnet": ProtoPNetHead,
    "dense": DenseHead,
}


def build_head(name: str, in_features: int, num_classes: int, **kwargs) -> nn.Module:
    """Build a classification head by name."""
    if name not in HEAD_REGISTRY:
        raise ValueError(f"Unknown head '{name}'. Available: {list(HEAD_REGISTRY.keys())}")
    return HEAD_REGISTRY[name](in_features, num_classes, **kwargs)
