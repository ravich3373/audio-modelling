"""Anti-collapse mechanisms for online teacher-student training.

Adapted from DINOv2/v3 for multi-label sigmoid classification:
1. Centering: per-class EMA mean subtracted from teacher logits
2. Sharpening: temperature scaling on teacher logits before sigmoid
3. KoLeo: uniform feature distribution regularization

Without these, the teacher-student loop can collapse:
- All predictions drift to 0.5 (centering prevents this)
- Uncertain predictions dominate (sharpening prevents this)
- All embeddings cluster together (KoLeo prevents this)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TeacherCentering(nn.Module):
    """Per-class running mean subtracted from teacher logits.

    Adapted from DINOv2's centering for multi-label:
    - DINOv2: centers softmax logits (shifts the distribution)
    - Ours: centers per-class logits before sigmoid

    If the teacher's average prediction for class k drifts to +2.0
    (always predicting positive), centering subtracts 2.0, bringing
    it back to 0 (50/50). The student then learns from the relative
    differences, not the absolute drift.

    center_k = momentum * center_k + (1 - momentum) * mean(logits_k)
    centered_logits_k = logits_k - center_k
    """

    def __init__(self, num_classes: int, momentum: float = 0.9):
        super().__init__()
        self.momentum = momentum
        self.register_buffer("center", torch.zeros(1, num_classes))

    @torch.no_grad()
    def update(self, teacher_logits: torch.Tensor):
        """Update the running center with current batch mean."""
        batch_center = teacher_logits.mean(dim=0, keepdim=True)
        self.center = self.momentum * self.center + (1 - self.momentum) * batch_center

    def forward(self, teacher_logits: torch.Tensor) -> torch.Tensor:
        """Center the teacher logits."""
        return teacher_logits - self.center


class TeacherSharpening:
    """Temperature-based sharpening for teacher predictions.

    DINOv3 style: starts SHARP (low τ), warms up to SOFTER (higher τ).
    This is the opposite of the naive approach (soft→sharp).

    Why start sharp:
    - Early training: teacher is weak, uncertain predictions (~0.5) are useless
    - Sharp temperature forces near-binary targets → clearer learning signal
    - As teacher improves, relax temperature → allow nuanced soft labels

    sigmoid(logits / τ):
    τ = 0.1: extremely sharp (near-binary)
    τ = 0.5: moderately sharp
    τ = 1.0: standard sigmoid
    """

    def __init__(self, start_temp: float = 0.1,
                 end_temp: float = 0.5,
                 warmup_epochs: int = 10):
        self.start_temp = start_temp
        self.end_temp = end_temp
        self.warmup_epochs = max(warmup_epochs, 1)

    def get_temperature(self, epoch: int) -> float:
        """Linear warmup from start_temp (sharp) to end_temp (softer)."""
        if epoch >= self.warmup_epochs:
            return self.end_temp
        t = epoch / self.warmup_epochs
        return self.start_temp + t * (self.end_temp - self.start_temp)

    def __call__(self, logits: torch.Tensor, epoch: int = 0) -> torch.Tensor:
        """Apply temperature-scaled sigmoid."""
        temp = self.get_temperature(epoch)
        return torch.sigmoid(logits / temp)


class KoLeoLoss(nn.Module):
    """Kozachenko-Leonenko entropic loss — encourages uniform feature distribution.

    Computes: -log(distance_to_nearest_neighbor).mean()

    If all embeddings cluster together → distances are small → loss is high.
    Pushes embeddings apart to fill the feature space uniformly.

    From: Sablayrolles et al., "Spreading vectors for similarity search" (2018)
    Used in DINOv2/v3 to prevent representation collapse.

    Applied to backbone features (before the classification head).
    """

    def __init__(self):
        super().__init__()
        self.pdist = nn.PairwiseDistance(2, eps=1e-8)

    def forward(self, embeddings: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        """
        Args:
            embeddings: (B, D) backbone features (before head)
        """
        with torch.autocast("cuda", enabled=False):
            x = F.normalize(embeddings.float(), p=2, dim=-1)

            # Find nearest neighbor for each sample
            dots = torch.mm(x, x.t())  # (B, B) cosine similarities
            n = x.shape[0]
            dots.view(-1)[:: (n + 1)].fill_(-1)  # mask diagonal (self-similarity)
            _, indices = torch.max(dots, dim=1)  # nearest neighbor indices

            # Distance to nearest neighbor
            distances = self.pdist(x, x[indices])  # (B,)

            # Loss: -log(distance) — penalizes small distances
            loss = -torch.log(distances + eps).mean()

        return loss
