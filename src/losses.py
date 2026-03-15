"""Loss functions for audio classification.

All loss functions support `reduction` parameter: "mean", "none", "sum".
"none" returns per-sample loss (B,) for logging.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BCEWithLogitsLossWrapper(nn.Module):
    """Wraps nn.BCEWithLogitsLoss with per-sample reduction + label smoothing."""

    def __init__(self, label_smoothing: float = 0.0):
        super().__init__()
        self.label_smoothing = label_smoothing

    def forward(self, logits, targets, reduction="mean"):
        if self.label_smoothing > 0:
            targets = targets * (1 - self.label_smoothing) + 0.5 * self.label_smoothing
        loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        if reduction == "none":
            return loss.mean(dim=-1)  # (B,)
        elif reduction == "sum":
            return loss.sum()
        return loss.mean()


class FocalBCELoss(nn.Module):
    """Focal loss for multi-label classification.

    Downweights easy examples so the model focuses on hard ones.
    Critical for class-imbalanced problems like 234-species bird ID.

    Reference: Lin et al., "Focal Loss for Dense Object Detection" (2017)
    """

    def __init__(self, gamma: float = 2.0, alpha: float = 0.25,
                 label_smoothing: float = 0.0):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor,
                reduction: str = "mean") -> torch.Tensor:
        """
        Args:
            reduction: "mean" (default), "none" (per-sample), "sum"
        """
        if self.label_smoothing > 0:
            targets = targets * (1 - self.label_smoothing) + 0.5 * self.label_smoothing

        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        p_t = probs * targets + (1 - probs) * (1 - targets)
        focal_weight = (1 - p_t) ** self.gamma

        if self.alpha > 0:
            alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
            focal_weight = alpha_t * focal_weight

        loss = focal_weight * bce  # (B, C)

        if reduction == "none":
            return loss.mean(dim=-1)  # (B,) per-sample loss
        elif reduction == "sum":
            return loss.sum()
        return loss.mean()
