"""File-level Multi-Instance Learning losses.

Aggregations follow Wang et al. 2018 (arXiv:1810.09050). Linear-softmax pooling was the
top performer in their SED-with-weak-labels comparison; we expose all five for ablation.

Hybrid loss: file-level MIL + λ × per-window BCE (the existing supervised signal).
λ=0 gives pure MIL; λ=1 weights per-window equal to per-file.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _safe_div(a, b, eps=1e-8):
    return a / (b + eps)


def aggregate(window_probs: torch.Tensor, valid: torch.Tensor, method: str = "linear_softmax",
              attention_weights: torch.Tensor = None) -> torch.Tensor:
    """Aggregate per-window probabilities to per-file probabilities.

    window_probs: (B, N_max, C)  sigmoid probs ∈ [0, 1]
    valid:        (B, N_max)     1 for real windows, 0 for padding
    Returns:      (B, C)         file-level probabilities
    """
    valid_e = valid.unsqueeze(-1)                                # (B, N, 1)
    if method == "max":
        # Mask padding to -inf-equivalent, take max
        masked = torch.where(valid_e > 0, window_probs, torch.full_like(window_probs, -1.0))
        return masked.max(dim=1).values.clamp(min=0.0)
    elif method == "mean":
        s = (window_probs * valid_e).sum(dim=1)
        n = valid.sum(dim=1, keepdim=True).clamp(min=1.0)
        return s / n
    elif method == "linear_softmax":
        # p_file_c = Σ_n p_nc · softmax(p_nc, dim=n) / Σ_n softmax(p_nc)
        # Compute softmax over windows for each class
        wp = window_probs * valid_e                              # mask padding to 0
        # softmax over windows (mask padding to very small before softmax)
        masked = torch.where(valid_e > 0, window_probs, torch.full_like(window_probs, -1e9))
        sm = F.softmax(masked, dim=1)                            # (B, N, C)
        return (wp * sm).sum(dim=1) / (sm * valid_e).sum(dim=1).clamp(min=1e-8)
    elif method == "noisy_or":
        # p_file_c = 1 - Π_n (1 - p_nc)
        # Skip padding by treating its (1 - p) as 1 (so product is unchanged)
        one_minus = (1.0 - window_probs) * valid_e + (1.0 - valid_e)
        return 1.0 - one_minus.prod(dim=1)
    elif method == "attention":
        # Provided externally: attention_weights (B, N, C), already softmax over windows
        if attention_weights is None:
            raise ValueError("attention method requires attention_weights")
        return (window_probs * attention_weights * valid_e).sum(dim=1)
    else:
        raise ValueError(f"unknown aggregation: {method}")


class MILLoss(nn.Module):
    """Configurable MIL loss with optional per-window auxiliary term.

    Args:
        agg: aggregation method (linear_softmax | max | mean | noisy_or | attention)
        lambda_window: weight on per-window BCE auxiliary loss (0 = pure file MIL)
        label_smoothing: target shift for soft labels
    """

    def __init__(self, agg: str = "linear_softmax", lambda_window: float = 0.0,
                 label_smoothing: float = 0.0, eps: float = 1e-7):
        super().__init__()
        self.agg = agg
        self.lambda_window = lambda_window
        self.label_smoothing = label_smoothing
        self.eps = eps

    def forward(self, window_logits: torch.Tensor, win_label: torch.Tensor,
                file_label: torch.Tensor, valid: torch.Tensor,
                attention_weights: torch.Tensor = None):
        """
        window_logits: (B, N, 234)
        win_label:     (B, N, 234) — per-window primary multi-hot (legacy, for hybrid loss)
        file_label:    (B, 234) — primary OR secondary multi-hot (the MIL target)
        valid:         (B, N) — 1 for real windows, 0 for padding
        """
        window_probs = torch.sigmoid(window_logits).clamp(self.eps, 1 - self.eps)
        p_file = aggregate(window_probs, valid, self.agg, attention_weights)
        # File-level BCE — convert aggregated prob back to logit so we can use the
        # autocast-safe BCEWithLogits (BCE-on-probabilities crashes under fp16 autocast).
        ft = file_label
        if self.label_smoothing > 0:
            ft = ft * (1.0 - self.label_smoothing) + 0.5 * self.label_smoothing
        p_file = p_file.clamp(self.eps, 1 - self.eps)
        file_logit = torch.log(p_file) - torch.log(1.0 - p_file)
        file_loss = F.binary_cross_entropy_with_logits(file_logit, ft, reduction="mean")
        comp = {"file_mil": float(file_loss.detach())}
        total = file_loss
        # Optional per-window auxiliary loss (apply only to valid windows)
        if self.lambda_window > 0:
            valid_e = valid.unsqueeze(-1)                                   # (B, N, 1)
            wt = win_label
            if self.label_smoothing > 0:
                wt = wt * (1.0 - self.label_smoothing) + 0.5 * self.label_smoothing
            wbce = F.binary_cross_entropy_with_logits(window_logits, wt, reduction="none")  # (B, N, C)
            wbce = (wbce * valid_e).sum() / (valid_e.sum() * window_logits.shape[-1]).clamp(min=1.0)
            comp["window_bce"] = float(wbce.detach())
            total = total + self.lambda_window * wbce
        comp["clf"] = float(total.detach())                                  # alias for trainer logging
        return total, comp
