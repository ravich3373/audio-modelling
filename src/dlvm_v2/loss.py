"""LEVM losses (research_reports/latent_variable_model_design.md, §11).

  L = L_y1 + (z_pos_weight * L_z_hard + z_soft_weight * L_z_soft) + L1(A) + L1(alpha)

L_y1: BCE on the 234 audio dataset logits, the main task loss.
L_z_hard: hard-positive BCE at the 203 Perch indices that map to audio dataset positives in this window
          (audio dataset positive => the corresponding Perch class IS present). We intentionally apply NO
          negative loss here — audio dataset-absent on a mapped class does NOT mean Perch-absent (missing-
          not-at-random), so we don't penalise it.
L_z_soft: soft-target BCE distilling Perch's full 14795-d teacher output onto z. This is the only
          signal for the 14592 non-mapped canonical classes; for the 203 mapped classes it weakly
          regularises z toward Perch where audio dataset is silent.
L1(A): keeps A sparse around its (sparse-identity) init.
L1(α): keeps the residual path quiet except for the 31 not-in-Perch classes where the canonical path
       has no signal.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class LEVMLoss(nn.Module):
    """Stateless loss module (no learnable parameters). Returns (total, comp) where `comp` is a dict
    of float-detached scalars for logging."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.y1_weight = cfg.y1_weight
        self.z_pos_weight = cfg.z_pos_weight
        self.z_soft_weight = cfg.z_soft_weight
        self.sparse_A_weight = cfg.sparse_A_weight
        self.residual_gate_weight = cfg.residual_gate_weight
        self.label_smoothing = cfg.label_smoothing
        # Precomputed at trainer setup (the perch_col buffer lives on the model; we pull it in forward)

    @staticmethod
    def _bce_with_smoothing(logits, targets, smoothing):
        if smoothing > 0:
            targets = targets * (1.0 - smoothing) + 0.5 * smoothing
        return F.binary_cross_entropy_with_logits(logits, targets, reduction="mean")

    def forward(self, out: dict, y_target: torch.Tensor, perch_logits: torch.Tensor,
                perch_col: torch.Tensor, perch_mask: torch.Tensor, A: torch.Tensor,
                alpha: torch.Tensor):
        """
        out:           dict from LatentEventModel.forward_train (y1_logit, z_logit, ...)
        y_target:    (B, Y=234) multi-hot float
        perch_logits:  (B, C=14795) Perch teacher logits (raw; we sigmoid for soft target)
        perch_col:     (Y,) Perch idx per audio dataset class (clamped >= 0)
        perch_mask:    (Y,) 1 if mapped, 0 if not-in-Perch
        A:             (Y, C) the model's mapping matrix (for L1 reg)
        alpha:         (Y,) the model's residual gate σ(g) (for L1 reg)
        """
        comp = {}

        # ---- 1) L_y1: main task BCE on the 234 audio dataset logits ----
        L_y1 = self._bce_with_smoothing(out["y1_logit"], y_target, self.label_smoothing)
        comp["y1"] = float(L_y1.detach())

        # ---- 2) L_z_hard: hard BCE only on (mapped Perch idx, audio dataset positive) entries ----
        # Scatter audio dataset positives into Perch space: for j with perch_col[j]=c, if y_target[:, j]==1,
        # then z_logit[:, c] must predict 1. We compute the loss only at those (sample, c) positions.
        # No loss on audio dataset negatives (avoid the missing-not-at-random false-negative trap).
        valid_pc = perch_col * perch_mask.long()                                # (Y,)
        z_at_mapped = out["z_logit"][:, valid_pc]                               # (B, Y) — z gathered at perch idx of each student class j
        pos_mask = (y_target > 0.5) & (perch_mask > 0.5).unsqueeze(0)         # (B, Y) — positives that ARE in Perch
        if pos_mask.any():
            z_pos = z_at_mapped[pos_mask]
            tgt = torch.ones_like(z_pos)
            L_z_hard = F.binary_cross_entropy_with_logits(z_pos, tgt, reduction="mean")
        else:
            L_z_hard = z_at_mapped.sum() * 0.0                                  # safe zero with grad path
        comp["z_hard"] = float(L_z_hard.detach())

        # ---- 3) L_z_soft: soft distillation from Perch's teacher logits over all 14795 z ----
        # BCE with soft targets is bounded (no MSE-blow-up from large negative logits) and matches the
        # y1 BCE loss family. detach() — Perch is a frozen teacher signal, not a learned target.
        soft_target = torch.sigmoid(perch_logits.detach())                       # (B, C) ∈ (0,1)
        L_z_soft = F.binary_cross_entropy_with_logits(out["z_logit"], soft_target, reduction="mean")
        comp["z_soft"] = float(L_z_soft.detach())

        # ---- 4) L1(A): keeps the canonical->y1 mapping sparse around init ----
        L_A = A.abs().mean()
        comp["L1_A"] = float(L_A.detach())

        # ---- 5) L1(α): keeps the residual path quiet except where canonical can't explain ----
        L_alpha = alpha.abs().mean()
        comp["L1_alpha"] = float(L_alpha.detach())

        total = (self.y1_weight * L_y1
                 + self.z_pos_weight * L_z_hard
                 + self.z_soft_weight * L_z_soft
                 + self.sparse_A_weight * L_A
                 + self.residual_gate_weight * L_alpha)
        comp["clf"] = float(L_y1.detach())                                       # alias used by the shared trainer's print
        return total, comp
