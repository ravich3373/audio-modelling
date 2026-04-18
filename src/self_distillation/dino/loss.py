"""DINO loss: cross-entropy between sharpened teacher and student soft targets.

The teacher output is centered (subtract running mean) and sharpened (low temperature).
The student output uses a higher temperature (softer).
Centering prevents mode collapse (all outputs converging to the same vector).

Directly adapted from facebookresearch/dino/main_dino.py DINOLoss.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class DINOLoss(nn.Module):
    """Self-distillation loss with centering and sharpening.

    For each pair of (teacher_view, student_view) where the views are different,
    computes: -sum(softmax(teacher/τ_t) * log_softmax(student/τ_s))

    Teacher temperature τ_t is low (0.04) for sharp targets.
    Student temperature τ_s is higher (0.1) for softer predictions.

    Args:
        out_dim: projection head output dimension (must match DINOHead out_dim)
        n_crops: total number of crops (global + local)
        warmup_teacher_temp: initial teacher temperature
        teacher_temp: final teacher temperature (after warmup)
        warmup_teacher_temp_epochs: epochs to linearly warm up teacher temp
        n_epochs: total training epochs
        student_temp: student temperature (fixed)
        center_momentum: EMA momentum for center update
    """

    def __init__(self, out_dim: int, n_crops: int,
                 warmup_teacher_temp: float = 0.04,
                 teacher_temp: float = 0.07,
                 warmup_teacher_temp_epochs: int = 30,
                 n_epochs: int = 100,
                 student_temp: float = 0.1,
                 center_momentum: float = 0.9):
        super().__init__()
        self.student_temp = student_temp
        self.center_momentum = center_momentum
        self.n_crops = n_crops
        self.register_buffer("center", torch.zeros(1, out_dim))

        # Linear warmup for teacher temperature
        self.teacher_temp_schedule = np.concatenate((
            np.linspace(warmup_teacher_temp, teacher_temp,
                        warmup_teacher_temp_epochs),
            np.ones(n_epochs - warmup_teacher_temp_epochs) * teacher_temp
        ))

    def forward(self, student_output: torch.Tensor,
                teacher_output: torch.Tensor, epoch: int) -> torch.Tensor:
        """
        Args:
            student_output: (B * n_crops, out_dim) — student predictions for ALL crops
            teacher_output: (B * n_global_crops, out_dim) — teacher predictions for global crops only
            epoch: current epoch (for teacher temperature schedule)
        """
        # Compute in float32 for numerical stability (softmax over large dim)
        student_output = student_output.float()
        teacher_output = teacher_output.float()

        student_out = student_output / self.student_temp
        student_out = student_out.chunk(self.n_crops)

        # Teacher centering and sharpening
        temp = self.teacher_temp_schedule[min(epoch, len(self.teacher_temp_schedule) - 1)]
        teacher_out = F.softmax((teacher_output - self.center) / temp, dim=-1)
        teacher_out = teacher_out.detach().chunk(2)  # 2 global crops

        total_loss = 0
        n_loss_terms = 0
        for iq, q in enumerate(teacher_out):
            for iv in range(len(student_out)):
                if iv == iq:
                    # Skip when student and teacher operate on the same view
                    continue
                loss = torch.sum(-q * F.log_softmax(student_out[iv], dim=-1), dim=-1)
                total_loss += loss.mean()
                n_loss_terms += 1
        total_loss /= n_loss_terms

        self.update_center(teacher_output)
        return total_loss

    @torch.no_grad()
    def update_center(self, teacher_output: torch.Tensor):
        """Update center with EMA of teacher outputs."""
        batch_center = torch.mean(teacher_output, dim=0, keepdim=True)
        self.center = self.center * self.center_momentum + \
                      batch_center * (1 - self.center_momentum)
