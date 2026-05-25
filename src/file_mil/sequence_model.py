"""Sequence model over the windows of a file ("ProtoSSM" stand-in via Transformer).

Mamba would be the natural choice but mamba_ssm isn't installed and adds dependency risk;
a small Transformer encoder over the N windows (N typically ≤ 16 for focal, ≤ 60 for ss)
achieves the same outcome: per-window contextualization so each window sees the others
in its file before classification.

Operates on PER-WINDOW LOGITS (B, N, 234), not raw features — this lets us bolt it on
to any existing DLVM checkpoint without re-extracting features. Adds ~0.5-1M params.
"""
import torch
import torch.nn as nn


class WindowSeqTransformer(nn.Module):
    """Small Transformer encoder over per-window class logits.

    Architecture:
      logit (B, N, 234) → linear_in (B, N, d) → positional add → TransformerEncoder
                                                              → linear_out (B, N, 234)
      Residual: output = original_logit + α * delta_logit, with α learnable (starts 0).
    """

    def __init__(self, n_classes: int = 234, d_model: int = 192, nhead: int = 4,
                 dim_feedforward: int = 512, n_layers: int = 2, dropout: float = 0.1,
                 max_n_windows: int = 128, residual: bool = True):
        super().__init__()
        self.residual = residual
        self.proj_in = nn.Linear(n_classes, d_model)
        self.pos = nn.Parameter(torch.zeros(max_n_windows, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)
        enc = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout,
                                          batch_first=True, activation="gelu", norm_first=True)
        self.enc = nn.TransformerEncoder(enc, n_layers)
        self.proj_out = nn.Linear(d_model, n_classes)
        # Residual gate — start at 0 so this module is identity at init (won't break
        # a teacher-loaded DLVM); training learns how much to lean on cross-window context.
        self.gate = nn.Parameter(torch.zeros(1)) if residual else None

    def forward(self, logits: torch.Tensor, valid: torch.Tensor = None) -> torch.Tensor:
        """logits: (B, N, C). valid: (B, N) optional mask (0=pad, 1=real)."""
        B, N, C = logits.shape
        x = self.proj_in(logits) + self.pos[:N].unsqueeze(0)
        # src_key_padding_mask: True = pad
        kpm = (valid < 0.5) if valid is not None else None
        ctx = self.enc(x, src_key_padding_mask=kpm)
        delta = self.proj_out(ctx)
        if self.residual:
            return logits + self.gate * delta
        return delta
