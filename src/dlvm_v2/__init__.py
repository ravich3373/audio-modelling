"""LEVM (Latent Event Variable Model) — semantic latent canonical-event model on frozen Perch features.

Implements `research_reports/latent_variable_model_design.md`: x -> encoder -> h -> protohead z (14795
Perch canonical events) -> sparse mapping A (z -> 234 audio dataset y1) + gated residual MLP (h -> 234 for
not-in-Perch y2). Trained end-to-end with: BCE(y1) + (lambda_pos * BCE_hard(z, mapped audio dataset positives)
+ lambda_soft * BCE_soft(z, Perch teacher logits)) + L1(A) + L1(alpha).
"""
from .config import LEVMConfig
from .model import LatentEventModel
from .loss import LEVMLoss

__all__ = ["LEVMConfig", "LatentEventModel", "LEVMLoss"]
