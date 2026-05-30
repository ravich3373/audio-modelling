"""Perch distillation paradigm.

Three-stage pipeline:
  Stage 1: adapted protohead (linear-mix W maps 14795 Perch prototypes -> 234 ours) trained on
           cached Perch spatial features with audio dataset labels.
  Stage 2: EfficientNet-B0 trained from raw audio mel-specs to (a) distill Perch's protohead
           outputs on every window and (b) match audio dataset labels on annotated windows.  Both
           heads are FROZEN; only the EffNet backbone learns.
  Stage 3: unfreeze the adapted head and continue with the Stage-2 objective; EffNet keeps
           training.  Polish epoch(s).

Inference: EffNet-B0 + adapted head only.  No Perch.
"""
from .stage1_model import AdaptedProtohead

__all__ = ["AdaptedProtohead"]
