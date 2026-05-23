"""Perch-decoder paradigm: a transformer decoder over frozen Perch 2.0 features
(spatial embedding + protohead logits + metadata) -> audio dataset class probabilities.

Phase 1: supervised on all annotated windows (feature-space mosaic, BCE/focal + ranking).
Phase 2 (later): self-distillation on unlabeled soundscapes.
"""
from .config import PerchDecoderConfig
from .model import PerchDecoder
from .loss import PerchDecoderLoss, pairwise_ranking_loss
from .dataset import PerchFeatureStore, PerchWindowDataset
from .trainer import run_perch_decoder_training, run_perch_decoder_training_rt

__all__ = [
    "PerchDecoderConfig", "PerchDecoder", "PerchDecoderLoss", "pairwise_ranking_loss",
    "PerchFeatureStore", "PerchWindowDataset",
    "run_perch_decoder_training", "run_perch_decoder_training_rt",
]
