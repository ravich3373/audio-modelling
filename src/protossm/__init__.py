"""ProtoSSM paradigm — Prototypical + Selective State Space Model over file's window sequence.

Ported from notebook imaadmahmood/audio dataset-2026-perch-v2-protossm-0-925 (LB 0.925). Self-contained
Mamba-style SelectiveSSM (no mamba-ssm dependency). Operates on FILE-LEVEL: per file, a sequence
of 12 windows (60 sec @ 5 sec/window), each a mean-pooled 1536-d Perch embedding.
"""
from .model import SelectiveSSM, LightProtoSSM, ResidualSSM
from .dataset import ProtoSSMFileDataset

__all__ = ["SelectiveSSM", "LightProtoSSM", "ResidualSSM", "ProtoSSMFileDataset"]
