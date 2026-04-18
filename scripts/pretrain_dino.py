#!/usr/bin/env python3
"""Launch DINO self-distillation pre-training for audio classification."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.self_distillation.dino.config import DINOConfig
from src.self_distillation.dino.trainer import run_dino_pretraining


def main():
    parser = argparse.ArgumentParser(description="DINO pre-training")
    parser.add_argument("--config", type=str, default=None,
                        help="Path to DINO config JSON")
    parser.add_argument("--experiment_name", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--gpus", type=str, default=None)
    parser.add_argument("--init_weights", type=str, default=None)
    parser.add_argument("--no_wandb", action="store_true")
    args = parser.parse_args()

    if args.config:
        cfg = DINOConfig.load(args.config)
    else:
        cfg = DINOConfig()

    if args.experiment_name:
        cfg.experiment_name = args.experiment_name
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.lr is not None:
        cfg.lr = args.lr
    if args.gpus:
        cfg.gpus = [int(g) for g in args.gpus.split(",")]
    if args.init_weights:
        cfg.init_weights = args.init_weights
    if args.no_wandb:
        cfg.use_wandb = False

    print(f"DINO Pre-training: {cfg.experiment_name}")
    print(f"Model: {cfg.model_name}")
    print(f"GPU: {cfg.gpus}")
    print(f"Epochs: {cfg.epochs}, BS: {cfg.batch_size}, LR: {cfg.lr}")
    print(f"Crops: {cfg.n_global_crops} global + {cfg.n_local_crops} local")
    print(f"Out dim: {cfg.out_dim}, Hidden: {cfg.hidden_dim}, Bottleneck: {cfg.bottleneck_dim}")

    backbone_path = run_dino_pretraining(cfg)
    print(f"\nBackbone saved: {backbone_path}")
    print(f"Fine-tune with: make train-v3 INIT_FROM=... ")


if __name__ == "__main__":
    main()
