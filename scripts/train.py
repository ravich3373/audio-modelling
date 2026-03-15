#!/usr/bin/env python3
"""Launch a training run for audio classification."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import TrainConfig
from src.trainer import run_training


def main():
    parser = argparse.ArgumentParser(description="Train audio classifier")
    parser.add_argument("--config", type=str, default=None,
                        help="Path to config JSON file")
    parser.add_argument("--experiment_name", type=str, default=None)
    parser.add_argument("--model_name", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--val_fold", type=int, default=None)
    parser.add_argument("--gpus", type=str, default=None,
                        help="Comma-separated GPU IDs, e.g. '0,1,2,3'")
    parser.add_argument("--no_wandb", action="store_true")
    parser.add_argument("--no_sed", action="store_true",
                        help="Disable SED, use simple classifier")
    parser.add_argument("--no_soundscapes", action="store_true",
                        help="Disable joint training with soundscape data")
    parser.add_argument("--resume", type=str, default=None,
                        help="Resume from checkpoint dir (e.g. experiments/v2_fold0)")
    parser.add_argument("--init_weights", type=str, default=None,
                        help="Initialize model weights from .pt file (fresh optimizer/scheduler)")
    parser.add_argument("--loss", type=str, default=None,
                        choices=["bce", "focal"],
                        help="Loss function (default: focal)")
    parser.add_argument("--no_class_weights", action="store_true",
                        help="Disable sqrt-based class rebalancing")
    args = parser.parse_args()

    # Load or create config
    if args.config:
        cfg = TrainConfig.load(args.config)
    else:
        cfg = TrainConfig()

    # Override with CLI args
    if args.experiment_name:
        cfg.experiment_name = args.experiment_name
    if args.model_name:
        cfg.model_name = args.model_name
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.lr is not None:
        cfg.lr = args.lr
    if args.val_fold is not None:
        cfg.val_fold = args.val_fold
    if args.gpus:
        cfg.gpus = [int(g) for g in args.gpus.split(",")]
    if args.no_wandb:
        cfg.use_wandb = False
    if args.no_sed:
        cfg.use_sed = False
    if args.no_soundscapes:
        cfg.use_soundscapes = False
    if args.resume:
        cfg.resume_from = args.resume
    if args.init_weights:
        cfg.init_weights = args.init_weights
    if args.loss:
        cfg.loss_fn = args.loss
    if args.no_class_weights:
        cfg.use_class_weights = False

    print(f"Experiment: {cfg.experiment_name}")
    print(f"Model: {cfg.model_name}")
    print(f"GPUs: {cfg.gpus}")
    print(f"Epochs: {cfg.epochs}, BS: {cfg.batch_size}, LR: {cfg.lr}")

    run_training(cfg)


if __name__ == "__main__":
    main()
