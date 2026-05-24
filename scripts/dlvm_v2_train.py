#!/usr/bin/env python3
"""Train a LEVM (src/dlvm_v2) on frozen Perch features. One GPU per run (set --gpu); launch several
in parallel for seed-pair ablations.

Example:
  python scripts/dlvm_v2_train.py --config configs/dlvm_v2_default.json --gpu 0
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--experiment_name", default=None)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--no_diagnostics", action="store_true")
    args = ap.parse_args()

    from src.dlvm_v2 import LEVMConfig
    cfg = LEVMConfig.load(args.config) if args.config else LEVMConfig()
    if args.experiment_name: cfg.experiment_name = args.experiment_name
    if args.epochs is not None: cfg.epochs = args.epochs
    if args.lr is not None: cfg.lr = args.lr
    if args.no_diagnostics: cfg.run_diagnostics = False

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    cfg.gpu = 0
    from src.dlvm_v2.trainer import run_levm_training
    print(f"=== LEVM {cfg.experiment_name} | lr={cfg.lr} ep={cfg.epochs} | GPU {args.gpu} | "
          f"K={cfg.num_prototypes} z={cfg.num_canonical} y1={cfg.num_classes} ===")
    run_levm_training(cfg)


if __name__ == "__main__":
    main()
