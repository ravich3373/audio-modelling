#!/usr/bin/env python3
"""Train a DLVM (src/dlvm) on frozen Perch features. One GPU per run (set --gpu); launch several in
parallel for ablations.

  python scripts/dlvm_train.py --experiment_name dlvm_p1_asl_cb --gpu 0 --loss_fn asl --class_balanced true
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root on path


def _bool(s):
    return str(s).lower() in ("1", "true", "yes", "y")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--experiment_name", default=None)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--loss_fn", default=None, choices=[None, "bce", "focal", "asl"])
    ap.add_argument("--class_balanced", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--phase", type=int, default=None)
    ap.add_argument("--no_diagnostics", action="store_true")
    ap.add_argument("--realmosaic", action="store_true",
                    help="E5: real audio mosaic via Ray Perch (uses ALL visible GPUs — actors + trainer)")
    args = ap.parse_args()

    from src.dlvm import DLVMConfig
    cfg = DLVMConfig.load(args.config) if args.config else DLVMConfig()
    if args.experiment_name: cfg.experiment_name = args.experiment_name
    if args.loss_fn: cfg.loss_fn = args.loss_fn
    if args.class_balanced is not None: cfg.class_balanced = _bool(args.class_balanced)
    if args.epochs is not None: cfg.epochs = args.epochs
    if args.lr is not None: cfg.lr = args.lr
    if args.phase is not None: cfg.phase = args.phase
    if args.no_diagnostics: cfg.run_diagnostics = False

    real_mosaic = args.realmosaic or getattr(cfg, "use_real_mosaic", False)
    if real_mosaic:
        # Real-mosaic uses ALL GPUs: n_perch_actors for Perch + 1 for trainer.
        from src.dlvm.trainer import run_dlvm_training_realmosaic
        print(f"=== DLVM-RT {cfg.experiment_name} | REAL audio mosaic ({cfg.n_perch_actors} Perch actors + trainer) ===")
        run_dlvm_training_realmosaic(cfg)
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)          # cached: one visible GPU -> cfg.gpu=0
        cfg.gpu = 0
        from src.dlvm.trainer import run_dlvm_training
        print(f"=== DLVM {cfg.experiment_name} | phase {cfg.phase} | loss={cfg.loss_fn} "
              f"class_balanced={cfg.class_balanced} | lr={cfg.lr} epochs={cfg.epochs} | GPU {args.gpu} ===")
        run_dlvm_training(cfg)


if __name__ == "__main__":
    main()
