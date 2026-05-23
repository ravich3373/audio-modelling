#!/usr/bin/env python3
"""Entry point for Perch-decoder training.

  # cached-feature training (fast, no real mosaic):
  python scripts/perch_decoder_train.py --config configs/perch_decoder.json --experiment_name pd_r1

  # REAL audio-mosaic -> Perch via Ray (mixed windows run through Perch on GPUs 1-2,
  # trainer on GPU 3; unmixed windows reuse cached features):
  python scripts/perch_decoder_train.py --config configs/perch_decoder.json \
      --experiment_name pd_rt1 --on_the_fly --n_perch_actors 2

Run in the `audio dataset` (torch) env; Ray launches the Perch actors in the `perch` env.
"""
import argparse
import os
import sys
sys.path.insert(0, ".")


def main():
    ap = argparse.ArgumentParser(description="Train the Perch-decoder model")
    ap.add_argument("--config", type=str, default=None)
    ap.add_argument("--experiment_name", type=str, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--gpu", type=int, default=None)
    ap.add_argument("--rank_weight", type=float, default=None)
    ap.add_argument("--auc_rank_weight", type=float, default=None)
    ap.add_argument("--auc_rank_cap", type=float, default=None)
    ap.add_argument("--mosaic_prob", type=float, default=None)
    # REAL audio-mosaic -> Perch (Ray)
    ap.add_argument("--on_the_fly", action="store_true", help="mix waveforms and run them through Perch (Ray)")
    ap.add_argument("--n_perch_actors", type=int, default=None)
    ap.add_argument("--visible_gpus", type=str, default="1,2,3", help="GPUs Ray+trainer may use (GPU 0 left for the notebook)")
    ap.add_argument("--wav_cache", type=str, default=None)
    ap.add_argument("--no_wandb", action="store_true")
    ap.add_argument("--wandb", action="store_true")
    args = ap.parse_args()

    # must be set BEFORE importing torch / ray
    if args.on_the_fly:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.visible_gpus

    from src.perch_decoder import (PerchDecoderConfig, run_perch_decoder_training,
                                   run_perch_decoder_training_rt)
    cfg = PerchDecoderConfig.load(args.config) if args.config else PerchDecoderConfig()
    for k in ["experiment_name", "epochs", "batch_size", "lr", "gpu", "rank_weight",
              "auc_rank_weight", "auc_rank_cap", "mosaic_prob"]:
        v = getattr(args, k)
        if v is not None:
            setattr(cfg, k, v)
    if args.no_wandb: cfg.use_wandb = False
    if args.wandb: cfg.use_wandb = True

    if args.on_the_fly:
        cfg.use_ray_perch = True
        if args.n_perch_actors is not None: cfg.n_perch_actors = args.n_perch_actors
        if args.wav_cache is not None: cfg.wav_cache = args.wav_cache
        print(f"=== Perch-decoder [REAL mosaic->Perch/Ray]: {cfg.experiment_name} | epochs={cfg.epochs} "
              f"bs={cfg.batch_size} lr={cfg.lr} rank_w={cfg.rank_weight} mosaic_p={cfg.mosaic_prob} "
              f"| {cfg.n_perch_actors} actors, visible GPUs {args.visible_gpus} ===")
        run_perch_decoder_training_rt(cfg)
    else:
        print(f"=== Perch-decoder [cached]: {cfg.experiment_name} | epochs={cfg.epochs} "
              f"bs={cfg.batch_size} lr={cfg.lr} rank_w={cfg.rank_weight} mosaic_p={cfg.mosaic_prob} ===")
        run_perch_decoder_training(cfg)


if __name__ == "__main__":
    main()
