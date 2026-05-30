#!/usr/bin/env python3
"""Stage 1 entry: train adapted Perch protohead on cached spatial features."""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--exp_dir", default="experiments_hdd/perch_distill/stage1_v1")
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    from src.perch_distill.stage1_trainer import run_stage1
    cfg = dict(
        feat_dir="experiments/perch_eval",
        perch_protohead_npz="experiments_hdd/perch_distill/perch_protohead.npz",
        class_map_csv="experiments/perch_eval/class_map.csv",
        exp_dir=args.exp_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        num_workers=8,
        gpu=0,                                                                # CUDA_VISIBLE_DEVICES set above
        seed=42,
    )
    print(f"=== STAGE 1 | {args.exp_dir} | GPU {args.gpu} ===")
    run_stage1(cfg)


if __name__ == "__main__":
    main()
