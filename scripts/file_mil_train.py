#!/usr/bin/env python3
"""Train DLVM with file-level MIL loss.

Usage:
  python scripts/file_mil_train.py --config configs/file_mil_default.json --gpu 0
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--experiment_name", default=None)
    args = ap.parse_args()

    from src.dlvm import DLVMConfig
    cfg = DLVMConfig.load(args.config)
    if args.experiment_name: cfg.experiment_name = args.experiment_name
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    cfg.gpu = 0

    # Pull MIL-specific knobs from the config JSON (not in DLVMConfig dataclass)
    cfg_dict = json.loads(open(args.config).read())
    mil_cfg = {
        "agg": cfg_dict.get("mil_agg", "linear_softmax"),
        "lambda_window": cfg_dict.get("mil_lambda_window", 0.0),
        "label_smoothing": cfg_dict.get("mil_label_smoothing", 0.0),
        "file_batch_size": cfg_dict.get("mil_file_batch_size", 8),
    }

    from src.file_mil.trainer import run_file_mil_training
    print(f"=== FILE-MIL {cfg.experiment_name} | GPU {args.gpu} | mil={mil_cfg} ===")
    run_file_mil_training(cfg, mil_cfg)


if __name__ == "__main__":
    main()
