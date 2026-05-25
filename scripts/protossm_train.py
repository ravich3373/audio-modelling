#!/usr/bin/env python3
"""Train ProtoSSM. Run cache builder first if cache missing:
    python -c "from src.protossm.dataset import build_protossm_cache; build_protossm_cache('experiments/perch_eval', 'experiments/perch_eval/manifest.csv', 'experiments/perch_eval/class_map.csv')"
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()
    cfg = json.load(open(args.config))
    cfg["gpu"] = args.gpu
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu); cfg["gpu"] = 0
    from src.protossm.trainer import run_protossm_training
    print(f"=== PROTOSSM {cfg['experiment_name']} | GPU {args.gpu} ===")
    run_protossm_training(cfg)


if __name__ == "__main__":
    main()
