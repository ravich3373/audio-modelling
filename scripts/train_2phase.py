#!/usr/bin/env python3
"""Two-phase final training:
  Phase 1: train on focal + ss_train (annotated data) with audio-mosaic + augs + BNM
           (uses run_dlvm_training_realmosaic with use_audio_aug=True)
  Phase 2: Stage-2 self-distillation on the 84k unlabelled soundscape windows
           (uses run_dlvm_training with use_self_distill=True, teacher_ckpt = Phase 1 best)

Each phase runs to completion before the next starts.

Usage:
  python scripts/train_2phase.py --config_phase1 configs/<phase1>.json [--phase2_epochs 30]
"""
import os, sys, json, argparse, copy
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config_phase1", required=True,
                    help="Phase-1 config (real-mosaic + audio_aug). Phase 2 derived from it.")
    ap.add_argument("--phase2_epochs", type=int, default=30,
                    help="Phase 2 epochs (self-distill on 84k unlabelled)")
    ap.add_argument("--phase2_lr", type=float, default=1e-4,
                    help="Phase 2 learning rate (low — fine-tuning the teacher)")
    ap.add_argument("--skip_phase1", action="store_true",
                    help="Use already-trained Phase 1; only run Phase 2 from --teacher_ckpt")
    ap.add_argument("--teacher_ckpt", default=None,
                    help="If --skip_phase1: path to teacher checkpoint")
    args = ap.parse_args()

    # ---- Phase 1 ----
    p1_cfg = json.load(open(args.config_phase1))
    p1_name = p1_cfg["experiment_name"]
    p1_dir = Path("experiments_hdd") / p1_name
    p1_best = p1_dir / "best_model.pt"

    if not args.skip_phase1:
        print(f"[2phase] === Phase 1: {p1_name} ===")
        from src.dlvm import DLVMConfig
        from src.dlvm.trainer import run_dlvm_training_realmosaic
        cfg = DLVMConfig.load(args.config_phase1)
        # cfg.gpu can be -1 for auto (after Perch actors take their GPUs)
        run_dlvm_training_realmosaic(cfg)
        if not p1_best.exists():
            raise RuntimeError(f"Phase 1 did not produce {p1_best}")
        print(f"[2phase] Phase 1 done. Best ckpt: {p1_best}")
    else:
        if args.teacher_ckpt: p1_best = Path(args.teacher_ckpt)
        if not p1_best.exists():
            raise RuntimeError(f"--skip_phase1 but teacher ckpt {p1_best} not found")
        print(f"[2phase] Skipping Phase 1. Using teacher: {p1_best}")

    # ---- Phase 2: self-distill on unlabelled soundscapes ----
    p2_cfg = copy.deepcopy(p1_cfg)
    p2_cfg["experiment_name"] = f"{p1_name}_p2"
    p2_cfg["use_real_mosaic"] = False                            # Phase 2 uses cached / unlabeled stream
    p2_cfg["use_self_distill"] = True
    p2_cfg["teacher_ckpt"] = str(p1_best)
    p2_cfg["init_from_teacher"] = True                            # Stage-2: continue from teacher weights
    p2_cfg["self_distill_weight"] = 1.0
    p2_cfg["epochs"] = args.phase2_epochs
    p2_cfg["lr"] = args.phase2_lr
    # Augs are not relevant in Phase 2 (cached, no waveform pipeline)
    p2_cfg["use_audio_aug"] = False

    cfg_p2_path = Path("configs") / f"{p2_cfg['experiment_name']}.json"
    json.dump(p2_cfg, open(cfg_p2_path, "w"), indent=2)
    print(f"[2phase] === Phase 2: {p2_cfg['experiment_name']} ===")
    print(f"   config -> {cfg_p2_path}")
    print(f"   teacher -> {p1_best}")

    from src.dlvm import DLVMConfig
    from src.dlvm.trainer import run_dlvm_training
    cfg2 = DLVMConfig.load(cfg_p2_path)
    cfg2.gpu = 0                                                   # Phase 2 only needs 1 GPU
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    run_dlvm_training(cfg2)

    p2_dir = Path("experiments_hdd") / p2_cfg["experiment_name"]
    p2_best = json.load(open(p2_dir / "best_metric.json"))
    p1_best_metric = json.load(open(p1_dir / "best_metric.json"))
    print(f"\n[2phase] === FINAL RESULTS ===")
    print(f"  Phase 1 ({p1_name}): ss_auc {p1_best_metric.get('ss_auc'):.4f} "
          f"full_auc {p1_best_metric.get('full_auc', 0):.4f}")
    print(f"  Phase 2 ({p2_cfg['experiment_name']}): ss_auc {p2_best.get('ss_auc'):.4f} "
          f"full_auc {p2_best.get('full_auc', 0):.4f}")
    delta = p2_best.get('ss_auc', 0) - p1_best_metric.get('ss_auc', 0)
    print(f"  Δ Phase 2 over Phase 1: {delta:+.4f}")
    return p2_best


if __name__ == "__main__":
    main()
