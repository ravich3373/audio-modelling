#!/usr/bin/env python3
"""Phase 3 — Mean Teacher + FixMatch on labelled + 84k unlabelled ss windows."""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--gpu", type=int, default=0,
                    help="Cached path: single GPU index. Ignored when use_real_mosaic=true.")
    ap.add_argument("--visible_gpus", default=None,
                    help="Real-audio path: comma-separated CUDA_VISIBLE_DEVICES (e.g. '0,1'). "
                         "Last index becomes the trainer, others run Perch actors.")
    args = ap.parse_args()

    from src.dlvm import DLVMConfig
    cfg = DLVMConfig.load(args.config)

    if getattr(cfg, "use_real_mosaic", False):
        # Real-audio path: needs n_perch_actors + 1 trainer GPUs. Set CUDA_VISIBLE_DEVICES so
        # parallel runs don't fight over devices; trainer index is last visible.
        if args.visible_gpus:
            os.environ["CUDA_VISIBLE_DEVICES"] = args.visible_gpus
            n_vis = len(args.visible_gpus.split(","))
            cfg.trainer_gpu_index = n_vis - 1                        # last visible = trainer
            if cfg.n_perch_actors > n_vis - 1:
                print(f"[launch] WARNING: n_perch_actors={cfg.n_perch_actors} > visible-1={n_vis-1}; "
                      f"clipping to {n_vis - 1}.")
                cfg.n_perch_actors = n_vis - 1
        cfg.gpu = cfg.trainer_gpu_index if cfg.trainer_gpu_index >= 0 else 0
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu); cfg.gpu = 0

    raw = json.load(open(args.config))
    p3_cfg = {
        "teacher_ckpt": raw["teacher_ckpt"],                                 # required
        "ema_decay": raw.get("p3_ema_decay", 0.999),
        "unlabelled_weight": raw.get("p3_unlabelled_weight", 0.5),
        "confidence_tau": raw.get("p3_confidence_tau", 0.6),
        "unlabelled_batch_size": raw.get("p3_unlabelled_batch_size", 256),
        "sharpen_teacher_temp": raw.get("p3_sharpen_teacher_temp", 0.5),
    }

    # Dispatch: use the real-audio (submission-eligible) path when use_real_mosaic is on,
    # else fall back to the cached feature-mosaic trainer for fast ablations only.
    if getattr(cfg, "use_real_mosaic", False):
        from src.dlvm.phase3_real_audio_trainer import run_dlvm_phase3_real_audio
        print(f"=== PHASE3 REAL-AUDIO MEAN-TEACHER {cfg.experiment_name} | "
              f"trainer GPU (visible-relative): {cfg.trainer_gpu_index} | p3={p3_cfg} ===")
        run_dlvm_phase3_real_audio(cfg, p3_cfg)
    else:
        from src.dlvm.phase3_trainer import run_dlvm_phase3_mean_teacher
        print(f"=== PHASE3 CACHED MEAN-TEACHER (DEV HACK, NOT SUBMISSION-ELIGIBLE) "
              f"{cfg.experiment_name} | GPU {args.gpu} | p3={p3_cfg} ===")
        run_dlvm_phase3_mean_teacher(cfg, p3_cfg)


if __name__ == "__main__":
    main()
