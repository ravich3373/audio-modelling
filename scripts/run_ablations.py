#!/usr/bin/env python3
"""Run ablation experiments efficiently across 4 GPUs.

Usage:
    # Smoke test all configs (1 epoch each, catches crashes)
    python scripts/run_ablations.py --mode smoke

    # Run a specific group
    python scripts/run_ablations.py --mode full --group loss

    # Run all groups sequentially (each group parallel across 4 GPUs)
    python scripts/run_ablations.py --mode full

    # List all configs and groups
    python scripts/run_ablations.py --mode list
"""

import argparse
import subprocess
import sys
import os
import json
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

CONFIGS_DIR = Path("configs/ablation")
N_GPUS = 4

# Define groups — order matters (cheapest/most-likely-to-break first)
GROUPS = {
    "loss":        ["loss_focal", "loss_bce"],
    "ema":         ["ema_on", "ema_off"],
    "preproc":     ["preproc_perch_mel", "preproc_legacy_mel"],
    "aug":         ["aug_full", "aug_no_mosaic", "aug_no_mixup",
                    "aug_mixup_interpolate", "aug_db_gain"],
    "backbone":    ["backbone_effnetv2s", "backbone_effnetb3",
                    "backbone_vit_s14_imagenet", "backbone_vit_s14_dino"],
    "head":        ["head_attention_pool", "head_protopnet", "head_dense"],
    "init":        ["init_vit_dinov2_pretrained", "init_vit_our_dino",
                    "init_vit_scratch"],
    "best":        ["best_effnet_protopnet", "best_effnetb3_protopnet",
                    "best_vit_dino_init"],
}


def run_one_experiment(config_path: str, gpu_id: int, epochs: int,
                       experiment_prefix: str = "", use_wandb: bool = True,
                       wandb_group: str = ""):
    """Run a single training experiment. Returns (name, success, message)."""
    name = Path(config_path).stem
    exp_name = f"{experiment_prefix}{name}" if experiment_prefix else name

    cmd = [
        sys.executable, "scripts/train.py",
        "--config", config_path,
        "--experiment_name", exp_name,
        "--gpus", str(gpu_id),
        "--epochs", str(epochs),
    ]
    if not use_wandb:
        cmd.append("--no_wandb")

    env = os.environ.copy()
    if wandb_group:
        env["WANDB_RUN_GROUP"] = wandb_group

    t0 = time.time()
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=7200, env=env,
        )
        elapsed = time.time() - t0
        if result.returncode == 0:
            # Extract final metrics from output
            last_lines = result.stdout.strip().split("\n")[-5:]
            return (name, True, f"OK ({elapsed:.0f}s)\n  " + "\n  ".join(last_lines))
        else:
            error = result.stderr.strip().split("\n")[-3:]
            return (name, False, f"FAILED ({elapsed:.0f}s)\n  " + "\n  ".join(error))
    except subprocess.TimeoutExpired:
        return (name, False, "TIMEOUT (>2h)")
    except Exception as e:
        return (name, False, f"ERROR: {e}")


def run_group_parallel(group_name: str, config_names: list, epochs: int,
                       prefix: str = "", use_wandb: bool = True):
    """Run a group of configs in parallel across N_GPUS."""
    configs = [(CONFIGS_DIR / f"{name}.json", name) for name in config_names]

    # Verify all configs exist
    missing = [name for path, name in configs if not path.exists()]
    if missing:
        print(f"  WARNING: Missing configs: {missing}")
        configs = [(p, n) for p, n in configs if p.exists()]

    if not configs:
        print(f"  No configs to run for group '{group_name}'")
        return []

    print(f"\n{'='*60}")
    print(f"GROUP: {group_name} ({len(configs)} configs, {N_GPUS} GPUs)")
    print(f"{'='*60}")
    for path, name in configs:
        print(f"  {name}")

    results = []

    # Run in batches of N_GPUS
    for batch_start in range(0, len(configs), N_GPUS):
        batch = configs[batch_start:batch_start + N_GPUS]
        print(f"\n  Batch {batch_start // N_GPUS + 1}: "
              f"{[n for _, n in batch]}")

        futures = {}
        with ProcessPoolExecutor(max_workers=len(batch)) as executor:
            for gpu_id, (config_path, name) in enumerate(batch):
                future = executor.submit(
                    run_one_experiment,
                    str(config_path), gpu_id, epochs, prefix,
                    use_wandb, f"ablation/{group_name}",
                )
                futures[future] = name

            for future in as_completed(futures):
                name, success, msg = future.result()
                status = "PASS" if success else "FAIL"
                print(f"  [{status}] {name}: {msg}")
                results.append((name, success, msg))

    return results


def smoke_test_all():
    """Run all configs for 1 epoch to catch crashes."""
    print("SMOKE TEST: 1 epoch each, all configs")
    print(f"Running across {N_GPUS} GPUs\n")

    all_configs = sorted(CONFIGS_DIR.glob("*.json"))
    config_names = [c.stem for c in all_configs]

    results = run_group_parallel(
        "smoke_test", config_names, epochs=1,
        prefix="smoke_", use_wandb=False,
    )

    # Summary
    passed = sum(1 for _, s, _ in results if s)
    failed = sum(1 for _, s, _ in results if not s)
    print(f"\n{'='*60}")
    print(f"SMOKE TEST RESULTS: {passed} passed, {failed} failed")
    print(f"{'='*60}")

    if failed > 0:
        print("\nFailed configs:")
        for name, success, msg in results:
            if not success:
                print(f"  {name}: {msg}")

    return failed == 0


def run_full_ablation(group_filter: str = None):
    """Run full ablation (15 epochs) group by group."""
    for group_name, config_names in GROUPS.items():
        if group_filter and group_name != group_filter:
            continue
        run_group_parallel(
            group_name, config_names, epochs=15,
            use_wandb=True,
        )


def list_configs():
    """List all configs organized by group."""
    print("ABLATION CONFIGS\n")
    for group_name, config_names in GROUPS.items():
        print(f"Group: {group_name}")
        for name in config_names:
            path = CONFIGS_DIR / f"{name}.json"
            exists = "OK" if path.exists() else "MISSING"
            deps = ""
            if path.exists():
                cfg = json.load(open(path))
                iw = cfg.get("init_weights", "")
                if iw:
                    dep_exists = Path(iw).exists()
                    deps = f" ← init: {iw} ({'OK' if dep_exists else 'MISSING'})"
            print(f"  [{exists}] {name}{deps}")
        print()


def main():
    parser = argparse.ArgumentParser(description="Run ablation experiments")
    parser.add_argument("--mode", choices=["smoke", "full", "list"],
                        default="list")
    parser.add_argument("--group", type=str, default=None,
                        help="Run only this group (for --mode full)")
    parser.add_argument("--gpus", type=int, default=4,
                        help="Number of GPUs to use")
    args = parser.parse_args()

    global N_GPUS
    N_GPUS = args.gpus

    if args.mode == "list":
        list_configs()
    elif args.mode == "smoke":
        success = smoke_test_all()
        sys.exit(0 if success else 1)
    elif args.mode == "full":
        run_full_ablation(args.group)


if __name__ == "__main__":
    main()
