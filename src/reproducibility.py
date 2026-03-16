"""Capture everything needed to reproduce an experiment."""

import os
import sys
import json
import hashlib
import subprocess
from pathlib import Path
from datetime import datetime


def get_git_info() -> dict:
    """Get current git commit, branch, and dirty status."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
        dirty = bool(subprocess.check_output(
            ["git", "status", "--porcelain"], stderr=subprocess.DEVNULL
        ).decode().strip())
        diff = ""
        if dirty:
            diff = subprocess.check_output(
                ["git", "diff", "--stat"], stderr=subprocess.DEVNULL
            ).decode().strip()
        return {"commit": commit, "branch": branch, "dirty": dirty, "diff_stat": diff}
    except Exception:
        return {"commit": "unknown", "branch": "unknown", "dirty": None}


def get_env_info() -> dict:
    """Capture Python and key package versions."""
    import torch
    versions = {
        "python": sys.version,
        "pytorch": torch.__version__,
        "cuda": torch.version.cuda or "none",
    }
    try:
        import timm
        versions["timm"] = timm.__version__
    except ImportError:
        pass
    try:
        import wandb
        versions["wandb"] = wandb.__version__
    except ImportError:
        pass
    return versions


def file_checksum(path: str, algo: str = "md5") -> str:
    """Compute checksum of a file."""
    path = Path(path)
    if not path.exists():
        return "missing"
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def save_manifest(exp_dir: str, cfg, argv: list = None):
    """Save a reproducibility manifest for this experiment.

    Call at the start of training, after config is finalized.
    """
    exp_dir = Path(exp_dir)
    data_dir = Path(cfg.data_dir) if hasattr(cfg, "data_dir") else Path("data")

    manifest = {
        "timestamp": datetime.now().isoformat(),
        "command": " ".join(argv or sys.argv),
        "cwd": os.getcwd(),
        "git": get_git_info(),
        "env": get_env_info(),
        "data_checksums": {
            "train_folds.csv": file_checksum(data_dir / "train_folds.csv"),
            "soundscape_train.csv": file_checksum(data_dir / "soundscape_train.csv"),
            "soundscape_val.csv": file_checksum(data_dir / "soundscape_val.csv"),
            "taxonomy.csv": file_checksum(data_dir / "taxonomy.csv"),
        },
    }

    # Init weights checksum if specified
    init_weights = getattr(cfg, "init_weights", "")
    if init_weights:
        manifest["init_weights_checksum"] = file_checksum(init_weights)

    with open(exp_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
