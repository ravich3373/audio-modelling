"""Per-epoch artifact logger.

Saves predictions, losses, augmentation metadata, and model weights
for every epoch. All analysis is done offline from these artifacts.

Storage: experiments_hdd/{experiment_name}/epochs/epoch_{N}/
    train_preds.npz    — per-sample sigmoid predictions + targets + sources
    train_losses.npy   — per-sample loss values
    train_meta.jsonl   — augmentation metadata per sample
    val_preds.npz      — val fold predictions + targets
    val_losses.npy     — val fold per-sample losses
    ss_preds.npz       — soundscape val predictions + targets
    model.pt           — student model weights
    ema_model.pt       — EMA model weights
    gradient_norms.json — per-layer gradient L2 norms
    metrics.json       — epoch summary metrics
"""

import json
import time
from pathlib import Path

import numpy as np
import torch


class EpochLogger:
    """Collects and saves per-epoch training artifacts."""

    def __init__(self, exp_dir: str, save_weights: bool = True):
        self.exp_dir = Path(exp_dir)
        self.save_weights = save_weights
        self.reset()

    def epoch_dir(self, epoch: int) -> Path:
        d = self.exp_dir / "epochs" / f"epoch_{epoch:03d}"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def reset(self):
        """Call at the start of each epoch."""
        self.train_losses = []
        self.train_metas = []
        self.train_preds = []
        self.train_targets = []
        self.train_sources = []

    def log_train_step(self, loss_per_sample: np.ndarray, metas: list,
                       preds: np.ndarray = None, targets: np.ndarray = None):
        """Log one training batch.

        Args:
            loss_per_sample: (B,) per-sample loss values
            metas: list of B metadata dicts
            preds: (B, C) sigmoid predictions (optional)
            targets: (B, C) target labels (optional)
        """
        self.train_losses.append(loss_per_sample)
        self.train_metas.extend(metas)
        if preds is not None:
            self.train_preds.append(preds)
        if targets is not None:
            self.train_targets.append(targets)
        # Extract source tags
        for m in metas:
            self.train_sources.append(m.get("source", "unknown"))

    def save_epoch(self, epoch: int, model=None, ema_model_state=None,
                   val_preds: np.ndarray = None,
                   val_targets: np.ndarray = None,
                   val_losses: np.ndarray = None,
                   ss_preds: np.ndarray = None,
                   ss_targets: np.ndarray = None,
                   gradient_norms: dict = None,
                   extra_metrics: dict = None):
        """Save all accumulated artifacts for this epoch."""
        d = self.epoch_dir(epoch)
        t0 = time.time()

        # Train losses
        if self.train_losses:
            np.save(d / "train_losses.npy", np.concatenate(self.train_losses))

        # Train metadata
        if self.train_metas:
            with open(d / "train_meta.jsonl", "w") as f:
                for m in self.train_metas:
                    f.write(json.dumps(m, default=_json_default) + "\n")

        # Train predictions
        if self.train_preds:
            save_dict = {
                "preds": np.concatenate(self.train_preds),
                "targets": np.concatenate(self.train_targets),
            }
            if self.train_sources:
                # Encode sources as integers for compact storage
                source_map = {"train_audio": 0, "mosaic": 1, "soundscape": 2, "unknown": 3}
                source_ids = np.array([source_map.get(s, 3) for s in self.train_sources],
                                      dtype=np.int8)
                save_dict["sources"] = source_ids
            np.savez_compressed(d / "train_preds.npz", **save_dict)

        # Val predictions
        if val_preds is not None:
            np.savez_compressed(d / "val_preds.npz",
                                preds=val_preds, targets=val_targets)

        # Val losses
        if val_losses is not None:
            np.save(d / "val_losses.npy", val_losses)

        # Soundscape val predictions
        if ss_preds is not None:
            np.savez_compressed(d / "ss_preds.npz",
                                preds=ss_preds, targets=ss_targets)

        # Student model weights
        if self.save_weights and model is not None:
            state = model.module.state_dict() if hasattr(model, 'module') else model.state_dict()
            torch.save(state, d / "model.pt")

        # EMA model weights
        if ema_model_state is not None:
            torch.save(ema_model_state, d / "ema_model.pt")

        # Gradient norms
        if gradient_norms is not None:
            with open(d / "gradient_norms.json", "w") as f:
                json.dump(gradient_norms, f, indent=2, default=_json_default)

        # Extra metrics
        if extra_metrics:
            with open(d / "metrics.json", "w") as f:
                json.dump(extra_metrics, f, indent=2, default=_json_default)

        elapsed = time.time() - t0
        total_mb = sum(f.stat().st_size for f in d.iterdir()) / 1e6
        print(f"  EpochLogger: saved epoch {epoch} ({total_mb:.1f} MB, {elapsed:.1f}s)")


def _json_default(obj):
    """JSON serializer for numpy types."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)
