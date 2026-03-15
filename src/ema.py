"""Exponential Moving Average (EMA) of model weights with DINO-style cosine schedule.

Decay ramps from decay_start to decay_end over total_steps using cosine annealing:
    decay(t) = decay_end - (decay_end - decay_start) * (1 + cos(pi * t / T)) / 2

Early training: low decay (0.996) → EMA tracks model closely, adapts fast.
Late training: high decay (0.9999) → EMA becomes very smooth, stabilizes.

Reference: Caron et al., "Emerging Properties in Self-Supervised Vision Transformers" (DINO), 2021
"""

import math
import torch
import torch.nn as nn


class ModelEMA:
    """EMA with DINO-style cosine decay schedule.

    Usage:
        ema = ModelEMA(model, decay_start=0.996, decay_end=0.9999, total_steps=N)
        for step, batch in enumerate(loader):
            loss.backward()
            optimizer.step()
            ema.step(model, global_step=step)
    """

    def __init__(self, model: nn.Module, decay: float = 0.994,
                 schedule: str = "constant",
                 decay_start: float = 0.996,
                 decay_end: float = 0.9999, total_steps: int = 1):
        self.decay_constant = decay
        self.schedule = schedule
        self.decay_start = decay_start
        self.decay_end = decay_end
        self.total_steps = max(total_steps, 1)
        self.current_decay = decay if schedule == "constant" else decay_start
        self.shadow = {}
        self.backup = {}

        # Track ALL parameters and buffers (not just requires_grad)
        for name, tensor in model.state_dict().items():
            self.shadow[name] = tensor.clone()

    def _get_decay(self, global_step: int) -> float:
        """Cosine annealing from decay_start to decay_end."""
        progress = min(global_step / self.total_steps, 1.0)
        return self.decay_end - (self.decay_end - self.decay_start) * \
               (1.0 + math.cos(math.pi * progress)) / 2.0

    @torch.no_grad()
    def step(self, model: nn.Module, global_step: int):
        """Update EMA. Supports constant or cosine-scheduled decay."""
        if self.schedule == "constant":
            self.current_decay = self.decay_constant
        else:
            self.current_decay = self._get_decay(global_step)
        d = self.current_decay
        for name, tensor in model.state_dict().items():
            if name in self.shadow:
                if tensor.is_floating_point():
                    self.shadow[name].mul_(d).add_(tensor, alpha=1.0 - d)
                else:
                    # Integer buffers (e.g. num_batches_tracked): just copy
                    self.shadow[name].copy_(tensor)

    def update(self, model: nn.Module, global_step: int = None):
        """Alias for step()."""
        if global_step is not None:
            self.step(model, global_step)
        else:
            d = self.current_decay
            for name, tensor in model.state_dict().items():
                if name in self.shadow:
                    if tensor.is_floating_point():
                        self.shadow[name].mul_(d).add_(tensor, alpha=1.0 - d)
                    else:
                        self.shadow[name].copy_(tensor)

    def state_dict(self) -> dict:
        return {
            "decay_constant": self.decay_constant,
            "schedule": self.schedule,
            "decay_start": self.decay_start,
            "decay_end": self.decay_end,
            "total_steps": self.total_steps,
            "current_decay": self.current_decay,
            "shadow": self.shadow,
        }

    def load_state_dict(self, state: dict):
        self.decay_constant = state.get("decay_constant", self.decay_constant)
        self.schedule = state.get("schedule", self.schedule)
        self.decay_start = state.get("decay_start", self.decay_start)
        self.decay_end = state.get("decay_end", self.decay_end)
        self.total_steps = state.get("total_steps", self.total_steps)
        self.current_decay = state.get("current_decay", state.get("decay", self.current_decay))
        self.shadow = state["shadow"]

    def apply(self, model: nn.Module):
        """Replace model state with EMA state. Call restore() to undo."""
        self.backup = {name: t.clone() for name, t in model.state_dict().items()}
        model.load_state_dict(self.shadow)

    def restore(self, model: nn.Module):
        """Restore original model state after apply()."""
        if self.backup:
            model.load_state_dict(self.backup)
            self.backup = {}

    def copy_to_model(self, target_model: nn.Module):
        """Copy full EMA state into a separate model."""
        target_model.load_state_dict(self.shadow)
