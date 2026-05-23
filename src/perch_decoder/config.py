"""Config for the Perch-decoder paradigm: a transformer decoder trained on
PRECOMPUTED Perch 2.0 features (spatial embedding + protohead logits + metadata)
mapping to audio dataset class probabilities.

Mirrors the save/load convention of src/config.py and src/self_distillation/dino/config.py.
"""
from dataclasses import dataclass, field, asdict
from pathlib import Path
import json


@dataclass
class PerchDecoderConfig:
    # ---- paths (precomputed Perch features live here) ----
    feat_dir: str = "experiments/perch_eval"   # shards/, windows.csv, windows_multihot.npy, class_map.csv
    data_dir: str = "data"
    output_dir: str = "experiments_hdd"

    # ---- input dims (Perch 2.0) ----
    spatial_dim: int = 1536          # spatial-embedding channel dim
    n_spatial_tokens: int = 64       # 16 time x 4 freq
    perch_logits_dim: int = 14795    # protohead output dim
    num_classes: int = 234
    use_perch_logits: bool = True    # feed the 14795 protohead vector as a token
    use_metadata: bool = True        # feed hour / site / month tokens
    use_perch_prior: bool = True     # add gathered Perch logits (covered classes) as a learned additive prior

    # ---- transformer decoder (Query2Label / ML-Decoder style) ----
    d_model: int = 384
    nhead: int = 8
    dim_feedforward: int = 1536
    n_encoder_layers: int = 2        # self-attention over the memory tokens (0 = none)
    n_decoder_layers: int = 3        # class-query cross-attention layers
    dropout: float = 0.1
    proj_dropout: float = 0.1        # dropout on the projected input tokens

    # ---- loss ----
    loss_fn: str = "focal"           # "focal" or "bce"
    focal_gamma: float = 2.0
    focal_alpha: float = 0.25
    label_smoothing: float = 0.0
    bce_weight: float = 1.0
    rank_weight: float = 0.0         # WITHIN-sample pairwise rank (wrong geometry for macro-AUC; default off)
    auc_rank_weight: float = 0.0     # CROSS-sample per-class AUC rank (correct macro-AUC surrogate)
    auc_rank_cap: float = 0.0        # clamp any single pair's softplus (>0 = noise-safe); 0 = off

    # ---- mosaic (OR labels) ----
    mosaic_prob: float = 0.5
    mosaic_max_sources: int = 4
    mosaic_beta_binomial_alpha: float = 1.0
    mosaic_beta_binomial_beta: float = 1.0
    mosaic_dirichlet_concentration: float = 2.0
    perch_gain_min: float = 0.15            # per-source peak-normalize target (Perch style)
    perch_gain_max: float = 0.25

    # ---- REAL audio-mosaic -> Perch via Ray (on-the-fly) ----
    # When True, genuinely-mixed windows (n>=2 sources) are mixed as WAVEFORMS and run
    # through Perch 2.0 (Ray actors in the `perch` env); unmixed windows reuse cached
    # features (hybrid, so Perch isn't the bottleneck). When False, trains on cached
    # features only (no real mosaic).
    use_ray_perch: bool = False
    n_perch_actors: int = 2
    perch_gpu_fraction: float = 1.0  # GPU fraction per Perch actor; <1 packs multiple actors/GPU (Perch is overhead-bound)
    perch_mem_mb: int = 0            # >0: hard-cap each Perch actor's GPU memory so actors+trainer share a GPU without OOM                 # Perch actors (1 GPU each); trainer uses the next GPU
    perch_env: str = "perch"                # conda env for the Perch actors
    trainer_gpu_index: int = -1             # torch device index (visible); -1 => n_perch_actors
    prefetch_batches: int = 3               # in-flight Perch futures (overlap Perch with training)
    wav_cache: str = ""                     # optional (N,160000) fp16 memmap of window waveforms

    # ---- training ----
    epochs: int = 30
    batch_size: int = 256
    lr: float = 3e-4
    min_lr: float = 1e-6
    weight_decay: float = 0.05
    scheduler: str = "cosine"        # "cosine" (+ warmup) or "none"
    warmup_epochs: int = 2
    clip_grad: float = 5.0

    # ---- data split ----
    train_sources: list = field(default_factory=lambda: ["train_audio", "ss_train"])
    val_source: str = "ss_val"
    val_fold: int = -1               # -1 = use ALL train_audio folds (phase-1 "all annotated data")
    mosaic_eval_dir: str = ""        # focal-mosaic eval features (build_eval_split.py); "" -> feat_dir/mosaic_eval
    eval_split: str = ""             # held-out eval split json (build_eval_split.py); "" -> feat_dir/eval_split.json
    use_eval_split: bool = True      # exclude eval_split.train_exclude_rows from training (avoid leakage)
    run_diagnostics: bool = True     # at end of training, run diagnostics.run_diagnostics on the best checkpoint

    # ---- EMA ----
    use_ema: bool = True
    ema_decay: float = 0.999

    # ---- infra ----
    preload_logits: bool = True      # load logits (~4GB) into RAM; spatial stays memmap (~27GB)
    num_workers: int = 16
    pin_memory: bool = True
    gpu: int = 0                     # single GPU (the model is tiny; data IO dominates)
    mixed_precision: bool = True
    best_metric: str = "ss_auc"

    # ---- tracking ----
    experiment_name: str = "perch_decoder"
    wandb_project: str = "perch-distill"
    use_wandb: bool = False
    seed: int = 42

    def save(self, path: str):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "PerchDecoderConfig":
        with open(path) as f:
            d = json.load(f)
        known = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in d.items() if k in known})
