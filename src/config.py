"""Configuration management for audio classification experiments."""

from dataclasses import dataclass, field, asdict
from pathlib import Path
import json


@dataclass
class AudioConfig:
    sample_rate: int = 32000
    duration: float = 5.0
    n_mels: int = 128
    n_fft: int = 1024
    hop_length: int = 320  # stride = sr // frame_rate = 32000 // 100
    fmin: int = 60
    fmax: int = 16000
    power: float = 1.0     # 1.0 = magnitude spectrogram (Perch 2.0), 2.0 = power
    # Mel scaling: "perch" = scalar*log(max(x,floor)), "db_zscore" = AmplitudeToDB + z-score
    mel_scaling: str = "perch"
    mel_log_floor: float = 1e-2
    mel_log_scalar: float = 0.1


@dataclass
class AugmentConfig:
    mixup_alpha: float = 0.5
    mixup_prob: float = 0.75
    # Mixup label mode: "interpolate" = weighted avg, "or" = union (Perch style)
    mixup_label_mode: str = "or"
    time_mask_max: int = 50
    freq_mask_max: int = 27
    # Waveform augmentations
    noise_prob: float = 0.5
    noise_snr_min: float = 5.0
    noise_snr_max: float = 30.0
    # Gain normalization: "perch" = normalize to random peak, "db" = random dB gain
    gain_mode: str = "perch"
    gain_prob: float = 0.5
    gain_min_db: float = -12.0
    gain_max_db: float = 12.0
    # Perch-style gain normalization
    perch_gain_min: float = 0.15
    perch_gain_max: float = 0.25
    perch_gain_eps: float = 0.01
    # Spectrogram resize crop
    resize_crop_prob: float = 0.5
    resize_crop_min: float = 0.8
    # Mosaic augmentation (synthetic multi-species soundscapes, Perch 2.0 style)
    mosaic_prob: float = 0.5
    mosaic_ratio: float = 1.0  # mosaic samples as fraction of train_audio (1.0=equal, 0.25=quarter)
    mosaic_max_sources: int = 4
    mosaic_beta_binomial_alpha: float = 1.0  # alpha=beta=1 → uniform number of sources
    mosaic_beta_binomial_beta: float = 1.0
    mosaic_dirichlet_concentration: float = 2.0  # asymmetric mixing; per-source gain norm prevents inaudibility
    # Vocal detector: "energy", "spectral_flux", "pcen", "ml" (extensible)
    mosaic_vocal_detector: str = "energy"
    # Probability of using VAD-guided crop vs pure random crop
    vad_crop_prob: float = 0.7  # 0.7 = 70% VAD guided, 30% random
    mosaic_vocal_detector_kwargs: dict = field(default_factory=lambda: {
        "threshold_db": -20.0,
    })


@dataclass
class TrainConfig:
    # Paths
    data_dir: str = "data"
    output_dir: str = "experiments_hdd"

    # Model
    model_name: str = "tf_efficientnetv2_s"
    pretrained: bool = True
    num_classes: int = 234
    use_sed: bool = True  # Sound Event Detection head
    head_type: str = "attention_pool"  # "attention_pool", "protopnet", "dense"
    head_kwargs: dict = field(default_factory=dict)  # extra args for head (e.g. num_prototypes)
    head_dropout: float = 0.3  # dropout rate for classification head

    # Training
    epochs: int = 30
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4  # default for fine-tuning. DINOv3 pretraining uses 0.04
    layerwise_lr_decay: float = 0.98  # per-layer LR decay (deeper = lower LR). 1.0 = uniform
    patch_embed_lr_mult: float = 0.2  # extra multiplier for patch embedding layer
    scheduler: str = "cosine"
    warmup_epochs: int = 2
    label_smoothing: float = 0.05

    # Loss
    loss_fn: str = "focal"  # "bce" or "focal"
    focal_gamma: float = 2.0
    focal_alpha: float = 0.25

    # Class rebalancing
    use_class_weights: bool = True  # sqrt-based sampling weights

    # EMA
    use_ema: bool = True
    ema_decay: float = 0.994           # constant momentum (DINOv3 style)
    ema_schedule: str = "constant"      # "constant" or "cosine"
    ema_decay_start: float = 0.996      # only used if ema_schedule="cosine"
    ema_decay_end: float = 0.9999       # only used if ema_schedule="cosine"

    # Online teacher (Perch 2.0 noisy student): EMA model provides soft labels per batch
    use_online_teacher: bool = True
    teacher_loss_weight: float = 1.0  # λ: weight for teacher loss vs hard label loss

    # Anti-collapse mechanisms (DINOv2/v3 style)
    # They work for softmax-over-prototypes (DINO) but not independent sigmoids.
    teacher_centering: bool = False
    teacher_center_momentum: float = 0.9
    teacher_temp_start: float = 1.0      # 1.0 = no sharpening (Perch 2.0 style)
    teacher_temp_end: float = 1.0        # 1.0 = no sharpening
    teacher_temp_warmup_epochs: int = 10  # epochs to warm up from start to end
    student_temperature: float = 1.0     # student sigmoid(logits/τ), 1.0 = standard
    koleo_loss_weight: float = 0.1       # KoLeo feature uniformity regularization
    use_gram_anchoring: bool = False     # GRAM anchoring (DINOv3, not used during distillation)
    freeze_last_layer_epochs: int = 0    # freeze head scoring layer for N epochs
    freeze_backbone_epochs: int = 0      # freeze backbone for N epochs (train head only)
    weight_decay_end: float = 0.04       # weight decay end value (DINOv3: constant 0.04)

    # Multi-head taxonomy prediction (Perch 2.0 style)
    use_taxonomy_heads: bool = False     # add genus + class-level auxiliary heads
    taxonomy_loss_weight: float = 0.5    # weight for taxonomy heads vs main species head
    taxonomy_stop_gradient: bool = True  # stop_gradient on embedding for taxonomy heads (Perch style)

    # Source prediction (Perch 2.0 — instance discrimination)
    use_source_prediction: bool = False  # predict which recording a 5s crop came from
    source_pred_weight: float = 0.5      # loss weight
    source_pred_rank: int = 128          # low-rank bottleneck (full is too large for ~28K classes)

    # Best checkpoint selection metric
    best_metric: str = "ss_auc"  # "ss_auc", "val_auc", "val_ap", "ema_val_ap"

    # VAD (used by mosaic augmentation)
    vad_update_epochs: int = 1       # re-precompute VAD every N epochs
    vad_source: str = "ema"          # "ema" or "current" — which weights to use for VAD
    vad_init_checkpoint: str = ""    # path to initial VAD model weights (empty = use pretrained)
    vad_threshold: float = 0.3      # sigmoid probability threshold for ML VAD

    # Audio cache (loads all train_audio into RAM — disable for parallel folds)
    use_audio_cache: bool = False
    audio_cache_workers: int = 64

    # Init / Resume
    init_weights: str = ""  # path to .pt file for weight init (fresh optimizer)
    resume_from: str = ""  # path to checkpoint dir to resume from (restores everything)

    # Data
    num_workers: int = 16
    pin_memory: bool = True
    val_fold: int = 0
    n_folds: int = 5
    use_soundscapes: bool = True  # joint training with labeled soundscape data
    soundscape_weight: float = 2.0  # upsample labeled soundscapes by this factor
    use_unlabeled_soundscapes: bool = False  # include unlabeled soundscapes (teacher provides labels)

    # Hardware
    gpus: list = field(default_factory=lambda: [0, 1, 2, 3])
    mixed_precision: bool = True

    # Experiment tracking
    experiment_name: str = "baseline"
    wandb_project: str = "perch-distill"
    use_wandb: bool = True

    # Sub-configs
    audio: AudioConfig = field(default_factory=AudioConfig)
    augment: AugmentConfig = field(default_factory=AugmentConfig)

    # Seed
    seed: int = 42

    def save(self, path: str):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "TrainConfig":
        with open(path) as f:
            d = json.load(f)
        # Filter to only known fields for backward compat with old configs
        audio_fields = {f.name for f in AudioConfig.__dataclass_fields__.values()}
        augment_fields = {f.name for f in AugmentConfig.__dataclass_fields__.values()}
        train_fields = {f.name for f in cls.__dataclass_fields__.values()} - {"audio", "augment"}

        audio = AudioConfig(**{k: v for k, v in d.pop("audio", {}).items() if k in audio_fields})
        augment = AugmentConfig(**{k: v for k, v in d.pop("augment", {}).items() if k in augment_fields})
        filtered = {k: v for k, v in d.items() if k in train_fields}
        return cls(audio=audio, augment=augment, **filtered)
