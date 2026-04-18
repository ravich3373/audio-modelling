"""Configuration for DINO self-distillation pre-training."""

from dataclasses import dataclass, field, asdict
from pathlib import Path
import json


@dataclass
class DINOConfig:
    # Paths
    data_dir: str = "data"
    output_dir: str = "experiments_hdd"

    # Backbone
    model_name: str = "vit_small_patch14_dinov2.lvd142m"
    pretrained: bool = True  # init from DINOv2 ImageNet weights

    # Audio
    sample_rate: int = 32000
    duration: float = 5.0
    n_mels: int = 128
    n_fft: int = 1024
    hop_length: int = 320
    fmin: int = 50
    fmax: int = 14000

    # Input image size (mel spectrogram: 128 freq bins, 504 ≈ 5s at hop=320)
    img_height: int = 128
    img_width: int = 504        # closest multiple of patch_size=14 to 501

    # DINO projection head
    embed_dim: int = 384        # ViT-S output dim (auto-detected)
    hidden_dim: int = 2048      # MLP hidden layer
    bottleneck_dim: int = 256   # final projection dim
    out_dim: int = 4096         # prototype dim (65536 for ImageNet-scale, 4096 for 46K files)
    n_layers: int = 3           # MLP depth
    use_bn: bool = True         # batch norm in projection head

    # Temperatures
    teacher_temp_start: float = 0.04    # teacher temperature (sharp)
    teacher_temp_end: float = 0.07      # warmed up over teacher_temp_warmup epochs
    teacher_temp_warmup: int = 30       # epochs to warm up teacher temp
    student_temp: float = 0.1           # student temperature (softer)

    # Centering
    center_momentum: float = 0.9        # EMA momentum for center update

    # EMA (teacher)
    ema_decay_start: float = 0.996
    ema_decay_end: float = 1.0          # DINO goes to 1.0 (teacher freezes)

    # Multi-crop
    n_global_crops: int = 2             # full 5s views
    n_local_crops: int = 6              # short 1-2s views
    local_crop_duration: float = 1.5    # seconds for local crops

    # Student augmentation (strong)
    student_noise_snr_min: float = 3.0
    student_noise_snr_max: float = 20.0
    student_gain_min_db: float = -15.0
    student_gain_max_db: float = 15.0
    student_freq_mask_max: int = 40
    student_time_mask_max: int = 80
    student_resize_crop_min: float = 0.6

    # Teacher augmentation (weak)
    teacher_noise_snr_min: float = 15.0
    teacher_noise_snr_max: float = 30.0
    teacher_gain_min_db: float = -6.0
    teacher_gain_max_db: float = 6.0

    # Training
    epochs: int = 100
    batch_size: int = 16
    grad_accum_steps: int = 4  # effective batch = batch_size * gpus * grad_accum
    lr: float = 5e-4
    min_lr: float = 1e-6
    weight_decay: float = 0.04
    weight_decay_end: float = 0.4
    warmup_epochs: int = 10
    clip_grad: float = 3.0              # gradient clipping norm

    # Data
    num_workers: int = 16
    pin_memory: bool = True
    use_audio_cache: bool = False
    audio_cache_workers: int = 64

    # Hardware
    gpus: list = field(default_factory=lambda: [0, 1, 2, 3])
    mixed_precision: bool = True
    mixed_precision_dtype: str = "bfloat16"  # "float16" or "bfloat16" (bf16 prevents overflow)

    # Experiment
    experiment_name: str = "dino_pretrain"
    wandb_project: str = "perch-distill"
    use_wandb: bool = True
    seed: int = 42

    # Data sources
    use_soundscapes: bool = True  # include unlabeled soundscapes in pre-training

    # Init
    init_weights: str = ""  # path to checkpoint for backbone init

    def save(self, path: str):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "DINOConfig":
        with open(path) as f:
            d = json.load(f)
        known = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in d.items() if k in known}
        return cls(**filtered)
