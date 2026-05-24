"""Config for the LEVM paradigm. Mirrors DLVMConfig's data/eval/optim fields so the shared
PerchFeatureStore / PerchWindowDataset / evaluate_all / _load_eval_bundle / run_diagnostics work
unchanged. LEVM-specific fields are in the `---- LEVM ----` section.
"""
from dataclasses import dataclass, field, asdict
import json


@dataclass
class LEVMConfig:
    # ---- features / data ----
    feat_dir: str = "experiments/perch_eval"
    output_dir: str = "experiments_hdd"
    num_classes: int = 234                # y1 size (student target classes)
    num_canonical: int = 14795            # z size (Perch's full taxonomy)
    spatial_dim: int = 1536
    n_spatial_tokens: int = 64
    perch_logits_dim: int = 14795         # alias for evaluate_all compatibility

    # ---- encoder ----
    d_model: int = 384
    nhead: int = 8
    dim_feedforward: int = 1536
    n_encoder_layers: int = 2
    dropout: float = 0.1
    use_metadata: bool = True

    # ---- LEVM ----
    # Protohead (z-head, Perch-style cos-sim -> max-over-regions -> Σw + b on the 14795 canonical classes).
    num_prototypes: int = 4               # K prototypes per canonical class (Perch uses 4)
    proto_chunk: int = 1024               # chunk-size over C=14795 for memory-bounded forward (B*T*chunk*K)
    ortho_weight: float = 0.0             # within-class prototype orthogonality penalty (off by default; LEVM
                                          # has 14795 classes — the regulariser is dominated by sheer size)
    # Sparse y -> y1 mapping A (init from class_map.csv at A[j, perch_col[j]] = init_A_val for mapped j).
    init_A_val: float = 5.0               # logit-scale strength of the canonical-to-y1 prior at init
    sparse_A_weight: float = 1e-5         # L1 penalty on A (per-entry); kept small so init survives
    # Residual MLP from pooled h -> 234 (handles the 31 not-in-Perch y2 classes; gated by per-class alpha).
    residual_hidden: int = 384
    residual_gate_init_logit: float = -3.0  # sigmoid(-3) ≈ 0.047 — residual quiet at init, L_y1 pulls it up
                                            # ONLY for classes where the canonical path can't explain y1
    residual_gate_weight: float = 1e-2    # L1 penalty on sigmoid(g) — keeps residual quiet unless data needs it
    # z supervision (combined hard audio dataset positives + soft Perch distillation, no negative on unknown).
    z_pos_weight: float = 1.0             # weight on hard-positive BCE at the 203 mapped Perch indices
    z_soft_weight: float = 0.1            # weight on soft-target BCE (sigmoid(perch_logits)) over all 14795
    # y1 supervision (main task loss on the 234 audio dataset classes).
    y1_weight: float = 1.0                # weight on BCE(y1_logit, student labels)
    label_smoothing: float = 0.0

    # ---- evaluate_all compatibility (DLVMConfig-side fields the shared evaluator reads) ----
    use_perch_prior: bool = False         # LEVM's A subsumes this — keep off (the shared eval just reads it)

    # ---- long-tail rebalancing ----
    class_balanced: bool = False          # mirrors the dlvm setup; off by default (dlvm experiments showed
                                          # oversampling overfits; rely on residual path + sparse A instead)
    cb_beta: float = 0.999

    # ---- feature-space mosaic (cached) ----
    mosaic_prob: float = 0.5
    mosaic_max_sources: int = 4
    mosaic_beta_binomial_alpha: float = 1.0
    mosaic_beta_binomial_beta: float = 1.0
    mosaic_dirichlet_concentration: float = 2.0

    # ---- split / eval ----
    train_sources: list = field(default_factory=lambda: ["train_audio", "ss_train"])
    val_source: str = "ss_val"
    val_fold: int = -1
    mosaic_eval_dir: str = ""
    eval_split: str = ""
    use_eval_split: bool = True
    run_diagnostics: bool = True

    # ---- optim ----
    epochs: int = 30
    batch_size: int = 128                 # halved vs DLVM (256): LEVM's 14795-class protohead doubles forward memory
    lr: float = 3e-4
    min_lr: float = 1e-6
    weight_decay: float = 0.05
    scheduler: str = "cosine"
    warmup_epochs: int = 2
    clip_grad: float = 5.0
    use_ema: bool = True
    ema_decay: float = 0.999

    # ---- infra ----
    preload_logits: bool = True
    num_workers: int = 12
    pin_memory: bool = True
    gpu: int = 0
    mixed_precision: bool = True
    best_metric: str = "select"
    experiment_name: str = "levm_v1"
    seed: int = 42
    use_wandb: bool = False
    wandb_project: str = "perch-distill"

    def save(self, path):
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, path) -> "LEVMConfig":
        with open(path) as f:
            d = json.load(f)
        known = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in d.items() if k in known})
