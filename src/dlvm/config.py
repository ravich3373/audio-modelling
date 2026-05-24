"""Config for the DLVM paradigm (src/dlvm/) — a latent-variable model on FROZEN Perch features that
addresses the pd_rt diagnostics: MNAR/background-suppression (ASL), long tail (class-balanced sampling),
focal->soundscape gap (VAE recon on unlabelled soundscapes, Phase 2+), via the proposal in
research_reports/proposal.md. Phase 1 = discriminative transformer (class-query head + Perch-max prior).
Mirrors PerchDecoderConfig fields so the shared PerchFeatureStore / PerchWindowDataset / evaluate_all /
run_diagnostics work unchanged.
"""
from dataclasses import dataclass, field, asdict
import json


@dataclass
class DLVMConfig:
    # ---- features / data ----
    feat_dir: str = "experiments/perch_eval"
    output_dir: str = "experiments_hdd"
    num_classes: int = 234
    spatial_dim: int = 1536
    n_spatial_tokens: int = 64
    perch_logits_dim: int = 14795

    # ---- model ----
    d_model: int = 384
    nhead: int = 8
    dim_feedforward: int = 1536
    n_encoder_layers: int = 2
    n_decoder_layers: int = 2
    dropout: float = 0.1
    use_perch_prior: bool = True       # additive Perch-protohead-max prior (gather covered logits)
    use_metadata: bool = True
    # ---- E1: head type — Perch-style prototype-max replaces cross-attention ----
    head_type: str = "query"           # "query" = cross-attention (Query2Label, current); "prototype" = cos-sim→max-over-regions→Σw+b
    num_prototypes: int = 4            # K prototypes/class (Perch uses 4)
    ortho_weight: float = 1e-3         # within-class prototype orthogonality penalty (Perch-style); 0 to disable

    # ---- phase / VAE (Phase 1 = discriminative only) ----
    phase: int = 1
    use_vae: bool = False
    latent_dim: int = 64
    kl_weight: float = 1.0
    free_bits: float = 0.5
    recon_weight: float = 1.0
    kl_anneal_epochs: int = 10
    use_gmm_prior: bool = False
    use_mechanism: bool = False       # Phase 3b MNAR: mask confident-predicted labelled-negatives (likely missing)
    mnar_tau: float = 0.5             # confidence above which a labelled-negative is treated as 'unknown'
    mnar_warmup_epochs: int = 5       # activate MNAR only after the model's predictions are meaningful
    use_ivae: bool = False
    # ---- Phase 2b: semi-supervised recon on UNLABELLED soundscapes (the D3 domain-alignment lever) ----
    use_unlabeled: bool = False
    unlabeled_feat_dir: str = "experiments/perch_eval/shards_unlabeled"
    unlabeled_weight: float = 1.0      # weight on the unlabelled (recon + KL) term
    unlabeled_batch_size: int = 256
    # ---- E2: Perch-label-space distillation (latent decodes to Perch's 14795-d logits, on ALL data) ----
    use_perch_distill: bool = False    # add an auxiliary head: pool z over tokens -> predict Perch's protohead logits
    perch_distill_weight: float = 0.1  # weight on the distillation MSE term
    perch_distill_pool: str = "mean"   # "mean" (avg over tokens) or "max"
    # ---- (NEW) Perch INPUT-side conditioning: encoder takes Perch logits as a "context token" alongside ----
    # spatial features + metadata, so the latent reasons over (features, class probs, metadata) jointly.
    # Architectural alternative to additive Perch-prior (output-side); strictly more flexible.
    use_perch_input: bool = False      # if True: prepend perch_proj(perch_logits) as a context token to encoder
    # ---- L3: MNAR likelihood (principled missing-label model; loss_fn="mnar_lik") ----
    mnar_init_pi: float = 0.95         # initial annotation propensity (high so loss starts ~BCE; drifts only if data supports)
    # ---- E3: Stage-2 self-distillation on the 84k unlabelled soundscapes ----
    use_self_distill: bool = False     # consistency loss between student and frozen teacher on unlabelled soundscapes
    teacher_ckpt: str = ""             # path to teacher's best_model.pt (Stage-1 model)
    self_distill_weight: float = 1.0   # weight on the consistency loss term (BCE-with-soft-targets)
    init_from_teacher: bool = True     # Stage-2 semantics: student starts from teacher's weights (Perch Phase-II
                                       # style); False = noisy-student-from-scratch (different paradigm, sibling)
    # ---- E5: REAL audio mosaic (replaces cached feature-space mosaic; mixes waveforms then runs Perch via Ray) ----
    use_real_mosaic: bool = False      # use MosaicWaveformDataset + Ray Perch pool
    wav_cache: str = "experiments/perch_eval/window_waveforms_f16.npy"
    n_perch_actors: int = 3
    perch_gpu_fraction: float = 1.0
    perch_env: str = "perch"
    perch_mem_mb: int = 0
    prefetch_batches: int = 6
    trainer_gpu_index: int = -1        # -1: auto (after the actors)
    perch_gain_min: float = 0.15
    perch_gain_max: float = 0.25

    # ---- Audio-domain augmentations (applied AFTER mosaic mixing, BEFORE Perch) ----
    # When ANY prob > 0, all train windows route through Perch (cached path bypassed) — Perch is the
    # bottleneck so this raises GPU demand on the actor pool.
    use_audio_aug: bool = False
    # BNM: background-noise mixing from calibrated bg pool (experiments/perch_eval/bg_pool_waveforms.npy)
    bnm_prob: float = 0.5
    bnm_snr_min: float = 0.0           # aggressive mixing: bg as loud as foreground
    bnm_snr_max: float = 15.0          # lightest: 15 dB SNR floor
    bg_waveforms_path: str = "experiments/perch_eval/bg_pool_waveforms.npy"
    # Pink noise (1/f) — more realistic of natural ambient than white Gaussian
    pink_noise_prob: float = 0.3
    pink_snr_min: float = 10.0
    pink_snr_max: float = 25.0
    # Gaussian noise — simple SNR floor
    gauss_noise_prob: float = 0.2
    gauss_snr_min: float = 5.0
    gauss_snr_max: float = 25.0
    # Pitch shift (±2 semitones, slow ~50ms/clip, leave off by default for throughput)
    pitch_shift_prob: float = 0.0
    pitch_semitones_max: float = 2.0
    # EQ jitter (random low/high shelf)
    eq_prob: float = 0.3
    eq_max_db: float = 6.0
    # Time shift (circular)
    time_shift_prob: float = 0.3
    time_shift_max_frac: float = 0.2
    # ---- tail balancing via pseudo-labels (Perch-teacher mined unlabelled windows; replaces oversampling) ----
    use_pseudolabels: bool = False
    pseudolabel_path: str = "experiments/perch_eval/pseudolabels_round1.npz"

    # ---- classification loss ----
    # default = BCE (sigmoid + binary cross-entropy). 30ep ablation 28-May-2026 showed BCE wins +0.021 ss_auc
    # over Perch-paper's softmax_ce_norm (1/k normalized softmax-CE) in OUR setup (small head on frozen features,
    # 234 classes) — Perch's claim doesn't transfer here, likely because our model is tiny vs Perch's full backbone
    # and our class count is small. softmax_ce_norm also showed 2.5× wider seed variance — drop it.
    loss_fn: str = "bce"               # bce | softmax_ce_norm | focal | asl | mnar_lik
    asl_gamma_neg: float = 4.0
    asl_gamma_pos: float = 0.0
    asl_clip: float = 0.05             # probability shift: confident negatives (likely-mislabelled bg) -> ~0 loss
    focal_gamma: float = 2.0
    focal_alpha: float = 0.25
    label_smoothing: float = 0.0

    # ---- long-tail rebalancing ----
    class_balanced: bool = True
    cb_beta: float = 0.999             # effective-number reweighting (Cui et al. 2019); sampler weight per window

    # ---- feature-space mosaic (cached; fast/parallel ablation) ----
    mosaic_prob: float = 0.5
    mosaic_max_sources: int = 4
    mosaic_beta_binomial_alpha: float = 1.0
    mosaic_beta_binomial_beta: float = 1.0
    mosaic_dirichlet_concentration: float = 2.0

    # ---- split / eval (shared all-234 eval) ----
    train_sources: list = field(default_factory=lambda: ["train_audio", "ss_train"])
    val_source: str = "ss_val"
    val_fold: int = -1
    mosaic_eval_dir: str = ""
    eval_split: str = ""
    use_eval_split: bool = True
    run_diagnostics: bool = True

    # ---- optim ----
    epochs: int = 30          # fast iteration for ablation; bump to 50 (slower cosine) only for final-recipe runs
    batch_size: int = 256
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
    experiment_name: str = "dlvm_p1"
    seed: int = 42
    use_wandb: bool = False
    wandb_project: str = "perch-distill"

    def save(self, path):
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, path) -> "DLVMConfig":
        with open(path) as f:
            d = json.load(f)
        known = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in d.items() if k in known})
