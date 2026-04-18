"""DINO self-distillation training loop.

Architecture:
    Student: backbone + projection head (updated by optimizer)
    Teacher: backbone + projection head (updated by EMA of student)

    Teacher sees only global crops (2 full 5s views)
    Student sees all crops (2 global + K local)

    Loss: cross-entropy between sharpened teacher and student outputs
    Centering: prevents collapse by subtracting running mean from teacher

Adapted from facebookresearch/dino/main_dino.py for audio.
"""

import os
import time
import json
import math
from pathlib import Path
from copy import deepcopy
from contextlib import nullcontext

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.amp import GradScaler, autocast

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))

from ...config import AudioConfig
from ...model import GPUMelSpectrogram, build_model
from ...audio_cache import AudioCache
from ...utils import set_seed, AverageMeter
from ...reproducibility import save_manifest

from .config import DINOConfig
from .head import DINOHead
from .loss import DINOLoss
from .augmentations import StudentAugment, TeacherAugment
from .dataset import build_dino_dataset, dino_collate_fn


def cosine_scheduler(base_value, final_value, epochs, niter_per_ep,
                     warmup_epochs=0, start_warmup_value=0):
    """Cosine schedule with optional linear warmup. Returns full schedule array."""
    warmup_schedule = np.array([])
    warmup_iters = warmup_epochs * niter_per_ep
    if warmup_epochs > 0:
        warmup_schedule = np.linspace(start_warmup_value, base_value, warmup_iters)

    iters = np.arange(epochs * niter_per_ep - warmup_iters)
    schedule = final_value + 0.5 * (base_value - final_value) * \
               (1 + np.cos(np.pi * iters / len(iters)))

    schedule = np.concatenate((warmup_schedule, schedule))
    assert len(schedule) == epochs * niter_per_ep
    return schedule


class DINOWrapper(nn.Module):
    """Wraps backbone + projection head. Handles multi-crop forward pass.

    Works with both ViT (returns CLS token) and CNN (returns feature map) backbones.
    timm ViTs with num_classes=0 return (B, embed_dim) directly.
    timm CNNs with global_pool="" return (B, C, H, W) needing pooling.
    """

    def __init__(self, backbone, head, mel_transform):
        super().__init__()
        self.backbone = backbone
        self.head = head
        self.mel_transform = mel_transform

    def _pool_features(self, features: torch.Tensor) -> torch.Tensor:
        """Handle both ViT (B, D) and CNN (B, C, H, W) outputs."""
        if features.dim() == 2:
            return features  # ViT: already pooled
        return features.mean(dim=(2, 3))  # CNN: global average pool

    def _pad_to_patch_size(self, mel: torch.Tensor) -> torch.Tensor:
        """Pad mel width to match ViT's expected img_size (multiple of patch size)."""
        if hasattr(self.backbone, 'patch_embed'):
            expected_w = self.backbone.patch_embed.img_size[1]
            if mel.shape[-1] != expected_w:
                diff = expected_w - mel.shape[-1]
                if diff > 0:
                    mel = torch.nn.functional.pad(mel, (0, diff))
                else:
                    mel = mel[..., :expected_w]
        return mel

    def forward(self, crops: list, aug: nn.Module = None) -> torch.Tensor:
        """Forward pass. Routes through DDP properly when wrapped.

        Args:
            crops: list of (B, num_samples) waveform tensors
            aug: spectrogram augmentation module (None = no aug)
        """
        outputs = []
        for crop in crops:
            with torch.no_grad():
                mel = self.mel_transform(crop)
            mel = self._pad_to_patch_size(mel)
            if aug is not None:
                mel = aug(mel)
            features = self._pool_features(self.backbone(mel))
            proj = self.head(features)
            outputs.append(proj)

        return torch.cat(outputs, dim=0)


def _setup_ddp(rank, world_size, port=12355):
    """Initialize DDP process group."""
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)


def _cleanup_ddp():
    if dist.is_initialized():
        dist.destroy_process_group()


def _is_main(rank):
    return rank == 0


def _dino_worker(rank, world_size, cfg: DINOConfig, gpu_ids: list,
                 audio_cache=None):
    """Single DDP worker. Launched per GPU. Audio cache is shared from parent."""
    gpu_id = gpu_ids[rank]
    _setup_ddp(rank, world_size)
    device = torch.device(f"cuda:{gpu_id}")
    torch.cuda.set_device(device)

    if _is_main(rank):
        exp_dir = Path(cfg.output_dir) / cfg.experiment_name
        exp_dir.mkdir(parents=True, exist_ok=True)
        cfg.save(exp_dir / "config.json")
        save_manifest(str(exp_dir), cfg)
    else:
        exp_dir = Path(cfg.output_dir) / cfg.experiment_name

    # ---- Data (cache already loaded by parent process) ----
    dataset = build_dino_dataset(cfg, audio_cache=audio_cache)
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank,
                                  shuffle=True)
    data_loader = DataLoader(
        dataset, batch_size=cfg.batch_size, sampler=sampler,
        num_workers=cfg.num_workers, pin_memory=cfg.pin_memory,
        drop_last=True, collate_fn=dino_collate_fn,
        persistent_workers=cfg.num_workers > 0,
    )

    if _is_main(rank):
        print(f"DINO DDP: {world_size} GPUs {gpu_ids}, "
              f"{len(dataset)} files, {len(data_loader)} batches/epoch/gpu")

    # ---- Build student and teacher ----
    audio_cfg = AudioConfig(
        sample_rate=cfg.sample_rate, n_mels=cfg.n_mels, n_fft=cfg.n_fft,
        hop_length=cfg.hop_length, fmin=cfg.fmin, fmax=cfg.fmax,
    )
    mel_transform = GPUMelSpectrogram(audio_cfg).to(device)

    import timm
    student_backbone = timm.create_model(
        cfg.model_name, pretrained=cfg.pretrained, in_chans=1,
        num_classes=0, img_size=(cfg.img_height, cfg.img_width),
    )
    embed_dim = student_backbone.num_features

    if cfg.init_weights:
        state = torch.load(cfg.init_weights, map_location="cpu", weights_only=True)
        backbone_state = {k.replace("backbone.", ""): v for k, v in state.items()
                          if k.startswith("backbone.")}
        if backbone_state:
            student_backbone.load_state_dict(backbone_state, strict=False)

    student_head = DINOHead(
        in_dim=embed_dim, out_dim=cfg.out_dim,
        hidden_dim=cfg.hidden_dim, bottleneck_dim=cfg.bottleneck_dim,
        n_layers=cfg.n_layers, use_bn=cfg.use_bn,
    )

    student = DINOWrapper(student_backbone, student_head, mel_transform).to(device)

    # Teacher: deep copy, no gradients
    teacher = deepcopy(student)
    for p in teacher.parameters():
        p.requires_grad = False

    # Wrap student in DDP
    student = DDP(student, device_ids=[gpu_id])

    if _is_main(rank):
        print(f"Backbone: {cfg.model_name}, embed_dim={embed_dim}, out_dim={cfg.out_dim}")

    # Spectrogram augmentations
    student_aug = StudentAugment(
        freq_mask_max=cfg.student_freq_mask_max,
        time_mask_max=cfg.student_time_mask_max,
        resize_crop_min=cfg.student_resize_crop_min,
    ).to(device)
    teacher_aug = TeacherAugment().to(device)

    # ---- Loss ----
    n_crops = cfg.n_global_crops + cfg.n_local_crops
    dino_loss = DINOLoss(
        out_dim=cfg.out_dim, n_crops=n_crops,
        warmup_teacher_temp=cfg.teacher_temp_start,
        teacher_temp=cfg.teacher_temp_end,
        warmup_teacher_temp_epochs=cfg.teacher_temp_warmup,
        n_epochs=cfg.epochs,
        student_temp=cfg.student_temp,
        center_momentum=cfg.center_momentum,
    ).to(device)

    # ---- Optimizer ----
    regularized = []
    not_regularized = []
    for name, param in student.named_parameters():
        if not param.requires_grad:
            continue
        if name.endswith(".bias") or len(param.shape) == 1:
            not_regularized.append(param)
        else:
            regularized.append(param)

    optimizer = torch.optim.AdamW([
        {"params": regularized},
        {"params": not_regularized, "weight_decay": 0.0},
    ])
    amp_dtype = torch.bfloat16 if cfg.mixed_precision_dtype == "bfloat16" else torch.float16
    # GradScaler not needed for bf16 (no overflow), only for fp16
    use_scaler = cfg.mixed_precision and amp_dtype == torch.float16
    scaler = GradScaler(enabled=use_scaler)

    # ---- Schedules (indexed by optimizer step, not raw iteration) ----
    n_iter_per_ep = len(data_loader)
    accum = cfg.grad_accum_steps
    opt_steps_per_ep = max(1, n_iter_per_ep // accum)

    lr_schedule = cosine_scheduler(
        cfg.lr * world_size, cfg.min_lr, cfg.epochs, opt_steps_per_ep,
        warmup_epochs=cfg.warmup_epochs,
    )
    wd_schedule = cosine_scheduler(
        cfg.weight_decay, cfg.weight_decay_end, cfg.epochs, opt_steps_per_ep,
    )
    momentum_schedule = cosine_scheduler(
        cfg.ema_decay_start, cfg.ema_decay_end, cfg.epochs, opt_steps_per_ep,
    )

    # ---- Resume from checkpoint ----
    start_epoch = 0
    ckpt_path = exp_dir / "checkpoint.pt"
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        student.module.load_state_dict(ckpt["student"])
        teacher.load_state_dict(ckpt["teacher"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        dino_loss.load_state_dict(ckpt["dino_loss"])
        start_epoch = ckpt["epoch"]
        if _is_main(rank):
            print(f"\n{'='*60}")
            print(f"  RESUMED from epoch {start_epoch}/{cfg.epochs}")
            print(f"{'='*60}\n")
    else:
        if _is_main(rank):
            print(f"\n  FRESH RUN — no checkpoint found\n")

    # ---- Wandb (main process only) ----
    if cfg.use_wandb and _is_main(rank):
        try:
            import wandb
            from dataclasses import asdict
            wandb.init(project=cfg.wandb_project, name=cfg.experiment_name,
                       group="self_distillation/dino",
                       tags=["dino", "pretrain"],
                       config=asdict(cfg))
        except Exception as e:
            print(f"Wandb init failed: {e}")
            cfg.use_wandb = False

    # ---- Training loop ----
    accum = cfg.grad_accum_steps
    effective_bs = cfg.batch_size * world_size * accum
    if _is_main(rank):
        print(f"\nStarting DINO: {cfg.epochs} epochs, {world_size} GPUs, "
              f"batch {cfg.batch_size}×{world_size}×{accum}={effective_bs}")

    history = []

    for epoch in range(start_epoch, cfg.epochs):
        sampler.set_epoch(epoch)
        t0 = time.time()
        loss_meter = AverageMeter()
        student.train()
        student_aug.train()
        optimizer.zero_grad(set_to_none=True)

        for step, crops in enumerate(data_loader):
            it = epoch * n_iter_per_ep + step

            # Update schedules at each actual optimizer step
            opt_step = it // accum
            if it % accum == 0:
                for i, param_group in enumerate(optimizer.param_groups):
                    param_group["lr"] = lr_schedule[min(opt_step, len(lr_schedule) - 1)]
                    if i == 0:
                        param_group["weight_decay"] = wd_schedule[min(opt_step, len(wd_schedule) - 1)]

            crops = [c.to(device, non_blocking=True) for c in crops]

            # Only sync DDP gradients on the last accumulation step
            sync_grads = ((step + 1) % accum == 0) or (step + 1 == n_iter_per_ep)
            ctx = student.no_sync if (not sync_grads and world_size > 1) else nullcontext

            with ctx():
                with autocast(device_type="cuda", enabled=cfg.mixed_precision, dtype=amp_dtype):
                    with torch.no_grad():
                        teacher_output = teacher(crops[:cfg.n_global_crops], teacher_aug)

                    # Student forward through DDP wrapper for gradient sync
                    student_output = student(crops, student_aug)

                    loss = dino_loss(student_output, teacher_output, epoch)
                    loss = loss / accum  # scale loss for accumulation

                if not math.isfinite(loss.item()):
                    print(f"Rank {rank}: Loss is {loss.item()}")
                    print(f"  teacher_out: nan={torch.isnan(teacher_output).any()}, "
                          f"range=[{teacher_output.min():.4f}, {teacher_output.max():.4f}]")
                    print(f"  student_out: nan={torch.isnan(student_output).any()}, "
                          f"range=[{student_output.min():.4f}, {student_output.max():.4f}]")
                    print(f"  center: nan={torch.isnan(dino_loss.center).any()}, "
                          f"max={dino_loss.center.abs().max():.4f}")
                    _cleanup_ddp()
                    return

                scaler.scale(loss).backward()

            loss_meter.update(loss.item() * accum, crops[0].size(0))

            # Optimizer step every accum iterations
            if sync_grads:
                if cfg.clip_grad > 0:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(student.parameters(), cfg.clip_grad)

                # Freeze last layer epoch 0 (stabilizes early training)
                if epoch == 0:
                    for name, p in student.module.head.last_layer.named_parameters():
                        p.grad = None

                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

                # EMA teacher update (only at optimizer steps)
                with torch.no_grad():
                    m = momentum_schedule[min(opt_step, len(momentum_schedule) - 1)]
                    for param_s, param_t in zip(student.module.parameters(),
                                                 teacher.parameters()):
                        param_t.data.mul_(m).add_((1 - m) * param_s.detach().data)

            if _is_main(rank) and step % 50 == 0:
                cur_lr = optimizer.param_groups[0]["lr"]
                print(f"  Epoch {epoch+1}/{cfg.epochs} Step {step}/{n_iter_per_ep} "
                      f"Loss: {loss_meter.avg:.4f} "
                      f"LR: {cur_lr:.6f}")

        elapsed = time.time() - t0

        if _is_main(rank):
            opt_step_end = (epoch * n_iter_per_ep + n_iter_per_ep) // accum
            epoch_stats = {
                "epoch": epoch + 1, "loss": loss_meter.avg,
                "lr": optimizer.param_groups[0]["lr"],
                "momentum": momentum_schedule[min(opt_step_end, len(momentum_schedule) - 1)],
                "time": elapsed,
            }
            history.append(epoch_stats)
            print(f"Epoch {epoch+1}/{cfg.epochs} | Loss: {loss_meter.avg:.4f} | {elapsed:.0f}s")

            if cfg.use_wandb:
                import wandb
                wandb.log(epoch_stats, step=epoch + 1)

            if True:  # save every epoch for safe resume
                checkpoint = {
                    "student": student.module.state_dict(),
                    "teacher": teacher.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict(),
                    "dino_loss": dino_loss.state_dict(),
                    "epoch": epoch + 1,
                }
                torch.save(checkpoint, exp_dir / "checkpoint.pt")

                backbone_state = {k.replace("backbone.", ""): v
                                  for k, v in teacher.state_dict().items()
                                  if k.startswith("backbone.")}
                torch.save(backbone_state, exp_dir / "backbone_teacher.pt")
                print(f"  Saved checkpoint + backbone (epoch {epoch+1})")

    if _is_main(rank):
        with open(exp_dir / "history.json", "w") as f:
            json.dump(history, f, indent=2)
        if cfg.use_wandb:
            import wandb
            wandb.finish()

    _cleanup_ddp()


def run_dino_pretraining(cfg: DINOConfig):
    """Launch DINO pre-training. Uses DDP if multiple GPUs configured."""
    set_seed(cfg.seed)

    # Load audio cache ONCE in main process before spawning workers.
    # Child processes share via copy-on-write (fork).
    audio_cache = None
    if cfg.use_audio_cache:
        audio_cache = AudioCache(sr=cfg.sample_rate)
        train_df = pd.read_csv(Path(cfg.data_dir) / "train.csv")
        audio_cache.load_all(
            train_df["filename"].unique().tolist(),
            str(Path(cfg.data_dir) / "train_audio"),
            n_workers=cfg.audio_cache_workers,
        )
        if cfg.use_soundscapes:
            ss_dir = Path(cfg.data_dir) / "train_soundscapes"
            ss_files = [f.name for f in sorted(ss_dir.glob("*.ogg"))]
            if ss_files:
                audio_cache.load_all(ss_files, str(ss_dir),
                                     n_workers=cfg.audio_cache_workers)

    gpu_ids = cfg.gpus
    world_size = len(gpu_ids)

    if world_size > 1:
        print(f"Launching DDP: {world_size} GPUs {gpu_ids}")
        import torch.multiprocessing as mp
        mp.spawn(_dino_worker, args=(world_size, cfg, gpu_ids, audio_cache),
                 nprocs=world_size, join=True)
    else:
        _dino_worker(rank=0, world_size=1, cfg=cfg, gpu_ids=gpu_ids,
                     audio_cache=audio_cache)

    exp_dir = Path(cfg.output_dir) / cfg.experiment_name
    backbone_path = exp_dir / "backbone_teacher.pt"
    print(f"\nDINO pre-training complete.")
    print(f"Backbone saved to: {backbone_path}")
    print(f"Fine-tune with: --init_weights {backbone_path}")
    return backbone_path
