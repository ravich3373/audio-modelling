"""Training loop for audio classification — DDP-enabled."""

import os
import time
import json
from pathlib import Path
from copy import deepcopy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, ConcatDataset
from torch.utils.data.distributed import DistributedSampler
from torch.amp import GradScaler, autocast
from sklearn.metrics import average_precision_score, roc_auc_score
from scipy import stats as sp_stats

from .config import TrainConfig
from .dataset import (
    AudioWindowDataset, SoundscapeDataset, MosaicDataset,
    build_train_dataset, build_sampler, build_species_weights,
    collate_with_meta,
)
from .epoch_logger import EpochLogger
from .reproducibility import save_manifest
from .model import build_model
from .augmentations import SpecAugment, RandomResizeCrop, mixup
from .losses import FocalBCELoss, BCEWithLogitsLossWrapper
from .ema import ModelEMA
from .vad import (
    select_vad_samples,
    compute_sample_predictions,
)
from .audio_cache import AudioCache
from .teacher_utils import TeacherCentering, TeacherSharpening, KoLeoLoss
from .taxonomy_heads import TaxonomyHeads
from .source_prediction import SourcePredictionHead, build_recording_index
from .utils import set_seed, get_label_mapping, create_folds, AverageMeter


def _get_mel_transform(model):
    """Get mel_transform from model, handling DDP/DataParallel."""
    return _unwrap(model).mel_transform


def _collect_gradient_norms(model) -> dict:
    """Collect per-layer gradient L2 norms."""
    norms = {}
    for name, param in _unwrap(model).named_parameters():
        if param.grad is not None:
            norms[name] = float(param.grad.data.norm(2).item())
    return norms


def _get_model_state(model):
    """Get state_dict from model, handling DDP/DataParallel."""
    return _unwrap(model).state_dict()


def build_criterion(cfg: TrainConfig, verbose: bool = True):
    """Build loss function based on config."""
    if cfg.loss_fn == "focal":
        if verbose:
            print(f"Loss: FocalBCE (gamma={cfg.focal_gamma}, alpha={cfg.focal_alpha})")
        return FocalBCELoss(
            gamma=cfg.focal_gamma,
            alpha=cfg.focal_alpha,
            label_smoothing=cfg.label_smoothing,
        )
    else:
        if verbose:
            print(f"Loss: BCEWithLogitsLoss (label_smoothing={cfg.label_smoothing})")
        return BCEWithLogitsLossWrapper(label_smoothing=cfg.label_smoothing)


def train_one_epoch(model, loader, optimizer, scheduler, criterion, scaler,
                    spec_aug, resize_crop, cfg, device, epoch, ema=None,
                    teacher_model=None, teacher_centering=None,
                    teacher_sharpening=None, koleo_loss_fn=None,
                    tax_heads=None, source_pred_head=None,
                    recording_index=None,
                    global_step_offset=0, epoch_logger=None):
    """Train one epoch with optional online teacher + DINOv2/v3 anti-collapse.

    Teacher pipeline:
      1. Teacher logits → centering (subtract per-class running mean)
      2. Centered logits → sharpening (sigmoid with low temperature)
      3. Student logits → softer temperature
      4. Loss = hard_loss + λ_teacher * teacher_loss + λ_koleo * koleo_loss

    Returns (avg_loss, final_global_step).
    """
    model.train()
    spec_aug.train()
    resize_crop.train()
    loss_meter = AverageMeter()
    teacher_loss_meter = AverageMeter()
    source_pred_loss_meter = AverageMeter()
    mel_fn = _get_mel_transform(model)
    global_step = global_step_offset
    teacher_weight = getattr(cfg, "teacher_loss_weight", 1.0)
    student_temp = getattr(cfg, "student_temperature", 1.0)
    koleo_weight = getattr(cfg, "koleo_loss_weight", 0.0)
    use_teacher = teacher_model is not None and cfg.use_online_teacher

    for step, batch in enumerate(loader):
        if len(batch) == 3:
            sources, source_labels, metas = batch
        else:
            sources, source_labels = batch
            metas = None

        # sources: (B, N_MAX, num_samples) — individual source waveforms
        # source_labels: (B, N_MAX, num_classes) — per-source file-level labels
        B, N_MAX, T = sources.shape
        sources = sources.to(device, non_blocking=True)
        source_labels = source_labels.to(device, non_blocking=True)

        # Get n_sources per sample from metadata
        n_sources_list = [m.get("n_sources", 1) for m in metas] if metas else [1] * B

        # Teacher: predict on each source INDIVIDUALLY (clean, pre-augmentation)
        # Apply DINOv2/v3 anti-collapse: centering → sharpening
        soft_targets = None
        if use_teacher:
            with torch.no_grad():
                # Compute mel for ALL sources (teacher needs per-source predictions)
                all_wavs = sources.reshape(B * N_MAX, T)
                all_mels = mel_fn(all_wavs)  # (B*N_MAX, 1, F, T_mel)
                teacher_logits = teacher_model(all_mels, apply_mel=False)  # (B*N_MAX, C)

                # Centering: update center with RAW logits, THEN subtract
                # (DINO uses use-then-update, but update must use RAW logits,
                #  not already-centered ones — otherwise center decays to zero)
                if teacher_centering is not None:
                    teacher_centering.update(teacher_logits)  # update with RAW
                    teacher_logits = teacher_centering(teacher_logits)  # then center

                # Sharpening: sigmoid with temperature
                if teacher_sharpening is not None:
                    teacher_preds = teacher_sharpening(teacher_logits, epoch=epoch)
                else:
                    teacher_preds = torch.sigmoid(teacher_logits)

                teacher_preds = teacher_preds.detach()
                teacher_preds = teacher_preds.reshape(B, N_MAX, -1)

            # Assign labels from teacher: union across real sources (vectorized)
            teacher_mask = torch.zeros(B, N_MAX, 1, device=device)
            for b in range(B):
                teacher_mask[b, :n_sources_list[b]] = 1.0
            masked_teacher = teacher_preds * teacher_mask
            soft_targets = masked_teacher.max(dim=1).values  # (B, C)

        # Mix waveforms on GPU with Dirichlet weights — vectorized
        dirichlet_conc = cfg.augment.mosaic_dirichlet_concentration
        n_sources_arr = np.array(n_sources_list)

        # Generate Dirichlet weights for all samples at once
        # Shape: (B, N_MAX) — zero-weight for padded sources
        mix_weights = np.zeros((B, N_MAX), dtype=np.float32)
        for b in range(B):
            n = n_sources_arr[b]
            if n == 1:
                mix_weights[b, 0] = 1.0
            else:
                mix_weights[b, :n] = sp_stats.dirichlet.rvs(
                    np.full(n, dirichlet_conc)
                )[0]

        mix_weights_t = torch.tensor(mix_weights, device=device)  # (B, N_MAX)

        # Gain-preserving normalization: divide by sqrt(sum(w^2))
        norm = torch.sqrt((mix_weights_t ** 2).sum(dim=1, keepdim=True))  # (B, 1)
        norm = torch.clamp(norm, min=1e-8)
        mix_weights_t = mix_weights_t / norm  # (B, N_MAX)

        # Weighted sum: (B, N_MAX, 1) * (B, N_MAX, T) → sum → (B, T)
        mixed_wavs = (mix_weights_t.unsqueeze(-1) * sources).sum(dim=1)  # (B, T)

        # Hard labels: union across real sources (max over N_MAX dim, zeros don't affect)
        # Create source mask to zero out padded sources
        source_mask = torch.zeros(B, N_MAX, 1, device=device)
        for b in range(B):
            source_mask[b, :n_sources_arr[b]] = 1.0
        masked_labels = source_labels * source_mask
        target = masked_labels.max(dim=1).values  # (B, C)

        # Compute mel of the MIXED waveform for the student
        with torch.no_grad():
            mel = mel_fn(mixed_wavs)  # (B, 1, F, T_mel)

        # Augmentations AFTER teacher (student sees augmented)
        batch_meta = {}
        mel = spec_aug(mel, meta=batch_meta)
        mel = resize_crop(mel, meta=batch_meta)

        if np.random.random() < cfg.augment.mixup_prob:
            # Generate mixup params once, apply to mel, target, AND soft_targets
            lam = np.random.beta(cfg.augment.mixup_alpha, cfg.augment.mixup_alpha)
            index = torch.randperm(mel.size(0), device=mel.device)

            mel = lam * mel + (1 - lam) * mel[index]

            if cfg.augment.mixup_label_mode == "or":
                target = torch.max(target, target[index])
            else:
                target = lam * target + (1 - lam) * target[index]

            if soft_targets is not None:
                if cfg.augment.mixup_label_mode == "or":
                    soft_targets = torch.max(soft_targets, soft_targets[index])
                else:
                    soft_targets = lam * soft_targets + (1 - lam) * soft_targets[index]

            if batch_meta is not None:
                batch_meta["mixup"] = {
                    "lambda": float(lam),
                    "label_mode": cfg.augment.mixup_label_mode,
                    "partner_indices": index.cpu().tolist(),
                }

        optimizer.zero_grad(set_to_none=True)

        with autocast(device_type="cuda", enabled=cfg.mixed_precision):
            # Single forward pass — get logits AND spatial features
            need_features = (koleo_loss_fn is not None or tax_heads is not None
                             or source_pred_head is not None
                             or hasattr(_unwrap(model), 'head') and
                             hasattr(_unwrap(model).head, 'ortho_loss'))
            if need_features:
                logits, spatial_features = model(mel, apply_mel=False,
                                                  return_features=True)
                features_pooled = spatial_features.mean(dim=(2, 3))  # (B, C)
            else:
                logits = model(mel, apply_mel=False)
                features_pooled = None

            # Student temperature
            if student_temp != 1.0:
                scaled_logits = logits / student_temp
            else:
                scaled_logits = logits

            hard_loss = criterion(scaled_logits, target)

            if soft_targets is not None:
                teacher_loss = criterion(scaled_logits, soft_targets)
                loss = hard_loss + teacher_weight * teacher_loss
            else:
                loss = hard_loss

            # KoLeo: uniform feature distribution
            if koleo_loss_fn is not None and koleo_weight > 0 and features_pooled is not None:
                koleo = koleo_loss_fn(features_pooled)
                loss = loss + koleo_weight * koleo

            # ProtoPNet ortho regularization
            base_model = _unwrap(model)
            if hasattr(base_model, 'head') and hasattr(base_model.head, 'ortho_loss'):
                ortho = base_model.head.ortho_loss()
                loss = loss + ortho

            # Taxonomy heads (genus + class level)
            if tax_heads is not None:
                tax_logits = tax_heads(features_pooled)
                tax_labels = tax_heads.species_labels_to_taxonomy(target)
                tax_loss = sum(
                    nn.functional.binary_cross_entropy_with_logits(
                        tax_logits[k], tax_labels[k]
                    ) for k in tax_logits
                ) / len(tax_logits)
                loss = loss + cfg.taxonomy_loss_weight * tax_loss

            # Source prediction (Phase 1 only — no teacher/distillation)
            # Only for single-source samples — mosaic mixes can't identify one recording
            if source_pred_head is not None and not use_teacher and metas is not None:
                rec_ids = []
                for m in metas:
                    n_src = m.get("n_sources", 1)
                    if n_src == 1:
                        comps = m.get("components", [{}])
                        fname = comps[0].get("filename", "") if comps else ""
                        rec_ids.append(recording_index.get(fname, -1))
                    else:
                        rec_ids.append(-1)  # skip mosaic/multi-source samples

                valid = [i for i, r in enumerate(rec_ids) if r >= 0]
                if valid:
                    valid_t = torch.tensor(valid, device=device)
                    rec_targets = torch.tensor(
                        [rec_ids[i] for i in valid], device=device, dtype=torch.long
                    )
                    source_logits = source_pred_head(features_pooled[valid_t], train=True)
                    source_loss = nn.functional.cross_entropy(source_logits, rec_targets)
                    loss = loss + cfg.source_pred_weight * source_loss
                    source_pred_loss_meter.update(source_loss.item(), len(valid))

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        # EMA update with cosine-scheduled decay
        if ema is not None:
            ema.step(_unwrap(model), global_step=global_step)

            # Update teacher model with latest EMA weights
            if use_teacher:
                teacher_model.load_state_dict(ema.shadow)

        global_step += 1

        if scheduler is not None and cfg.scheduler == "onecycle":
            scheduler.step()

        loss_meter.update(hard_loss.item(), mel.size(0))
        if soft_targets is not None:
            teacher_loss_meter.update(teacher_loss.item(), mel.size(0))

        # Log per-sample data
        if epoch_logger is not None and metas is not None:
            for m in metas:
                m.update(batch_meta)
            with torch.no_grad():
                per_sample_loss = criterion(logits, target, reduction="none")
                per_sample_loss = per_sample_loss.detach().cpu().numpy()
                preds_np = torch.sigmoid(logits).detach().cpu().numpy()
                targets_np = target.detach().cpu().numpy()
            epoch_logger.log_train_step(
                per_sample_loss, metas,
                preds=preds_np, targets=targets_np,
            )

        if step % 100 == 0 and (not dist.is_initialized() or dist.get_rank() == 0):
            decay_str = f" decay={ema.current_decay:.6f}" if ema else ""
            teacher_str = f" T={teacher_loss_meter.avg:.4f}" if use_teacher else ""
            srcpred_str = f" SP={source_pred_loss_meter.avg:.4f}" if source_pred_head is not None and source_pred_loss_meter.count > 0 else ""
            print(f"  Epoch {epoch} Step {step}/{len(loader)} "
                  f"Loss: {loss_meter.avg:.4f}{teacher_str}{srcpred_str}{decay_str}")

    return loss_meter.avg, global_step


@torch.no_grad()
def validate(model, loader, criterion, device, num_classes):
    """Returns (loss, auc, ap, all_preds, all_targets)."""
    model.eval()
    loss_meter = AverageMeter()
    all_preds = []
    all_targets = []

    for batch in loader:
        sources = batch[0].to(device, non_blocking=True)  # (B, N_MAX, T)
        labels = batch[1].to(device, non_blocking=True)    # (B, N_MAX, C)

        # Val samples are single-source: take source 0
        waveform = sources[:, 0, :]  # (B, T)
        target = labels[:, 0, :]     # (B, C)

        logits = model(waveform, apply_mel=True)
        loss = criterion(logits, target)
        loss_meter.update(loss.item(), waveform.size(0))

        preds = torch.sigmoid(logits).cpu().numpy()
        all_preds.append(preds)
        all_targets.append(target.cpu().numpy())

    all_preds = np.concatenate(all_preds, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)

    col_mask = all_targets.sum(axis=0) > 0
    if col_mask.sum() > 0:
        macro_auc = roc_auc_score(
            all_targets[:, col_mask], all_preds[:, col_mask],
            average="macro"
        )
        macro_ap = average_precision_score(
            all_targets[:, col_mask], all_preds[:, col_mask],
            average="macro"
        )
    else:
        macro_auc = 0.0
        macro_ap = 0.0

    return loss_meter.avg, macro_auc, macro_ap, all_preds, all_targets


@torch.no_grad()
def validate_soundscape(model, cfg, device, label2idx):
    """Validate on train_soundscapes for domain-relevant metrics."""
    # Use held-out soundscape val set
    ssl_path = Path(cfg.data_dir) / "soundscape_val.csv"
    if not ssl_path.exists():
        ssl_path = Path(cfg.data_dir) / "train_soundscapes_labels.csv"
    if not ssl_path.exists():
        return None, None, None, None

    ssl = pd.read_csv(ssl_path).drop_duplicates()
    ss_ds = SoundscapeDataset(
        ssl, cfg, label2idx,
        audio_dir=str(Path(cfg.data_dir) / "train_soundscapes"),
        is_train=False,
    )
    loader = DataLoader(ss_ds, batch_size=cfg.batch_size * 2, shuffle=False,
                        num_workers=cfg.num_workers, pin_memory=True)

    model.eval()
    all_preds = []
    all_targets = []

    for batch in loader:
        sources = batch[0].to(device, non_blocking=True)  # (B, N_MAX, T)
        labels = batch[1]                                   # (B, N_MAX, C)

        waveform = sources[:, 0, :]  # (B, T)
        target = labels[:, 0, :]     # (B, C)

        logits = model(waveform, apply_mel=True)
        preds = torch.sigmoid(logits).cpu().numpy()
        all_preds.append(preds)
        all_targets.append(target.numpy())

    all_preds = np.concatenate(all_preds, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)

    col_mask = all_targets.sum(axis=0) > 0
    if col_mask.sum() > 0:
        ss_auc = roc_auc_score(
            all_targets[:, col_mask], all_preds[:, col_mask], average="macro"
        )
        ss_ap = average_precision_score(
            all_targets[:, col_mask], all_preds[:, col_mask], average="macro"
        )
        return ss_auc, ss_ap, all_preds, all_targets
    return 0.0, 0.0, all_preds, all_targets


def build_scheduler(optimizer, cfg, steps_per_epoch):
    if cfg.scheduler == "cosine":
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg.epochs - cfg.warmup_epochs, eta_min=1e-6
        )
        if cfg.warmup_epochs > 0:
            warmup = torch.optim.lr_scheduler.LinearLR(
                optimizer, start_factor=1e-3, total_iters=cfg.warmup_epochs
            )
            return torch.optim.lr_scheduler.SequentialLR(
                optimizer, schedulers=[warmup, cosine],
                milestones=[cfg.warmup_epochs]
            )
        return cosine
    elif cfg.scheduler == "onecycle":
        return torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=cfg.lr,
            epochs=cfg.epochs, steps_per_epoch=steps_per_epoch,
        )
    return None


def save_checkpoint(model, optimizer, scheduler, scaler, epoch, best_ap,
                    history, exp_dir, ema=None,
                    tax_heads=None, source_pred_head=None):
    """Save full checkpoint for resumable training."""
    checkpoint = {
        "model": _get_model_state(model),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "epoch": epoch,
        "best_ap": best_ap,
        "history": history,
    }
    if scheduler is not None:
        checkpoint["scheduler"] = scheduler.state_dict()
    if ema is not None:
        checkpoint["ema"] = ema.state_dict()
    if tax_heads is not None:
        checkpoint["tax_heads"] = tax_heads.state_dict()
    if source_pred_head is not None:
        checkpoint["source_pred_head"] = source_pred_head.state_dict()
    torch.save(checkpoint, exp_dir / "checkpoint.pt")


def load_checkpoint(path, model, optimizer, scheduler, scaler, device, ema=None,
                    tax_heads=None, source_pred_head=None):
    """Load checkpoint and return (start_epoch, best_ap, history)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)

    _unwrap(model).load_state_dict(ckpt["model"])

    # Load optimizer state — handle param group count mismatches from code changes
    try:
        optimizer.load_state_dict(ckpt["optimizer"])
    except ValueError:
        is_main = not dist.is_initialized() or dist.get_rank() == 0
        if is_main:
            print("  Warning: optimizer state mismatch (param groups changed), "
                  "starting fresh optimizer")
    scaler.load_state_dict(ckpt["scaler"])
    if scheduler is not None and "scheduler" in ckpt:
        try:
            scheduler.load_state_dict(ckpt["scheduler"])
        except (ValueError, KeyError):
            is_main = not dist.is_initialized() or dist.get_rank() == 0
            if is_main:
                print("  Warning: scheduler state mismatch, starting fresh scheduler")
    if ema is not None and "ema" in ckpt:
        ema.load_state_dict(ckpt["ema"])
    if tax_heads is not None and "tax_heads" in ckpt:
        tax_heads.load_state_dict(ckpt["tax_heads"])
    if source_pred_head is not None and "source_pred_head" in ckpt:
        source_pred_head.load_state_dict(ckpt["source_pred_head"])

    if not dist.is_initialized() or dist.get_rank() == 0:
        print(f"Resumed from epoch {ckpt['epoch']} (best AP: {ckpt['best_ap']:.4f})")
    return ckpt["epoch"], ckpt["best_ap"], ckpt.get("history", [])


def _worker_init_fn(worker_id):
    """Seed numpy/random per DataLoader worker to avoid identical augmentations."""
    info = torch.utils.data.get_worker_info()
    seed = info.seed % (2**32) if info else worker_id
    np.random.seed(seed)
    import random
    random.seed(seed)


def _find_mosaic_dataset(train_ds):
    """Find the MosaicDataset inside a ConcatDataset (if present)."""
    if isinstance(train_ds, MosaicDataset):
        return train_ds
    if isinstance(train_ds, ConcatDataset):
        for ds in train_ds.datasets:
            if isinstance(ds, MosaicDataset):
                return ds
    return None


def _setup_ddp(rank, world_size, port=12356, device_id=None):
    from datetime import timedelta
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(port)
    kwargs = {"timeout": timedelta(minutes=30)}
    if device_id is not None:
        kwargs["device_id"] = torch.device(f"cuda:{device_id}")
    dist.init_process_group("nccl", rank=rank, world_size=world_size, **kwargs)


def _is_main(rank):
    return rank == 0


def _unwrap(model):
    """Get the base model from DDP/DataParallel wrapper."""
    if isinstance(model, (DDP, nn.DataParallel)):
        return model.module
    return model


def _training_worker(rank, world_size, cfg, gpu_ids, audio_cache=None):
    """Single DDP worker for supervised training."""
    gpu_id = gpu_ids[rank]
    if world_size > 1:
        _setup_ddp(rank, world_size, device_id=gpu_id)
    device = torch.device(f"cuda:{gpu_id}")
    torch.cuda.set_device(device)
    set_seed(cfg.seed + rank)

    is_main = _is_main(rank)

    exp_dir = Path(cfg.output_dir) / cfg.experiment_name
    hdd_dir = Path("experiments_hdd") / cfg.experiment_name

    if is_main:
        exp_dir.mkdir(parents=True, exist_ok=True)
        hdd_dir.mkdir(parents=True, exist_ok=True)
        cfg.save(exp_dir / "config.json")
        save_manifest(exp_dir, cfg)
        save_manifest(hdd_dir, cfg)
        print(f"\n{'='*60}")
        print(f"  Experiment: {cfg.experiment_name}")
        print(f"  Output:     {exp_dir.resolve()}")
        print(f"  Epoch logs: {hdd_dir.resolve()}")
        print(f"  DDP: {world_size} GPU(s) {gpu_ids}")
        print(f"{'='*60}\n")

    epoch_logger = EpochLogger(hdd_dir, save_weights=True) if is_main else None

    label2idx, idx2label = get_label_mapping(cfg.data_dir)

    fold_path = Path(cfg.data_dir) / "train_folds.csv"
    if fold_path.exists():
        train_df = pd.read_csv(fold_path)
    else:
        train_df = create_folds(cfg.data_dir, cfg.n_folds, cfg.seed)
    train_df["primary_label"] = train_df["primary_label"].astype(str)

    trn_df = train_df[train_df.fold != cfg.val_fold].reset_index(drop=True)
    val_df = train_df[train_df.fold == cfg.val_fold].reset_index(drop=True)
    if is_main:
        print(f"Train audio: {len(trn_df)}, Val audio: {len(val_df)}")

    # Build datasets
    train_ds = build_train_dataset(cfg, trn_df, label2idx, audio_cache=audio_cache)
    mosaic_ds = _find_mosaic_dataset(train_ds)

    if mosaic_ds is not None and audio_cache is not None and cfg.augment.mosaic_vocal_detector != "ml":
        mosaic_ds.vad_cache = audio_cache.vad_regions

    val_ds = AudioWindowDataset(val_df, cfg, label2idx, is_train=False)

    # Distributed samplers
    if world_size > 1:
        train_sampler = DistributedSampler(train_ds, num_replicas=world_size,
                                            rank=rank, shuffle=True)
        val_sampler = DistributedSampler(val_ds, num_replicas=world_size,
                                          rank=rank, shuffle=False)
    elif cfg.use_class_weights and not isinstance(train_ds, ConcatDataset):
        train_sampler = build_sampler(trn_df, label2idx)
        val_sampler = None
        if is_main:
            print(f"Class-weighted sampling: sqrt-inverse frequency")
    else:
        train_sampler = None
        val_sampler = None

    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size,
        sampler=train_sampler, shuffle=(train_sampler is None),
        num_workers=cfg.num_workers, pin_memory=cfg.pin_memory,
        drop_last=True, persistent_workers=cfg.num_workers > 0,
        collate_fn=collate_with_meta,
        worker_init_fn=_worker_init_fn,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.batch_size * 2,
        sampler=val_sampler, shuffle=False,
        num_workers=cfg.num_workers, pin_memory=cfg.pin_memory,
        persistent_workers=cfg.num_workers > 0,
        collate_fn=collate_with_meta,
    )

    if is_main:
        print(f"Train batches/epoch: {len(train_loader)}")

    # Build model
    model = build_model(cfg)
    if is_main:
        print(f"Model: {cfg.model_name} ({'SED' if cfg.use_sed else 'baseline'})")

    if cfg.init_weights:
        state = torch.load(cfg.init_weights, map_location="cpu", weights_only=True)

        # Auto-detect and fix prefix mismatches
        model_keys = set(model.state_dict().keys())
        state_keys = set(state.keys())

        remapped = {}
        for k, v in state.items():
            if k in model_keys:
                # Direct match
                remapped[k] = v
            elif f"backbone.{k}" in model_keys:
                # DINO checkpoint: missing "backbone." prefix
                remapped[f"backbone.{k}"] = v
            elif k.replace("fc1.", "head.fc.").replace("att_pool.", "head.") in model_keys:
                # Old v2 checkpoint: fc1/att_pool → head.fc/head.attention
                new_k = k.replace("fc1.", "head.fc.").replace("att_pool.", "head.")
                remapped[new_k] = v
            else:
                remapped[k] = v  # pass through, will be "unexpected" if no match

        missing, unexpected = model.load_state_dict(remapped, strict=False)
        if is_main:
            loaded = len(state) - len(unexpected)
            print(f"Initialized weights from: {cfg.init_weights}")
            print(f"  Loaded: {loaded}, Missing: {len(missing)}, Unexpected: {len(unexpected)}")

    model = model.to(device)
    if world_size > 1:
        model = DDP(model, device_ids=[gpu_id])

    # Parameter groups with layerwise LR decay (DINOv3 style)
    # Deeper backbone layers get lower LR, head gets full LR
    base = _unwrap(model)

    def _get_layer_id(name):
        """Assign layer depth for layerwise LR decay.

        Convention (DINOv3): deeper = lower layer_id = lower LR.
          layer 0: patch_embed, cls_token, pos_embed (input-level)
          layer 1..N: transformer blocks (block 0 = deepest)
          layer N+1: final norm (output-level, closest to head = highest backbone LR)
        """
        if "patch_embed" in name or "cls_token" in name or "pos_embed" in name:
            return 0
        elif "blocks." in name:
            try:
                return int(name.split("blocks.")[1].split(".")[0]) + 1
            except (IndexError, ValueError):
                return 0
        elif name.startswith("backbone."):
            # Final norm or other backbone params → highest backbone layer
            # (closest to head = least decay = highest LR)
            return -2  # sentinel: will be replaced with max_layer below
        return -1  # head params, not backbone

    # Count backbone depth
    max_layer = 0
    for name, _ in base.named_parameters():
        lid = _get_layer_id(name)
        if lid > max_layer:
            max_layer = lid
    # Add one more layer for final norm (sentinel -2 maps here)
    final_norm_layer = max_layer + 1
    n_layers = final_norm_layer + 1  # 0 to final_norm_layer inclusive

    # Build param groups with per-layer LR
    param_groups = []
    scoring_group = {"params": [], "lr": cfg.lr, "weight_decay": cfg.weight_decay,
                     "name": "scoring"}
    head_body_group = {"params": [], "lr": cfg.lr, "weight_decay": cfg.weight_decay,
                       "name": "head_body"}

    # Per-layer backbone groups
    layer_groups = {}
    for layer_id in range(n_layers):
        # LR decay: layer 0 (deepest) gets lowest, layer N (shallowest) gets highest
        decay = cfg.layerwise_lr_decay ** (n_layers - 1 - layer_id)
        layer_lr = cfg.lr * decay
        if layer_id == 0:  # patch_embed gets extra multiplier
            layer_lr *= cfg.patch_embed_lr_mult
        layer_groups[layer_id] = {
            "params": [], "lr": layer_lr, "weight_decay": cfg.weight_decay,
            "name": f"backbone_layer_{layer_id}"
        }

    def _no_weight_decay(name):
        """Bias and normalization params should not get weight decay."""
        return name.endswith(".bias") or "norm" in name.lower() or "bn" in name.lower()

    # Also create no-decay groups for each existing group
    no_decay_groups = {}  # keyed same as layer_groups, plus "scoring", "head_body"

    for name, param in base.named_parameters():
        if not param.requires_grad:
            continue
        wd = 0.0 if _no_weight_decay(name) else cfg.weight_decay

        if hasattr(base, 'head') and (
            'head.proto_kernel' in name or 'head.bias' in name or
            'head.classifier' in name or 'head.last_layer' in name
        ):
            if wd == 0.0:
                if "scoring_nodecay" not in no_decay_groups:
                    no_decay_groups["scoring_nodecay"] = {
                        "params": [], "lr": cfg.lr, "weight_decay": 0.0,
                        "name": "scoring_nodecay"
                    }
                no_decay_groups["scoring_nodecay"]["params"].append(param)
            else:
                scoring_group["params"].append(param)
        elif name.startswith('head.'):
            if wd == 0.0:
                if "head_body_nodecay" not in no_decay_groups:
                    no_decay_groups["head_body_nodecay"] = {
                        "params": [], "lr": cfg.lr, "weight_decay": 0.0,
                        "name": "head_body_nodecay"
                    }
                no_decay_groups["head_body_nodecay"]["params"].append(param)
            else:
                head_body_group["params"].append(param)
        else:
            lid = _get_layer_id(name)
            if lid == -2:
                lid = final_norm_layer  # final norm → highest backbone LR
            elif lid < 0 or lid not in layer_groups:
                lid = 0  # fallback: use lowest backbone LR
            if wd == 0.0:
                key = f"backbone_layer_{lid}_nodecay"
                if key not in no_decay_groups:
                    no_decay_groups[key] = {
                        "params": [], "lr": layer_groups[lid]["lr"],
                        "weight_decay": 0.0, "name": key
                    }
                no_decay_groups[key]["params"].append(param)
            else:
                layer_groups[lid]["params"].append(param)

    # Assemble: backbone layers (decay + no-decay) + head_body + scoring
    backbone_group_indices = []
    for lid in sorted(layer_groups.keys()):
        if layer_groups[lid]["params"]:
            backbone_group_indices.append(len(param_groups))
            param_groups.append(layer_groups[lid])
        nd_key = f"backbone_layer_{lid}_nodecay"
        if nd_key in no_decay_groups and no_decay_groups[nd_key]["params"]:
            backbone_group_indices.append(len(param_groups))
            param_groups.append(no_decay_groups[nd_key])
    if head_body_group["params"]:
        param_groups.append(head_body_group)
    if "head_body_nodecay" in no_decay_groups and no_decay_groups["head_body_nodecay"]["params"]:
        param_groups.append(no_decay_groups["head_body_nodecay"])
    param_groups.append(scoring_group)  # always present (may be empty)
    if "scoring_nodecay" in no_decay_groups and no_decay_groups["scoring_nodecay"]["params"]:
        param_groups.append(no_decay_groups["scoring_nodecay"])

    # Track indices for freeze logic (explicitly tracked, not assumed)
    scoring_group_idx = len(param_groups) - 1
    # Also include scoring_nodecay group in freeze logic
    scoring_group_indices = [i for i, g in enumerate(param_groups)
                             if g.get("name", "").startswith("scoring")]

    optimizer = torch.optim.AdamW(param_groups)

    if is_main:
        backbone_count = sum(len(g["params"]) for g in param_groups if g["name"].startswith("backbone"))
        head_count = len(head_body_group["params"])
        scoring_count = len(scoring_group["params"])
        min_lr = min(g["lr"] for g in param_groups if g["params"] and g["name"].startswith("backbone")) if backbone_count > 0 else cfg.lr
        max_lr = max(g["lr"] for g in param_groups if g["params"] and g["name"].startswith("backbone")) if backbone_count > 0 else cfg.lr
        print(f"Params: backbone={backbone_count} (lr={min_lr:.1e}→{max_lr:.1e}), "
              f"head_body={head_count}, scoring={scoring_count} (lr={cfg.lr:.1e})")
        print(f"Layerwise LR decay: {cfg.layerwise_lr_decay}, {n_layers} layers, "
              f"patch_embed_mult={cfg.patch_embed_lr_mult}")
        if cfg.freeze_last_layer_epochs > 0:
            print(f"Freeze scoring layer for {cfg.freeze_last_layer_epochs} epochs")

    criterion = build_criterion(cfg, verbose=is_main)

    spec_aug = SpecAugment(
        freq_mask_max=cfg.augment.freq_mask_max,
        time_mask_max=cfg.augment.time_mask_max,
    ).to(device)
    resize_crop = RandomResizeCrop(
        prob=cfg.augment.resize_crop_prob,
        min_scale=cfg.augment.resize_crop_min,
    ).to(device)
    scaler = GradScaler(enabled=cfg.mixed_precision)

    # EMA
    ema = None
    if cfg.use_ema:
        base = _unwrap(model)
        total_steps = cfg.epochs * len(train_loader)
        ema = ModelEMA(base, decay=cfg.ema_decay,
                       schedule=cfg.ema_schedule,
                       decay_start=cfg.ema_decay_start,
                       decay_end=cfg.ema_decay_end, total_steps=total_steps)
        if is_main:
            if cfg.ema_schedule == "constant":
                print(f"EMA: constant decay={cfg.ema_decay}")
            else:
                print(f"EMA: cosine {cfg.ema_decay_start} -> {cfg.ema_decay_end} "
                      f"over {total_steps} steps")

    # Sample tracking (rank 0 only)
    tracked_samples = None
    if is_main:
        tax_path = str(Path(cfg.data_dir) / "taxonomy.csv")
        tracked_samples = select_vad_samples(trn_df, taxonomy_path=tax_path)
        print(f"Tracking {len(tracked_samples)} sample files")

    # Auxiliary heads — add their params to the optimizer BEFORE scheduler/resume
    aux_params = []

    # Taxonomy heads (Perch 2.0 style)
    tax_heads = None
    if cfg.use_taxonomy_heads:
        base = _unwrap(model)
        tax_path = str(Path(cfg.data_dir) / "taxonomy.csv")
        tax_heads = TaxonomyHeads(
            in_features=base.feat_dim,
            taxonomy_path=tax_path,
            species_label2idx=label2idx,
            stop_gradient=cfg.taxonomy_stop_gradient,
        ).to(device)
        aux_params.extend(tax_heads.parameters())
        if is_main:
            print(f"Taxonomy heads: genus={tax_heads.n_genus}, class={tax_heads.n_class}, "
                  f"weight={cfg.taxonomy_loss_weight}, stop_grad={cfg.taxonomy_stop_gradient}")

    # Source prediction (Phase 1 only — pretraining without distillation)
    source_pred_head = None
    recording_index = None
    if cfg.use_source_prediction and not cfg.use_online_teacher:
        ss_dir = str(Path(cfg.data_dir) / "train_soundscapes")
        recording_index = build_recording_index(trn_df, soundscape_dir=ss_dir)
        base = _unwrap(model)
        source_pred_head = SourcePredictionHead(
            in_features=base.feat_dim,
            n_recordings=len(recording_index),
            rank=cfg.source_pred_rank,
        ).to(device)
        aux_params.extend(source_pred_head.parameters())
        if is_main:
            print(f"Source prediction (Phase 1): {len(recording_index)} recordings, "
                  f"rank={cfg.source_pred_rank}, weight={cfg.source_pred_weight}")
    elif cfg.use_source_prediction and cfg.use_online_teacher:
        if is_main:
            print("Source prediction: SKIPPED (Phase 2 distillation — not applicable)")

    # Add auxiliary head params to optimizer BEFORE building scheduler
    if aux_params:
        optimizer.add_param_group({"params": aux_params, "lr": cfg.lr, "weight_decay": 0.0})
        if is_main:
            print(f"Auxiliary params added to optimizer: {len(aux_params)} tensors")

    # Rebuild scheduler AFTER all param groups are finalized (fixes Bug 9)
    scheduler = build_scheduler(optimizer, cfg, len(train_loader))

    # Auto-resume (AFTER aux heads created so we can restore their weights)
    start_epoch = 1
    best_metric_val = 0.0
    history = []

    ckpt_path = None
    if cfg.resume_from:
        ckpt_path = Path(cfg.resume_from) / "checkpoint.pt"
    elif (exp_dir / "checkpoint.pt").exists():
        ckpt_path = exp_dir / "checkpoint.pt"

    if ckpt_path and ckpt_path.exists():
        start_epoch, best_metric_val, history = load_checkpoint(
            ckpt_path, model, optimizer, scheduler, scaler, device, ema,
            tax_heads=tax_heads, source_pred_head=source_pred_head,
        )
        start_epoch += 1

    # Wandb (rank 0 only)
    if cfg.use_wandb and is_main:
        try:
            import wandb
            from dataclasses import asdict
            wandb.init(project=cfg.wandb_project, name=cfg.experiment_name,
                       group="supervised", tags=["supervised", "sed"],
                       config=asdict(cfg),
                       resume="allow" if cfg.resume_from else None)
        except Exception as e:
            print(f"Wandb init failed: {e}")
            cfg.use_wandb = False

    # Online teacher + anti-collapse mechanisms
    teacher_model = None
    t_centering = None
    t_sharpening = None
    koleo_fn = None

    if cfg.use_ema and cfg.use_online_teacher:
        teacher_model = deepcopy(_unwrap(model)).to(device)
        teacher_model.eval()
        for p in teacher_model.parameters():
            p.requires_grad = False
        if ema is not None:
            teacher_model.load_state_dict(ema.shadow)

        # DINOv2/v3 anti-collapse
        if cfg.teacher_centering:
            t_centering = TeacherCentering(cfg.num_classes, cfg.teacher_center_momentum).to(device)
        t_sharpening = TeacherSharpening(
            start_temp=cfg.teacher_temp_start,
            end_temp=cfg.teacher_temp_end,
            warmup_epochs=cfg.teacher_temp_warmup_epochs,
        )
        if cfg.koleo_loss_weight > 0:
            koleo_fn = KoLeoLoss().to(device)

        if is_main:
            print(f"Online teacher: weight={cfg.teacher_loss_weight}, "
                  f"temp={cfg.teacher_temp_start}→{cfg.teacher_temp_end} "
                  f"(warmup {cfg.teacher_temp_warmup_epochs}ep), "
                  f"center={cfg.teacher_centering}, koleo={cfg.koleo_loss_weight}")

    # ---- Training loop ----
    global_step = (start_epoch - 1) * len(train_loader)

    for epoch in range(start_epoch, cfg.epochs + 1):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        # Freeze/unfreeze backbone and scoring layer
        freeze_backbone = epoch <= cfg.freeze_backbone_epochs
        freeze_scoring = epoch <= cfg.freeze_last_layer_epochs
        if freeze_backbone:
            for idx in backbone_group_indices:
                optimizer.param_groups[idx]["lr"] = 0.0
        if freeze_scoring:
            for idx in scoring_group_indices:
                optimizer.param_groups[idx]["lr"] = 0.0
        if is_main:
            if epoch == cfg.freeze_backbone_epochs + 1 and cfg.freeze_backbone_epochs > 0:
                print(f"  Unfreezing backbone")
            if epoch == cfg.freeze_last_layer_epochs + 1 and cfg.freeze_last_layer_epochs > 0:
                print(f"  Unfreezing scoring layer")

        if is_main and epoch == 1:
            parts = []
            if freeze_backbone:
                parts.append(f"backbone frozen for {cfg.freeze_backbone_epochs}ep")
            if freeze_scoring:
                parts.append(f"scoring frozen for {cfg.freeze_last_layer_epochs}ep")
            if parts:
                print(f"  Freeze: {', '.join(parts)}")

        t0 = time.time()
        if epoch_logger:
            epoch_logger.reset()

        train_loss, global_step = train_one_epoch(
            model, train_loader, optimizer, scheduler, criterion,
            scaler, spec_aug, resize_crop, cfg, device, epoch, ema=ema,
            teacher_model=teacher_model,
            teacher_centering=t_centering,
            teacher_sharpening=t_sharpening,
            koleo_loss_fn=koleo_fn,
            tax_heads=tax_heads,
            source_pred_head=source_pred_head,
            recording_index=recording_index,
            global_step_offset=global_step,
            epoch_logger=epoch_logger if is_main else None,
        )

        # Validation — ALL ranks run (each on its DDP shard) to avoid deadlocks
        val_loss, val_auc, val_ap, val_preds, val_targets = validate(
            model, val_loader, criterion, device, cfg.num_classes
        )

        ema_val_auc, ema_val_ap = None, None
        if ema is not None:
            base = _unwrap(model)
            ema.apply(base)
            _, ema_val_auc, ema_val_ap, _, _ = validate(
                model, val_loader, criterion, device, cfg.num_classes
            )
            ema.restore(base)

        # Soundscape eval + gradient norms — rank 0 only (no DDP sync needed)
        ss_auc, ss_ap, ss_preds, ss_targets = None, None, None, None
        grad_norms = None
        if is_main:
            run_ss = (epoch % 5 == 0 or epoch == cfg.epochs or
                      cfg.best_metric.startswith("ss_"))
            if run_ss:
                result = validate_soundscape(
                    _unwrap(model), cfg, device, label2idx)
                ss_auc, ss_ap = result[0], result[1]
                ss_preds, ss_targets = result[2], result[3]

            grad_norms = _collect_gradient_norms(model)

        # Sync so all ranks advance to scheduler.step() together
        if world_size > 1:
            dist.barrier()

        if scheduler is not None and cfg.scheduler == "cosine":
            scheduler.step()

        sample_pred_metrics = {}
        if is_main and tracked_samples:
            sample_pred_metrics = compute_sample_predictions(
                _unwrap(model), tracked_samples, label2idx,
                audio_dir=str(Path(cfg.data_dir) / "train_audio"),
                cfg=cfg, device=device,
            )

        elapsed = time.time() - t0

        if is_main:
            log_str = (f"Epoch {epoch}/{cfg.epochs} | "
                       f"Train: {train_loss:.4f} | "
                       f"Val: {val_loss:.4f} AUC={val_auc:.4f} AP={val_ap:.4f}")
            if ema_val_auc is not None:
                log_str += f" | EMA: AUC={ema_val_auc:.4f} AP={ema_val_ap:.4f}"
            if ss_auc is not None:
                log_str += f" | SS: AUC={ss_auc:.4f} AP={ss_ap:.4f}"
            log_str += f" | {elapsed:.0f}s"
            print(log_str)

            epoch_stats = {
                "epoch": epoch, "train_loss": train_loss,
                "val_loss": val_loss, "val_auc": val_auc, "val_ap": val_ap,
                "lr": optimizer.param_groups[0]["lr"], "time": elapsed,
            }
            if ema_val_auc is not None:
                epoch_stats["ema_val_auc"] = ema_val_auc
                epoch_stats["ema_val_ap"] = ema_val_ap
                epoch_stats["ema_decay"] = ema.current_decay
            if ss_auc is not None:
                epoch_stats["ss_auc"] = ss_auc
                epoch_stats["ss_ap"] = ss_ap
            if sample_pred_metrics:
                epoch_stats.update(sample_pred_metrics)
            history.append(epoch_stats)

            if cfg.use_wandb:
                import wandb
                wandb.log(epoch_stats, step=epoch)

            # Save best model based on configured metric
            metric_map = {
                "ss_auc": ss_auc,
                "val_auc": val_auc,
                "val_ap": val_ap,
                "ema_val_auc": ema_val_auc,
                "ema_val_ap": ema_val_ap,
            }
            current_metric = metric_map.get(cfg.best_metric)

            if current_metric is not None and current_metric > best_metric_val:
                best_metric_val = current_metric
                base = _unwrap(model)
                if ema is not None:
                    ema.apply(base)
                    torch.save(base.state_dict(), exp_dir / "best_model.pt")
                    ema.restore(base)
                else:
                    torch.save(base.state_dict(), exp_dir / "best_model.pt")
                print(f"  -> New best {cfg.best_metric}: {best_metric_val:.4f}"
                      f"{' (EMA)' if ema is not None else ''}")

            torch.save(_unwrap(model).state_dict(), exp_dir / "last_model.pt")

            if ema is not None:
                base = _unwrap(model)
                ema.apply(base)
                torch.save(base.state_dict(), exp_dir / "ema_model.pt")
                ema.restore(base)

            save_checkpoint(model, optimizer, scheduler, scaler, epoch, best_metric_val,
                            history, exp_dir, ema=ema,
                            tax_heads=tax_heads, source_pred_head=source_pred_head)

            ema_state = dict(ema.shadow) if ema is not None else None
            epoch_logger.save_epoch(
                epoch, model=_unwrap(model),
                ema_model_state=ema_state,
                val_preds=val_preds, val_targets=val_targets,
                ss_preds=ss_preds, ss_targets=ss_targets,
                gradient_norms=grad_norms,
                extra_metrics=epoch_stats,
            )

    if is_main:
        with open(exp_dir / "history.json", "w") as f:
            json.dump(history, f, indent=2)
        if cfg.use_wandb:
            import wandb
            wandb.finish()
        print(f"\n{'='*60}")
        print(f"  Training complete. Best {cfg.best_metric}: {best_metric_val:.4f}")
        print(f"  Checkpoints: {exp_dir.resolve()}")
        print(f"  Epoch logs:  {hdd_dir.resolve()}")
        print(f"{'='*60}")

    if world_size > 1:
        dist.destroy_process_group()

    return best_metric_val if is_main else None


def run_training(cfg: TrainConfig):
    """Launch supervised training. DDP if multiple GPUs, direct if single."""
    set_seed(cfg.seed)

    gpu_ids = cfg.gpus
    world_size = len(gpu_ids)

    # Load audio cache ONCE before spawning (shared via copy-on-write)
    audio_cache = None
    if cfg.use_audio_cache:
        audio_cache = AudioCache(sr=cfg.audio.sample_rate)
        audio_dir = str(Path(cfg.data_dir) / "train_audio")
        fold_path = Path(cfg.data_dir) / "train_folds.csv"
        if fold_path.exists():
            trn_df = pd.read_csv(fold_path)
            trn_df = trn_df[trn_df.fold != cfg.val_fold]
            filenames = trn_df["filename"].unique().tolist()
        else:
            filenames = []
        audio_cache.load_all(filenames, audio_dir, n_workers=cfg.audio_cache_workers)

        if cfg.augment.mosaic_prob > 0 and cfg.augment.mosaic_vocal_detector != "ml":
            vad_kwargs = dict(cfg.augment.mosaic_vocal_detector_kwargs)
            audio_cache.precompute_vad(method=cfg.augment.mosaic_vocal_detector,
                                       **vad_kwargs)

    if world_size > 1:
        print(f"Launching DDP: {world_size} GPUs {gpu_ids}")
        import torch.multiprocessing as mp
        mp.spawn(_training_worker, args=(world_size, cfg, gpu_ids, audio_cache),
                 nprocs=world_size, join=True)
    else:
        return _training_worker(rank=0, world_size=1, cfg=cfg, gpu_ids=gpu_ids,
                                audio_cache=audio_cache)
