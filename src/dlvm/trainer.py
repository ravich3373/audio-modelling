"""DLVM trainer (cached features, single GPU — the model is small and feature IO dominates). Reuses the
shared PerchFeatureStore / PerchWindowDataset (cached + feature-space mosaic), evaluate_all, _load_eval_bundle
and run_diagnostics from the perch_decoder paradigm, so the DLVM is measured on the *identical* all-234 eval
and gets the same end-of-run diagnostics.md. Adds: class-balanced sampling (long-tail) + the DLVM loss (ASL).
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler, ConcatDataset
from torch.amp import autocast, GradScaler

from src.ema import ModelEMA
from src.perch_decoder.dataset import PerchFeatureStore, PerchWindowDataset, load_eval_exclude
from src.perch_decoder.trainer import _build_scheduler, evaluate_all, _load_eval_bundle
from src.perch_decoder.diagnostics import run_diagnostics
from .config import DLVMConfig
from .model import DLVM
from .loss import DLVMLoss
from .data import UnlabeledFeatureStore, UnlabeledWindowDataset, PseudoLabelDataset


def _cycle(loader):
    """Infinite reshuffling iterator over a (smaller) loader — for the unlabelled recon stream."""
    while True:
        for b in loader:
            yield b


def _kl_freebits(mu, logvar, free_bits):
    """Per-dim free-bits KL, MEANed over (batch, tokens, dims) so it stays O(1) (see KL-collapse note)."""
    return (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp())).clamp(min=free_bits).mean()


def _gmm_kl(mu, logvar, y, means, free_bits):
    """Phase 3a: KL from q(z_t|x)=N(mu,σ²) to a label-restricted GMM(K+1) prior with unit-variance components
    at `means` (class anchors + background). HARD assignment — each token is pulled to its NEAREST *present*
    class (or background) component; y (B,C) gates which class components are allowed per window (bg always).
    Means appear via ||mu-mean_k||² = ||mu||²+||mean_k||²-2 mu·mean_k (no L-blowup). Free-bits clamp avoids collapse."""
    B, T, L = mu.shape
    term_q = 0.5 * (logvar.exp() - 1.0 - logvar).sum(-1)                      # (B,T) component-independent part
    dist2 = (mu * mu).sum(-1, keepdim=True) + (means * means).sum(-1)[None, None, :] - 2.0 * (mu @ means.t())
    kl_k = (term_q.unsqueeze(-1) + 0.5 * dist2) / L                           # (B,T,C+1) per-dim (O(1), matches _kl_freebits)
    allowed = torch.cat([y > 0.5, torch.ones(B, 1, dtype=torch.bool, device=y.device)], 1)   # bg always allowed
    kl_k = kl_k.masked_fill(~allowed.unsqueeze(1), float("inf"))
    return kl_k.min(-1).values.clamp(min=free_bits).mean()                   # nearest allowed component, per token


def _ivae_kl(mu_q, lv_q, mu_p, lv_p, free_bits):
    """Phase 4 iVAE: per-dim KL(N(mu_q,e^lv_q) || N(mu_p,e^lv_p)) to the metadata-conditioned prior
    (mu_p,lv_p are (B,1,L), broadcast over tokens), MEANed (O(1)) + free-bits clamped."""
    kl = 0.5 * (lv_p - lv_q + (lv_q.exp() + (mu_q - mu_p).pow(2)) / lv_p.exp() - 1.0)
    return kl.clamp(min=free_bits).mean()


def _class_balanced_sampler(cfg, store, train_ds):
    """WeightedRandomSampler: each window's weight = max over its present classes of the class's
    effective-number weight (Cui et al. 2019), so windows carrying rare classes are sampled more."""
    MH = np.load(Path(cfg.feat_dir) / "windows_multihot.npy").astype(np.float32)
    rows = train_ds.rows
    freq = MH[rows].sum(0)                                              # per-class count in the train pool
    beta = cfg.cb_beta
    eff_w = np.where(freq > 0, (1.0 - beta) / (1.0 - np.power(beta, np.maximum(freq, 1.0))), 0.0)
    eff_w = eff_w / (eff_w[freq > 0].mean() + 1e-12)                   # normalize ~1
    Wrows = MH[rows] * eff_w[None, :]
    w = Wrows.max(1)                                                   # rarest-present-class weight per window
    w[w <= 0] = w[w > 0].min() if (w > 0).any() else 1.0
    return WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), num_samples=len(rows), replacement=True)


def _maybe_diagnose(cfg, store, exp_dir, device):
    if not getattr(cfg, "run_diagnostics", False):
        return
    try:
        best = Path(exp_dir) / "best_model.pt"
        if not best.exists():
            print("[dlvm] no best_model.pt; skipping diagnostics"); return
        model = DLVM(cfg, store.num_sites, store.perch_col).to(device)
        model.load_state_dict(torch.load(best, map_location=device))
        print("[dlvm] end-of-training diagnostics on best checkpoint...")
        R = run_diagnostics(cfg, store, None, device, exp_dir, model=model)
        print(f"[dlvm] diagnostics: decoder mosaic AUC {R.get('decoder_mosaic_auc')} -> {exp_dir}/diagnostics.md")
        # Automated per-class + domain-shift analysis (analysis.md inside exp_dir)
        from src.post_train_analysis import write_analysis
        write_analysis(exp_dir, model=model, device=device)
    except Exception as e:
        import traceback; traceback.print_exc(); print(f"[dlvm] diagnostics FAILED (non-fatal): {e}")


def run_dlvm_training(cfg: DLVMConfig):
    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed)
    device = torch.device(f"cuda:{cfg.gpu}" if torch.cuda.is_available() else "cpu")
    exp_dir = Path(cfg.output_dir) / cfg.experiment_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(exp_dir / "config.json")

    store = PerchFeatureStore(cfg.feat_dir, preload_logits=cfg.preload_logits)
    train_ds = PerchWindowDataset(store, cfg, "train")
    val_ds = PerchWindowDataset(store, cfg, "val")
    sampler = _class_balanced_sampler(cfg, store, train_ds) if cfg.class_balanced else None
    if cfg.use_pseudolabels and not cfg.class_balanced:
        pl_ds = PseudoLabelDataset(UnlabeledFeatureStore(cfg.unlabeled_feat_dir), cfg.pseudolabel_path)
        n_lab = len(train_ds); train_ds = ConcatDataset([train_ds, pl_ds])
        print(f"[dlvm] tail balancing: +{len(pl_ds)} Perch-mined pseudo-labelled windows (labelled {n_lab} -> {len(train_ds)})")
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=(sampler is None), sampler=sampler,
                              num_workers=cfg.num_workers, pin_memory=cfg.pin_memory, drop_last=True,
                              persistent_workers=cfg.num_workers > 0)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size * 2, shuffle=False, num_workers=cfg.num_workers)
    eval_bundle = _load_eval_bundle(cfg, store)

    # Phase 2b / E3: an infinite stream of UNLABELLED soundscape windows.
    #   use_unlabeled  -> recon/KL on unlabelled (domain alignment, P2b)
    #   use_self_distill -> consistency loss vs a frozen teacher (E3 noisy-student / mean-teacher)
    unlab_iter = None
    if (cfg.use_unlabeled and cfg.use_vae) or cfg.use_self_distill:
        u_store = UnlabeledFeatureStore(cfg.unlabeled_feat_dir)
        u_loader = DataLoader(UnlabeledWindowDataset(u_store, include_logits=True),
                              batch_size=cfg.unlabeled_batch_size, shuffle=True,
                              num_workers=cfg.num_workers, pin_memory=cfg.pin_memory,
                              drop_last=True, persistent_workers=cfg.num_workers > 0)
        unlab_iter = _cycle(u_loader)
        modes = []
        if cfg.use_unlabeled and cfg.use_vae: modes.append(f"recon (w={cfg.unlabeled_weight})")
        if cfg.use_self_distill:             modes.append(f"self-distill (w={cfg.self_distill_weight})")
        print(f"[dlvm] unlabelled stream: {len(u_store)} soundscape windows | {' + '.join(modes)}")

    # E3: load the frozen teacher once.
    teacher = None
    if cfg.use_self_distill:
        if not cfg.teacher_ckpt:
            raise ValueError("use_self_distill requires teacher_ckpt")
        teacher = DLVM(cfg, store.num_sites, store.perch_col).to(device).eval()
        # strict=False so missing student-only auxiliary heads (e.g. distill_head when adding
        # perch_distill on top of a teacher trained without it) don't crash teacher loading.
        teacher.load_state_dict(torch.load(cfg.teacher_ckpt, map_location=device), strict=False)
        for p in teacher.parameters(): p.requires_grad = False
        print(f"[dlvm] teacher loaded from {cfg.teacher_ckpt} (frozen, strict=False)")

    model = DLVM(cfg, store.num_sites, store.perch_col).to(device)
    # Initialise from a checkpoint when `init_from_teacher=True` AND `teacher_ckpt` is set.  This is
    # independent of `use_self_distill` — you may want to fine-tune from a strong starting point
    # without the live distillation signal (controlled A/B experiments rely on this).
    if cfg.init_from_teacher and cfg.teacher_ckpt:
        model.load_state_dict(torch.load(cfg.teacher_ckpt, map_location=device), strict=False)
        print(f"[dlvm] init from teacher_ckpt={cfg.teacher_ckpt} (strict=False, self_distill={cfg.use_self_distill})")
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[dlvm] {cfg.experiment_name} | phase {cfg.phase} | loss={cfg.loss_fn} class_balanced={cfg.class_balanced} "
          f"| params {n_params/1e6:.2f}M | train={len(train_ds)} val={len(val_ds)} | sampler={'CB' if sampler else 'uniform'}")
    criterion = DLVMLoss(cfg).to(device)                                          # move criterion to device (its Parameters too)
    optimizer = torch.optim.AdamW(list(model.parameters()) + list(criterion.parameters()),  # include criterion's learnable params (MNAR propensity etc.)
                                  lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = _build_scheduler(optimizer, cfg, len(train_loader))
    scaler = GradScaler("cuda", enabled=cfg.mixed_precision)
    ema = ModelEMA(model, decay=cfg.ema_decay, schedule="constant") if cfg.use_ema else None

    history, best, gstep = [], -1.0, 0
    for epoch in range(cfg.epochs):
        t0 = time.time(); model.train()
        losses, clfs, recons, kls, urecons, orthos, distills, sds = [], [], [], [], [], [], [], []
        kl_w = cfg.kl_weight * min(1.0, (epoch + 1) / max(cfg.kl_anneal_epochs, 1)) if cfg.use_vae else 0.0
        criterion.mnar_active = getattr(cfg, "use_mechanism", False) and epoch >= cfg.mnar_warmup_epochs
        proto_ortho = getattr(cfg, "head_type", "query") == "prototype" and getattr(cfg, "ortho_weight", 0) > 0
        perch_distill = getattr(cfg, "use_perch_distill", False) and cfg.use_vae
        for b in train_loader:
            sp = b["spatial"].to(device); lg = b["perch_logits"].to(device); y = b["label"].to(device)
            h, s, mo = b["hour"].to(device), b["site"].to(device), b["month"].to(device)
            optimizer.zero_grad(set_to_none=True)
            with autocast("cuda", enabled=cfg.mixed_precision):
                logits, recon, mu, logvar = model.forward_train(sp, lg, h, s, mo)
                vae = None
                if cfg.use_vae:
                    recon_loss = cfg.recon_weight * torch.nn.functional.mse_loss(recon, sp)
                    if cfg.use_gmm_prior:
                        klv = _gmm_kl(mu, logvar, y, model.gmm_means(), cfg.free_bits)
                    elif cfg.use_ivae:
                        pm, plv = model.prior_params(h, s, mo)
                        klv = _ivae_kl(mu, logvar, pm.unsqueeze(1), plv.unsqueeze(1), cfg.free_bits)
                    else:
                        klv = _kl_freebits(mu, logvar, cfg.free_bits)
                    vae = (recon_loss, kl_w * klv)
                loss, comp = criterion(logits, y, vae=vae)
                if proto_ortho:
                    ortho_loss = cfg.ortho_weight * model.orthogonality_loss()
                    loss = loss + ortho_loss
                    comp["ortho"] = float(ortho_loss.detach())
                if perch_distill:
                    distill_pred = model.distill_from_latent(mu, pool=cfg.perch_distill_pool)   # (B, 14795)
                    distill_loss = cfg.perch_distill_weight * torch.nn.functional.mse_loss(distill_pred, lg.detach())
                    loss = loss + distill_loss
                    comp["distill"] = float(distill_loss.detach())
                u_recon_val = None
                if unlab_iter is not None:                     # Phase 2b recon and/or E3 self-distill on unlabelled
                    ub = next(unlab_iter)
                    sp_u = ub["spatial"].to(device, non_blocking=True)
                    lg_u = ub["perch_logits"].to(device, non_blocking=True)
                    h_u, s_u, mo_u = ub["hour"].to(device), ub["site"].to(device), ub["month"].to(device)
                    if cfg.use_unlabeled and cfg.use_vae:                                       # Phase 2b: unlabelled recon
                        recon_u, mu_u, logvar_u = model.recon_only(sp_u, h_u, s_u, mo_u, logits=lg_u)
                        recon_u_loss = cfg.recon_weight * torch.nn.functional.mse_loss(recon_u, sp_u)
                        loss = loss + cfg.unlabeled_weight * (recon_u_loss + kl_w * _kl_freebits(mu_u, logvar_u, cfg.free_bits))
                        u_recon_val = float(recon_u_loss.detach())
                    if cfg.use_self_distill and teacher is not None:                            # E3: consistency to teacher
                        with torch.no_grad():
                            t_logits = teacher(sp_u, lg_u, h_u, s_u, mo_u)                     # (B, 234)
                            t_probs = torch.sigmoid(t_logits)                                   # soft targets ∈ [0,1]
                        s_logits = model(sp_u, lg_u, h_u, s_u, mo_u)                            # student forward (deterministic)
                        # BCE-with-soft-targets is the standard distillation loss for multi-label sigmoid;
                        # bounded scale (no MSE-blow-up from large negative logits) and matches the labelled BCE.
                        sd_loss = cfg.self_distill_weight * torch.nn.functional.binary_cross_entropy_with_logits(s_logits, t_probs)
                        loss = loss + sd_loss
                        comp["sd"] = float(sd_loss.detach())
            scaler.scale(loss).backward()
            if cfg.clip_grad > 0:
                scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_grad)
            scaler.step(optimizer); scaler.update()
            if ema is not None: ema.step(model, global_step=gstep)
            losses.append(float(loss.detach())); clfs.append(comp["clf"]); gstep += 1
            if "recon" in comp: recons.append(comp["recon"]); kls.append(comp["kl"])
            if u_recon_val is not None: urecons.append(u_recon_val)
            if "ortho" in comp: orthos.append(comp["ortho"])
            if "distill" in comp: distills.append(comp["distill"])
            if "sd" in comp: sds.append(comp["sd"])
        if scheduler is not None: scheduler.step()

        ev = evaluate_all(model, val_loader, eval_bundle, device, cfg, ema)
        stats = {"epoch": epoch, "train_loss": float(np.mean(losses)), "train_clf": float(np.mean(clfs)),
                 "ss_auc": ev["ss_auc"], "ss_ap": ev["ss_ap"], "select": ev["select"],
                 "lr": optimizer.param_groups[0]["lr"], "time": time.time() - t0}
        if "full_auc" in ev:
            stats["mosaic_auc"] = ev["mosaic_auc"]; stats["full_auc"] = ev["full_auc"]
        if recons:
            stats["recon"] = float(np.mean(recons)); stats["kl"] = float(np.mean(kls))
        if urecons:
            stats["urecon"] = float(np.mean(urecons))
        if orthos:
            stats["ortho"] = float(np.mean(orthos))
        if distills:
            stats["distill"] = float(np.mean(distills))
        if sds:
            stats["sd"] = float(np.mean(sds))
        if criterion.mnar_active:
            stats["mnar_masked"] = criterion.last_mnar_masked
        history.append(stats)
        print(f"ep {epoch:03d} loss {stats['train_loss']:.4f} | ss_auc {ev['ss_auc']:.4f}"
              + (f" mosaic {ev['mosaic_auc']:.4f} full {ev['full_auc']:.4f} sel {ev['select']:.4f}" if "full_auc" in ev else "")
              + (f" | recon {stats['recon']:.3f} kl {stats['kl']:.2f}" if recons else "")
              + (f" urecon {stats['urecon']:.3f}" if urecons else "")
              + (f" mnar_masked {stats['mnar_masked']:.3f}" if "mnar_masked" in stats else "")
              + f" | {stats['time']:.0f}s")
        ed = exp_dir / "epochs" / f"epoch_{epoch:03d}"; ed.mkdir(parents=True, exist_ok=True)
        np.savez(ed / "ss_preds.npz", preds=ev["ss_preds"], targets=ev["ss_targs"])
        (ed / "metrics.json").write_text(json.dumps(stats, indent=2))
        (exp_dir / "history.json").write_text(json.dumps(history, indent=2))
        torch.save(model.state_dict(), exp_dir / "last_model.pt")
        if ema is not None: torch.save(ema.shadow, exp_dir / "ema_model.pt")
        if ev["select"] > best:
            best = ev["select"]
            torch.save(ema.shadow if ema is not None else model.state_dict(), exp_dir / "best_model.pt")
            (exp_dir / "best_metric.json").write_text(json.dumps(
                {"epoch": epoch, "select": best, "ss_auc": ev["ss_auc"], "full_auc": ev.get("full_auc")}, indent=2))
    print(f"[dlvm] done. best select={best:.4f} -> {exp_dir}/best_model.pt")
    _maybe_diagnose(cfg, store, exp_dir, device)
    return best


def run_dlvm_training_realmosaic(cfg: DLVMConfig):
    """E5: same DLVM recipe, but train on REAL audio mosaics fed through Perch via a Ray actor pool
    (replaces the cached feature-space mosaic). Mirrors `perch_decoder_rt` pattern: producer thread
    pulls batches, dispatches mosaic waveforms to Perch actors, fills `spatial`/`perch_logits` rows
    before the trainer step. All VAE / perch-distill / prototype / self-distill bells are kept."""
    import os, threading, queue
    from functools import partial
    os.environ.setdefault("RAY_DEFAULT_PYTHON_VERSION_MATCH_LEVEL", "minor")
    import ray
    from src.perch_decoder.dataset import MosaicWaveformDataset, collate_mosaic
    from src.perch_decoder.perch_service import make_perch_pool

    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed)
    n_visible = torch.cuda.device_count()
    gpu_idx = (cfg.trainer_gpu_index if cfg.trainer_gpu_index >= 0
               else (cfg.n_perch_actors if cfg.n_perch_actors < n_visible else n_visible - 1))
    device = torch.device(f"cuda:{gpu_idx}")
    exp_dir = Path(cfg.output_dir) / cfg.experiment_name; exp_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(exp_dir / "config.json")

    store = PerchFeatureStore(cfg.feat_dir, preload_logits=cfg.preload_logits)
    wav_cache = np.load(cfg.wav_cache, mmap_mode="r") if (cfg.wav_cache and Path(cfg.wav_cache).exists()) else None
    # Audio-domain augmentations: BNM + pink/Gaussian + EQ + time-shift + pitch (all configurable).
    audio_aug = None
    if getattr(cfg, "use_audio_aug", False):
        from src.audio_aug import AudioAugmentChain
        bg_wavs = (np.load(cfg.bg_waveforms_path, mmap_mode="r")
                   if cfg.bnm_prob > 0 and Path(cfg.bg_waveforms_path).exists() else None)
        audio_aug = AudioAugmentChain(cfg, bg_waveforms=bg_wavs)
        print(f"[dlvm_rt] audio aug ON: bnm={cfg.bnm_prob}(SNR {cfg.bnm_snr_min}-{cfg.bnm_snr_max}dB) "
              f"pink={cfg.pink_noise_prob} gauss={cfg.gauss_noise_prob} eq={cfg.eq_prob} "
              f"time_shift={cfg.time_shift_prob} pitch={cfg.pitch_shift_prob} "
              f"| bg_pool size={len(bg_wavs) if bg_wavs is not None else 0}")
    train_ds = MosaicWaveformDataset(store, cfg, "train", wav_cache=wav_cache, audio_aug=audio_aug)
    val_ds = MosaicWaveformDataset(store, cfg, "val")
    collate = partial(collate_mosaic, n_classes=cfg.num_classes, spatial_tokens=cfg.n_spatial_tokens,
                      spatial_dim=cfg.spatial_dim, perch_dim=cfg.perch_logits_dim)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers,
                              collate_fn=collate, drop_last=True, persistent_workers=cfg.num_workers > 0)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size * 2, shuffle=False,
                            num_workers=cfg.num_workers, collate_fn=collate)
    eval_bundle = _load_eval_bundle(cfg, store)

    model = DLVM(cfg, store.num_sites, store.perch_col).to(device)
    # Init from checkpoint independent of self_distill (see run_dlvm_training for rationale).
    if cfg.init_from_teacher and cfg.teacher_ckpt:
        model.load_state_dict(torch.load(cfg.teacher_ckpt, map_location=device), strict=False)
        print(f"[dlvm_rt] init from teacher_ckpt={cfg.teacher_ckpt} (strict=False, self_distill={cfg.use_self_distill})")
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[dlvm_rt] {cfg.experiment_name} | params {n_params/1e6:.2f}M | head={cfg.head_type} "
          f"| train={len(train_ds)} val={len(val_ds)} | trainer cuda:{gpu_idx}")
    criterion = DLVMLoss(cfg).to(device)                                          # move criterion to device (its Parameters too)
    optimizer = torch.optim.AdamW(list(model.parameters()) + list(criterion.parameters()),  # include criterion's learnable params (MNAR propensity etc.)
                                  lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = _build_scheduler(optimizer, cfg, len(train_loader))
    scaler = GradScaler("cuda", enabled=cfg.mixed_precision)
    ema = ModelEMA(model, decay=cfg.ema_decay, schedule="constant") if cfg.use_ema else None

    # ---- E3 teacher (optional) ----
    teacher = None
    if cfg.use_self_distill:
        teacher = DLVM(cfg, store.num_sites, store.perch_col).to(device).eval()
        teacher.load_state_dict(torch.load(cfg.teacher_ckpt, map_location=device))
        for p in teacher.parameters(): p.requires_grad = False
        print(f"[dlvm_rt] teacher loaded from {cfg.teacher_ckpt} (frozen, E3 self-distill on)")

    # ---- Ray Perch pool ----
    n_perch_gpus = max(1, int(round(cfg.n_perch_actors * cfg.perch_gpu_fraction)))
    ray.init(num_gpus=n_perch_gpus, ignore_reinit_error=True)
    rt = {"conda": cfg.perch_env, "env_vars": {"RAY_DEFAULT_PYTHON_VERSION_MATCH_LEVEL": "minor",
                                               "TF_FORCE_GPU_ALLOW_GROWTH": "true",
                                               "TF_ENABLE_GPU_GARBAGE_COLLECTION": "false",
                                               "PERCH_MEM_MB": str(cfg.perch_mem_mb)}}
    pool = make_perch_pool(cfg.n_perch_actors, rt, num_gpus=cfg.perch_gpu_fraction)
    ray.get([a.ping.remote() for a in pool])
    tw = time.time()
    ray.get([a.extract.remote(np.zeros((128, 160000), np.float32)) for a in pool])         # XLA-precompile padded shape
    print(f"[dlvm_rt] Perch ready ({cfg.n_perch_actors} actors, warmup {time.time()-tw:.0f}s)")

    sp_tok, sp_dim, PAD = cfg.n_spatial_tokens, cfg.spatial_dim, 64
    aidx = [0]
    def submit(b):
        M = b["wavs"].shape[0]
        if M == 0: return None
        w = b["wavs"]
        pad = (-M) % PAD
        if pad: w = np.concatenate([w, np.zeros((pad, w.shape[1]), w.dtype)], 0)
        a = pool[aidx[0] % len(pool)]; aidx[0] += 1
        return a.extract.remote(w)
    def fill(b, fut):
        if fut is not None:
            sp, lg = ray.get(fut); M = int(b["wav_pos"].shape[0])
            b["spatial"][b["wav_pos"]] = torch.from_numpy(sp[:M].reshape(M, sp_tok, sp_dim))
            b["perch_logits"][b["wav_pos"]] = torch.from_numpy(lg[:M])
        return b

    history, best, gstep = [], -1.0, 0
    for epoch in range(cfg.epochs):
        t0 = time.time(); model.train()
        losses, clfs, recons, kls, distills, sds = [], [], [], [], [], []
        kl_w = cfg.kl_weight * min(1.0, (epoch + 1) / max(cfg.kl_anneal_epochs, 1)) if cfg.use_vae else 0.0
        criterion.mnar_active = getattr(cfg, "use_mechanism", False) and epoch >= cfg.mnar_warmup_epochs
        perch_distill = getattr(cfg, "use_perch_distill", False) and cfg.use_vae

        q = queue.Queue(maxsize=cfg.prefetch_batches + 1)
        depth = max(cfg.prefetch_batches, cfg.n_perch_actors + 1)
        def producer():
            it = iter(train_loader); pending = {}; done = [False]
            def feed():
                if done[0]: return
                try: bb = next(it)
                except StopIteration: done[0] = True; return
                fut = submit(bb)
                if fut is None: q.put(fill(bb, None))
                else: pending[fut] = bb
            for _ in range(depth): feed()
            while pending or not done[0]:
                if not pending: feed(); continue
                ready, _ = ray.wait(list(pending), num_returns=1)
                fut = ready[0]; bb = pending.pop(fut)
                q.put(fill(bb, fut)); feed()
            q.put(None)
        th = threading.Thread(target=producer, daemon=True); th.start()

        while True:
            b = q.get()
            if b is None: break
            sp = b["spatial"].to(device); lg = b["perch_logits"].to(device); y = b["label"].to(device)
            h, s, mo = b["hour"].to(device), b["site"].to(device), b["month"].to(device)
            optimizer.zero_grad(set_to_none=True)
            with autocast("cuda", enabled=cfg.mixed_precision):
                logits, recon, mu, logvar = model.forward_train(sp, lg, h, s, mo)
                vae = None
                if cfg.use_vae:
                    recon_loss = cfg.recon_weight * torch.nn.functional.mse_loss(recon, sp)
                    klv = _kl_freebits(mu, logvar, cfg.free_bits)
                    vae = (recon_loss, kl_w * klv)
                loss, comp = criterion(logits, y, vae=vae)
                if perch_distill:
                    dp = model.distill_from_latent(mu, pool=cfg.perch_distill_pool)
                    dl = cfg.perch_distill_weight * torch.nn.functional.mse_loss(dp, lg.detach())
                    loss = loss + dl; comp["distill"] = float(dl.detach())
                # ---- Self-distillation in real-mosaic path (the FIXED Phase 2 setup) ----
                # Teacher predicts on the SAME augmented features (no separate clean path). The
                # student is regularised toward teacher's prediction on top of supervised loss —
                # combined with augmentations on, this is a noisy-student-style consistency target.
                if cfg.use_self_distill and teacher is not None:
                    with torch.no_grad():
                        t_logits = teacher(sp, lg, h, s, mo)
                        t_probs = torch.sigmoid(t_logits)
                    sd_loss = cfg.self_distill_weight * torch.nn.functional.binary_cross_entropy_with_logits(
                        logits, t_probs)
                    loss = loss + sd_loss
                    comp["sd"] = float(sd_loss.detach())
            scaler.scale(loss).backward()
            if cfg.clip_grad > 0:
                scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_grad)
            scaler.step(optimizer); scaler.update()
            if ema is not None: ema.step(model, global_step=gstep)
            losses.append(float(loss.detach())); clfs.append(comp["clf"]); gstep += 1
            if "recon" in comp: recons.append(comp["recon"]); kls.append(comp["kl"])
            if "distill" in comp: distills.append(comp["distill"])
        th.join()
        if scheduler is not None: scheduler.step()

        ev = evaluate_all(model, val_loader, eval_bundle, device, cfg, ema)
        stats = {"epoch": epoch, "train_loss": float(np.mean(losses)), "train_clf": float(np.mean(clfs)),
                 "ss_auc": ev["ss_auc"], "ss_ap": ev["ss_ap"], "select": ev["select"],
                 "lr": optimizer.param_groups[0]["lr"], "time": time.time() - t0}
        if "full_auc" in ev: stats["mosaic_auc"] = ev["mosaic_auc"]; stats["full_auc"] = ev["full_auc"]
        if recons: stats["recon"] = float(np.mean(recons)); stats["kl"] = float(np.mean(kls))
        if distills: stats["distill"] = float(np.mean(distills))
        history.append(stats)
        print(f"ep {epoch:03d} loss {stats['train_loss']:.4f} | ss_auc {ev['ss_auc']:.4f}"
              + (f" mosaic {ev['mosaic_auc']:.4f} full {ev['full_auc']:.4f} sel {ev['select']:.4f}" if "full_auc" in ev else "")
              + (f" | recon {stats['recon']:.3f} kl {stats['kl']:.2f}" if recons else "")
              + (f" distill {stats['distill']:.4f}" if distills else "")
              + f" | {stats['time']:.0f}s")
        ed = exp_dir / "epochs" / f"epoch_{epoch:03d}"; ed.mkdir(parents=True, exist_ok=True)
        np.savez(ed / "ss_preds.npz", preds=ev["ss_preds"], targets=ev["ss_targs"])
        (ed / "metrics.json").write_text(json.dumps(stats, indent=2))
        (exp_dir / "history.json").write_text(json.dumps(history, indent=2))
        torch.save(model.state_dict(), exp_dir / "last_model.pt")
        if ema is not None: torch.save(ema.shadow, exp_dir / "ema_model.pt")
        if ev["select"] > best:
            best = ev["select"]
            torch.save(ema.shadow if ema is not None else model.state_dict(), exp_dir / "best_model.pt")
            (exp_dir / "best_metric.json").write_text(json.dumps(
                {"epoch": epoch, "select": best, "ss_auc": ev["ss_auc"], "full_auc": ev.get("full_auc")}, indent=2))
    ray.shutdown()
    print(f"[dlvm_rt] done. best select={best:.4f} -> {exp_dir}/best_model.pt")
    _maybe_diagnose(cfg, store, exp_dir, device)
    return best
