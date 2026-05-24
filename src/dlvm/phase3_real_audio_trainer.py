"""Phase 3 (compliant) — Mean Teacher + FixMatch on real-audio mosaic + clean ss.

Builds on `src/dlvm/trainer.py::run_dlvm_real_mosaic` (real waveform mosaic via Ray Perch actor pool
with `audio_aug` on focal windows) and adds:

  1. **Mean Teacher EMA** — teacher is initialised from `cfg.teacher_ckpt`, then updated each step
       θ_teacher ← decay · θ_teacher + (1−decay) · θ_student
     (replaces the static teacher used by dlvm_rt's self-distill block).
  2. **Unlabelled stream** — 84k cached ss windows are sampled in parallel with the labelled stream;
     a confidence-masked BCE-vs-soft-target consistency loss (FixMatch style) is added per step.
  3. **Source-conditional aug** is already enforced by `MosaicWaveformDataset`: ss anchors (labelled
     ss_train + unlabelled ss) always pass through the cached path with NO mosaic/aug.

Why this is submission-eligible: focal labelled stream goes through the real waveform → Perch path
with mosaic + BNM + noise + EQ, distillation phase is present (Mean Teacher).  ss data is clean by
construction so the student adapts to the actual soundscape distribution.

`improving_epoch` is recorded — the first epoch where `sel > teacher_baseline_sel + 0.001` — for the
later external "drop val + retrain through this epoch" trick.
"""
import copy
import json
import os
import queue
import threading
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader

from src.dlvm import DLVM, DLVMConfig
from src.dlvm.data import UnlabeledFeatureStore, UnlabeledWindowDataset
from src.perch_decoder.dataset import PerchFeatureStore
from src.perch_decoder.trainer import _build_scheduler, _load_eval_bundle, evaluate_all


def _cycle(loader):
    while True:
        for b in loader: yield b


@torch.no_grad()
def _ema_update(teacher: torch.nn.Module, student: torch.nn.Module, decay: float):
    for tp, sp in zip(teacher.parameters(), student.parameters()):
        tp.data.mul_(decay).add_(sp.data, alpha=1.0 - decay)
    for tb, sb in zip(teacher.buffers(), student.buffers()):
        if tb.dtype == sb.dtype and tb.is_floating_point():
            tb.data.mul_(decay).add_(sb.data, alpha=1.0 - decay)
        else:
            tb.data.copy_(sb.data)


def run_dlvm_phase3_real_audio(cfg: DLVMConfig, p3_cfg: dict):
    """p3_cfg keys: teacher_ckpt, ema_decay, unlabelled_weight, confidence_tau,
    unlabelled_batch_size, sharpen_teacher_temp."""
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
    (exp_dir / "phase3_cfg.json").write_text(json.dumps(p3_cfg, indent=2))

    teacher_ckpt = p3_cfg["teacher_ckpt"]
    ema_decay = p3_cfg.get("ema_decay", 0.999)
    lam = p3_cfg.get("unlabelled_weight", 0.5)
    tau = p3_cfg.get("confidence_tau", 0.6)
    unl_bs = p3_cfg.get("unlabelled_batch_size", 256)
    sharpen = p3_cfg.get("sharpen_teacher_temp", 0.5)

    # ---- Stores ----
    store = PerchFeatureStore(cfg.feat_dir, preload_logits=cfg.preload_logits)
    wav_cache = np.load(cfg.wav_cache, mmap_mode="r") if (cfg.wav_cache and Path(cfg.wav_cache).exists()) else None

    # ---- Audio aug (focal-only, enforced by MosaicWaveformDataset) ----
    audio_aug = None
    if getattr(cfg, "use_audio_aug", False):
        from src.audio_aug import AudioAugmentChain
        bg_wavs = (np.load(cfg.bg_waveforms_path, mmap_mode="r")
                   if cfg.bnm_prob > 0 and Path(cfg.bg_waveforms_path).exists() else None)
        audio_aug = AudioAugmentChain(cfg, bg_waveforms=bg_wavs)
        print(f"[p3_rt] audio aug ON (focal-only via source-conditional dataset): "
              f"bnm={cfg.bnm_prob}(SNR {cfg.bnm_snr_min}-{cfg.bnm_snr_max}dB) "
              f"pink={cfg.pink_noise_prob} gauss={cfg.gauss_noise_prob} eq={cfg.eq_prob} "
              f"time_shift={cfg.time_shift_prob} pitch={cfg.pitch_shift_prob} "
              f"| bg_pool={len(bg_wavs) if bg_wavs is not None else 0}")
    else:
        print("[p3_rt] WARNING: cfg.use_audio_aug=False — submission-eligibility rule violated. "
              "Set use_audio_aug=true to comply.")

    # ---- Labelled stream (real-audio mosaic for focal, cached for ss) ----
    train_ds = MosaicWaveformDataset(store, cfg, "train", wav_cache=wav_cache, audio_aug=audio_aug)
    val_ds = MosaicWaveformDataset(store, cfg, "val")
    collate = partial(collate_mosaic, n_classes=cfg.num_classes, spatial_tokens=cfg.n_spatial_tokens,
                      spatial_dim=cfg.spatial_dim, perch_dim=cfg.perch_logits_dim)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                              num_workers=cfg.num_workers, collate_fn=collate,
                              drop_last=True, persistent_workers=cfg.num_workers > 0)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size * 2, shuffle=False,
                            num_workers=cfg.num_workers, collate_fn=collate)

    # ---- Unlabelled stream (84k ss; clean cached features) ----
    u_store = UnlabeledFeatureStore(cfg.unlabeled_feat_dir)
    u_loader = DataLoader(UnlabeledWindowDataset(u_store, include_logits=True),
                          batch_size=unl_bs, shuffle=True,
                          num_workers=cfg.num_workers, pin_memory=cfg.pin_memory,
                          drop_last=True, persistent_workers=cfg.num_workers > 0)
    u_iter = _cycle(u_loader)
    n_focal = int(train_ds._is_focal[train_ds.rows].sum())
    print(f"[p3_rt] labelled: {len(train_ds)} ({n_focal} focal -> aug+mosaic, "
          f"{len(train_ds) - n_focal} ss -> clean cached) | unlabelled: {len(u_store)} ss")

    eval_bundle = _load_eval_bundle(cfg, store)

    # ---- Student + EMA-teacher ----
    student = DLVM(cfg, store.num_sites, store.perch_col).to(device)
    student.load_state_dict(torch.load(teacher_ckpt, map_location=device), strict=False)
    teacher = copy.deepcopy(student).to(device).eval()
    for p in teacher.parameters(): p.requires_grad = False
    n_params = sum(p.numel() for p in student.parameters() if p.requires_grad)
    print(f"[p3_rt] {cfg.experiment_name} | DLVM params {n_params/1e6:.2f}M | "
          f"start from {teacher_ckpt} | EMA decay {ema_decay} | λ {lam} | τ {tau} | sharpen {sharpen}")

    optimizer = torch.optim.AdamW(student.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = _build_scheduler(optimizer, cfg, len(train_loader))
    scaler = GradScaler("cuda", enabled=cfg.mixed_precision)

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
    ray.get([a.extract.remote(np.zeros((128, 160000), np.float32)) for a in pool])           # warmup
    print(f"[p3_rt] Perch ready ({cfg.n_perch_actors} actors, warmup {time.time()-tw:.0f}s)")

    sp_tok, sp_dim, PAD = cfg.n_spatial_tokens, cfg.spatial_dim, 64
    aidx = [0]
    def submit(b):
        M = b["wavs"].shape[0]
        if M == 0: return None
        w = b["wavs"]; pad = (-M) % PAD
        if pad: w = np.concatenate([w, np.zeros((pad, w.shape[1]), w.dtype)], 0)
        a = pool[aidx[0] % len(pool)]; aidx[0] += 1
        return a.extract.remote(w)
    def fill(b, fut):
        if fut is not None:
            sp, lg = ray.get(fut); M = int(b["wav_pos"].shape[0])
            b["spatial"][b["wav_pos"]] = torch.from_numpy(sp[:M].reshape(M, sp_tok, sp_dim))
            b["perch_logits"][b["wav_pos"]] = torch.from_numpy(lg[:M])
        return b

    # ---- Teacher baseline (the bar we must beat) ----
    with torch.no_grad():
        ev0 = evaluate_all(student, val_loader, eval_bundle, device, cfg, None)
    teacher_sel = ev0["select"]
    print(f"[p3_rt] teacher baseline: ss {ev0['ss_auc']:.4f} sel {teacher_sel:.4f}")

    history, best, gstep = [], -1.0, 0
    improving_epoch = None
    for epoch in range(cfg.epochs):
        t0 = time.time(); student.train()
        losses, sup_ls, cons_ls, cons_masks = [], [], [], []

        q_b = queue.Queue(maxsize=cfg.prefetch_batches + 1)
        depth = max(cfg.prefetch_batches, cfg.n_perch_actors + 1)
        def producer():
            it = iter(train_loader); pending = {}; done = [False]
            def feed():
                if done[0]: return
                try: bb = next(it)
                except StopIteration: done[0] = True; return
                fut = submit(bb)
                if fut is None: q_b.put(fill(bb, None))
                else: pending[fut] = bb
            for _ in range(depth): feed()
            while pending or not done[0]:
                if not pending: feed(); continue
                ready, _ = ray.wait(list(pending), num_returns=1)
                fut = ready[0]; bb = pending.pop(fut)
                q_b.put(fill(bb, fut)); feed()
            q_b.put(None)
        th = threading.Thread(target=producer, daemon=True); th.start()

        while True:
            b = q_b.get()
            if b is None: break
            # Labelled batch (focal mosaic+aug rows already filled by Perch; ss rows cached)
            sp = b["spatial"].to(device); lg = b["perch_logits"].to(device); y = b["label"].to(device).float()
            h, s, mo = b["hour"].to(device), b["site"].to(device), b["month"].to(device)
            # Unlabelled batch (clean cached ss features)
            ub = next(u_iter)
            sp_u = ub["spatial"].to(device); lg_u = ub["perch_logits"].to(device)
            h_u, s_u, mo_u = ub["hour"].to(device), ub["site"].to(device), ub["month"].to(device)

            optimizer.zero_grad(set_to_none=True)
            with autocast("cuda", enabled=cfg.mixed_precision):
                # Supervised on labelled
                logits_lab = student(sp, lg, h, s, mo)
                sup_loss = F.binary_cross_entropy_with_logits(logits_lab, y, reduction="mean")

                # FixMatch-style consistency on unlabelled
                with torch.no_grad():
                    t_logits = teacher(sp_u, lg_u, h_u, s_u, mo_u)
                    t_probs = torch.sigmoid(t_logits / sharpen)
                    max_p, _ = t_probs.max(dim=-1)
                    conf_mask = (max_p > tau).float()
                s_logits = student(sp_u, lg_u, h_u, s_u, mo_u)
                cons_per_window = F.binary_cross_entropy_with_logits(
                    s_logits, t_probs.detach(), reduction="none").mean(dim=-1)
                if conf_mask.sum() > 0:
                    cons_loss = (cons_per_window * conf_mask).sum() / conf_mask.sum().clamp(min=1.0)
                else:
                    cons_loss = cons_per_window.mean() * 0.0

                total = sup_loss + lam * cons_loss

            scaler.scale(total).backward()
            if cfg.clip_grad > 0:
                scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(student.parameters(), cfg.clip_grad)
            scaler.step(optimizer); scaler.update()
            _ema_update(teacher, student, ema_decay)

            losses.append(float(total.detach())); sup_ls.append(float(sup_loss.detach()))
            cons_ls.append(float(cons_loss.detach())); cons_masks.append(float(conf_mask.mean().detach()))
            gstep += 1
        th.join()
        if scheduler is not None: scheduler.step()

        # Eval
        with torch.no_grad():
            ev = evaluate_all(student, val_loader, eval_bundle, device, cfg, None)
        stats = {
            "epoch": epoch, "train_loss": float(np.mean(losses)),
            "sup_loss": float(np.mean(sup_ls)), "cons_loss": float(np.mean(cons_ls)),
            "conf_mask": float(np.mean(cons_masks)),
            "ss_auc": ev["ss_auc"], "select": ev["select"],
            "lr": optimizer.param_groups[0]["lr"], "time": time.time() - t0,
        }
        if "full_auc" in ev: stats["mosaic_auc"] = ev["mosaic_auc"]; stats["full_auc"] = ev["full_auc"]
        history.append(stats)
        if improving_epoch is None and stats["select"] > teacher_sel + 0.001:
            improving_epoch = epoch
            print(f"  >>> IMPROVING EPOCH: ep {epoch} first surpassed teacher sel "
                  f"({teacher_sel:.4f} → {stats['select']:.4f}) <<<")
        print(f"ep {epoch:03d} loss {stats['train_loss']:.4f} | sup {stats['sup_loss']:.4f} "
              f"cons {stats['cons_loss']:.4f} mask {stats['conf_mask']:.2%} | ss_auc {ev['ss_auc']:.4f}"
              + (f" full {ev['full_auc']:.4f} sel {ev['select']:.4f}" if "full_auc" in ev else "")
              + f" | {stats['time']:.0f}s")

        ed = exp_dir / "epochs" / f"epoch_{epoch:03d}"; ed.mkdir(parents=True, exist_ok=True)
        np.savez(ed / "ss_preds.npz", preds=ev["ss_preds"], targets=ev["ss_targs"])
        (ed / "metrics.json").write_text(json.dumps(stats, indent=2))
        (exp_dir / "history.json").write_text(json.dumps(
            {"history": history, "teacher_sel": teacher_sel,
             "improving_epoch": improving_epoch}, indent=2))
        torch.save(student.state_dict(), exp_dir / "last_model.pt")
        torch.save(teacher.state_dict(), exp_dir / "teacher_ema_last.pt")
        if ev["select"] > best:
            best = ev["select"]
            torch.save(student.state_dict(), exp_dir / "best_model.pt")
            (exp_dir / "best_metric.json").write_text(json.dumps(
                {"epoch": epoch, "select": best, "ss_auc": ev["ss_auc"],
                 "full_auc": ev.get("full_auc"), "improving_epoch": improving_epoch,
                 "teacher_sel": teacher_sel}, indent=2))
    ray.shutdown()
    print(f"[p3_rt] done. best select={best:.4f} (teacher baseline {teacher_sel:.4f}) "
          f"improving from ep {improving_epoch}")
    return best
