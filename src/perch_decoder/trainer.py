"""Trainer for the Perch-decoder paradigm (single-GPU; the model is tiny and feature
IO dominates, so DDP would be pure overhead). Mirrors the supervised trainer's
conventions: AdamW + cosine/warmup, AMP, EMA (src.ema), validate on the held-out
soundscape val (macro-AUC like validate_soundscape), best by ss_auc, and the
experiments_hdd/<run>/{best_model.pt,last_model.pt,ema_model.pt,history.json,
config.json,epochs/epoch_NNN/{metrics.json,ss_preds.npz}} layout.
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler
from sklearn.metrics import roc_auc_score, average_precision_score

from src.ema import ModelEMA
from .config import PerchDecoderConfig
from .dataset import PerchFeatureStore, PerchWindowDataset, UNKNOWN_HOUR, UNKNOWN_SITE, UNKNOWN_MONTH
from .model import PerchDecoder
from .loss import PerchDecoderLoss


def _build_scheduler(optimizer, cfg, steps_per_epoch):
    if cfg.scheduler != "cosine":
        return None
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(cfg.epochs - cfg.warmup_epochs, 1), eta_min=cfg.min_lr)
    if cfg.warmup_epochs > 0:
        warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=1e-3, total_iters=cfg.warmup_epochs)
        return torch.optim.lr_scheduler.SequentialLR(
            optimizer, [warmup, cosine], milestones=[cfg.warmup_epochs])
    return cosine


@torch.no_grad()
def _infer(model, loader, device, num_classes):
    model.eval()
    preds, targs = [], []
    for b in loader:
        with autocast("cuda", enabled=True):                  # batch tensors are f16 (collate_mosaic)
            logits = model(b["spatial"].to(device), b["perch_logits"].to(device),
                           b["hour"].to(device), b["site"].to(device), b["month"].to(device))
        preds.append(torch.sigmoid(logits).float().cpu().numpy())
        targs.append(b["label"].numpy())
    return np.concatenate(preds), np.concatenate(targs)


def _macro_metrics(preds, targs):
    col = targs.sum(0) > 0
    if col.sum() == 0:
        return 0.0, 0.0
    auc = roc_auc_score(targs[:, col], preds[:, col], average="macro")
    ap = average_precision_score(targs[:, col], preds[:, col], average="macro")
    return float(auc), float(ap)


def _load_eval_bundle(cfg, store):
    """Load the held-out all-234-class eval bundle (build_eval_split.py): the focal-mosaic
    features (206 cls, unknown meta) + the class-23 orphan windows read from the cache (real
    meta). ss_val is evaluated separately via the val_loader. Returns None if not built."""
    import json as _json
    d = Path(cfg.mosaic_eval_dir) if cfg.mosaic_eval_dir else Path(cfg.feat_dir) / "mosaic_eval"
    if not (d / "spatial.npy").exists():
        return None
    b = {"m_sp": np.load(d / "spatial.npy", mmap_mode="r"),
         "m_lg": np.load(d / "logits.npy", mmap_mode="r"),
         "m_lb": np.load(d / "labels.npy").astype(np.float32)}
    sj = Path(cfg.eval_split) if cfg.eval_split else Path(cfg.feat_dir) / "eval_split.json"
    orow = np.array(_json.loads(sj.read_text()).get("orphan_eval_rows", []), np.int64) if sj.exists() else np.array([], np.int64)
    if len(orow):
        b["o_sp"] = np.stack([store.spatial(int(r)) for r in orow]).astype(np.float32)
        b["o_lg"] = np.stack([store.logit(int(r)) for r in orow]).astype(np.float32)
        b["o_lb"] = np.stack([store.label(int(r)) for r in orow]).astype(np.float32)
        b["o_h"], b["o_s"], b["o_m"] = store.hour_idx[orow], store.site_idx[orow], store.month_idx[orow]
    return b


@torch.no_grad()
def _infer_feats(model, sp, lg, hour, site, month, device, bs):
    """Predict from cached/precomputed features (sp, lg) with given meta index arrays."""
    h = torch.as_tensor(hour, dtype=torch.long, device=device)
    s = torch.as_tensor(site, dtype=torch.long, device=device)
    m = torch.as_tensor(month, dtype=torch.long, device=device)
    preds = []
    for i in range(0, len(sp), bs):
        j = min(len(sp), i + bs)
        spi = torch.as_tensor(np.asarray(sp[i:j]), dtype=torch.float32, device=device)
        lgi = torch.as_tensor(np.asarray(lg[i:j]), dtype=torch.float32, device=device)
        preds.append(torch.sigmoid(model(spi, lgi, h[i:j], s[i:j], m[i:j])).float().cpu().numpy())
    return np.concatenate(preds)


@torch.no_grad()
def evaluate_all(model, val_loader, bundle, device, cfg, ema=None):
    """Evaluate the SELECTED (EMA if present) weights. Returns ss_auc/ss_ap (soundscape proxy)
    and, if the eval bundle is present, mosaic_auc (focal 206) and full_auc (all 234 = focal-mosaic
    + ss_val + orphan). Selection metric = mean(ss_auc, full_auc) per the user's choice."""
    if ema is not None:
        ema.apply(model)
    model.eval()
    ss_preds, ss_targs = _infer(model, val_loader, device, cfg.num_classes)
    ss_auc, ss_ap = _macro_metrics(ss_preds, ss_targs)
    out = {"ss_auc": ss_auc, "ss_ap": ss_ap, "ss_preds": ss_preds, "ss_targs": ss_targs, "select": ss_auc}
    if bundle is not None:
        bs = cfg.batch_size * 2
        M = len(bundle["m_lb"])
        unk_h = np.full(M, UNKNOWN_HOUR, np.int64); unk = np.zeros(M, np.int64)   # focal-mosaic: unknown meta
        m_preds = _infer_feats(model, bundle["m_sp"], bundle["m_lg"], unk_h, unk, unk, device, bs)
        mosaic_auc, _ = _macro_metrics(m_preds, bundle["m_lb"])
        preds_all, targs_all = [m_preds, ss_preds], [bundle["m_lb"], ss_targs]
        if "o_sp" in bundle:
            o_preds = _infer_feats(model, bundle["o_sp"], bundle["o_lg"], bundle["o_h"], bundle["o_s"], bundle["o_m"], device, bs)
            preds_all.append(o_preds); targs_all.append(bundle["o_lb"])
        full_auc, _ = _macro_metrics(np.concatenate(preds_all), np.concatenate(targs_all))
        out.update({"mosaic_auc": mosaic_auc, "full_auc": full_auc, "select": 0.5 * (ss_auc + full_auc)})
    if ema is not None:
        ema.restore(model)
    return out


def _maybe_diagnose(cfg, store, exp_dir, device):
    """End-of-training analysis (Tests 1–3 + per-class decomposition) on the best checkpoint.
    Non-fatal: a diagnostics failure must never lose a finished training run."""
    if not getattr(cfg, "run_diagnostics", False):
        return
    try:
        from .diagnostics import run_diagnostics
        best = Path(exp_dir) / "best_model.pt"
        if not best.exists():
            print("[diagnostics] no best_model.pt; skipping"); return
        print("[diagnostics] running end-of-training analysis on the best checkpoint...")
        R = run_diagnostics(cfg, store, torch.load(best, map_location=device), device, exp_dir)
        t3 = R.get("test3", {})
        print(f"[diagnostics] decoder mosaic AUC {R['decoder_mosaic_auc']:.4f} | "
              f"linear-probe {t3.get('linear_probe_auc')} | Perch-alone {t3.get('perch_protohead_alone_auc')} "
              f"-> see {exp_dir}/diagnostics.md")
    except Exception as e:
        import traceback; traceback.print_exc()
        print(f"[diagnostics] FAILED (non-fatal): {e}")


def run_perch_decoder_training(cfg: PerchDecoderConfig):
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device(f"cuda:{cfg.gpu}" if torch.cuda.is_available() else "cpu")
    exp_dir = Path(cfg.output_dir) / cfg.experiment_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(exp_dir / "config.json")

    # ---- data ----
    store = PerchFeatureStore(cfg.feat_dir, preload_logits=cfg.preload_logits)
    train_ds = PerchWindowDataset(store, cfg, "train")
    val_ds = PerchWindowDataset(store, cfg, "val")
    print(f"[perch_decoder] train={len(train_ds)} val={len(val_ds)} "
          f"sites={store.num_sites} | covered classes={(store.perch_col >= 0).sum()}/{cfg.num_classes}")
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                              num_workers=cfg.num_workers, pin_memory=cfg.pin_memory, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size * 2, shuffle=False,
                            num_workers=cfg.num_workers, pin_memory=cfg.pin_memory)
    eval_bundle = _load_eval_bundle(cfg, store)
    if eval_bundle is not None:
        print(f"[perch_decoder] all-class eval: focal-mosaic={len(eval_bundle['m_lb'])} "
              f"+ orphan={len(eval_bundle.get('o_lb', []))} + ss_val={len(val_ds)} (select=mean(ss_auc,full_auc))")

    # ---- model / optim ----
    model = PerchDecoder(cfg, num_sites=store.num_sites, perch_col=store.perch_col).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[perch_decoder] model params: {n_params/1e6:.2f}M")
    criterion = PerchDecoderLoss(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = _build_scheduler(optimizer, cfg, len(train_loader))
    scaler = GradScaler("cuda", enabled=cfg.mixed_precision)
    total_steps = len(train_loader) * cfg.epochs
    ema = ModelEMA(model, decay=cfg.ema_decay, schedule="constant",
                   total_steps=total_steps) if cfg.use_ema else None

    use_wandb = cfg.use_wandb
    if use_wandb:
        try:
            import wandb
            from dataclasses import asdict
            wandb.init(project=cfg.wandb_project, name=cfg.experiment_name,
                       group="perch_decoder", config=asdict(cfg))
        except Exception as e:
            print(f"wandb init failed: {e}"); use_wandb = False

    history, best = [], -1.0
    gstep = 0
    for epoch in range(cfg.epochs):
        t0 = time.time()
        model.train()
        losses, clfs, ranks, aucs = [], [], [], []
        for b in train_loader:
            optimizer.zero_grad(set_to_none=True)
            with autocast("cuda", enabled=cfg.mixed_precision):
                logits = model(b["spatial"].to(device), b["perch_logits"].to(device),
                               b["hour"].to(device), b["site"].to(device), b["month"].to(device))
                loss, comp = criterion(logits, b["label"].to(device))
            scaler.scale(loss).backward()
            if cfg.clip_grad > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_grad)
            scaler.step(optimizer); scaler.update()
            if ema is not None:
                ema.step(model, global_step=gstep)
            losses.append(float(loss.detach())); clfs.append(comp["clf"]); ranks.append(comp["rank"]); aucs.append(comp["auc_rank"])
            gstep += 1
        if scheduler is not None:
            scheduler.step()

        # ---- validate: ss_auc (proxy) + mosaic_auc (focal 206) + full_auc (all 234); EMA weights ----
        ev = evaluate_all(model, val_loader, eval_bundle, device, cfg, ema)
        stats = {"epoch": epoch, "train_loss": float(np.mean(losses)),
                 "train_clf": float(np.mean(clfs)), "train_rank": float(np.mean(ranks)),
                 "train_auc_rank": float(np.mean(aucs)),
                 "ss_auc": ev["ss_auc"], "ss_ap": ev["ss_ap"], "select": ev["select"],
                 "lr": optimizer.param_groups[0]["lr"], "time": time.time() - t0}
        if "full_auc" in ev:
            stats["mosaic_auc"] = ev["mosaic_auc"]; stats["full_auc"] = ev["full_auc"]
        history.append(stats)
        print(f"ep {epoch:03d} loss {stats['train_loss']:.4f} | ss_auc {ev['ss_auc']:.4f}"
              + (f" mosaic {ev['mosaic_auc']:.4f} full {ev['full_auc']:.4f} sel {ev['select']:.4f}" if "full_auc" in ev else "")
              + f" | {stats['time']:.0f}s")
        if use_wandb:
            import wandb; wandb.log(stats, step=epoch)

        # ---- per-epoch artifacts ----
        ed = exp_dir / "epochs" / f"epoch_{epoch:03d}"; ed.mkdir(parents=True, exist_ok=True)
        np.savez(ed / "ss_preds.npz", preds=ev["ss_preds"], targets=ev["ss_targs"])
        (ed / "metrics.json").write_text(json.dumps(stats, indent=2))
        (exp_dir / "history.json").write_text(json.dumps(history, indent=2))

        torch.save(model.state_dict(), exp_dir / "last_model.pt")
        if ema is not None:
            torch.save(ema.shadow, exp_dir / "ema_model.pt")
        if ev["select"] > best:
            best = ev["select"]
            torch.save(ema.shadow if ema is not None else model.state_dict(), exp_dir / "best_model.pt")
            (exp_dir / "best_metric.json").write_text(json.dumps(
                {"epoch": epoch, "select": best, "ss_auc": ev["ss_auc"], "full_auc": ev.get("full_auc")}, indent=2))

    print(f"[perch_decoder] done. best select={best:.4f} -> {exp_dir}/best_model.pt")
    _maybe_diagnose(cfg, store, exp_dir, device)
    return best


def run_perch_decoder_training_rt(cfg: PerchDecoderConfig):
    """REAL audio-mosaic -> Perch via Ray. Genuinely-mixed windows are mixed as waveforms
    and run through Perch actors (perch env, GPUs 0..n-1); unmixed windows reuse cached
    features (hybrid). The trainer (torch) runs on the next GPU. Perch futures are
    prefetched so Perch overlaps decoder compute. Validation uses cached ss_val features."""
    import os, threading, queue
    from collections import deque
    from functools import partial
    os.environ.setdefault("RAY_DEFAULT_PYTHON_VERSION_MATCH_LEVEL", "minor")
    import ray
    from .dataset import MosaicWaveformDataset, collate_mosaic
    from .perch_service import make_perch_pool

    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed)
    n_visible = torch.cuda.device_count()
    # dedicated GPU after the actors if available, else share the last GPU with an actor
    gpu_idx = (cfg.trainer_gpu_index if cfg.trainer_gpu_index >= 0
               else (cfg.n_perch_actors if cfg.n_perch_actors < n_visible else n_visible - 1))
    device = torch.device(f"cuda:{gpu_idx}")
    exp_dir = Path(cfg.output_dir) / cfg.experiment_name; exp_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(exp_dir / "config.json")

    store = PerchFeatureStore(cfg.feat_dir, preload_logits=cfg.preload_logits)
    wav_cache = np.load(cfg.wav_cache, mmap_mode="r") if (cfg.wav_cache and Path(cfg.wav_cache).exists()) else None
    train_ds = MosaicWaveformDataset(store, cfg, "train", wav_cache=wav_cache)
    val_ds = MosaicWaveformDataset(store, cfg, "val")
    collate = partial(collate_mosaic, n_classes=cfg.num_classes, spatial_tokens=cfg.n_spatial_tokens,
                      spatial_dim=cfg.spatial_dim, perch_dim=cfg.perch_logits_dim)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers,
                              collate_fn=collate, drop_last=True, persistent_workers=cfg.num_workers > 0)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size * 2, shuffle=False,
                            num_workers=cfg.num_workers, collate_fn=collate)

    eval_bundle = _load_eval_bundle(cfg, store)
    model = PerchDecoder(cfg, store.num_sites, store.perch_col).to(device)
    print(f"[perch_decoder_rt] params {sum(p.numel() for p in model.parameters())/1e6:.2f}M | "
          f"train={len(train_ds)} val={len(val_ds)} | trainer cuda:{gpu_idx}"
          + (f" | all-class eval: focal-mosaic={len(eval_bundle['m_lb'])} + ss_val (select=mean(ss,full))" if eval_bundle is not None else ""))
    criterion = PerchDecoderLoss(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = _build_scheduler(optimizer, cfg, len(train_loader))
    scaler = GradScaler("cuda", enabled=cfg.mixed_precision)
    ema = ModelEMA(model, decay=cfg.ema_decay, schedule="constant") if cfg.use_ema else None

    n_perch_gpus = max(1, int(round(cfg.n_perch_actors * cfg.perch_gpu_fraction)))   # give Ray only these,
    ray.init(num_gpus=n_perch_gpus, ignore_reinit_error=True)                        # leaving the rest for the trainer (no sharing)
    rt = {"conda": cfg.perch_env, "env_vars": {"RAY_DEFAULT_PYTHON_VERSION_MATCH_LEVEL": "minor",
                                               "TF_FORCE_GPU_ALLOW_GROWTH": "true",
                                               "TF_ENABLE_GPU_GARBAGE_COLLECTION": "false",  # no churn near the ceiling
                                               "PERCH_MEM_MB": str(cfg.perch_mem_mb)}}
    pool = make_perch_pool(cfg.n_perch_actors, rt, num_gpus=cfg.perch_gpu_fraction)
    ray.get([a.ping.remote() for a in pool])                  # load Perch in each actor
    # Perch is overhead-bound (~185 win/s/actor, flat in batch size) and each input shape costs ~50s to
    # XLA-compile. Pre-warm the padded shapes we'll send so compiles happen ONCE here, not mid-training.
    warm_sizes = [128]                                        # PAD=64 + mosaic count ~96±8 -> always pads to 128 (one shape)
    print(f"[perch_decoder_rt] {cfg.n_perch_actors} actors @ {cfg.perch_gpu_fraction} GPU each; "
          f"warming shapes {warm_sizes}...", flush=True)
    tw = time.time()
    ray.get([a.extract.remote(np.zeros((s, 160000), np.float32)) for a in pool for s in warm_sizes])
    print(f"[perch_decoder_rt] Perch ready ({cfg.n_perch_actors} actors, warmup {time.time()-tw:.0f}s)")

    sp_tok, sp_dim = cfg.n_spatial_tokens, cfg.spatial_dim
    PAD = 64                                                  # round Perch batch up to a multiple of 64 -> the
    aidx = [0]                                                # ~96-window mosaic count collapses onto the pre-warmed 128 shape
    PROF = int(os.environ.get("PD_PROFILE", "0"))             # >0: profile this many train batches then stop
    prof = {"submit": 0.0, "fill": 0.0, "wait": 0.0, "step": 0.0, "n": 0, "qsum": 0}
    def submit(b):                                            # dispatch the mixed subset to an actor
        t = time.time()
        M = b["wavs"].shape[0]
        if M == 0:
            prof["submit"] += time.time() - t; return None
        w = b["wavs"]
        pad = (-M) % PAD
        if pad: w = np.concatenate([w, np.zeros((pad, w.shape[1]), w.dtype)], 0)   # keep f16 (actor recasts)
        a = pool[aidx[0] % len(pool)]; aidx[0] += 1
        fut = a.extract.remote(w)                             # .remote() serializes w into the Ray object store
        prof["submit"] += time.time() - t
        return fut
    def fill(b, fut):
        t = time.time()
        if fut is not None:
            sp, lg = ray.get(fut); M = int(b["wav_pos"].shape[0])   # drop the padded rows (actor returns f16)
            b["spatial"][b["wav_pos"]] = torch.from_numpy(sp[:M].reshape(M, sp_tok, sp_dim))
            b["perch_logits"][b["wav_pos"]] = torch.from_numpy(lg[:M])
        prof["fill"] += time.time() - t
        return b

    history, best, gstep = [], -1.0, 0
    for epoch in range(cfg.epochs):
        t0 = time.time(); model.train(); losses, clfs, ranks, aucs = [], [], [], []
        # background producer: DataLoader + Perch (Ray) run in a thread that keeps `depth`
        # in-flight futures across ALL actors and fills a queue; the main thread only trains.
        q = queue.Queue(maxsize=cfg.prefetch_batches + 1)
        depth = max(cfg.prefetch_batches, cfg.n_perch_actors + 1)
        def producer():
            it = iter(train_loader); pending = {}; done = [False]
            def feed():                                       # pull one batch, dispatch its mosaic wavs to an actor
                if done[0]: return
                try: bb = next(it)
                except StopIteration: done[0] = True; return
                fut = submit(bb)
                if fut is None: q.put(fill(bb, None))         # no mosaic windows -> straight to the trainer
                else: pending[fut] = bb
            for _ in range(depth): feed()
            while pending or not done[0]:
                if not pending:                               # only no-Perch batches in flight
                    feed(); continue
                ready, _ = ray.wait(list(pending), num_returns=1)   # whichever actor finished first (no head-of-line block)
                fut = ready[0]; bb = pending.pop(fut)
                q.put(fill(bb, fut))                          # ray.get(fut) is now instant; backpressure on a full queue
                feed()
            q.put(None)                                       # epoch-end sentinel
        th = threading.Thread(target=producer, daemon=True); th.start()
        while True:
            tw = time.time(); b = q.get(); prof["wait"] += time.time() - tw
            if b is None: break
            prof["qsum"] += q.qsize()
            ts = time.time()
            optimizer.zero_grad(set_to_none=True)
            with autocast("cuda", enabled=cfg.mixed_precision):
                logits = model(b["spatial"].to(device), b["perch_logits"].to(device),
                               b["hour"].to(device), b["site"].to(device), b["month"].to(device))
                loss, comp = criterion(logits, b["label"].to(device))
            scaler.scale(loss).backward()
            if cfg.clip_grad > 0:
                scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_grad)
            scaler.step(optimizer); scaler.update()
            if ema is not None: ema.step(model, global_step=gstep)
            losses.append(float(loss.detach())); clfs.append(comp["clf"]); ranks.append(comp["rank"]); aucs.append(comp["auc_rank"]); gstep += 1
            prof["step"] += time.time() - ts; prof["n"] += 1
            if PROF and prof["n"] >= PROF:
                tot = prof["wait"] + prof["step"] + 1e-9
                print(f"\n[PROFILE {prof['n']} batches @ bs={cfg.batch_size}, {cfg.n_perch_actors} actors, trainer cuda:{gpu_idx}]\n"
                      f"  trainer:  wait-on-queue {prof['wait']:.1f}s ({100*prof['wait']/tot:.0f}%)  |  gpu step {prof['step']:.1f}s ({100*prof['step']/tot:.0f}%)\n"
                      f"  avg queue depth at get: {prof['qsum']/prof['n']:.2f} / {cfg.prefetch_batches+1}  (≈0 ⇒ trainer starved by the pipeline)\n"
                      f"  producer (overlapped):  submit/serialize {prof['submit']:.1f}s  |  ray.get+scatter (Perch) {prof['fill']:.1f}s  over {aidx[0]} dispatches\n"
                      f"  per-batch: wait {1000*prof['wait']/prof['n']:.0f}ms  step {1000*prof['step']/prof['n']:.0f}ms  "
                      f"submit {1000*prof['submit']/max(aidx[0],1):.0f}ms  perch-fill {1000*prof['fill']/max(aidx[0],1):.0f}ms")
                ray.shutdown(); return -1.0
        th.join()
        if scheduler is not None: scheduler.step()

        ev = evaluate_all(model, val_loader, eval_bundle, device, cfg, ema)
        stats = {"epoch": epoch, "train_loss": float(np.mean(losses)), "train_clf": float(np.mean(clfs)),
                 "train_rank": float(np.mean(ranks)), "train_auc_rank": float(np.mean(aucs)),
                 "ss_auc": ev["ss_auc"], "ss_ap": ev["ss_ap"], "select": ev["select"],
                 "lr": optimizer.param_groups[0]["lr"], "time": time.time() - t0}
        if "full_auc" in ev:
            stats["mosaic_auc"] = ev["mosaic_auc"]; stats["full_auc"] = ev["full_auc"]
        history.append(stats)
        print(f"ep {epoch:03d} loss {stats['train_loss']:.4f} | ss_auc {ev['ss_auc']:.4f}"
              + (f" mosaic {ev['mosaic_auc']:.4f} full {ev['full_auc']:.4f} sel {ev['select']:.4f}" if "full_auc" in ev else "")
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
    print(f"[perch_decoder_rt] done. best select={best:.4f} -> {exp_dir}/best_model.pt")
    _maybe_diagnose(cfg, store, exp_dir, device)            # Perch actors freed -> trainer GPU is free
    return best
