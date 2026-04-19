#!/usr/bin/env python3
"""Build a TRAIN-PROPORTION-FLOORED, all-234-class eval split. Fixes the rare-class bias of v1:
v1's `E_MIN=10, TRAIN_MIN=3` rule put 10 windows in eval and 3 in train for rare focals → 23% train,
which starves the model and inflates the noisy AUC over 10 windows. The fix:

  eval_target = min(10, floor(0.40 * N_c))   # at most 40% of class windows to eval, hard cap 10
  rare classes (N_c < FILE_GROUP_MIN=20): drop file-grouping, do a WINDOW-level split (accepts some
                                          intra-file leakage as the price of meaningful coverage)
  classes with N_c=0:                     untrainable from focal — depend on ss_val / pseudolabels

Greedy assignment, rarest classes first, so rare classes get their eval quota before being absorbed
into a common class's file group.

Writes:
  experiments/perch_eval/eval_split_v2.json          -- new split JSON
  (use SPLIT_ONLY=1 to skip the mosaic eval rebuild)
  experiments/perch_eval/mosaic_eval_v2/{spatial,logits,labels}.npy  -- new focal-mosaic eval features
"""
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1,2,3")
os.environ.setdefault("RAY_DEFAULT_PYTHON_VERSION_MATCH_LEVEL", "minor")
import sys; sys.path.insert(0, ".")
import json, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import betabinom

ED = Path("experiments/perch_eval"); OUT = ED / "mosaic_eval_v2"; OUT.mkdir(exist_ok=True)
WINL = 160000
TRAIN_FLOOR = 0.60           # >= TRAIN_FLOOR of each class's windows must go to train
EVAL_CAP = 10                # never put more than 10 windows in eval per class
FILE_GROUP_MIN = 20          # classes with < this many total windows: relax file-grouping (window-level split)
N_PER_CLASS, MAX_SOURCES, PERCH_BATCH, SEED = 20, 4, 128, 42
ORPHAN_C, ORPHAN_EVAL_N = 23, 6                                      # untouched: class-23 ss_train orphan window-split
rng = np.random.default_rng(SEED)

win = pd.read_csv(ED / "windows.csv", low_memory=False)
MH = np.load(ED / "windows_multihot.npy").astype(np.uint8)
C = MH.shape[1]
assert np.array_equal(win.row.values, np.arange(len(win))), "windows.csv must be row-aligned to MH"
src = win.source.values; fn = win.filename.values

# ---------- focal split (the meat) ----------
focal_pos = np.where(src == "train_audio")[0]                        # global row ids of focal windows
MHf = MH[focal_pos]; fnf = fn[focal_pos]                             # local view aligned to focal_pos
files, finv = np.unique(fnf, return_inverse=True)                    # local-row -> file index
class_local = [np.where(MHf[:, c] == 1)[0] for c in range(C)]        # local rows per class
focal_classes = [c for c in range(C) if len(class_local[c]) > 0]
focal_class_N = {c: len(class_local[c]) for c in focal_classes}

file_local = {fi: np.where(finv == fi)[0] for fi in range(len(files))}

# Greedy rarest-first eval assignment. A row is assigned at most once; we visit classes from rarest
# to most common so rare-class needs are met before being eaten by common-class file groups.
eval_local = set()                                                    # local row ids in eval
held_files = set()                                                    # files entirely in eval (file-grouped path)
cnt_eval = np.zeros(C, int)                                           # per-class eval window count
intra_file_leak_classes = []                                          # classes that needed within-file split

def _add_local(idxs):
    for li in idxs:
        li = int(li)
        if li in eval_local: continue
        eval_local.add(li); cnt_eval[np.where(MHf[li] == 1)[0]] += 1

ordered = sorted(focal_classes, key=lambda c: focal_class_N[c])       # rarest first
for c in ordered:
    Nc = focal_class_N[c]
    eval_target = min(EVAL_CAP, int(np.floor((1.0 - TRAIN_FLOOR) * Nc)))
    eval_target = max(1, eval_target) if Nc >= 3 else (1 if Nc >= 2 else 0)   # tiny-N safety: at least 1 if N>=3
    # How many already-eval rows does this class have? (other classes' assignments may have covered some)
    cur = int(cnt_eval[c])
    if cur >= eval_target:
        continue

    if Nc >= FILE_GROUP_MIN:
        # File-grouped: pick files with the most of class c's windows, hold them whole (their other-class
        # windows also go to eval). Standard pattern from v1.
        fis = np.unique(finv[class_local[c]])
        # Sort by (file-not-already-held first, then most c-windows first)
        fis = sorted(fis, key=lambda fi: (fi in held_files, -int(MHf[file_local[fi], c].sum())))
        for fi in fis:
            if cnt_eval[c] >= eval_target: break
            if fi in held_files: continue
            held_files.add(fi); _add_local(file_local[fi])
    else:
        # Rare class: WINDOW-level split (relaxed file-grouping). Accept some intra-file leakage as the
        # price of getting per-class train coverage above TRAIN_FLOOR.
        intra_file_leak_classes.append(c)
        avail = [int(r) for r in class_local[c] if int(r) not in eval_local]
        rng.shuffle(avail)
        need = eval_target - cnt_eval[c]
        for r in avail[:max(0, need)]:
            _add_local([r])

focal_eval_rows = sorted(int(focal_pos[li]) for li in eval_local)
focal_train_rows = sorted(int(focal_pos[li]) for li in range(len(focal_pos)) if li not in eval_local)

# ---------- per-class final counts (sanity + the user's audit fields) ----------
focal_train_set = set(focal_train_rows)
per_class_train = {int(c): int(sum(1 for r in class_local[c] if int(focal_pos[r]) in focal_train_set))
                   for c in focal_classes}
per_class_eval = {int(c): int(cnt_eval[c]) for c in focal_classes}
per_class_frac = {int(c): per_class_train[int(c)] / focal_class_N[c] if focal_class_N[c] > 0 else float("nan")
                  for c in focal_classes}

# ---------- class-23 orphan: window-split its single ss_train file (unchanged from v1) ----------
ss_pos = np.where(src == "ss_train")[0]
o_rows = ss_pos[MH[ss_pos][:, ORPHAN_C] == 1]
orphan_eval_rows = sorted(int(x) for x in rng.choice(o_rows, size=min(ORPHAN_EVAL_N, max(1, len(o_rows) - 1)),
                                                    replace=False))

# ---------- diagnostics: how did we do vs the v1 split? ----------
below_floor = [c for c in focal_classes if per_class_frac[c] < TRAIN_FLOOR - 1e-6]
print(f"v2 split: TRAIN_FLOOR={TRAIN_FLOOR}, EVAL_CAP={EVAL_CAP}, FILE_GROUP_MIN={FILE_GROUP_MIN}, seed={SEED}")
print(f"  focal classes covered: {sum(1 for c in focal_classes if per_class_eval[c] > 0)}/{len(focal_classes)}")
print(f"  per-class TRAIN windows: min={min(per_class_train.values())} median="
      f"{int(np.median(list(per_class_train.values())))} max={max(per_class_train.values())}")
print(f"  per-class TRAIN fraction: p10={np.percentile(list(per_class_frac.values()), 10):.2f} "
      f"p50={np.percentile(list(per_class_frac.values()), 50):.2f}")
print(f"  classes below TRAIN_FLOOR={TRAIN_FLOOR}: {len(below_floor)}  (these have N<{int(np.ceil(1/(1-TRAIN_FLOOR)))} so couldn't reach the floor)")
if below_floor:
    print(f"     {below_floor[:10]} (first 10)")
print(f"  intra-file-leak classes (N<{FILE_GROUP_MIN}, window-level split): {len(intra_file_leak_classes)}")
print(f"  total eval rows: {len(focal_eval_rows)} (v1 had 2017)")
print(f"  total held files (file-grouped path): {len(held_files)}")

# train_exclude_rows = focal eval + orphan eval (these are excluded from training to avoid leakage)
train_exclude = sorted(set(focal_eval_rows) | set(orphan_eval_rows))
split = {
    "version": "v2", "train_floor": TRAIN_FLOOR, "eval_cap": EVAL_CAP,
    "file_group_min": FILE_GROUP_MIN, "seed": SEED, "orphan_class": ORPHAN_C,
    "focal_eval_rows": focal_eval_rows, "orphan_eval_rows": orphan_eval_rows,
    "train_exclude_rows": train_exclude,
    "shared_rows": [],                                               # v2 has NO shared rows (eval+train) — clean split
    "intra_file_leak_classes": sorted(intra_file_leak_classes),       # the price of N<20 coverage
    "n_held_focal_files": len(held_files),
    "single_file_focal_classes": [],                                  # n/a in v2 rule (handled inline)
    "per_class_eval_windows": per_class_eval,
    "per_class_train_windows": per_class_train,
    "per_class_train_fraction": per_class_frac,
}
out_json = ED / "eval_split_v2.json"
out_json.write_text(json.dumps(split, indent=2))
print(f"saved -> {out_json}")

if os.environ.get("SPLIT_ONLY") == "1":
    sys.exit(0)

# ---------- mosaic eval rebuild (Ray + Perch) ----------
# Same recipe as v1: stratified mosaics over focal_classes, with file_local index for sampling.
import ray
from src.perch_decoder.perch_service import make_perch_pool

wav_cache = np.load(ED / "window_waveforms_f16.npy", mmap_mode="r")
nsrc = betabinom(MAX_SOURCES - 1, 1.0, 1.0)
held = set(train_exclude)
def _gain(y, g): return y * (g / (np.abs(y).max() + 0.01))

def make_specs(pool, gen):
    pool = np.asarray(pool); specs = []
    for c in focal_classes:
        crows = pool[MH[pool][:, c] == 1]
        if len(crows) == 0: continue
        for _ in range(N_PER_CLASS):
            n = 1 + int(nsrc.rvs(random_state=gen))
            spec = [int(gen.choice(crows))]
            if n > 1:
                spec += [int(x) for x in gen.choice(pool, size=n - 1, replace=False)]
            specs.append(spec)
    gen.shuffle(specs); return specs

def mix(specs, gen):
    M = len(specs)
    wavs = np.zeros((M, WINL), np.float32); labels = np.zeros((M, C), np.uint8); gains = np.zeros((M, C), np.float32)
    for i, spec in enumerate(specs):
        w = gen.dirichlet([2.0] * len(spec)).astype(np.float32)
        peaks = gen.uniform(0.15, 0.25, size=len(spec)).astype(np.float32)
        wavs[i] = sum(w[j] * _gain(wav_cache[r].astype(np.float32), peaks[j]) for j, r in enumerate(spec)) / np.sqrt((w ** 2).sum())
        for j, r in enumerate(spec):
            cls = np.where(MH[r] == 1)[0]
            labels[i, cls] = 1
            gains[i, cls] = np.maximum(gains[i, cls], w[j] * peaks[j])
    return wavs, labels, gains.astype(np.float16)

# eval pool = held-out focal rows; train-probe pool = train focal rows (for diagnostics)
eval_pool = np.array(focal_eval_rows)
train_pool = np.array([int(r) for r in focal_pos if int(r) not in held])

gen_e = np.random.default_rng(SEED + 1); gen_t = np.random.default_rng(SEED + 2)
specs_e = make_specs(eval_pool, gen_e); specs_t = make_specs(train_pool, gen_t)
print(f"mosaic specs: eval={len(specs_e)}, train-probe={len(specs_t)}")

ray.init(num_gpus=3, ignore_reinit_error=True)
pool = make_perch_pool(3, {"conda": "perch",
                            "env_vars": {"RAY_DEFAULT_PYTHON_VERSION_MATCH_LEVEL": "minor",
                                         "TF_FORCE_GPU_ALLOW_GROWTH": "true"}}, num_gpus=1.0)
ray.get([a.ping.remote() for a in pool])
ray.get([a.extract.remote(np.zeros((128, WINL), np.float32)) for a in pool])
print(f"[v2] Perch pool ready ({len(pool)} actors)")

def _run(specs, gen, label):
    t = time.time()
    wavs, labels, gains = mix(specs, gen)
    # batch dispatch across actors
    sp_out = []; lg_out = []
    aidx = 0; futs = []
    for i0 in range(0, len(wavs), PERCH_BATCH):
        w = wavs[i0:i0+PERCH_BATCH]
        if len(w) < PERCH_BATCH:
            w = np.concatenate([w, np.zeros((PERCH_BATCH - len(w), WINL), np.float32)], 0)
        futs.append((pool[aidx % len(pool)].extract.remote(w), len(wavs[i0:i0+PERCH_BATCH])))
        aidx += 1
    for fut, n_real in futs:
        sp, lg = ray.get(fut)
        sp_out.append(sp[:n_real]); lg_out.append(lg[:n_real])
    sp_all = np.concatenate(sp_out); lg_all = np.concatenate(lg_out)
    print(f"  {label}: {len(wavs)} mosaics in {time.time()-t:.0f}s | spatial {sp_all.shape} logits {lg_all.shape}")
    return sp_all, lg_all, labels, gains

sp_e, lg_e, lb_e, gn_e = _run(specs_e, gen_e, "eval-mosaic")
sp_t, lg_t, lb_t, gn_t = _run(specs_t, gen_t, "train-probe")

# Reshape to (N, 64, 1536): Perch outputs (N, 16, 4, 1536) tokens; the trainer/eval expects them
# flattened to a 64-token sequence (same as PerchFeatureStore.spatial() does for cached shards).
sp_e = sp_e.reshape(sp_e.shape[0], -1, sp_e.shape[-1]).astype(np.float16)
sp_t = sp_t.reshape(sp_t.shape[0], -1, sp_t.shape[-1]).astype(np.float16)
np.save(OUT / "spatial.npy", sp_e); np.save(OUT / "logits.npy", lg_e)
np.save(OUT / "labels.npy", lb_e); np.save(OUT / "gains.npy", gn_e)
np.save(OUT / "train_probe_spatial.npy", sp_t); np.save(OUT / "train_probe_logits.npy", lg_t)
np.save(OUT / "train_probe_labels.npy", lb_t); np.save(OUT / "train_probe_gains.npy", gn_t)

ray.shutdown()
print(f"saved mosaic eval to {OUT}/")
