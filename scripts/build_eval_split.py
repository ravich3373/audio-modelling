#!/usr/bin/env python3
"""Build the held-out, FILE-grouped, all-234-class EVAL split + focal-mosaic eval set.

Coverage reality (see research report): 206 classes have focal (train_audio) data; 28 are
soundscape-only (11 ONLY in ss_val, 1 ONLY in ss_train). An all-class eval is therefore a HYBRID:
  * focal-mosaic    (206 cls): held-out train_audio windows, FILE-grouped (multi-file class -> hold
                    whole files rarest-first to >= E_MIN eval windows; single-file class -> window-split
                    keeping >=1 for training), mixed as WAVEFORMS -> Perch.
  * ss_val          (+27 cls): real soundscapes, already held out by source (the trusted ss_auc proxy).
  * class-23 orphan (+1  cls): window-split its single ss_train file (6 -> eval, rest -> train).

Writes:
  experiments/perch_eval/eval_split.json          -- held-out rows (excluded from training)
  experiments/perch_eval/mosaic_eval/{spatial,logits,labels}.npy  -- focal-mosaic eval features

Run in `audio dataset` env (Ray launches Perch in `perch`). Uses the window-waveform cache for fast mixing.
Set env SPLIT_ONLY=1 to compute/save the split and skip Perch (fast sanity check).
"""
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1,2,3")
os.environ.setdefault("RAY_DEFAULT_PYTHON_VERSION_MATCH_LEVEL", "minor")
import sys; sys.path.insert(0, ".")
import json, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import betabinom

ED = Path("experiments/perch_eval"); OUT = ED / "mosaic_eval"; OUT.mkdir(exist_ok=True)
WINL = 160000
E_MIN, N_PER_CLASS, MAX_SOURCES, PERCH_BATCH, SEED = 10, 20, 4, 128, 42
TRAIN_MIN = 3                      # NEW invariant: every focal class MUST keep >= min(TRAIN_MIN, n) TRAIN windows
ORPHAN_C, ORPHAN_EVAL_N = 23, 6
rng = np.random.default_rng(SEED)

win = pd.read_csv(ED / "windows.csv", low_memory=False)
MH = np.load(ED / "windows_multihot.npy").astype(np.uint8)
C = MH.shape[1]
assert np.array_equal(win.row.values, np.arange(len(win))), "windows.csv must be row-aligned to MH"
src = win.source.values; fn = win.filename.values

# ---------- focal file-grouped held-out ----------
focal_pos = np.where(src == "train_audio")[0]
MHf = MH[focal_pos]; fnf = fn[focal_pos]
files, finv = np.unique(fnf, return_inverse=True)          # finv: local-row -> file index
class_local = [np.where(MHf[:, c] == 1)[0] for c in range(C)]      # local idx (into focal_pos) per class
focal_classes = [c for c in range(C) if len(class_local[c]) > 0]
class_nfiles = {c: len(np.unique(finv[class_local[c]])) for c in focal_classes}
single_file = {c for c in focal_classes if class_nfiles[c] == 1}
protected = set(int(finv[class_local[c][0]]) for c in single_file)  # sole files of single-file classes

file_local = {}                                            # file index -> local row idxs
for fi in range(len(files)):
    file_local[fi] = np.where(finv == fi)[0]

held_files, eval_local, cnt = set(), set(), np.zeros(C, int)
def add_local(idxs):
    for li in idxs:
        if li in eval_local:
            continue
        eval_local.add(int(li)); cnt[np.where(MHf[li] == 1)[0]] += 1

# multi-file classes, rarest first; hold whole files (most c-windows first) until E_MIN
multi = sorted((c for c in focal_classes if c not in single_file), key=lambda c: len(class_local[c]))
for c in multi:
    fis = np.unique(finv[class_local[c]])
    fis = sorted(fis, key=lambda fi: -int(MHf[file_local[fi], c].sum()))    # files with most c-windows first
    k = 0
    while cnt[c] < E_MIN and k < len(fis):
        fi = fis[k]; k += 1
        if fi in held_files or fi in protected:
            continue
        held_files.add(fi); add_local(file_local[fi])
# single-file focal classes: window-split (keep >=1 for training)
for c in sorted(single_file):
    rows_c = class_local[c]
    n_eval = min(E_MIN, max(1, len(rows_c) - 1))
    add_local(rng.choice(rows_c, size=n_eval, replace=False))

focal_eval_rows = sorted(int(focal_pos[li]) for li in eval_local)
uncovered = [c for c in focal_classes if cnt[c] == 0]
assert not uncovered, f"focal classes with 0 eval windows: {uncovered}"

# ---------- GUARANTEE per-class TRAIN coverage (the bug: rare multi-file classes were 100% held -> 0 train) ----------
# Holding whole files to reach E_MIN ate ALL windows of classes with < E_MIN total (e.g. frogs: 9 windows / 3
# files -> 0 train). Fix: every focal class must keep >= min(TRAIN_MIN, n) TRAIN windows; if its eval holdout
# starves it, SHARE the minimum windows back into training (those are in BOTH eval+train -> flagged leakage,
# unavoidable + intended for ultra-rare classes: "if only a single window, use it in both").
exclude_local = set(eval_local); shared_local = set()
for c in sorted(focal_classes, key=lambda c: len(class_local[c])):           # rarest first
    rows_c = [int(r) for r in class_local[c]]; n = len(rows_c)
    need = min(TRAIN_MIN, n) - sum(1 for r in rows_c if r not in exclude_local)
    for r in [r for r in rows_c if r in exclude_local][:max(0, need)]:
        exclude_local.discard(r); shared_local.add(r)                        # share back into training
focal_exclude_rows = sorted(int(focal_pos[li]) for li in exclude_local)      # ONLY these are excluded from train

# ---------- class-23 orphan: window-split its single ss_train file ----------
ss_pos = np.where(src == "ss_train")[0]
o_rows = ss_pos[MH[ss_pos][:, ORPHAN_C] == 1]
orphan_eval_rows = sorted(int(x) for x in rng.choice(o_rows, size=min(ORPHAN_EVAL_N, max(1, len(o_rows) - 1)), replace=False))

train_exclude = sorted(set(focal_exclude_rows) | set(orphan_eval_rows))      # shared windows stay trainable
train_focal_set = set(int(r) for r in focal_pos) - set(train_exclude)
per_class_train = {int(c): int(sum(1 for r in class_local[c] if int(focal_pos[r]) in train_focal_set)) for c in focal_classes}
assert min(per_class_train.values()) >= 1, f"focal classes with 0 TRAIN windows: {[c for c,v in per_class_train.items() if v==0]}"
split = {
    "e_min": E_MIN, "train_min": TRAIN_MIN, "seed": SEED, "orphan_class": ORPHAN_C,
    "focal_eval_rows": focal_eval_rows, "orphan_eval_rows": orphan_eval_rows,
    "train_exclude_rows": train_exclude,
    "shared_rows": sorted(int(focal_pos[li]) for li in shared_local),         # in BOTH eval+train (rare-class leakage)
    "n_held_focal_files": len(held_files), "single_file_focal_classes": sorted(int(c) for c in single_file),
    "per_class_eval_windows": {int(c): int(cnt[c]) for c in focal_classes},
    "per_class_train_windows": per_class_train,
}
print(f"per-class TRAIN windows: min={min(per_class_train.values())} median={int(np.median(list(per_class_train.values())))} "
      f"| {len(shared_local)} windows SHARED (eval+train) across {sum(1 for v in per_class_train.values() if v<=TRAIN_MIN)} rare classes")
(ED / "eval_split.json").write_text(json.dumps(split, indent=2))
ssv_cls = int((MH[np.where(src == "ss_val")[0]].sum(0) > 0).sum())
full_cls = int((MH[np.array(focal_eval_rows + orphan_eval_rows + list(np.where(src == "ss_val")[0]))].sum(0) > 0).sum())
print(f"focal eval: {len(focal_eval_rows)} windows from {len(held_files)} held files + {len(single_file)} window-split classes")
print(f"            focal classes covered {sum(cnt>0)}/206 | per-class eval windows: "
      f"min={int(cnt[cnt>0].min())} median={int(np.median(cnt[cnt>0]))} max={int(cnt.max())}")
print(f"orphan class {ORPHAN_C}: {len(orphan_eval_rows)} eval / {len(o_rows)} total ss_train windows")
print(f"train windows excluded: {len(train_exclude)} ({100*len(train_exclude)/len(win):.2f}% of all)")
print(f"FULL eval class coverage (focal-mosaic + orphan + ss_val): {full_cls}/234   (ss_val alone: {ssv_cls})")
print(f"saved -> {ED/'eval_split.json'}")
if os.environ.get("SPLIT_ONLY") == "1":
    sys.exit(0)

# ---------- mosaic builder: eval (held-out) + train-probe (held-in), with per-class GAINS ----------
# gains[i,c] = the loudest source weight among the mosaic's sources that carry class c (0 if absent).
# Used by diagnostics Test 2 (drop quiet/inaudible "present" labels) and Test 1 (train-probe vs eval).
import ray
from src.perch_decoder.perch_service import make_perch_pool
wav_cache = np.load(ED / "window_waveforms_f16.npy", mmap_mode="r")
nsrc = betabinom(MAX_SOURCES - 1, 1.0, 1.0)

def _gain(y, g): return y * (g / (np.abs(y).max() + 0.01))

def make_specs(pool, gen):
    """Stratified mosaics: every focal class present in `pool` seeds N_PER_CLASS mosaics."""
    pool = np.asarray(pool); specs = []
    for c in focal_classes:
        crows = pool[MH[pool][:, c] == 1]
        if len(crows) == 0:
            continue
        for _ in range(N_PER_CLASS):
            n = 1 + int(nsrc.rvs(random_state=gen))
            spec = [int(gen.choice(crows))]
            if n > 1:
                spec += [int(x) for x in gen.choice(pool, size=n - 1, replace=False)]
            specs.append(spec)
    gen.shuffle(specs); return specs

def mix(specs, gen):
    """Returns (wavs, labels uint8, gains f16). gains saved in the same pass -> aligned to labels."""
    M = len(specs)
    wavs = np.zeros((M, WINL), np.float32); labels = np.zeros((M, C), np.uint8); gains = np.zeros((M, C), np.float32)
    for i, spec in enumerate(specs):
        w = gen.dirichlet([2.0] * len(spec)).astype(np.float32)
        peaks = gen.uniform(0.15, 0.25, size=len(spec)).astype(np.float32)         # per-source peak jitter
        wavs[i] = sum(w[j] * _gain(wav_cache[r].astype(np.float32), peaks[j]) for j, r in enumerate(spec)) / np.sqrt((w ** 2).sum())
        for j, r in enumerate(spec):
            cls = np.where(MH[r] == 1)[0]
            labels[i, cls] = 1
            gains[i, cls] = np.maximum(gains[i, cls], w[j] * peaks[j])              # effective amplitude of c's source
    return wavs, labels, gains.astype(np.float16)

held = set(train_exclude)
train_focal = np.array([int(r) for r in focal_pos if int(r) not in held])          # held-IN focal rows
ev_specs = make_specs(focal_eval_rows, np.random.default_rng(SEED + 1))
tp_specs = make_specs(train_focal, np.random.default_rng(SEED + 2))
print(f"\nbuilding eval mosaic ({len(ev_specs)}) + train-probe mosaic ({len(tp_specs)})...")
ev_wavs, ev_labels, ev_gains = mix(ev_specs, np.random.default_rng(SEED + 3))
tp_wavs, tp_labels, tp_gains = mix(tp_specs, np.random.default_rng(SEED + 4))

t0 = time.time()
ray.init(num_gpus=3, ignore_reinit_error=True)
actors = make_perch_pool(3, {"conda": "perch", "env_vars": {
    "RAY_DEFAULT_PYTHON_VERSION_MATCH_LEVEL": "minor", "TF_FORCE_GPU_ALLOW_GROWTH": "true"}})
ray.get([a.ping.remote() for a in actors])
def perch(wavs):
    futs = [actors[(k // PERCH_BATCH) % 3].extract.remote(wavs[k:k + PERCH_BATCH]) for k in range(0, len(wavs), PERCH_BATCH)]
    res = ray.get(futs)
    return (np.concatenate([r[0] for r in res]).reshape(len(wavs), -1, 1536), np.concatenate([r[1] for r in res]))
ev_sp, ev_lg = perch(ev_wavs)
tp_sp, tp_lg = perch(tp_wavs)
ray.shutdown()

for d, sp, lg, lb, ga, tag in [(OUT, ev_sp, ev_lg, ev_labels, ev_gains, "eval"),
                               (ED / "train_probe", tp_sp, tp_lg, tp_labels, tp_gains, "train-probe")]:
    d.mkdir(exist_ok=True)
    np.save(d / "spatial.npy", sp.astype(np.float16)); np.save(d / "logits.npy", lg.astype(np.float16))
    np.save(d / "labels.npy", lb); np.save(d / "gains.npy", ga)
    print(f"saved {tag}-mosaic -> {d}: {len(lb)} windows | classes {int((lb.sum(0)>0).sum())} | "
          f"mean labels/win {lb.sum(1).mean():.2f}")
print(f"Perch on {len(ev_wavs)+len(tp_wavs)} windows in {time.time()-t0:.0f}s")
