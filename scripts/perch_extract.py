#!/usr/bin/env python3
"""Extract Perch 2.0 representations for one shard of the manifest.

Calls the SavedModel's serving_default directly (perch-hoplite's embed() discards
the spatial map), replicating its preprocessing exactly (normalize_audio +
target_peak — validated bit-identical to embed()). Per window it saves:
  - emb       (1536,)        pooled embedding        -> for linear / proto-mean / kNN
  - logits    (14795,)       full Perch class logits -> for native / logit-remap
  - spatial   (16,4,1536)    un-pooled time-freq grid-> for the ProtoPNet head
emb/logits/meta go in shard_NN.npz; spatial goes in shard_NN_spatial.npy (fp16,
memmap-friendly) so the eval can stream it without holding 27 GB in RAM.

Run in the `perch` env, one process per GPU:
    CUDA_VISIBLE_DEVICES=0 python scripts/perch_extract.py --shard 0 --num_shards 4
"""
import os, warnings, logging
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
warnings.filterwarnings("ignore")
try:
    from absl import logging as absl_logging
    absl_logging.set_verbosity(absl_logging.ERROR)
except Exception:
    pass
logging.getLogger("tensorflow").setLevel(logging.ERROR)

import argparse, time
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf, librosa
import tensorflow as tf
from tqdm import tqdm

SR = 32000
WIN = SR * 5


def load_audio(path):
    y, fsr = sf.read(path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    if fsr != SR:
        y = librosa.resample(y, orig_sr=fsr, target_sr=SR)
    return y


def peak_energy_starts(y, k):
    if len(y) <= WIN:
        return [0]
    starts = list(range(0, len(y) - WIN + 1, WIN))
    if starts[-1] != len(y) - WIN:
        starts.append(len(y) - WIN)
    rms = [float(np.sqrt(np.mean(y[s:s + WIN] ** 2))) for s in starts]
    top = np.argsort(rms)[::-1][:k]
    return sorted(int(starts[i]) for i in top)


def get_window(y, start):
    seg = y[start:start + WIN]
    if len(seg) < WIN:
        seg = np.pad(seg, (0, WIN - len(seg)))
    return seg.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="experiments/perch_eval/manifest.csv")
    ap.add_argument("--out_dir", default="experiments/perch_eval/shards")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--k_windows", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--save_spatial", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    from perch_hoplite.zoo import model_configs
    model = model_configs.load_model_by_name("perch_v2")
    sig = model.model.signatures["serving_default"]
    target_peak = model.target_peak

    man = pd.read_csv(args.manifest)
    man = man.iloc[args.shard::args.num_shards].reset_index(drop=True)
    if args.limit:
        man = man.iloc[:args.limit]

    embs, logits_all, spats = [], [], []
    rids, widx, starts = [], [], []
    buf_w, buf_meta = [], []
    t0 = time.time(); n_files = 0

    def flush():
        if not buf_w:
            return
        framed = model.normalize_audio(np.stack(buf_w).astype(np.float32), target_peak)
        out = sig(inputs=tf.constant(framed, tf.float32))
        e = out["embedding"].numpy()                     # (B,1536)
        lg = out["label"].numpy()                        # (B,14795)
        sp = out["spatial_embedding"].numpy() if args.save_spatial else None  # (B,16,4,1536)
        for i, (rid, wi, st) in enumerate(buf_meta):
            embs.append(e[i].astype(np.float16))
            logits_all.append(lg[i].astype(np.float16))
            if sp is not None:
                spats.append(sp[i].astype(np.float16))
            rids.append(rid); widx.append(wi); starts.append(st)
        buf_w.clear(); buf_meta.clear()

    bar = tqdm(man.itertuples(index=False), total=len(man), desc=f"GPU{args.shard}",
               position=args.shard, leave=True, dynamic_ncols=True, smoothing=0.05, unit="file")
    for r in bar:
        try:
            y = load_audio(r.filepath)
        except Exception:
            continue
        n_files += 1
        if r.window_mode == "fixed":
            wins = [(0, int(round(r.start_sec * SR)))]
        else:
            wins = list(enumerate(peak_energy_starts(y, args.k_windows)))
        for wi, st in wins:
            buf_w.append(get_window(y, st))
            buf_meta.append((int(r.row_id), int(wi), float(st) / SR))
            if len(buf_w) >= args.batch_size:
                flush()
        bar.set_postfix(win=len(embs), refresh=False)
    flush(); bar.close()

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    np.savez(Path(args.out_dir) / f"shard_{args.shard:02d}.npz",
             emb=np.stack(embs), logits=np.stack(logits_all),
             row_id=np.array(rids), win_idx=np.array(widx), start_sec=np.array(starts))
    if args.save_spatial:
        np.save(Path(args.out_dir) / f"shard_{args.shard:02d}_spatial.npy",
                np.stack(spats))   # (n,16,4,1536) fp16, row-aligned with the npz
    print(f"[shard {args.shard}] DONE {n_files} files, {len(embs)} windows, "
          f"{time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
