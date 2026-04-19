#!/usr/bin/env python3
"""Precompute a (N, 160000) fp16 memmap of each window's 5s waveform (32kHz mono) so the
mosaic dataset mixes from a memmap instead of decoding ogg per item every epoch.

Output: experiments/perch_eval/window_waveforms_f16.npy  (~44GB, row-aligned with windows.csv).
Run in the `audio dataset` env. Parallel soundfile decode (matches the load path validated
against the cached Perch extraction)."""
import sys, time
sys.path.insert(0, ".")
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd, soundfile as sf, librosa

ED = Path("experiments/perch_eval"); SR, WINL = 32000, 160000
win = pd.read_csv(ED / "windows.csv", low_memory=False)
N = len(win); out_path = ED / "window_waveforms_f16.npy"
FP = win["filepath"].values; ST = win["start_sec"].values


def load(i):
    try:
        fsr = sf.info(FP[i]).samplerate
        y, _ = sf.read(FP[i], start=int(ST[i] * fsr), frames=int(5 * fsr), dtype="float32")
        if y.ndim > 1: y = y.mean(1)
        if fsr != SR: y = librosa.resample(y, orig_sr=fsr, target_sr=SR)
        y = np.pad(y, (0, max(0, WINL - len(y))))[:WINL]
        return i, y.astype(np.float16)
    except Exception:
        return i, np.zeros(WINL, np.float16)


if __name__ == "__main__":
    mm = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float16, shape=(N, WINL))
    t0 = time.time()
    with Pool(48) as p:
        for k, (i, y) in enumerate(p.imap_unordered(load, range(N), chunksize=64)):
            mm[i] = y
            if k % 20000 == 0:
                print(f"  {k}/{N}  {time.time()-t0:.0f}s", flush=True)
    mm.flush()
    print(f"wrote {out_path}  shape {mm.shape}  dtype {mm.dtype}  in {time.time()-t0:.0f}s")
