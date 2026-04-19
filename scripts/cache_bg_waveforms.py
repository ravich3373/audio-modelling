#!/usr/bin/env python3
"""Build waveform cache for the bg pool indices (so BNM augmentation has fast access).

Reads each bg-pool unlabelled soundscape window (5-s slice) from the original .ogg files,
resamples to 32 kHz, pads to 160_000 samples, stores as float16.

Output: experiments/perch_eval/bg_pool_waveforms.npy   (N_bg, 160_000) float16
"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd, soundfile as sf, librosa
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

ED = Path("experiments/perch_eval")
SR, WINL = 32000, 160000


def main():
    t0 = time.time()
    bg = np.load(ED / "bg_pool.npz")
    bg_indices = bg["bg_indices"]
    print(f"[1] bg_indices: {len(bg_indices)} windows")

    # Use the unlabeled manifest + shard win_idx + start_sec to know which file/offset each row is
    # The shards already contain win_idx and start_sec
    import glob
    shards = sorted(glob.glob(str(ED / "shards_unlabeled" / "shard_*.npz")))
    row_ids, win_idxs, start_secs = [], [], []
    for s in shards:
        d = np.load(s)
        row_ids.append(d["row_id"])
        win_idxs.append(d["win_idx"])
        start_secs.append(d["start_sec"])
    row_id_all = np.concatenate(row_ids)
    win_idx_all = np.concatenate(win_idxs)
    start_sec_all = np.concatenate(start_secs)
    print(f"    full unlabelled shard meta: {row_id_all.shape}")

    # Manifest gives file paths per recording (row_id)
    manifest = pd.read_csv(ED / "manifest_unlabeled.csv")
    print(f"    manifest_unlabeled rows: {len(manifest)}")

    # Pick the bg-pool rows from the shard meta
    bg_row_id = row_id_all[bg_indices]                # which RECORDING in manifest
    bg_win_idx = win_idx_all[bg_indices]              # which window within the recording
    bg_start_sec = start_sec_all[bg_indices]          # start time (sec) in the recording
    print(f"    bg pool spans {len(np.unique(bg_row_id))} unique recordings")

    # Build a lookup row_id -> filepath
    rid_to_fp = {int(r): fp for r, fp in zip(manifest["row_id"].values, manifest["filepath"].values)}

    # Group by filepath, read each file once
    out_wavs = np.zeros((len(bg_indices), WINL), dtype=np.float16)
    groups = {}
    for i, rid in enumerate(bg_row_id):
        groups.setdefault(int(rid), []).append(i)

    def process_file(rid_group):
        rid, idxs = rid_group
        fp = rid_to_fp[rid]
        if not Path(fp).exists(): return rid, "missing", len(idxs)
        try:
            info = sf.info(fp)
            fsr = info.samplerate
            duration = info.duration
            for i in idxs:
                start_s = float(bg_start_sec[i])
                if start_s < 0: start_s = float(bg_win_idx[i]) * 5.0  # fallback if start_sec absent
                y, _ = sf.read(fp, start=int(start_s * fsr), frames=int(5 * fsr), dtype="float32")
                if y.ndim > 1: y = y.mean(axis=1)
                if fsr != SR: y = librosa.resample(y, orig_sr=fsr, target_sr=SR)
                if len(y) < WINL: y = np.pad(y, (0, WINL - len(y)))
                else: y = y[:WINL]
                out_wavs[i] = y.astype(np.float16)
            return rid, "ok", len(idxs)
        except Exception as e:
            return rid, str(e), len(idxs)

    # Parallel read
    n_done, n_missing = 0, 0
    t_files = time.time()
    items = list(groups.items())
    print(f"[2] reading {len(items)} files for {len(bg_indices)} windows (8-thread)...")
    with ThreadPoolExecutor(max_workers=8) as ex:
        for rid, status, n in ex.map(process_file, items):
            n_done += n
            if status != "ok": n_missing += n
    print(f"[3] read {n_done} windows in {time.time() - t_files:.0f}s ({n_missing} missing)")

    np.save(ED / "bg_pool_waveforms.npy", out_wavs)
    print(f"[4] saved -> {ED / 'bg_pool_waveforms.npy'} ({out_wavs.nbytes/1e9:.2f} GB)")
    print(f"\n[5] Sanity check: first 3 bg waveforms")
    for i in range(3):
        w = out_wavs[i].astype(np.float32)
        print(f"  bg[{i}]: row_id={bg_row_id[i]} start_s={bg_start_sec[i]:.1f} "
              f"range [{w.min():.3f}, {w.max():.3f}], rms={np.sqrt((w**2).mean()):.4f}")


if __name__ == "__main__":
    main()
