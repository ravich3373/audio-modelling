"""In-memory audio cache for fast dataset access.

With 256GB RAM, we can hold the entire train_audio dataset in memory.
Uses multiprocessing to load files in parallel — 28K files in ~3-4 min
on NVMe with 32 workers.

Usage:
    cache = AudioCache(sr=32000)
    cache.load_all(filenames, audio_dir="data/train_audio", n_workers=32)
    waveform = cache.get("grekis/XC212464.ogg")
    regions = cache.get_vad("grekis/XC212464.ogg")
"""

import os
import time
from pathlib import Path
from multiprocessing import Pool
from functools import partial

import numpy as np
import soundfile as sf
import librosa


def _load_one_file(filename: str, audio_dir: str, sr: int) -> tuple:
    """Load a single audio file. Used by multiprocessing pool."""
    path = os.path.join(audio_dir, filename)
    try:
        y, file_sr = sf.read(path, dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        if file_sr != sr:
            y = librosa.resample(y, orig_sr=file_sr, target_sr=sr)
        return (filename, y)
    except Exception:
        return (filename, None)


class AudioCache:
    """Holds all training waveforms + VAD regions in memory."""

    def __init__(self, sr: int = 32000):
        self.sr = sr
        self.waveforms = {}   # filename -> np.ndarray (float32)
        self.vad_regions = {} # filename -> [(start_sample, end_sample), ...]

    def load_all(self, filenames, audio_dir: str, n_workers: int = 32):
        """Load all audio files in parallel using multiprocessing."""
        # Filter out already cached
        to_load = [f for f in filenames if f not in self.waveforms]
        if not to_load:
            print(f"AudioCache: all {len(filenames)} files already cached")
            return

        print(f"AudioCache: loading {len(to_load)} files with {n_workers} workers...")
        t0 = time.time()

        load_fn = partial(_load_one_file, audio_dir=str(audio_dir), sr=self.sr)

        loaded = 0
        total_sec = 0.0

        with Pool(n_workers) as pool:
            for filename, waveform in pool.imap_unordered(load_fn, to_load,
                                                           chunksize=64):
                if waveform is not None:
                    self.waveforms[filename] = waveform
                    total_sec += len(waveform) / self.sr
                loaded += 1

                if loaded % 5000 == 0:
                    elapsed = time.time() - t0
                    print(f"  AudioCache: {loaded}/{len(to_load)} files, "
                          f"{self.mem_mb:.0f} MB, {elapsed:.0f}s")

        elapsed = time.time() - t0
        print(f"AudioCache: {len(self.waveforms)} files, "
              f"{total_sec/3600:.1f}h audio, {self.mem_mb:.0f} MB, {elapsed:.0f}s")

    def precompute_vad(self, method: str = "energy", n_workers: int = 32,
                       **kwargs):
        """Precompute VAD regions for all cached waveforms in parallel."""
        from .dataset import detect_vocal_regions

        filenames = [f for f in self.waveforms if f not in self.vad_regions]
        if not filenames:
            print(f"VAD precompute: all {len(self.waveforms)} files already cached")
            return

        print(f"VAD precompute: {len(filenames)} files with {n_workers} workers...")
        t0 = time.time()

        # Prepare args for multiprocessing
        work_items = [(f, self.waveforms[f]) for f in filenames]
        vad_fn = partial(_vad_one_file, sr=self.sr, method=method, **kwargs)

        n_regions = 0
        done = 0

        with Pool(n_workers) as pool:
            for filename, regions in pool.imap_unordered(vad_fn, work_items,
                                                          chunksize=64):
                self.vad_regions[filename] = regions
                n_regions += len(regions)
                done += 1

                if done % 5000 == 0:
                    elapsed = time.time() - t0
                    print(f"  VAD precompute: {done}/{len(filenames)}, {elapsed:.0f}s")

        elapsed = time.time() - t0
        print(f"VAD precompute: {len(self.vad_regions)} files, "
              f"{n_regions} regions, {elapsed:.0f}s")

    def get(self, filename: str) -> np.ndarray:
        """Get cached waveform. Returns None if not cached."""
        return self.waveforms.get(filename)

    def get_vad(self, filename: str) -> list:
        """Get cached VAD regions. Returns None if not cached."""
        return self.vad_regions.get(filename)

    def update_vad(self, new_regions: dict):
        """Replace VAD regions (e.g., from ML VAD precompute)."""
        self.vad_regions.update(new_regions)

    @property
    def mem_mb(self) -> float:
        return sum(w.nbytes for w in self.waveforms.values()) / 1e6

    def __len__(self):
        return len(self.waveforms)

    def __contains__(self, filename: str):
        return filename in self.waveforms


def _vad_one_file(item: tuple, sr: int, method: str, **kwargs) -> tuple:
    """Run VAD on one waveform. Used by multiprocessing pool."""
    from .dataset import detect_vocal_regions
    filename, waveform = item
    regions = detect_vocal_regions(waveform, sr=sr, method=method, **kwargs)
    return (filename, regions)
