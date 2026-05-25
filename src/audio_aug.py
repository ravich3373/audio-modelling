"""Waveform-domain audio augmentations for the real-mosaic training pipeline.

Designed to be applied IN the DataLoader worker (CPU) so the Perch actor pool on GPU stays fed.

  - BNM: background-noise mixing — sample a bg-pool waveform, scale to target SNR, add
  - Pink noise (1/f power spectrum): more realistic of natural ambient than white Gaussian
  - Gaussian noise: simple SNR floor injection
  - Pitch shift via librosa (small ±2 semitones; throughput is ~50 ms / 5-s clip)
  - EQ jitter: random low/high-shelf filter to simulate microphone/equipment variation
  - Time shift: circular shift within the 5-s window

All augmentations support a `meta` dict for offline reproducibility logging.
"""
import numpy as np
from scipy import signal as sps


# ---------- Noise generators ----------

def gaussian_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    return rng.standard_normal(n).astype(np.float32)


def pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    """Pink (1/f) noise via Voss-McCartney approximation. Generates `n` samples; output zero-mean
    with unit variance approximately."""
    # FFT-based pink noise: white noise filtered by 1/sqrt(f).
    white = rng.standard_normal(n).astype(np.float32)
    F = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n)
    freqs[0] = freqs[1] if freqs[1] > 0 else 1e-6                    # avoid divide-by-zero
    # 1/sqrt(f) shaping
    F /= np.sqrt(freqs)
    out = np.fft.irfft(F, n=n)
    # Normalize to unit variance so SNR math is consistent across noise types
    out = (out / out.std()).astype(np.float32)
    return out


# ---------- SNR-controlled mixing ----------

def mix_at_snr(signal: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Scale `noise` so the resulting (signal + noise) has the requested SNR in dB.
    SNR = 10 * log10(P_signal / P_noise).
    Returns signal + scaled_noise."""
    sig_p = np.mean(signal.astype(np.float32) ** 2) + 1e-12
    noise_p = np.mean(noise.astype(np.float32) ** 2) + 1e-12
    target_noise_p = sig_p / (10.0 ** (snr_db / 10.0))
    scale = np.sqrt(target_noise_p / noise_p)
    return signal + (scale * noise).astype(signal.dtype)


# ---------- EQ / spectral shaping ----------

def random_eq(wav: np.ndarray, sr: int, rng: np.random.Generator,
              max_db: float = 6.0) -> np.ndarray:
    """Apply a random 1-pole low-shelf or high-shelf filter to perturb spectral balance.
    `max_db`: maximum gain/cut in dB at the shelf."""
    db = rng.uniform(-max_db, max_db)
    if abs(db) < 0.5: return wav
    # Random shelf type and corner frequency
    shelf = "low" if rng.random() < 0.5 else "high"
    f0 = rng.uniform(500, 4000) if shelf == "low" else rng.uniform(2000, 8000)
    # Simple 1-pole biquad shelf
    A = 10 ** (db / 40)
    w0 = 2 * np.pi * f0 / sr
    cosw = np.cos(w0); sinw = np.sin(w0)
    S = 1.0
    alpha = sinw / 2 * np.sqrt((A + 1/A) * (1/S - 1) + 2)
    if shelf == "low":
        b0 = A * ((A + 1) - (A - 1) * cosw + 2 * np.sqrt(A) * alpha)
        b1 = 2 * A * ((A - 1) - (A + 1) * cosw)
        b2 = A * ((A + 1) - (A - 1) * cosw - 2 * np.sqrt(A) * alpha)
        a0 = (A + 1) + (A - 1) * cosw + 2 * np.sqrt(A) * alpha
        a1 = -2 * ((A - 1) + (A + 1) * cosw)
        a2 = (A + 1) + (A - 1) * cosw - 2 * np.sqrt(A) * alpha
    else:
        b0 = A * ((A + 1) + (A - 1) * cosw + 2 * np.sqrt(A) * alpha)
        b1 = -2 * A * ((A - 1) + (A + 1) * cosw)
        b2 = A * ((A + 1) + (A - 1) * cosw - 2 * np.sqrt(A) * alpha)
        a0 = (A + 1) - (A - 1) * cosw + 2 * np.sqrt(A) * alpha
        a1 = 2 * ((A - 1) - (A + 1) * cosw)
        a2 = (A + 1) - (A - 1) * cosw - 2 * np.sqrt(A) * alpha
    b = np.array([b0, b1, b2]) / a0
    a = np.array([1.0, a1 / a0, a2 / a0])
    return sps.lfilter(b, a, wav).astype(np.float32)


# ---------- Time-domain perturbation ----------

def time_shift(wav: np.ndarray, rng: np.random.Generator, max_frac: float = 0.2) -> np.ndarray:
    """Circular shift in time by a random fraction of the window length."""
    shift = int(rng.uniform(-max_frac, max_frac) * len(wav))
    if shift == 0: return wav
    return np.roll(wav, shift)


def pitch_shift(wav: np.ndarray, sr: int, semitones: float) -> np.ndarray:
    """Pitch shift via librosa (slow: ~50ms per 5-s clip). Use only if pitch_shift_prob > 0
    and you can afford it."""
    if abs(semitones) < 0.05: return wav
    import librosa
    return librosa.effects.pitch_shift(wav.astype(np.float32), sr=sr, n_steps=float(semitones))


# ---------- Composite augmentation chain ----------

class AudioAugmentChain:
    """Configurable pipeline of waveform augmentations. Applied AFTER mosaic mixing in the
    DataLoader worker. All randomness is per-call to support multiprocessing workers."""

    def __init__(self, cfg, bg_waveforms: np.ndarray = None):
        """
        cfg: object with attributes
            bnm_prob, bnm_snr_min, bnm_snr_max
            pink_noise_prob, pink_snr_min, pink_snr_max
            gauss_noise_prob, gauss_snr_min, gauss_snr_max
            pitch_shift_prob, pitch_semitones_max
            eq_prob, eq_max_db
            time_shift_prob, time_shift_max_frac
        bg_waveforms: (N_bg, n_samples) float16 — bg pool waveform cache (loaded via mmap)
        """
        self.cfg = cfg
        self.sr = 32000
        # BNM
        self.bnm_prob = getattr(cfg, "bnm_prob", 0.0)
        self.bnm_snr_min = getattr(cfg, "bnm_snr_min", 0.0)
        self.bnm_snr_max = getattr(cfg, "bnm_snr_max", 15.0)
        self.bg_waveforms = bg_waveforms
        if self.bnm_prob > 0 and self.bg_waveforms is None:
            raise ValueError("bnm_prob > 0 but bg_waveforms not provided")
        # Pink
        self.pink_prob = getattr(cfg, "pink_noise_prob", 0.0)
        self.pink_snr_min = getattr(cfg, "pink_snr_min", 10.0)
        self.pink_snr_max = getattr(cfg, "pink_snr_max", 25.0)
        # Gaussian
        self.gauss_prob = getattr(cfg, "gauss_noise_prob", 0.0)
        self.gauss_snr_min = getattr(cfg, "gauss_snr_min", 5.0)
        self.gauss_snr_max = getattr(cfg, "gauss_snr_max", 25.0)
        # Pitch
        self.pitch_prob = getattr(cfg, "pitch_shift_prob", 0.0)
        self.pitch_max_st = getattr(cfg, "pitch_semitones_max", 2.0)
        # EQ
        self.eq_prob = getattr(cfg, "eq_prob", 0.0)
        self.eq_max_db = getattr(cfg, "eq_max_db", 6.0)
        # Time shift
        self.ts_prob = getattr(cfg, "time_shift_prob", 0.0)
        self.ts_max_frac = getattr(cfg, "time_shift_max_frac", 0.2)

    def __call__(self, wav: np.ndarray, meta: dict = None) -> np.ndarray:
        """Apply the augmentation chain. `wav` is f32, length n_samples."""
        rng = np.random.default_rng()                                 # new RNG each call, OK for workers
        wav = wav.astype(np.float32)
        log = {}

        # 1) Time shift (cheap, do first so all other augs see the shifted signal)
        if self.ts_prob > 0 and rng.random() < self.ts_prob:
            wav = time_shift(wav, rng, self.ts_max_frac)
            log["time_shift"] = True

        # 2) BNM — mix in a bg-pool waveform at target SNR
        if self.bnm_prob > 0 and rng.random() < self.bnm_prob:
            bg_idx = int(rng.integers(0, len(self.bg_waveforms)))
            bg_wav = np.asarray(self.bg_waveforms[bg_idx]).astype(np.float32)
            # Pad/clip if length mismatch
            if len(bg_wav) < len(wav): bg_wav = np.pad(bg_wav, (0, len(wav) - len(bg_wav)))
            elif len(bg_wav) > len(wav): bg_wav = bg_wav[:len(wav)]
            snr = float(rng.uniform(self.bnm_snr_min, self.bnm_snr_max))
            wav = mix_at_snr(wav, bg_wav, snr)
            log["bnm"] = {"bg_idx": bg_idx, "snr_db": snr}

        # 3) Pink noise injection
        if self.pink_prob > 0 and rng.random() < self.pink_prob:
            pn = pink_noise(len(wav), rng)
            snr = float(rng.uniform(self.pink_snr_min, self.pink_snr_max))
            wav = mix_at_snr(wav, pn, snr)
            log["pink"] = snr

        # 4) Gaussian noise
        if self.gauss_prob > 0 and rng.random() < self.gauss_prob:
            gn = gaussian_noise(len(wav), rng)
            snr = float(rng.uniform(self.gauss_snr_min, self.gauss_snr_max))
            wav = mix_at_snr(wav, gn, snr)
            log["gauss"] = snr

        # 5) EQ
        if self.eq_prob > 0 and rng.random() < self.eq_prob:
            wav = random_eq(wav, self.sr, rng, self.eq_max_db)
            log["eq"] = True

        # 6) Pitch shift (slowest — last so we don't waste compute on aborted-by-NaN windows)
        if self.pitch_prob > 0 and rng.random() < self.pitch_prob:
            st = float(rng.uniform(-self.pitch_max_st, self.pitch_max_st))
            wav = pitch_shift(wav, self.sr, st)
            log["pitch_st"] = st

        if meta is not None:
            meta["audio_aug"] = log

        return wav
