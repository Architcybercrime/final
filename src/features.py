"""
features.py — MFCC front-end shared by training and live inference.

Both paths MUST use this module. The single most common cause of
"97% in training, 60% on device" is a mismatch between how features
were computed at training time and at inference time.
"""

import numpy as np
import librosa

SR = 16000
CLIP_LEN = SR          # 1 second
N_MFCC = 20            # cepstral coefficients kept
N_MELS = 40            # mel filter bank size
N_FFT = 480            # 30 ms window
HOP = 320              # 20 ms hop  -> 51 frames per second
N_FRAMES = 1 + CLIP_LEN // HOP


def fit_length(x, n=CLIP_LEN):
    if len(x) > n:
        s = (len(x) - n) // 2
        return x[s:s + n]
    if len(x) < n:
        pad = n - len(x)
        return np.pad(x, (pad // 2, pad - pad // 2))
    return x


def normalize(x, peak=0.7):
    p = float(np.max(np.abs(x)))
    return x if p < 1e-6 else x * (peak / p)


def prepare(wave, sr=SR):
    """Convert audio to the single feature representation used by all callers."""
    x = np.asarray(wave, dtype=np.float32).reshape(-1)
    if sr != SR:
        x = librosa.resample(x, orig_sr=sr, target_sr=SR)
    x = np.clip(x, -1.0, 1.0)
    x = normalize(fit_length(x))
    m = librosa.feature.mfcc(y=x, sr=SR, n_mfcc=N_MFCC, n_mels=N_MELS,
                             n_fft=N_FFT, hop_length=HOP)
    m = (m - m.mean()) / (m.std() + 1e-6)
    if m.shape[1] < N_FRAMES:
        m = np.pad(m, ((0, 0), (0, N_FRAMES - m.shape[1])))
    return m[:, :N_FRAMES].astype(np.float32)


def mfcc(wave, sr=SR):
    """Backward-compatible name for the shared feature preparation path."""
    return prepare(wave, sr=sr)


def load_wave(path):
    """Load mono audio at the model's sample rate without feature extraction."""
    y, _ = librosa.load(path, sr=SR, mono=True)
    return y.astype(np.float32)


def load_mfcc(path):
    return prepare(load_wave(path))


class RollingBuffer:
    """Fixed-size float32 audio window shared by microphone and replay paths."""

    def __init__(self, size=CLIP_LEN):
        self.size = size
        self.data = np.zeros(size, dtype=np.float32)

    def push(self, block):
        samples = np.asarray(block, dtype=np.float32).reshape(-1)
        if len(samples) >= self.size:
            self.data[:] = samples[-self.size:]
        elif len(samples):
            self.data[:-len(samples)] = self.data[len(samples):].copy()
            self.data[-len(samples):] = samples
        return self.data


INPUT_SHAPE = (N_MFCC, N_FRAMES, 1)
