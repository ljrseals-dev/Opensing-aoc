# MIT License - Copyright (c) 2026 Lewis James Seals Jr.
"""String and talk-box render from Aura-G-Adapter (aura_g_adapter.py).
Two changes: an optional per-note vowel, and pitch class is rounded so detuned tracks do not jump vowels."""
import numpy as np
from scipy import signal

from . import mouth_tract as M

class TunedWaveguideString:
    """Digital waveguide string: ring buffer + 2-tap damping + first-order all-pass fractional delay, tuned to f0 * 2^(fret/12)."""
    def __init__(self, sr=48000, seed=0): self.sr = sr; self.rng = np.random.default_rng(seed)
    def render(self, f0, dur, fret=0, pluck_pos=0.3, dynamics=0.8, t60=None, pick_lowpass=0.5):
        sr = self.sr; f = f0 * 2 ** (fret / 12.0); n = int(sr * dur)
        D = sr / f - 0.5; L = int(np.floor(D - 0.5)); frac = D - L; eta = (1 - frac) / (1 + frac)
        t60 = t60 if t60 is not None else float(np.clip(4.0 * (110.0 / f) ** 0.35, 0.8, 6.0)); g = 10 ** (-3.0 * D / (t60 * sr))
        w = self.rng.uniform(-1, 1, L + 2); k = max(1, int(round(pluck_pos * D))); ex = w.copy(); ex[k:] -= w[:-k]
        ex = signal.lfilter(*signal.butter(1, min(0.45 * sr, 600 + 7400 * pick_lowpass * (0.5 + 0.5 * dynamics)) / (sr / 2)), ex)
        loop = np.convolve([0.5, 0.5], [eta, 1.0]) * g
        den = np.zeros(L + len(loop)); den[:2] = [1.0, eta]; den[L:L + len(loop)] -= loop
        x = np.zeros(n); x[:len(ex)] = ex[:n]; y = signal.lfilter([1.0, eta], den, x)
        tail = min(int(0.02 * sr), n); y[-tail:] *= np.linspace(1, 0, tail)
        return (y / (np.max(np.abs(y)) + 1e-12) * dynamics).astype(np.float64)

def render_talkbox_aura(notes, fs=48000, tail=0.8, glide=0.04, seed=0, vowels=None):
    n = int(fs * (max(x.start + x.dur for x in notes) + tail)); src = np.zeros(n); curve = np.zeros(n); S = TunedWaveguideString(fs, seed)
    for nt in sorted(notes, key=lambda z: z.start):
        a = int(nt.start * fs); p = S.render(440 * 2 ** ((nt.midi - 69) / 12), nt.dur + tail, 0, 0.3, 0.25 + 0.7 * nt.vel / 127)
        src[a:a + len(p)] += p[:n - a]; curve[a:] = (round(nt.midi) % 12) / 12.0 if vowels is None else vowels[id(nt)]
    curve = signal.lfilter([1 - np.exp(-1 / (glide * fs))], [1, -np.exp(-1 / (glide * fs))], curve)
    y = M.Tract().process(src, curve); return y / (np.max(np.abs(y)) + 1e-12) * 0.7
