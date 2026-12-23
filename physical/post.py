# MIT License - Copyright (c) 2026 Lewis James Seals Jr. (ljrseals-dev)
import numpy as np


def peak_eq(x, sr, f0, gain_db, q=1.0):
    A, w = 10 ** (gain_db / 40), 2 * np.pi * f0 / sr
    al = np.sin(w) / (2 * q)
    a0 = 1 + al / A
    b0, b1, b2 = (1 + al * A) / a0, -2 * np.cos(w) / a0, (1 - al * A) / a0
    a1, a2 = b1, (1 - al / A) / a0
    y, x1, x2, y1, y2 = np.empty(len(x)), 0.0, 0.0, 0.0, 0.0
    for n, xn in enumerate(x):
        yn = b0 * xn + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
        x2, x1, y2, y1, y[n] = x1, xn, y1, yn, yn
    return y


def compressor(x, sr, thresh_db=-18.0, ratio=4.0, attack_ms=5.0, release_ms=80.0):
    up, down = np.exp(-1000 / (attack_ms * sr)), np.exp(-1000 / (release_ms * sr))
    env, g = np.empty(len(x)), 0.0
    for n, v in enumerate(np.abs(x)):
        c = up if v > g else down
        g = c * g + (1 - c) * v
        env[n] = g
    over = np.maximum(20 * np.log10(env + 1e-9) - thresh_db, 0)
    return x * 10 ** (-over * (1 - 1 / ratio) / 20)


def reverb(x, sr, decay_s=1.2, mix=0.15):
    n = int(decay_s * sr)
    ir = np.random.default_rng(0).standard_normal(n) * np.exp(-6.9 * np.arange(n) / n)
    ir /= np.sqrt(np.sum(ir ** 2))
    size = 1 << (len(x) + n).bit_length()
    wet = np.fft.irfft(np.fft.rfft(x, size) * np.fft.rfft(ir, size), size)[:len(x)]
    return (1 - mix) * x + mix * wet


def mix_stems(stems, sr, eq_bands=(), comp=True, rev_mix=0.0):
    out = np.zeros(max(map(len, stems.values())))
    for x in stems.values():
        y = np.asarray(x, float)
        for band in eq_bands:
            y = peak_eq(y, sr, *band)
        if comp:
            y = compressor(y, sr)
        if rev_mix:
            y = reverb(y, sr, mix=rev_mix)
        out[:len(y)] += y
    return (out * 0.98 / (np.abs(out).max() or 1.0)).astype(np.float32)
