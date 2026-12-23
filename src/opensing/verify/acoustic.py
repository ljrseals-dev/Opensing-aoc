# MIT License - Copyright (c) 2026 Lewis James Seals Jr. (ljrseals-dev)
"""Per-harmonic shape check. Use on DRY held notes, without vibrato."""
import numpy as np
from ..voices.physical import area_for, glottal_source, response


def harmonic_tract_check(audio, sr, vowel, f0_hz, max_harmonics=10, limit_db=2.0):
    a = np.asarray(audio, float).reshape(-1)
    s, e = int(0.1 * sr), len(a) - int(0.06 * sr)
    if e - s < sr // 4:
        return {"median_db": None, "worst_db": None, "pass": False}
    src = glottal_source(np.full(len(a), f0_hz), sr)
    win, t = np.hanning(e - s), np.arange(s, e) / sr
    f = f0_hz * np.arange(1, max_harmonics + 1)
    f = f[f < min(8000, sr / 2)]
    probe = np.exp(-2j * np.pi * np.outer(f, t)) * win
    x, y = np.abs(probe @ src[s:e]), np.abs(probe @ a[s:e])
    keep = x > x.max() * 0.03          # skip source nulls
    err = 20 * np.log10((y[keep] + 1e-12) / x[keep] / np.abs(response(area_for(vowel), f[keep], sr)))
    err = np.abs(err - np.median(err))
    return {"median_db": float(np.median(err)), "worst_db": float(err.max()),
            "pass": bool(err.max() <= limit_db)}
