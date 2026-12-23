# MIT License - Copyright (c) 2026 Lewis James Seals Jr. (ljrseals-dev)
"""48-section Kelly-Lochbaum tract (run at 2x sr, about 17.5 cm) and glottal source."""
from functools import lru_cache
import numpy as np

SR, N, RG, RL = 48000, 48, 0.75, -0.90
ORDER = ("ah", "eh", "ee", "oh", "oo")
# Peterson-Barney male F1, F2, F3 (Hz)
VOWELS = {"ah": (730, 1090, 2440), "eh": (530, 1840, 2480), "ee": (270, 2290, 3010),
          "oh": (570, 840, 2410), "oo": (300, 870, 2240)}


def reflections(area):
    return (area[:-1] - area[1:]) / (area[:-1] + area[1:])


def response(area, freqs, sr=SR):
    """Exact glottis-to-lips transfer function of the waveguide."""
    z = np.exp(-2j * np.pi * np.asarray(freqs) / (2 * sr))
    f, b = np.ones_like(z), RL * np.ones_like(z)
    r = reflections(area)
    for i in range(N - 2, -1, -1):
        f, b = f / z, b * z          # to left end of section i+1
        f_prev = (f + r[i] * b) / (1 + r[i])
        f, b = f_prev, r[i] * f_prev + (1 - r[i]) * b
    f, b = f / z, b * z
    return (1 + RL) * (1 + RG) / 2 / (f - RG * b)


def formants(area, count=3):
    fr = np.arange(100.0, 4500.0, 2.0)
    m = np.abs(response(area, fr))
    i = np.flatnonzero((m[1:-1] > m[:-2]) & (m[1:-1] >= m[2:])) + 1
    a, b, c = m[i - 1], m[i], m[i + 1]
    peaks = fr[i] + (a - c) / (a - 2 * b + c)
    return np.pad(peaks, (0, count), constant_values=6000.0)[:count]


@lru_cache(maxsize=None)
def area_for(vowel):
    """Fit a smooth area function (Levenberg-Marquardt) to the vowel's formants."""
    target = np.array(VOWELS[vowel], float)
    x = (np.arange(N) + 0.5) / N
    basis = np.array([np.cos(np.pi * k * x) for k in range(1, 9)])
    area = lambda c: np.exp(np.clip(c @ basis, -3, 3))
    weight = np.array([3.0, 3.0, 1.0])
    res = lambda c: np.r_[weight * np.log(formants(area(c)) / target), 0.01 * c]
    best, best_cost = None, np.inf
    rng = np.random.default_rng(0)
    for trial in range(8):
        c = rng.normal(0, 0.5, 8) if trial else np.zeros(8)
        lam, e = 1e-2, res(c)
        for _ in range(40):
            J = np.array([(res(c + 0.02 * d) - e) / 0.02 for d in np.eye(8)]).T
            step = np.linalg.solve(J.T @ J + lam * np.eye(8), -J.T @ e)
            e2 = res(c + step)
            if e2 @ e2 < e @ e:
                c, e, lam = c + step, e2, lam / 3
            else:
                lam *= 5
        if e @ e < best_cost:
            best, best_cost = area(c), e @ e
        if np.all(np.abs(formants(best)[:2] / target[:2] - 1) < 0.03):
            break
    best.setflags(write=False)
    return best


def _lowpass():
    n = np.arange(-63, 64)
    h = 0.5 * np.sinc(0.5 * n) * np.kaiser(127, 8.0)
    return h / h.sum()


class Tract:
    def __init__(self, sr=SR):
        self.sr = sr

    def process(self, src, vowel_curve):
        """vowel_curve: (len(src),) positions 0..4 in ORDER."""
        src = np.asarray(src, float).reshape(-1)
        pos = np.clip(np.asarray(vowel_curve, float), 0, 4)
        if pos.shape != src.shape:
            raise ValueError("vowel_curve must match src length")
        if not len(src):
            return np.zeros(0, np.float32)
        h = _lowpass()
        up = np.zeros(2 * len(src))
        up[::2] = 2 * src
        up = np.convolve(up, h)[63:63 + len(up)]
        anchors = {i: np.log(area_for(ORDER[i])) for i in
                   set(np.floor(pos).astype(int)) | set(np.ceil(pos).astype(int))}
        F, B, out = np.zeros(N), np.zeros(N), np.empty_like(up)
        g, last = (1 + RG) / 2, None
        for n, x in enumerate(up):
            if n % 128 == 0:
                p = pos[n // 2]
                if p != last:
                    lo, hi = int(np.floor(p)), int(np.ceil(p))
                    w, last = p - lo, p
                    r = reflections(np.exp((1 - w) * anchors[lo] + w * anchors[hi]))
            out[n] = (1 + RL) * F[-1]
            fl, br = F[:-1], B[1:]
            d = r * (fl - br)
            nF, nB = np.empty(N), np.empty(N)
            nF[0] = g * x + RG * B[0]
            nF[1:] = fl + d
            nB[:-1] = br + d
            nB[-1] = RL * F[-1]
            F, B = nF, nB
        return np.convolve(out, h)[63:63 + len(out):2].astype(np.float32)


def glottal_source(f0, sr=SR):
    """Derivative of a Rosenberg pulse. Not band-limited."""
    p = np.mod(np.cumsum(f0) / sr, 1.0)
    g = np.zeros_like(p)
    o, c = p < 0.4, (p >= 0.4) & (p < 0.56)
    g[o] = 0.5 * (1 - np.cos(np.pi * p[o] / 0.4))
    g[c] = np.cos(np.pi * (p[c] - 0.4) / 0.32)
    return np.diff(g, prepend=0.0)


def vowel_index(lyric):
    """Placeholder until the real phoneme map is wired in."""
    s = lyric.lower().strip()
    for key, i in (("ee", 2), ("oo", 4), ("ah", 0), ("eh", 1), ("oh", 3),
                   ("あ", 0), ("え", 1), ("い", 2), ("お", 3), ("う", 4)):
        if key in s:
            return i
    return next(({"a": 0, "e": 1, "i": 2, "o": 3, "u": 4}[ch] for ch in s if ch in "aeiou"), 0)


class PhysicalVoice:
    def __init__(self, sr=SR):
        self.sr, self.tract = sr, Tract(sr)

    def render_note(self, f0_hz, length_s, lyric="ah", vibrato=0.0):
        n = int(length_s * self.sr)
        t = np.arange(n) / self.sr
        f0 = f0_hz * (1 + 0.012 * vibrato * np.sin(2 * np.pi * 5.5 * t))
        y = self.tract.process(glottal_source(f0, self.sr), np.full(n, vowel_index(lyric)))
        a, r = min(int(0.02 * self.sr), n // 2), min(int(0.05 * self.sr), n // 2)
        y[:a] *= np.linspace(0, 1, a)
        y[n - r:] *= np.linspace(1, 0, r)
        return y
