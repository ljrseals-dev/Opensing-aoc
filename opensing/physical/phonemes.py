# MIT License - Copyright (c) 2026 Lewis James Seals Jr. (ljrseals-dev)
"""Lyric -> ARPAbet phonemes -> sound. English and Japanese kana."""
import unicodedata
from functools import lru_cache

import numpy as np

from .phoneme_roll import VOWELS as ARPA_VOWELS, guess_pron, load_lexicon
from .voice import SR, VOWELS, Tract, area_for, glottal_source

# F1, F2, F3 targets. Consonant rows marked (heka) come from generate_heka_samples.py.
VOWELS.update({
    "IY": (270, 2290, 3010), "IH": (390, 1990, 2550), "EH": (530, 1840, 2480),
    "AE": (660, 1720, 2410), "AH": (640, 1190, 2390), "AA": (730, 1090, 2440),
    "AO": (570, 840, 2410), "UH": (440, 1020, 2240), "UW": (300, 870, 2240),
    "ER": (490, 1350, 1690),
    "M": (280, 900, 2200),     # (heka) also N, NG
    "Y": (300, 2000, 2900),    # (heka)
    "L": (360, 1300, 2700), "W": (300, 700, 2200),
})
GLIDES = {"AY": ("AA", "IH"), "AW": ("AA", "UH"), "EY": ("EH", "IH"),
          "OW": ("AO", "UH"), "OY": ("AO", "IH")}
SONORANT = {"M": ("M", 0.35), "N": ("M", 0.3), "NG": ("M", 0.3), "L": ("L", 0.6),
            "R": ("ER", 0.6), "W": ("W", 0.6), "Y": ("Y", 0.6)}
# noise band (Hz), level relative to the vowel, voiced
NOISE = {"F": (1500, 8000, .12, 0), "V": (1500, 8000, .08, 1), "TH": (1400, 7000, .1, 0),
         "DH": (1400, 6000, .06, 1), "S": (4200, 9000, .3, 0), "Z": (4200, 9000, .2, 1),
         "SH": (2200, 6000, .3, 0), "ZH": (2200, 6000, .2, 1), "HH": (500, 4000, .15, 0)}
STOPS = {"P": (500, 1500, .2, 0), "B": (400, 1200, .15, 1), "T": (3000, 8000, .3, 0),
         "D": (2500, 6000, .2, 1), "K": (1500, 3500, .3, 0), "G": (1200, 3000, .2, 1),
         "CH": (2200, 6000, .35, 0), "JH": (2200, 6000, .25, 1)}


@lru_cache(maxsize=1)
def _lexicon():
    lex = load_lexicon()
    try:
        import cmudict                        # installed by OpenSing (GPL-3.0+)
    except ImportError:
        return lex, {}
    return lex, cmudict.dict()


# sung syllables that spelling rules get wrong
SUNG = {"ah": ["AA"], "eh": ["EH"], "ee": ["IY"], "oh": ["OW"], "oo": ["UW"], "ooh": ["UW"],
        "la": ["L", "AA"], "na": ["N", "AA"], "da": ["D", "AA"]}


def _english(word):
    lex, cmu = _lexicon()
    key = "".join(c for c in word.lower() if c.isalpha() or c == "'")
    if key in SUNG:
        return SUNG[key]
    if key in cmu:
        return [p.rstrip("012") for p in cmu[key][0]]
    return [p for p, _ in (lex.get(key) or guess_pron(key))]


ROMAJI_V = {"A": "AA", "I": "IY", "U": "UW", "E": "EH", "O": "AO"}
ONSETS = {"": [], "K": ["K"], "S": ["S"], "SH": ["SH"], "T": ["T"], "CH": ["CH"],
          "TS": ["T", "S"], "N": ["N"], "H": ["HH"], "F": ["F"], "M": ["M"], "Y": ["Y"],
          "R": ["R"], "W": ["W"], "G": ["G"], "Z": ["Z"], "J": ["JH"], "D": ["D"],
          "B": ["B"], "P": ["P"], "V": ["V"]}
SPECIAL = {"SI": ["SH", "IY"], "TI": ["CH", "IY"], "TU": ["T", "S", "UW"],
           "HU": ["F", "UW"], "ZI": ["JH", "IY"], "DI": ["JH", "IY"]}


def _japanese(text, previous):
    out = []
    for ch in unicodedata.normalize("NFKC", text):
        name = unicodedata.name(ch, "")
        if ch == "ー":
            vowels = [p for p in out if p in ARPA_VOWELS]
            out.append(vowels[-1] if vowels else previous)
            continue
        if not name.startswith(("HIRAGANA LETTER ", "KATAKANA LETTER ")):
            continue
        rom = name.split()[-1]
        if "SMALL" in name:
            if rom == "TU":                   # っ: held closure
                continue
            if out and out[-1] in ARPA_VOWELS:
                out.pop()
                if rom.startswith("Y") and out and out[-1] not in ("SH", "CH", "JH"):
                    out.append("Y")
            out.append(ROMAJI_V[rom[-1]])
        elif rom == "N":
            out.append("N")
        elif rom in SPECIAL:
            out += SPECIAL[rom]
        else:
            out += ONSETS.get(rom[:-1], []) + [ROMAJI_V[rom[-1]]]
    return out


def phonemes(lyric, lang="en", previous="AA"):
    if lang == "ja":
        return _japanese(lyric, previous)
    return [p for word in lyric.split() for p in _english(word)]


def _noise(n, lo, hi, rng, sr):
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / sr)
    spec[(f < lo) | (f > hi)] = 0
    y = np.fft.irfft(spec, n)
    return y / (np.sqrt(np.mean(y ** 2)) or 1.0)


def sing(phones, f0, sr=SR):
    """phones: ARPAbet list; f0: per-sample Hz. Consonants sit inside the note."""
    n = len(f0)
    if not phones or not n:
        return np.zeros(n, np.float32)
    nv = sum(p in ARPA_VOWELS for p in phones)
    dur = {i: int((0.07 if p in SONORANT else 0.08 if p in NOISE else 0.06) * sr)
           for i, p in enumerate(phones) if p not in ARPA_VOWELS}
    cons = sum(dur.values())
    scale = min(1.0, (0.5 if nv else 1.0) * n / cons) if cons else 1.0
    dur = {i: int(d * scale) for i, d in dur.items()}
    vlen = (n - sum(dur.values())) // max(nv, 1)

    keys, voicing, events, t, last = [], np.zeros(n), [], 0, None
    for i, p in enumerate(phones):
        d = dur.get(i, vlen)
        if i == len(phones) - 1:
            d = n - t
        if p in ARPA_VOWELS:
            a, b = GLIDES.get(p, (p, p))
            keys += [(t + 0.15 * d, a), (t + 0.65 * d, a), (t + 0.9 * d, b)]
            voicing[t:t + d] = 1.0
            last = b
        elif p in SONORANT:
            shape, level = SONORANT[p]
            keys.append((t + 0.5 * d, shape))
            voicing[t:t + d] = level
        else:
            events.append((t, d, p))
        t += d
    keys = keys or [(0, last or "AA")]
    times = np.array([k[0] for k in keys])
    areas = np.array([np.log(area_for(k[1])) for k in keys])

    def area_at(i):
        j = int(np.searchsorted(times, i))
        lo, hi = max(j - 1, 0), min(j, len(times) - 1)
        w = 0.0 if lo == hi else (i - times[lo]) / (times[hi] - times[lo])
        return np.exp((1 - w) * areas[lo] + w * areas[hi])

    ramp = np.ones(int(0.008 * sr)) / int(0.008 * sr)
    voicing = np.convolve(voicing, ramp, mode="same")[:n]
    y = Tract(sr).run(glottal_source(f0, sr) * voicing, area_at).astype(float)
    loud = np.sqrt(np.mean(y[voicing > 0.9] ** 2)) if np.any(voicing > 0.9) else 0.2
    rng = np.random.default_rng(len(phones))
    for start, d, p in events:
        if d < 16:
            continue
        lo, hi, level, voiced = NOISE.get(p) or STOPS[p]
        if p in STOPS:                        # silence, then a burst
            burst = max(d // (2 if p not in ("CH", "JH") else 1) - 1, 8)
            start, d = start + d - burst, burst
            env = np.exp(-4 * np.arange(d) / d)
        else:
            env = np.sin(np.pi * (np.arange(d) + 0.5) / d) ** 0.5
        y[start:start + d] += _noise(d, lo, hi, rng, sr) * env * level * loud
        if voiced:
            hum = np.sin(2 * np.pi * np.cumsum(f0[start:start + d]) / sr)
            y[start:start + d] += hum * env * 0.25 * loud
    return y.astype(np.float32)
