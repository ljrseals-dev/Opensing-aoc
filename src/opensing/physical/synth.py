# MIT License - Copyright (c) 2026 Lewis James Seals Jr. (ljrseals-dev)
"""The "physical" backend: waveguide vocal tract, no AI models."""
from __future__ import annotations

import numpy as np

from ..expression import generate_note_f0_curve
from ..g2p import lyric_to_phonemes
from .voice import SR, VOWELS, Tract, area_for, glottal_source

ARPA_VOWELS = {"IY", "IH", "EH", "AE", "AH", "AA", "AO", "UH", "UW", "ER",
               "AW", "AY", "EY", "OW", "OY"}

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


# OpenSing's Japanese tokens -> the sounds above
JA = {"a": ["AA"], "i": ["IY"], "u": ["UW"], "e": ["EH"], "o": ["AO"], "N": ["N"],
      "k": ["K"], "s": ["S"], "sh": ["SH"], "t": ["T"], "ch": ["CH"], "ts": ["T", "S"],
      "n": ["N"], "h": ["HH"], "f": ["F"], "m": ["M"], "y": ["Y"], "r": ["R"], "w": ["W"],
      "g": ["G"], "z": ["Z"], "j": ["JH"], "d": ["D"], "b": ["B"], "p": ["P"], "v": ["V"],
      "cl": ["cl"]}
KNOWN = ARPA_VOWELS | set(SONORANT) | set(NOISE) | set(STOPS)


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
    scale = min(1.0, (0.8 if nv else 1.0) * n / cons) if cons else 1.0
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


def _note_phones(note, previous, g2p_dicts):
    """-> (consonants before the first vowel, the rest, vowel to carry forward)."""
    raw = lyric_to_phonemes(note.lyric, lang=note.lang, override=note.phonemes or None,
                            custom_dict=(g2p_dicts or {}).get(note.lang))
    if not raw:                                          # "-" holds the previous vowel
        return [], [previous], previous
    phones = []
    for token in raw:
        if note.lang == "ja" and token in JA:
            phones += JA[token]
        else:
            phones.append(token.rstrip("012").upper())
    phones = [p for p in phones if p in KNOWN]           # っ, SP, AP become silence
    first = next((i for i, p in enumerate(phones) if p in ARPA_VOWELS), 0)
    vowels = [p for p in phones if p in ARPA_VOWELS]
    last = GLIDES.get(vowels[-1], (None, vowels[-1]))[1] if vowels else previous
    return phones[:first], phones[first:], last


def _length(phones, sr):
    """Seconds-based consonant lengths, matching sing()."""
    return sum(int((0.07 if p in SONORANT else 0.08 if p in NOISE else 0.06) * sr)
               for p in phones)


def _layout(notes, bpm, sr, g2p_dicts, preroll_sec):
    """Yields (index, note, onset, body, start, stop, before) in samples, for sung notes."""
    lead, beat = round(preroll_sec * sr), 60.0 / bpm
    parts, previous = [], "AA"
    for note in notes:
        onset, body, previous = _note_phones(note, previous, g2p_dicts)
        parts.append((onset, body))
    for i, (note, (onset, body)) in enumerate(zip(notes, parts)):
        if not onset and not body:
            continue
        start = lead + round(note.start_beat * beat * sr)
        stop = start + round(note.duration * beat * sr)
        if i + 1 < len(notes):                           # make room for the next consonants
            following = lead + round(notes[i + 1].start_beat * beat * sr)
            stop = min(stop, following - _length(parts[i + 1][0], sr))
        stop = max(stop, start + round(0.05 * sr))
        yield i, note, onset, body, start, stop, min(_length(onset, sr), start)


def vowel_times(notes, bpm, g2p_dicts=None, sr=SR, preroll_sec=1.0):
    """{id(note): (start_sec, end_sec)} of each note's first vowel, for verify."""
    out = {}
    for _, note, onset, body, start, stop, before in _layout(notes, bpm, sr, g2p_dicts, preroll_sec):
        phones = onset + body
        nv = sum(p in ARPA_VOWELS for p in phones)
        if not nv:
            continue
        n, cons = stop - start + before, _length([p for p in phones if p not in ARPA_VOWELS], sr)
        scale = min(1.0, 0.8 * n / cons) if cons else 1.0
        first = start - before + int(_length(onset, sr) * scale)
        out[id(note)] = (first / sr, (first + (n - cons * scale) / nv) / sr)
    return out


def synth_track_physical(notes, bpm, sr, defaults, g2p_dicts=None,
                         detune_cents=0.0, transpose=0, preroll_sec=1.0):
    """One mono stem, starting preroll_sec before beat 0.

    A note's beat is where its vowel starts: its first consonants are sung just before.
    """
    lead = round(preroll_sec * sr)
    if not notes:
        return np.zeros(lead + sr, dtype=np.float32)
    end = max(n.start_beat + n.duration for n in notes) * 60.0 / bpm
    out = np.zeros(lead + round((end + 0.45) * sr))
    for i, note, onset, body, start, stop, before in _layout(notes, bpm, sr, g2p_dicts, preroll_sec):
        n_body = stop - start
        frames = max(2, int(np.ceil(n_body / sr / 0.005)))
        curve = generate_note_f0_curve(
            note, notes[i - 1] if i else None, notes[i + 1] if i + 1 < len(notes) else None,
            frames, 0.005, defaults, detune_cents=detune_cents, transpose=transpose)
        f0 = np.interp(np.linspace(0, frames - 1, n_body), np.arange(frames), curve)
        f0 = np.concatenate([np.full(before, f0[0]), f0])
        y = sing(onset + body, f0, sr).astype(float)
        fade_in, fade_out = min(int(0.005 * sr), len(y) // 2), min(int(0.02 * sr), len(y) // 2)
        y[:fade_in] *= np.linspace(0, 1, fade_in)
        y[len(y) - fade_out:] *= np.linspace(1, 0, fade_out)
        level = 0.45 if note.mode == "soft" else 0.65
        y *= level / (np.abs(y).max() + 1e-9) * 10 ** (note.gain_db / 20)
        a = start - before
        y = y[:len(out) - a]
        out[a:a + len(y)] += y
    peak = np.abs(out).max()
    if peak > 0.92:
        out *= 0.89 / peak
    return out.astype(np.float32)
