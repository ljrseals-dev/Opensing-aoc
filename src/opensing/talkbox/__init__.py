# MIT License - Copyright (c) 2026 Lewis James Seals Jr.
"""The "talkbox" backend: plucked string through the talk-box mouth."""
from types import SimpleNamespace

import numpy as np

from ..g2p import lyric_to_phonemes
from .adapter import render_talkbox_aura

# vowel knob: ah=0, eh=0.25, ee=0.5, oh=0.75, oo=1
KNOB = {"a": 0, "AA": 0, "AE": 0.15, "AH": 0, "AY": 0, "AW": 0, "e": 0.25, "EH": 0.25,
        "EY": 0.25, "ER": 0.25, "i": 0.5, "IH": 0.5, "IY": 0.5, "o": 0.75, "AO": 0.75,
        "OW": 0.75, "OY": 0.75, "u": 1.0, "UH": 1.0, "UW": 1.0}


def synth_track_talkbox(notes, bpm, sr, profile, g2p_dicts=None, detune_cents=0.0,
                        transpose=0, seed=0, preroll_sec=1.0):
    """profile["vowels"]: "pitch" (the adapter's own behaviour, default) or "lyrics"."""
    if not notes:
        return np.zeros(round((preroll_sec + 1) * sr), dtype=np.float32)
    beat = 60.0 / bpm
    played, vowels, knob = [], {}, 0.0
    for n in notes:
        velocity = float(np.clip((70 if n.mode == "soft" else 100) * 10 ** (n.gain_db / 20), 1, 127))
        p = SimpleNamespace(start=preroll_sec + n.start_beat * beat, dur=n.duration * beat,
                            midi=n.midi + transpose + detune_cents / 100, vel=velocity)
        phones = lyric_to_phonemes(n.lyric, lang=n.lang, override=n.phonemes or None,
                                   custom_dict=(g2p_dicts or {}).get(n.lang))
        knob = next((KNOB[x] for x in phones if x in KNOB), knob)
        played.append(p)
        vowels[id(p)] = knob
    follow = vowels if profile.get("vowels") == "lyrics" else None
    return render_talkbox_aura(played, sr, seed=seed, vowels=follow).astype(np.float32)
