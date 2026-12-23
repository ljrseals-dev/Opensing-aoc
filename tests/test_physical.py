# MIT License - Copyright (c) 2026 Lewis James Seals Jr. (ljrseals-dev)
import numpy as np

from opensing.physical import PhysicalVoice, harmonic_tract_check
from opensing.physical.phonemes import VOWELS, phonemes, sing
from opensing.physical.voice import area_for, formants


def test_map():
    assert phonemes("night") == ["N", "AY", "T"]
    assert phonemes("mid") == ["M", "IH", "D"]
    assert phonemes("ひ", "ja") == ["HH", "IY"]
    assert phonemes("び", "ja") == ["B", "IY"]
    assert phonemes("け", "ja") == ["K", "EH"]
    assert phonemes("きゃ", "ja") == ["K", "Y", "AA"]
    assert phonemes("し", "ja") == ["SH", "IY"]


def test_formant_targets():
    for name, target in VOWELS.items():
        got = formants(area_for(name))[:2]
        assert np.allclose(got, target[:2], rtol=0.08), (name, got, target[:2])


def test_vowel_shape():
    y = PhysicalVoice().render_note(220.0, 0.6, "ah")
    assert harmonic_tract_check(y, 48000, "AA", 220.0)["pass"]


def test_render_is_finite_and_full_length():
    for word in ("night", "straight", "a", "sh"):
        y = sing(phonemes(word), np.full(9600, 440.0))
        assert len(y) == 9600 and np.isfinite(y).all() and np.abs(y).max() > 0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
