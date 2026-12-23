# MIT License - Copyright (c) 2026 Lewis James Seals Jr. (ljrseals-dev)
import numpy as np
import pytest
from opensing.audio.post import mix_stems
from opensing.verify.acoustic import harmonic_tract_check
from opensing.voices.physical import ORDER, VOWELS, PhysicalVoice, area_for, formants


@pytest.mark.parametrize("v", ORDER)
def test_formants(v):
    assert np.allclose(formants(area_for(v))[:2], VOWELS[v][:2], rtol=0.05)


@pytest.mark.parametrize("v", ORDER)
def test_shape(v):
    y = PhysicalVoice().render_note(220.0, 0.6, v)
    assert harmonic_tract_check(y, 48000, v, 220.0)["pass"]


def test_wrong_vowel_fails():
    y = PhysicalVoice().render_note(220.0, 0.6, "ah")
    assert not harmonic_tract_check(y, 48000, "ee", 220.0)["pass"]


def test_mix():
    t = np.arange(4800) / 48000
    m = mix_stems({"a": np.sin(2764 * t), "b": np.sin(2073 * t)}, 48000, rev_mix=0.2)
    assert np.isfinite(m).all() and np.abs(m).max() <= 0.981
