# MIT License - Copyright (c) 2026 Lewis James Seals Jr. (ljrseals-dev)
"""python -m opensing.physical song.oscore --out out   (assumes 4 beats per bar)"""
import argparse
import json
import re
import unicodedata
import wave
from pathlib import Path

import numpy as np

from .post import mix_stems
from .voice import SR, PhysicalVoice

KANA = ("あかさたなはまやらわがざだばぱゃぁ", "えけせてねへめれげぜでべぺぇ",
        "いきしちにひみりぎじぢびぴぃ", "おこそとのほもよろをごぞどぼぽょぉ",
        "うくすつぬふむゆるぐずづぶぷゅぅ")   # in ah, eh, ee, oh, oo order
VOWEL = ("ah", "eh", "ee", "oh", "oo")


def vowel_of(lyric, lang, previous="ah"):
    if lang != "ja":
        return lyric
    for ch in reversed(unicodedata.normalize("NFKC", lyric)):
        if "ァ" <= ch <= "ヶ":
            ch = chr(ord(ch) - 0x60)          # katakana to hiragana
        for i, group in enumerate(KANA):
            if ch in group:
                return VOWEL[i]
    return previous                            # ん, っ, ー


def midi(name):
    m = re.fullmatch(r"([A-G])([#b]?)(-?\d)", name)
    if not m:
        raise ValueError(f"bad pitch: {name}")
    step = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}[m[1]]
    return step + {"#": 1, "b": -1, "": 0}[m[2]] + 12 * (int(m[3]) + 1)


def load(path):
    text = Path(path).read_text(encoding="utf-8")
    if text.lstrip().startswith("{"):
        return json.loads(text)
    import yaml
    return yaml.safe_load(text)


def render(score, sr=SR):
    beat = 60.0 / score["bpm"]
    voice, stems = PhysicalVoice(sr), {}
    for track in score["tracks"]:
        notes, previous = [], "ah"
        for phrase in track["phrases"]:
            for start, length, pitch, lyric, *opts in phrase["notes"]:
                previous = vowel_of(lyric, phrase.get("lang", "en"), previous)
                t = ((phrase["bar"] - 1) * 4 + start) * beat
                vib = opts[0].get("vibrato", 0.0) if opts else 0.0
                f0 = 440.0 * 2 ** ((midi(pitch) - 69) / 12)
                notes.append((int(round(t * sr)),
                              voice.render_note(f0, length * beat, previous, vib)))
        buf = np.zeros(max((s + len(y) for s, y in notes), default=1))
        for s, y in notes:
            buf[s:s + len(y)] += y
        stems[track["name"]] = buf
    return stems


def write_wav(path, x, sr):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())


def main():
    ap = argparse.ArgumentParser(prog="python -m opensing.physical")
    ap.add_argument("score")
    ap.add_argument("--out", default="out")
    args = ap.parse_args()
    stems = render(load(args.score))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    peak = max(np.abs(x).max() for x in stems.values()) or 1.0
    for name, x in stems.items():
        write_wav(out / f"{Path(name).name}.wav", x * 0.9 / peak, SR)
    write_wav(out / "mix.wav", mix_stems(stems, SR, rev_mix=0.15), SR)


if __name__ == "__main__":
    main()
