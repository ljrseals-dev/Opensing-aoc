# MIT License - Copyright (c) 2026 Lewis James Seals Jr. (ljrseals-dev)
"""python -m opensing.physical song.oscore --out out   (assumes 4 beats per bar)"""
import argparse
from pathlib import Path

import numpy as np

from .post import mix_stems
from .render import load, render, write_wav
from .voice import SR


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
