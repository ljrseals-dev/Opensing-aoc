from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from . import PREROLL_SEC
from .physical import vowel_times
from .render import load_score
from .schema import NoteEvent, hz_to_midi, note_name_to_midi
from .timeline import is_vowel, plan_timeline


def _estimate_f0_autocorr(segment: np.ndarray, sr: int, fmin: float = 110.0, fmax: float = 1100.0) -> float | None:
    """Fast, zero-dependency autocorrelation F0 estimator for note-center pitch QA."""
    if len(segment) < 256:
        return None
    x = segment.astype(np.float64)
    x = x - np.mean(x)
    energy = float(np.dot(x, x))
    if energy < 1e-7:
        return None
    n = len(x)
    fft_n = 1 << (2 * n - 1).bit_length()
    spec = np.fft.rfft(x, n=fft_n)
    acf = np.fft.irfft(spec * np.conj(spec), n=fft_n)[:n]
    acf /= acf[0] + 1e-12

    min_lag = max(1, int(sr / fmax))
    max_lag = min(n - 1, int(sr / fmin))
    if max_lag <= min_lag:
        return None
    region = acf[min_lag:max_lag]
    peak_idx = int(np.argmax(region))
    if region[peak_idx] < 0.35:
        return None
    lag = min_lag + peak_idx
    # Parabolic interpolation around peak
    if 0 < lag < len(acf) - 1:
        y0, y1, y2 = acf[lag - 1], acf[lag], acf[lag + 1]
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            lag = lag + 0.5 * (y0 - y2) / denom
    return float(sr / lag)


def _vowel_times(notes: list[NoteEvent], bpm: float, voicebank: Path | str) -> dict[int, tuple[float, float]]:
    """When each note's vowel is held (seconds), for voices whose bank describes their articulation.

    Such a voice sings the next note's consonants at the end of this one and glides through them, so the
    middle of a short written note can already be on its way to the next pitch.
    """
    with zipfile.ZipFile(voicebank, "r") as zf:
        voice = json.loads(zf.read("voice.json"))
        physical = voice.get("backend") == "physical"
        if not physical and "articulation" not in voice:
            return {}
        g2p = {Path(n).stem.lower(): json.loads(zf.read(n)) for n in zf.namelist() if n.startswith("g2p/")}
    if physical:
        return vowel_times(notes, bpm, g2p, voice.get("sampleRate", 48000), PREROLL_SEC)
    frame_sec = voice["hopSize"] / voice["sampleRate"]
    line = plan_timeline(notes, bpm, frame_sec, voice["articulation"], PREROLL_SEC, g2p_dicts=g2p)
    out = {}
    for note, a, b in line.spans:
        vowels = [(max(s, a), min(e, b)) for p, s, e in line.phonemes if is_vowel(p) and s < b and e > a]
        if vowels:
            s, e = max(vowels, key=lambda v: v[1] - v[0])
            out[id(note)] = (s * frame_sec, e * frame_sec)
    return out


def verify_render(
    score_path: Path | str,
    wav_path: Path | str,
    track_name: str = "lead",
    voicebank_path: Path | str | None = None,
    pitch_tol_cents: float = 45.0,
) -> dict[str, Any]:
    """Closed-loop QA report for an AI agent: pitch accuracy, range, silence, loudness, peak."""
    score = load_score(score_path)
    tracks = [t for t in score.tracks if t.name == track_name]
    if not tracks:
        raise ValueError(f"Track {track_name!r} not found in {score_path}")
    track = tracks[0]

    data, sr = sf.read(wav_path, always_2d=True)
    mono = data.mean(axis=1)
    peak = float(np.max(np.abs(mono)))
    peak_dbfs = float(20.0 * np.log10(max(peak, 1e-12)))
    rms = float(np.sqrt(np.mean(mono ** 2)))
    rms_dbfs = float(20.0 * np.log10(max(rms, 1e-12)))

    range_min_midi = None
    range_max_midi = None
    vowel_times: dict[int, tuple[float, float]] = {}
    if voicebank_path and Path(voicebank_path).is_file():
        vowel_times = _vowel_times(track.notes, score.bpm, voicebank_path)
        with zipfile.ZipFile(voicebank_path, "r") as zf:
            manifest = json.loads(zf.read("opensing.json").decode("utf-8"))
        rng = manifest.get("range")
        if isinstance(rng, list) and len(rng) == 2:
            range_min_midi = note_name_to_midi(rng[0])
            range_max_midi = note_name_to_midi(rng[1])

    sec_per_beat = 60.0 / score.bpm
    note_reports: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []

    for i, note in enumerate(track.notes):
        s_sec = PREROLL_SEC + note.start_beat * sec_per_beat
        s_sec, e_sec = vowel_times.get(id(note), (s_sec, s_sec + note.duration * sec_per_beat))
        # Measure the middle 50% of the vowel, or of the whole note when the voice does not say where it is
        mid_s = round((s_sec + (e_sec - s_sec) * 0.25) * sr)
        mid_e = round((s_sec + (e_sec - s_sec) * 0.75) * sr)
        seg = mono[max(0, mid_s) : min(len(mono), mid_e)]
        seg_rms = float(np.sqrt(np.mean(seg ** 2))) if len(seg) else 0.0
        seg_db = float(20.0 * np.log10(max(seg_rms, 1e-12)))

        f0_hz = _estimate_f0_autocorr(seg, sr)
        cents_err = None
        if f0_hz is not None:
            meas_midi = hz_to_midi(f0_hz)
            cents_err = round((meas_midi - note.midi) * 100.0, 1)

        note_issues: list[str] = []
        if seg_db < -48.0:
            note_issues.append("silent_or_dropped")
        if cents_err is not None and abs(cents_err) > pitch_tol_cents:
            note_issues.append(f"pitch_error_{cents_err:+.0f}_cents")
        if range_min_midi is not None and note.midi < range_min_midi:
            note_issues.append("below_voicebank_range")
        if range_max_midi is not None and note.midi > range_max_midi:
            note_issues.append("above_voicebank_range")

        entry = {
            "index": i,
            "bar": note.bar,
            "beat": note.beat,
            "lyric": note.lyric,
            "target_pitch": note.pitch,
            "measured_f0_hz": round(f0_hz, 2) if f0_hz else None,
            "cents_error": cents_err,
            "rms_dbfs": round(seg_db, 1),
            "issues": note_issues,
        }
        note_reports.append(entry)
        for iss in note_issues:
            issues.append({"note_index": i, "bar": note.bar, "lyric": note.lyric, "code": iss})

    if peak_dbfs > -0.3:
        issues.append({"note_index": None, "bar": None, "lyric": None, "code": "clipping_risk"})

    pitched_errs = [abs(n["cents_error"]) for n in note_reports if n["cents_error"] is not None]
    mean_abs_cents = round(float(np.mean(pitched_errs)), 2) if pitched_errs else None

    return {
        "ok": len(issues) == 0,
        "track": track_name,
        "sample_rate": sr,
        "duration_sec": round(len(mono) / sr, 3),
        "peak_dbfs": round(peak_dbfs, 2),
        "rms_dbfs": round(rms_dbfs, 2),
        "notes_checked": len(note_reports),
        "mean_abs_pitch_error_cents": mean_abs_cents,
        "issue_count": len(issues),
        "issues": issues,
        "notes": note_reports,
    }
