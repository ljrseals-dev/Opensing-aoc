from __future__ import annotations

import concurrent.futures
import json
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import yaml

from . import PREROLL_SEC
from .archive import validate_voicebank
from .physical import synth_track_physical
from .schema import Score, TrackSpec, parse_score_dict
from .synth_dsp import synth_track_dsp
from .synth_onnx import OnnxNeuralBackend
from .talkbox import synth_track_talkbox
from .timeline import BREATH, SILENCE, relative_position


def load_score(score_path: Path | str) -> Score:
    p = Path(score_path)
    text = p.read_text(encoding="utf-8")
    raw = json.loads(text) if p.suffix.lower() == ".json" else yaml.safe_load(text)
    return parse_score_dict(raw)


def _apply_delay(sig: np.ndarray, delay_ms: float, sr: int) -> np.ndarray:
    shift = round(delay_ms * 0.001 * sr)
    if shift <= 0:
        return sig
    return np.concatenate([np.zeros(shift, dtype=sig.dtype), sig])


def _pan_stereo(mono: np.ndarray, pan: float, gain_db: float) -> np.ndarray:
    gain = 10.0 ** (gain_db / 20.0)
    p = float(np.clip(pan, -1.0, 1.0))
    angle = (p + 1.0) * (np.pi / 4.0)
    left = mono * (np.cos(angle) * gain)
    right = mono * (np.sin(angle) * gain)
    return np.stack([left, right], axis=1)


def render_take(
    take_path: Path | str, voicebank_path: Path | str, out_path: Path | str, seed: int = 42
) -> dict[str, Any]:
    """Sing a finished performance (.npz with one value per frame: ph_ids, semis, loud, mode) to one WAV.

    Frame 0 is the first sample of the WAV, so a take read off a recording lines up with that recording.
    """
    val = validate_voicebank(voicebank_path)
    if not val["ok"]:
        raise ValueError(f"Invalid voicebank {voicebank_path}: {val['errors']}")
    with np.load(take_path) as z:
        ids, semis, loud, mode = (z[k] for k in ("ph_ids", "semis", "loud", "mode"))
    with tempfile.TemporaryDirectory(prefix="opensing_") as tmp:
        with zipfile.ZipFile(voicebank_path) as zf:
            zf.extractall(tmp)
        cfg = json.loads((Path(tmp) / "voice.json").read_text(encoding="utf-8"))
        if cfg.get("backend") != "neural-onnx":
            raise ValueError("Only neural-onnx voicebanks can sing a finished performance")
        engine = OnnxNeuralBackend(Path(tmp) / "model", cfg)
        rel = relative_position(ids)
        wav = np.zeros(len(ids) * engine.hop_size, dtype=np.float32)
        silent = [engine.phoneme_to_id[p] for p in (SILENCE, BREATH)]
        for a, b in _sung_parts(~np.isin(ids, silent), margin=30):
            part = engine.sing(ids[a:b], rel[a:b], mode[a:b], semis[a:b], loud[a:b].astype(np.float32), seed)
            wav[a * engine.hop_size : b * engine.hop_size] = part
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out, wav, engine.sr, subtype="FLOAT")
    return {"ok": True, "voice": val["id"], "file": str(out), "duration_sec": round(len(wav) / engine.sr, 3)}


def _sung_parts(sung: np.ndarray, margin: int) -> list[tuple[int, int]]:
    """Stretches of frames with singing in them; rests longer than two margins are left out."""
    out: list[list[int]] = []
    for f in np.flatnonzero(sung).tolist():
        a, b = max(0, f - margin), min(len(sung), f + margin)
        if out and a <= out[-1][1]:
            out[-1][1] = b
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def render_score(
    score_path: Path | str,
    voicebank_path: Path | str,
    out_dir: Path | str,
    seed: int = 42,
    write_mix: bool = True,
) -> dict[str, Any]:
    """Render an .oscore file with a validated .osing voicebank into WAV stems + mix."""
    val = validate_voicebank(voicebank_path)
    if not val["ok"]:
        raise ValueError(f"Invalid voicebank {voicebank_path}: {val['errors']}")

    score = load_score(score_path)
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="opensing_") as tmp:
        tmp_dir = Path(tmp)
        with zipfile.ZipFile(voicebank_path, "r") as zf:
            zf.extractall(tmp_dir)

        voice_cfg = json.loads((tmp_dir / "voice.json").read_text(encoding="utf-8"))
        sr = int(voice_cfg.get("sampleRate", 48000))
        backend = voice_cfg.get("backend", "formant-dsp")

        g2p_dicts: dict[str, dict[str, list[str]]] = {}
        g2p_dir = tmp_dir / "g2p"
        if g2p_dir.is_dir():
            for fp in g2p_dir.glob("*.json"):
                g2p_dicts[fp.stem.lower()] = json.loads(fp.read_text(encoding="utf-8"))

        # Resolve derived tracks (e.g. double_l / double_r / harmony)
        by_name: dict[str, TrackSpec] = {t.name: t for t in score.tracks}
        resolved_tracks: list[TrackSpec] = []
        for t in score.tracks:
            if t.derive_from:
                if t.derive_from not in by_name:
                    raise ValueError(f"Track {t.name!r} derives from missing track {t.derive_from!r}")
                src_notes = by_name[t.derive_from].notes
                resolved_tracks.append(
                    TrackSpec(
                        name=t.name,
                        notes=src_notes,
                        derive_from=t.derive_from,
                        detune_cents=t.detune_cents,
                        delay_ms=t.delay_ms,
                        gender_offset=t.gender_offset,
                        transpose=t.transpose,
                        pan=t.pan,
                        gain_db=t.gain_db,
                    )
                )
            else:
                resolved_tracks.append(t)

        profile = (
            json.loads((tmp_dir / "model" / "profile.json").read_text(encoding="utf-8"))
            if backend in ("formant-dsp", "talkbox")
            else {}
        )
        onnx_engine = OnnxNeuralBackend(tmp_dir / "model", voice_cfg) if backend == "neural-onnx" else None

        def _render_one(idx_track: tuple[int, TrackSpec]) -> tuple[TrackSpec, np.ndarray]:
            idx, tr = idx_track
            if backend == "formant-dsp":
                wav = synth_track_dsp(
                    notes=tr.notes,
                    bpm=score.bpm,
                    sr=sr,
                    defaults=score.defaults,
                    profile=profile,
                    g2p_dicts=g2p_dicts,
                    detune_cents=tr.detune_cents,
                    gender_offset=tr.gender_offset,
                    transpose=tr.transpose,
                    seed=seed + idx * 101,
                )
                wav = np.concatenate([np.zeros(round(PREROLL_SEC * sr), dtype=wav.dtype), wav])
            elif backend == "talkbox":
                wav = synth_track_talkbox(
                    notes=tr.notes,
                    bpm=score.bpm,
                    sr=sr,
                    profile=profile,
                    g2p_dicts=g2p_dicts,
                    detune_cents=tr.detune_cents,
                    transpose=tr.transpose,
                    seed=seed + idx * 101,
                    preroll_sec=PREROLL_SEC,
                )
            elif backend == "physical":
                wav = synth_track_physical(
                    notes=tr.notes,
                    bpm=score.bpm,
                    sr=sr,
                    defaults=score.defaults,
                    g2p_dicts=g2p_dicts,
                    detune_cents=tr.detune_cents,
                    transpose=tr.transpose,
                    preroll_sec=PREROLL_SEC,
                )
            elif backend == "neural-onnx" and onnx_engine is not None:
                wav = onnx_engine.synthesize(
                    notes=tr.notes,
                    bpm=score.bpm,
                    defaults=score.defaults,
                    g2p_dicts=g2p_dicts,
                    detune_cents=tr.detune_cents,
                    gender_offset=tr.gender_offset,
                    transpose=tr.transpose,
                    seed=seed + idx * 101,
                )
            else:
                raise ValueError(f"Unsupported backend: {backend!r}")
            wav = _apply_delay(wav, tr.delay_ms, sr)
            return tr, wav

        # Render stems in parallel
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, max(1, len(resolved_tracks)))) as ex:
            rendered = list(ex.map(_render_one, enumerate(resolved_tracks)))

        stems_meta: list[dict[str, Any]] = []
        max_len = max((len(w) for _, w in rendered), default=sr)
        mix = np.zeros((max_len, 2), dtype=np.float64)

        for tr, mono in rendered:
            stem_path = out / f"{tr.name}.wav"
            sf.write(stem_path, mono, sr, subtype="PCM_16")
            stems_meta.append(
                {
                    "track": tr.name,
                    "file": str(stem_path),
                    "notes": len(tr.notes),
                    "duration_sec": round(len(mono) / sr, 3),
                }
            )
            padded = np.pad(mono, (0, max_len - len(mono)))
            mix += _pan_stereo(padded, tr.pan, tr.gain_db)

        mix_path = None
        if write_mix and rendered:
            peak = float(np.max(np.abs(mix)))
            if peak > 0.92:
                mix = mix * (0.89 / peak)
            mix_path = out / "mix.wav"
            sf.write(mix_path, mix.astype(np.float32), sr, subtype="PCM_16")

        return {
            "ok": True,
            "voice": val["id"],
            "backend": backend,
            "sample_rate": sr,
            "preroll_sec": PREROLL_SEC,
            "stems": stems_meta,
            "mix": str(mix_path) if mix_path else None,
        }
