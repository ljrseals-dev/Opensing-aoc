from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path
from typing import Any

from . import FORMAT_VERSION

REQUIRED_FILES = {"opensing.json", "voice.json", "SHA256SUMS.json"}
BINARY_EXTS = {".onnx", ".png", ".jpg", ".jpeg", ".webp", ".wav", ".flac", ".bin", ".safetensors"}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_safe_relpath(name: str) -> bool:
    if not name or name.startswith("/") or "\\" in name:
        return False
    parts = name.split("/")
    return not any(p in ("", ".", "..") for p in parts)


def pack_voicebank(src_dir: Path | str, out_path: Path | str) -> dict[str, Any]:
    """Pack a voicebank directory into a verified .osing archive."""
    src = Path(src_dir).resolve()
    out = Path(out_path).resolve()
    if not (src / "opensing.json").is_file():
        raise FileNotFoundError(f"Missing opensing.json in {src}")
    if not (src / "voice.json").is_file():
        raise FileNotFoundError(f"Missing voice.json in {src}")

    manifest = json.loads((src / "opensing.json").read_text(encoding="utf-8"))
    voice_cfg = json.loads((src / "voice.json").read_text(encoding="utf-8"))

    # Collect all non-checksum files
    entries: list[tuple[str, bytes]] = []
    for p in sorted(src.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(src).as_posix()
        if rel == "SHA256SUMS.json":
            continue
        if not _is_safe_relpath(rel):
            raise ValueError(f"Unsafe archive path: {rel!r}")
        if rel == "opensing.json":
            continue
        entries.append((rel, p.read_bytes()))

    # Recompute exact manifest stats so manifest parity always holds
    model_files = [r for r, _ in entries if r.startswith("model/")]
    art_files = [r for r, _ in entries if r.startswith("art/")]
    manifest["format"] = FORMAT_VERSION
    manifest["stats"] = {
        "files": len(entries) + 1,  # includes opensing.json, excludes SHA256SUMS.json
        "models": len(model_files),
        "artAssets": len(art_files),
        "languages": len(manifest.get("languages") or []),
        "modes": len(manifest.get("modes") or []),
    }
    manifest.setdefault("backend", voice_cfg.get("backend", "formant-dsp"))

    manifest_bytes = (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    all_entries = [("opensing.json", manifest_bytes), *entries]
    all_entries.sort(key=lambda kv: kv[0])

    checksums = {rel: _sha256_bytes(data) for rel, data in all_entries}
    sums_bytes = (json.dumps(checksums, indent=2, sort_keys=True) + "\n").encode("utf-8")

    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w") as zf:
        for rel, data in all_entries:
            ext = Path(rel).suffix.lower()
            comp = zipfile.ZIP_STORED if ext in BINARY_EXTS else zipfile.ZIP_DEFLATED
            zf.writestr(rel, data, compress_type=comp)
        zf.writestr("SHA256SUMS.json", sums_bytes, compress_type=zipfile.ZIP_DEFLATED)

    return {"ok": True, "path": str(out), "files": len(all_entries) + 1, "stats": manifest["stats"]}


def unpack_voicebank(archive_path: Path | str, out_dir: Path | str) -> dict[str, Any]:
    """Validate and unpack a .osing archive into a target directory."""
    report = validate_voicebank(archive_path)
    if not report["ok"]:
        raise ValueError(f"Invalid .osing archive: {report['errors']}")
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path, "r") as zf:
        for info in zf.infolist():
            target = out / info.filename
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(zf.read(info.filename))
    return {"ok": True, "path": str(out), "files": report["stats"]["files"] + 1}


def validate_voicebank(archive_path: Path | str) -> dict[str, Any]:
    """Strictly validate an .osing archive (structure, paths, checksums, manifest parity)."""
    errors: list[str] = []
    warnings: list[str] = []
    path = Path(archive_path)
    if not path.is_file():
        return {"ok": False, "errors": [f"Archive not found: {path}"], "warnings": []}

    try:
        zf = zipfile.ZipFile(path, "r")
    except zipfile.BadZipFile as exc:
        return {"ok": False, "errors": [f"Not a valid ZIP archive: {exc}"], "warnings": []}

    with zf:
        names = zf.namelist()
        if len(names) != len(set(names)):
            errors.append("Archive contains duplicate filenames")
        for n in names:
            if not _is_safe_relpath(n):
                errors.append(f"Unsafe archive member path: {n!r}")

        name_set = set(names)
        for req in sorted(REQUIRED_FILES):
            if req not in name_set:
                errors.append(f"Missing required member: {req}")

        if errors:
            return {"ok": False, "errors": errors, "warnings": warnings}

        manifest = json.loads(zf.read("opensing.json").decode("utf-8"))
        voice_cfg = json.loads(zf.read("voice.json").decode("utf-8"))
        checksums = json.loads(zf.read("SHA256SUMS.json").decode("utf-8"))

        if manifest.get("format") != FORMAT_VERSION:
            errors.append(f"manifest.format must be {FORMAT_VERSION!r}, got {manifest.get('format')!r}")

        non_sum_members = sorted(n for n in name_set if n != "SHA256SUMS.json")
        if sorted(checksums.keys()) != non_sum_members:
            errors.append("SHA256SUMS.json keys do not exactly match non-checksum archive members")
        else:
            for member in non_sum_members:
                actual = _sha256_bytes(zf.read(member))
                if actual != checksums[member]:
                    errors.append(f"SHA-256 mismatch for {member}")

        # Compression check
        for info in zf.infolist():
            ext = Path(info.filename).suffix.lower()
            if ext in BINARY_EXTS and info.compress_type != zipfile.ZIP_STORED:
                warnings.append(f"Binary member {info.filename} should use ZIP_STORED")

        # Backend model checks
        backend = voice_cfg.get("backend")
        if backend == "neural-onnx":
            for req_m in ("model/variance.onnx", "model/acoustic.onnx", "model/vocoder.onnx"):
                if req_m not in name_set:
                    errors.append(f"neural-onnx backend missing required file: {req_m}")
        elif backend == "physical":
            if "model/profile.json" not in name_set:
                errors.append("physical backend missing model/profile.json")
            if voice_cfg.get("sampleRate", 48000) != 48000:
                errors.append("physical backend needs sampleRate 48000")
        elif backend == "talkbox":
            if "model/profile.json" not in name_set:
                errors.append("talkbox backend missing model/profile.json")
            if voice_cfg.get("sampleRate", 48000) != 48000:
                errors.append("talkbox backend needs sampleRate 48000")
        elif backend == "formant-dsp":
            if "model/profile.json" not in name_set:
                errors.append("formant-dsp backend missing model/profile.json")
        else:
            errors.append(f"Unknown backend: {backend!r}")

        # Manifest stats parity
        expected_stats = {
            "files": len(non_sum_members),
            "models": sum(1 for m in non_sum_members if m.startswith("model/")),
            "artAssets": sum(1 for m in non_sum_members if m.startswith("art/")),
            "languages": len(manifest.get("languages") or []),
            "modes": len(manifest.get("modes") or []),
        }
        if manifest.get("stats") != expected_stats:
            errors.append(f"manifest.stats mismatch: got {manifest.get('stats')}, expected {expected_stats}")

        return {
            "ok": len(errors) == 0,
            "id": manifest.get("id"),
            "name": manifest.get("name"),
            "backend": backend,
            "languages": manifest.get("languages", []),
            "modes": manifest.get("modes", []),
            "range": manifest.get("range"),
            "sweetSpot": manifest.get("sweetSpot"),
            "stats": expected_stats,
            "errors": errors,
            "warnings": warnings,
        }
