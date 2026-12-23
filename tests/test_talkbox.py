# MIT License - Copyright (c) 2026 Lewis James Seals Jr.
from pathlib import Path

from opensing.archive import pack_voicebank, validate_voicebank
from opensing.render import render_score
from opensing.verify import verify_render

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_talkbox_voice_renders_and_verifies(tmp_path: Path):
    bank = tmp_path / "talkbox.osing"
    pack_voicebank(EXAMPLES / "talkbox-voice", bank)
    assert validate_voicebank(bank)["ok"]
    # spaced short notes: ringing strings that overlap would confuse verify's pitch estimate
    score = tmp_path / "spaced.oscore"
    notes = "".join(f'          - [{i * 4}, 0.5, "{p}", "la"]\n' for i, p in enumerate(["A4", "C5", "E5"]))
    score.write_text("bpm: 120\ntracks:\n  - name: lead\n    phrases:\n      - bar: 1\n        notes:\n" + notes)
    out = tmp_path / "out"
    assert render_score(score, bank, out)["backend"] == "talkbox"
    report = verify_render(score, out / "lead.wav", voicebank_path=bank)
    assert report["ok"], report["issues"]
