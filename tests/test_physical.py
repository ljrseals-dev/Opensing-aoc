# MIT License - Copyright (c) 2026 Lewis James Seals Jr. (ljrseals-dev)
from pathlib import Path

from opensing.archive import pack_voicebank, validate_voicebank
from opensing.render import render_score
from opensing.verify import verify_render

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_physical_voice_renders_and_verifies(tmp_path: Path):
    bank = tmp_path / "physical.osing"
    pack_voicebank(EXAMPLES / "physical-voice", bank)
    assert validate_voicebank(bank)["ok"]
    score = EXAMPLES / "demo.oscore"
    out = tmp_path / "out"
    assert render_score(score, bank, out)["backend"] == "physical"
    report = verify_render(score, out / "lead.wav", voicebank_path=bank)
    assert report["ok"], report["issues"]
