Drop-in modules for OpenSing: copy `src/opensing/*` and `tests/` into the repo.
Test: `PYTHONPATH=src python -m pytest tests`

Not included: CLI wiring, `.osing` packing, SPEC.md, AOC/Harmonia LICENSE files.
These need the actual repos. `vowel_index` is a placeholder for the phoneme map.
