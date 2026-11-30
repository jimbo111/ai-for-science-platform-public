"""The domain accept-lists of eval/run_grounding_check.py are locked to the corpus's
category keys (papers/categories.json), so cat-hit measures relevance, not filing."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GROUNDING = ROOT / "phase0" / "eval" / "run_grounding_check.py"
CATEGORIES = ROOT / "papers" / "categories.json"


def _probes():
    spec = importlib.util.spec_from_file_location("run_grounding_check_under_test", GROUNDING)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.PROBES


def _keys() -> list[str]:
    return list(json.loads(CATEGORIES.read_text(encoding="utf-8")))


def _matches(accept: list[str], keys: list[str]) -> set[str]:
    return {k for k in keys if any(a in k for a in accept)}


def test_every_accept_substring_matches_exactly_one_category_key():
    keys = _keys()
    for query, accept in _probes():
        for a in accept:
            hits = [k for k in keys if a in k]
            assert len(hits) == 1, f"{query!r}: {a!r} matches {hits}"


def test_accept_lists_cover_the_categories_beyond_19():
    keys = _keys()
    lists = dict(_probes())
    crypto = _matches(lists["post-quantum cryptography lattice-based schemes"], keys)
    assert any("cryptography" in k for k in crypto)
    protein = _matches(lists["foundation models for protein structure prediction"], keys)
    assert any("protein-design" in k for k in protein)
