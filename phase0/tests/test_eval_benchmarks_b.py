"""Benchmark scripts: the phase-1 governance arm can see a mis-calibrated tail, the conformal
benchmark scores the exchangeable target, and the demo scripts run the configured path and label
it truthfully."""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import pytest

EVAL = Path(__file__).resolve().parents[1] / "eval"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"eval_{name}_under_test", EVAL / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- benchmark_phase1

def test_small_pool_null_arm_detects_a_normal_tail(monkeypatch):
    bp1 = _load("benchmark_phase1")
    from aiscience.discovery import governance
    n = 400
    ok = bp1.small_pool_null_hits(n) / n
    assert ok <= 0.05 + 0.03                         # Student-t tail: at or below alpha
    monkeypatch.setattr(governance, "_t_sf", lambda t, df: governance._normal_sf(t))
    bug = bp1.small_pool_null_hits(n) / n
    assert bug >= 0.12                                # normal tail: ~0.19 (the arm can see the bug)


def test_phase1_helpers_wilson_paired_and_uniform_allocation():
    bp1 = _load("benchmark_phase1")
    lo, hi = bp1.wilson(0, 80)
    assert lo == 0.0 and 0.03 < hi < 0.06             # 0/80 is not "0% FWER" with no uncertainty
    assert "±" in bp1.paired([0.1, 0.2, 0.0], [0.1, 0.1, 0.1]) and "1 exact ties" in bp1.paired(
        [0.1, 0.2, 0.0], [0.1, 0.1, 0.1])
    assert not hasattr(bp1, "random_search")          # it never was random: renamed

    from aiscience.discovery.simulator import StubSimulator
    pool = ["a", "b", "c"]
    seen = []

    class _Rec(StubSimulator):
        def evaluate(self, c, **kw):
            seen.append(c)
            return super().evaluate(c, **kw)
    bp1.uniform_allocation(_Rec(noise=0.0), pool, 6, 1)
    assert seen == ["a", "b", "c", "a", "b", "c"]     # cycles the pool in the given order


# ---------------------------------------------------------------- benchmark_conformal

def test_conformal_coverage_is_per_trial_with_fresh_and_truth_columns():
    bc = _load("benchmark_conformal")
    from aiscience.reasoning.belief import SimpleBelief
    out = bc._coverage(lambda f: (lambda: SimpleBelief()), normalized=False, trials=3)
    assert out["skipped"] == 0
    for key in ("raw", "conf", "conf_truth", "raw_w", "conf_w"):
        assert len(out[key]) == 3
    m, h = bc._mean_ci(out["conf"])
    assert 0.0 <= m <= 1.0 and math.isfinite(h)
    assert bc.TRIALS >= 200


def test_conformal_coverage_counts_skipped_trials(monkeypatch):
    bc = _load("benchmark_conformal")
    monkeypatch.setattr(bc, "calibrate_belief", lambda *a, **k: None)
    out = bc._coverage(lambda f: (lambda: None), normalized=False, trials=4)
    assert out["skipped"] == 4 and out["conf"] == []


@pytest.mark.parametrize("kind", ["clear-winner", "flat", "random"])
def test_loop_band_section_reports_the_loops_band(kind):
    bc = _load("benchmark_conformal")
    b = bc.loop_band(kind, 0.05, runs=6)
    assert b["abstained"] == 0
    for key in ("fresh", "fresh_vs_mean", "truth"):
        assert 0.0 <= b[key] <= 1.0
    assert 1.0 < b["hw_over_noise"] < 5.0             # a noise-scale band, not the landscape's spread


# ---------------------------------------------------------------- compare_llm, attribution_demo

def test_compare_llm_exits_2_under_the_stub(monkeypatch, tmp_path, capsys):
    corpus = tmp_path / "tiny.json"
    corpus.write_text(json.dumps([{"id": "x1", "title": "Hallucination in QA", "year": 2024,
                                   "abstract": "Retrieval reduces hallucination in QA."}]))
    monkeypatch.setenv("AISCI_CORPUS", str(corpus))
    monkeypatch.delenv("AISCI_LLM", raising=False)
    cmp = _load("compare_llm")
    assert cmp.main() == 2
    out = capsys.readouterr()
    assert "(after)" not in out.out and "both sides would be the stub" in out.err


def test_compare_llm_uses_the_shipped_answer_path():
    src = (EVAL / "compare_llm.py").read_text()
    assert "_compose(" not in src and ".answer(QUERY" in src and "build_reranker(" in src


def test_attribution_demo_uses_the_configured_verifier_and_labels_cases(monkeypatch, capsys):
    monkeypatch.delenv("AISCI_VERIFY", raising=False)
    monkeypatch.delenv("AISCI_LLM", raising=False)
    ad = _load("attribution_demo")
    assert ad.main() == 0
    out = capsys.readouterr().out
    assert "verifier: stub" in out
    assert out.count("misattribution not rescued by the stub") == 2
    assert "fabrication stays flagged" in out and "meaning_aware" in out
    assert "PARAPHRASED" not in out


def test_attribution_demo_recites_with_a_meaning_aware_verifier(capsys):
    from aiscience.models.verifier import StubVerifier

    class _NliLike(StubVerifier):
        name = "nli"
    ad = _load("attribution_demo")
    assert ad.main(_NliLike()) == 0
    out = capsys.readouterr().out
    assert out.count("RE-CITED -> [c2]") == 2         # both misattributions re-cited to [P2]
    assert "fabrication stays flagged" in out
