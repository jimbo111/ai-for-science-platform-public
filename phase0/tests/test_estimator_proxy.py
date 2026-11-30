"""Lattice-Estimator difficulty proxy: offline-safe unit tests (parser, mapping, injection,
graceful degradation) + a Sage-guarded real integration test that skips when pqc-sage is absent.
"""
import pytest

from aiscience.discovery.estimator_proxy import (
    EstimatorProxy,
    bits_to_crack_proxy,
    build_sage_script,
    parse_results,
)
from aiscience.discovery.lwe import LWEAttackSimulator


def test_parse_results():
    text = "noise\nRESULT 0 39.800000\nRESULT 1 nan\nRESULT 2 64.1\nignore me\n"
    out = parse_results(text)
    assert out == {0: 39.8, 1: None, 2: 64.1}
    assert parse_results("") == {}


def test_build_sage_script_shapes_secret():
    cfgs = [{"n": 64, "h": 3, "q": 3329, "secret": "binary"},
            {"n": 128, "h": 4, "q": 3329, "secret": "ternary"}]
    s = build_sage_script(cfgs, sigma_e=1.5, attack="usvp")
    assert "from estimator import *" in s
    assert "ND.SparseBinary(3, n=64)" in s
    # SparseTernary(p, m, n): p entries +1 and m entries -1, total weight h=4 -> (2, 2) not (4,)
    assert "ND.SparseTernary(2, 2, n=128)" in s
    assert "LWE.primal_usvp" in s
    assert "RESULT 0" in s and "RESULT 1" in s


def test_bits_to_crack_proxy_monotone():
    # lower hardness (bits) => higher crack proxy; crosses 0.5 at bits == budget
    assert bits_to_crack_proxy(20, budget_bits=45, scale=0.5) > 0.9
    assert bits_to_crack_proxy(70, budget_bits=45, scale=0.5) < 0.1
    assert abs(bits_to_crack_proxy(45, budget_bits=45, scale=0.5) - 0.5) < 1e-9
    assert bits_to_crack_proxy(30, budget_bits=45, scale=0.5) > bits_to_crack_proxy(40, budget_bits=45, scale=0.5)


def test_difficulty_fn_injection_overrides_placeholder():
    # a stub difficulty_fn must drive true_value (and be clamped to [0,1])
    sim = LWEAttackSimulator(difficulty_fn=lambda cfg: 0.73)
    assert sim.true_value("n=64,h=3,beta=30") == 0.73
    sim_hi = LWEAttackSimulator(difficulty_fn=lambda cfg: 5.0)      # out of range -> clamped
    assert sim_hi.true_value("n=64,h=3,beta=30") == 1.0
    # default (no difficulty_fn) still uses the placeholder, unchanged
    base = LWEAttackSimulator()
    assert 0.0 <= base.true_value("n=64,h=3,beta=30") <= 1.0


def test_crack_proxy_degrades_when_estimator_unavailable():
    # point at a bogus env/dir so the subprocess yields nothing -> fall back to placeholder (no crash)
    ep = EstimatorProxy(sage_env="definitely-not-an-env", estimator_dir="/nonexistent/dir")
    cfg = {"n": 64, "h": 3, "q": 3329, "secret": "binary", "beta": 30}
    v = ep.crack_proxy(cfg)
    assert 0.0 <= v <= 1.0
    assert ep.bits([cfg]) == [None]


@pytest.mark.skipif(not EstimatorProxy.available(),
                    reason="pqc-sage env + lattice-estimator not available")
def test_real_estimator_bits_are_sane():
    ep = EstimatorProxy()
    cfgs = [{"n": 64, "h": 3, "q": 3329, "secret": "binary"},
            {"n": 256, "h": 6, "q": 3329, "secret": "binary"}]
    bits = ep.bits(cfgs)
    assert all(b is not None for b in bits), bits
    assert 20 < bits[0] < 90 and 20 < bits[1] < 200
    assert bits[1] > bits[0]                        # bigger n/h => harder
    # and the injected proxy drives the oracle end to end
    sim = LWEAttackSimulator(difficulty_fn=ep.difficulty_fn())
    assert 0.0 <= sim.true_value("n=64,h=3,beta=30") <= 1.0


# ---- Correct ternary weight, recorded fallbacks, no cached failures, batch + lock ------

import subprocess


def test_ternary_weight_split_in_script():
    # fixed-weight split: h=40 -> 20/+1, 20/-1; h=5 -> 3/+1, 2/-1 (was SparseTernary(h, n=..), i.e. 2h)
    s40 = build_sage_script([{"n": 64, "h": 40, "secret": "ternary"}], sigma_e=1.5, attack="usvp")
    assert "ND.SparseTernary(20, 20, n=64)" in s40
    s5 = build_sage_script([{"n": 64, "h": 5, "secret": "ternary"}], sigma_e=1.5, attack="usvp")
    assert "ND.SparseTernary(3, 2," in s5


def test_partial_timeout_output_is_used_and_absent_indices_retried(monkeypatch):
    calls = {"n": 0}
    state = {"text": None}

    def fake_run(cmd, **kw):
        calls["n"] += 1
        if state["text"] is None:
            raise subprocess.TimeoutExpired(cmd, kw.get("timeout", 1), output=b"RESULT 0 40.0\n")
        return subprocess.CompletedProcess(cmd, 0, stdout=state["text"], stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    ep = EstimatorProxy()
    cfg_a = {"n": 64, "h": 3, "q": 3329, "secret": "binary"}
    assert ep.bits([cfg_a]) == [40.0]                      # parsed from the TimeoutExpired partial output

    # a config absent from a yield-nothing run is NOT cached; the next call retries and succeeds
    ep2 = EstimatorProxy()
    state["text"] = None
    calls["n"] = 0

    def fake_run2(cmd, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            raise subprocess.TimeoutExpired(cmd, 1, output=b"")   # nothing parsed
        return subprocess.CompletedProcess(cmd, 0, stdout="RESULT 0 50.0\n", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run2)
    cfg_b = {"n": 128, "h": 4, "q": 3329, "secret": "binary"}
    assert ep2.bits([cfg_b]) == [None]                     # first run yielded nothing
    assert ep2.bits([cfg_b]) == [50.0]                     # retried (not pinned to None)
    assert calls["n"] == 2


def test_inf_bits_map_to_zero_crack_proxy(monkeypatch):
    def fake_run(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 0, stdout="RESULT 0 inf\n", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    ep = EstimatorProxy()
    cfg = {"n": 999, "h": 400, "q": 3329, "secret": "binary", "beta": 20}
    assert ep.bits([cfg])[0] == float("inf")
    assert ep.crack_proxy(cfg) == 0.0                      # was OverflowError on a huge hardness


def test_constructor_validates_attack_and_sigma():
    with pytest.raises(ValueError):
        EstimatorProxy(attack="typo")                      # LWE.primal_<typo> would fail silently
    with pytest.raises(ValueError):
        EstimatorProxy(sigma_e="1.5); import os")          # Sage-injection vector
    with pytest.raises(ValueError):
        EstimatorProxy(sigma_e=0.0)                         # must be finite and > 0


def test_summary_records_sources_and_strict_raises(monkeypatch):
    # one config returns bits (estimator), one fails (placeholder); summary() must report both
    def fake_run(cmd, **kw):
        script = cmd[-1]
        out = "RESULT 0 40.0\n" if "n=64" in script else ""   # only the n=64 instance estimates
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    ep = EstimatorProxy()
    est = {"n": 64, "h": 3, "q": 3329, "secret": "binary", "beta": 20}
    miss = {"n": 128, "h": 4, "q": 3329, "secret": "binary", "beta": 20}   # yields nothing -> placeholder
    ep.crack_proxy(est)
    ep.crack_proxy(miss)
    srcs = ep.summary()["sources"]
    assert srcs.get("estimator") == 1 and srcs.get("placeholder") == 1

    strict = EstimatorProxy(strict=True)
    monkeypatch.setattr(subprocess, "run",
                        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, stdout="", stderr=""))
    with pytest.raises(RuntimeError):
        strict.crack_proxy(miss)


def test_concurrent_misses_cause_one_subprocess(monkeypatch):
    import threading
    import time
    calls = {"n": 0}

    def fake_run(cmd, **kw):
        calls["n"] += 1
        time.sleep(0.02)                                   # widen the race window
        return subprocess.CompletedProcess(cmd, 0, stdout="RESULT 0 40.0\n", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    ep = EstimatorProxy()
    cfg = {"n": 64, "h": 3, "q": 3329, "secret": "binary"}
    threads = [threading.Thread(target=lambda: ep.bits([cfg])) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert calls["n"] == 1                                 # the lock serialises miss-detect+run+fill


def test_bits_to_crack_proxy_no_overflow():
    assert bits_to_crack_proxy(3000, budget_bits=45, scale=0.5) == 0.0    # was OverflowError
