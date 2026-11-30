"""Phase 1 hardening — determinism, GP numerical stability, edge cases, and
randomized stress sweeps across the belief/generator/simulator matrix."""
from __future__ import annotations

import math
import random

import pytest

from aiscience.discovery.generators import LLMGenerator, NullGenerator, StringMutationGenerator
from aiscience.discovery.loop import DiscoveryLoop
from aiscience.discovery.simulator import StubSimulator
from aiscience.discovery.surrogate import GPBelief, HashFeaturizer


def _gp_factory():
    return GPBelief(HashFeaturizer(128), noise=0.05)


# ---------- determinism (threads + GP order-invariance must not leak) ----------
@pytest.mark.parametrize("gp", [False, True])
@pytest.mark.parametrize("gen", [False, True])
def test_loop_is_deterministic(gp, gen):
    sim = StubSimulator(noise=0.1)
    cands = [f"c{i}" for i in range(12)]

    def once():
        loop = DiscoveryLoop(
            sim, replicates=3, max_concurrent=8,
            belief_factory=_gp_factory if gp else None,
            generator=StringMutationGenerator() if gen else NullGenerator(), generate_k=5)
        return loop.run(list(cands), objective="quality", rounds=4, batch=5, seed0=0, early_stop=False)

    a, b = once(), once()
    assert a.best == b.best
    assert [c for c, _, _ in a.leaderboard] == [c for c, _, _ in b.leaderboard]
    assert a.generated == b.generated and a.pool_size == b.pool_size


def test_gp_prediction_is_permutation_invariant():
    obs = [("aaa", 0.9), ("bbb", 0.2), ("ccc", 0.7), ("ddd", 0.4)]
    b1, b2 = GPBelief(HashFeaturizer(64), noise=0.05), GPBelief(HashFeaturizer(64), noise=0.05)
    for c, v in obs:
        b1.register(c); b1.update(c, v)
    for c, v in reversed(obs):                       # observe in the opposite order
        b2.register(c); b2.update(c, v)
    for c in ("aaa", "bbb", "zzz"):
        assert abs(b1.predict(c).mean - b2.predict(c).mean) < 1e-6


# ---------- GP numerical stability ----------
def test_gp_stable_under_heavy_duplicate_evaluations():
    b = GPBelief(HashFeaturizer(64), noise=0.0)       # noise=0 => relies on jitter escalation
    for _ in range(60):                               # 60 identical feature rows -> singular K0
        b.register("same"); b.update("same", 0.8)
    for _ in range(60):
        b.register("other"); b.update("other", 0.3)
    e = b.predict("same")
    assert math.isfinite(e.mean) and math.isfinite(e.std) and e.std >= 0.0
    assert abs(e.mean - 0.8) < 0.2                    # still recovers the signal


def test_gp_variance_nonnegative_over_random_sweep():
    rng = random.Random(0)
    b = GPBelief(HashFeaturizer(128), noise=0.05)
    cands = ["".join(rng.choice("ABCDE") for _ in range(5)) for _ in range(40)]
    for c in cands[:25]:
        b.register(c); b.update(c, rng.random())
    for c in cands:                                   # observed + unobserved
        e = b.predict(c)
        assert e.std >= 0.0 and math.isfinite(e.mean) and math.isfinite(e.std)


# ---------- edge cases ----------
def test_edge_single_candidate_and_oversized_batch():
    sim = StubSimulator(noise=0.0)
    assert DiscoveryLoop(sim).run(["only"], objective="quality", rounds=3).best == "only"
    d = DiscoveryLoop(sim).run(["a", "b"], objective="quality", rounds=2, batch=50)
    assert d.best in ("a", "b")


def test_edge_rounds_one_and_generate_k_zero():
    sim = StubSimulator(noise=0.0)
    assert DiscoveryLoop(sim).run(["a", "b", "c"], objective="quality", rounds=1).rounds == 1
    d = DiscoveryLoop(sim, generator=StringMutationGenerator(), generate_k=0).run(
        ["a", "b"], objective="quality", rounds=3, early_stop=False)
    assert d.generated == 0


def test_pool_growth_bounded_by_max_pool():
    sim = StubSimulator(noise=0.0)
    d = DiscoveryLoop(sim, generator=StringMutationGenerator(), generate_k=20, max_pool=15).run(
        [f"s{i}" for i in range(5)], objective="quality", rounds=6, batch=8, early_stop=False)
    assert d.generated > 0
    assert d.pool_size <= 15                          # the search front is capped


def test_llm_generator_in_matrix_with_gp():
    sim = StubSimulator(noise=0.05)
    llm = _make_canned("alpha\nbeta\ngamma\ndelta\nepsilon")
    d = DiscoveryLoop(sim, belief_factory=_gp_factory, generator=LLMGenerator(llm), generate_k=5).run(
        ["seed-a", "seed-b"], objective="quality", rounds=3, early_stop=False)
    assert d.best and d.pool_size >= 2 and math.isfinite(d.estimate.mean)


# ---------- randomized stress sweep (no crashes, invariants hold) ----------
def test_random_stress_sweep_no_crash():
    rng = random.Random(1)
    sim = StubSimulator(noise=0.1)
    for _ in range(40):
        n = rng.randint(1, 18)
        cands = [f"m{rng.randint(0, 9999)}" for _ in range(n)]
        gp = rng.random() < 0.5
        gen = StringMutationGenerator() if rng.random() < 0.5 else NullGenerator()
        d = DiscoveryLoop(
            sim, replicates=rng.randint(1, 3), max_concurrent=rng.randint(1, 8),
            belief_factory=_gp_factory if gp else None,
            generator=gen, generate_k=rng.randint(0, 6)).run(
            cands, objective="quality", rounds=rng.randint(1, 5),
            batch=rng.randint(1, 8), early_stop=bool(rng.randint(0, 1)))
        # invariants regardless of config
        assert d.best in (set(cands) | {""}) or d.generated > 0
        assert d.gate == "pending-human-review"
        assert 0.0 <= d.estimate.std and math.isfinite(d.estimate.mean)
        assert d.pool_size >= 0 and d.evaluations >= 0


def _make_canned(text):
    class _C:
        name = "canned"
        def complete(self, prompt, *, max_tokens=512, temperature=0.0):
            return text
    return _C()


# ---------- The A2 gate uses the replicate SEM, not the GP's fixed-noise std ----------
class _TableSim(StubSimulator):
    """Fixed truth table keyed on the candidate's suffix ('-hi' / '-lo' / '-mid')."""

    def __init__(self, table, noise):
        super().__init__(noise=noise)
        self._table = table

    def true_value(self, candidate, objective="quality"):
        return self._table[candidate.rsplit("-", 1)[1]]


def _gp_gate_passes(table, layout, noise, runs):
    passes = 0
    for r in range(runs):
        cands = [f"r{r}c{i}-{kind}" for i, kind in enumerate(layout)]
        d = DiscoveryLoop(_TableSim(table, noise), replicates=2,
                          belief_factory=lambda: GPBelief(HashFeaturizer())).run(
            cands, objective="quality", rounds=1, seed0=1000 * r)
        passes += bool(d.stat_gate.get("pass"))
    return passes


def test_gp_gate_does_not_pass_a_tied_lead_at_high_noise():
    # Two candidates tied at 0.8 and one at 0.2, 2 replicates, oracle noise 0.3: there is no single
    # winner. Too few replicate degrees of freedom for the GP to estimate its noise, so its
    # posterior std came from the fixed 0.08 prior; used as the SE it passed 15 of 100 runs.
    passes = _gp_gate_passes({"hi": 0.8, "lo": 0.2}, ["hi", "hi", "lo"], 0.3, 100)
    assert passes <= 5, passes


def test_gp_gate_still_passes_a_clear_winner_at_low_noise():
    passes = _gp_gate_passes({"hi": 0.9, "mid": 0.3, "lo": 0.2}, ["hi", "mid", "lo"], 0.02, 20)
    assert passes == 20, passes


# ---------- Oracle failure handling ----------
class _ReturnSim(StubSimulator):
    def __init__(self, value):
        super().__init__(noise=0.0)
        self._v = value

    def evaluate(self, candidate, *, objective="quality", seed=0, fidelity=None):
        return self._v


@pytest.mark.parametrize("value", [None, "0.5", True, [0.5]])
def test_non_numeric_oracle_output_is_a_failed_evaluation(value):
    d = DiscoveryLoop(_ReturnSim(value), replicates=3).run(["A", "B"], objective="quality", rounds=2)
    assert d.best == "" and d.evaluations == 0
    assert any("All evaluations failed" in c for c in d.caveats)


def test_numpy_scalar_oracle_output_is_accepted():
    import numpy as np
    d = DiscoveryLoop(_ReturnSim(np.float32(0.25)), replicates=2).run(["A", "B"], objective="quality",
                                                                     rounds=1)
    assert d.best in ("A", "B") and d.evaluations == 4
    assert isinstance(d.estimate.mean, float)


class _OnceThenFail(StubSimulator):
    """C07 returns 0.99 on its first call and raises on every later one."""

    def __init__(self):
        super().__init__(noise=0.0)
        self.c07 = 0

    def evaluate(self, candidate, *, objective="quality", seed=0, fidelity=None):
        if candidate == "C07":
            self.c07 += 1
            if self.c07 > 1:
                raise RuntimeError("oracle crash")
            return 0.99
        return 0.2 + 0.01 * int(candidate[1:])


def test_candidate_that_fails_after_one_success_is_blacklisted():
    sim = _OnceThenFail()
    d = DiscoveryLoop(sim, replicates=1, max_fail_rounds=2).run(
        [f"C{i:02d}" for i in range(10)], objective="quality", rounds=8, batch=2, early_stop=False)
    assert sim.c07 <= 3                                      # was re-selected and re-failed every round
    assert d.next_experiment != "C07"
    assert d.best == "C07"                                   # its single 0.99 still leads ...
    assert any("Winner 'C07' failed every" in c for c in d.caveats)   # ... and the report says so


def test_success_resets_the_consecutive_failure_count():
    class _Alternating(StubSimulator):
        def __init__(self):
            super().__init__(noise=0.0)
            self.n = 0

        def evaluate(self, candidate, *, objective="quality", seed=0, fidelity=None):
            if candidate == "A":
                self.n += 1
                if self.n % 2 == 0:
                    raise RuntimeError("every other call fails")
                return 0.9
            return 0.1
    sim = _Alternating()
    DiscoveryLoop(sim, replicates=1, max_fail_rounds=2).run(
        ["A", "B"], objective="quality", rounds=6, batch=1, early_stop=False)
    assert sim.n == 6                                          # never two failed rounds in a row


def test_candidate_missing_an_objective_is_not_ranked():
    class _TwoObj(StubSimulator):
        def __init__(self):
            super().__init__(noise=0.0, objectives=("a", "b"))

        def evaluate(self, candidate, *, objective="a", seed=0, fidelity=None):
            if candidate == "HALF" and objective == "b":
                raise RuntimeError("second objective never returns")
            v = {"HALF": 0.99, "X": 0.6, "Y": 0.5, "Z": 0.4}[candidate]
            return v if objective == "a" else 1.0 - v
    d = DiscoveryLoop(_TwoObj(), replicates=2).run(["HALF", "X", "Y", "Z"], objectives=["a", "b"],
                                                   rounds=2, early_stop=False)
    assert d.best != "HALF"
    assert "HALF" not in {c for c, _, _ in d.pareto}
    assert "HALF" not in {c for c, _, _ in d.leaderboard}


def test_no_candidate_measured_on_every_objective_names_no_winner():
    class _BrokenSecond(StubSimulator):
        def __init__(self):
            super().__init__(noise=0.0, objectives=("a", "b"))

        def evaluate(self, candidate, *, objective="a", seed=0, fidelity=None):
            if objective == "b":
                raise RuntimeError("broken")
            return 0.5
    d = DiscoveryLoop(_BrokenSecond(), replicates=1).run(["A", "B"], objectives=["a", "b"], rounds=1)
    assert d.best == ""
    assert any("measured on every objective" in c for c in d.caveats)


def test_raising_generator_does_not_abort_the_run():
    class _Boom:
        name = "boom"

        def propose(self, leaders, k):
            raise RuntimeError("generator exploded")
    d = DiscoveryLoop(StubSimulator(noise=0.01), generator=_Boom(), generate_k=4).run(
        ["a", "b", "c"], objective="quality", rounds=3, early_stop=False)
    assert d.best in ("a", "b", "c") and d.generated == 0
    cav = [c for c in d.caveats if "Generator boom" in c]
    assert len(cav) == 1 and "failed on 2 call(s)" in cav[0] and "generator exploded" in cav[0]


def test_llm_generator_failures_are_reported_once():
    # LLMGenerator swallows an LLM error (returns [] and counts it), so a run labelled
    # generator='llm' with zero proposals looked like rank-only
    class _DeadLLM:
        def complete(self, prompt, **kw):
            raise ConnectionError("llm down")
    gen = LLMGenerator(_DeadLLM())
    d = DiscoveryLoop(StubSimulator(noise=0.01), generator=gen, generate_k=4).run(
        ["a", "b", "c"], objective="quality", rounds=3, early_stop=False)
    cav = [c for c in d.caveats if "Generator llm" in c]
    assert len(cav) == 1 and "failed on 2 call(s)" in cav[0] and "llm down" in cav[0]
    # a second run on the same generator reports only its own failures
    d2 = DiscoveryLoop(StubSimulator(noise=0.01), generator=gen, generate_k=4).run(
        ["a", "b", "c"], objective="quality", rounds=2, early_stop=False)
    assert any("failed on 1 call(s)" in c for c in d2.caveats)


# ---------- One scheduler per run ----------
class _NoisyCountingSim(StubSimulator):
    """Non-deterministic oracle (fresh random noise per call) that counts its calls."""
    def __init__(self):
        super().__init__(noise=0.0)
        self.calls = 0
        self._rng = random.Random(7)

    def evaluate(self, candidate, *, objective="quality", seed=0, fidelity=None):
        self.calls += 1
        return self.true_value(candidate, objective) + self._rng.gauss(0.0, 0.05)


def test_second_run_on_one_loop_calls_the_oracle_again():
    sim = _NoisyCountingSim()
    loop = DiscoveryLoop(sim, replicates=2)
    cands = [f"c{i:02d}" for i in range(12)]
    loop.run(cands, objective="quality", rounds=3, batch=4, early_stop=False)
    first = sim.calls
    cache0 = len(loop.scheduler._cache)
    loop.run(cands, objective="quality", rounds=3, batch=4, early_stop=False)
    assert sim.calls - first > 0                    # was 0: every result replayed from the cache
    assert len(loop.scheduler._cache) == cache0     # the loop-level cache does not grow


def test_plain_stub_runs_are_identical_across_repeated_runs():
    loop = DiscoveryLoop(StubSimulator(noise=0.05), replicates=3)
    cands = [f"c{i:02d}" for i in range(12)]
    a = loop.run(cands, objective="quality", rounds=3, batch=4)
    b = loop.run(cands, objective="quality", rounds=3, batch=4)
    assert (a.best, a.estimate, a.stat_gate) == (b.best, b.estimate, b.stat_gate)
