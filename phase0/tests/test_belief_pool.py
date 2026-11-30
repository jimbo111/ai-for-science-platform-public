"""Belief pool restriction, GP predict memoization, and replicate aggregation.

The loop prunes `valid` to `max_pool` each round, but a Belief keeps every key it
was ever asked about, so `most_informative_next()` could hand back a candidate the
loop had already discarded. `pool=` restricts the ranking to the live pool.
"""
from __future__ import annotations

import numpy as np
import pytest

from aiscience.discovery.surrogate import GPBelief, HashFeaturizer
from aiscience.reasoning.belief import SimpleBelief


# --- (a) SimpleBelief: pool restriction -------------------------------------------

def test_simple_belief_next_respects_pool():
    b = SimpleBelief(exploration=1.0)
    for c in ["in1", "in2", "pruned"]:
        b.register(c, prior_mean=0.5, prior_std=0.5)
    # the pruned candidate has by far the highest UCB (untested, huge prior mean)
    b.register("pruned_hi", prior_mean=5.0, prior_std=0.5)
    for _ in range(3):
        b.update("in1", 0.4)
        b.update("in2", 0.6)
    assert b.most_informative_next() == "pruned_hi"                  # unrestricted: the pruned one wins
    pool = ["in1", "in2"]
    for _ in range(5):
        assert b.most_informative_next(pool=pool) in pool
    assert b.most_informative_next(pool=[]) is None


def test_simple_belief_next_prefers_uncertain_within_pool():
    b = SimpleBelief(exploration=1.0)
    b.register("tested", prior_mean=0.5, prior_std=0.5)
    b.register("untested", prior_mean=0.5, prior_std=0.5)
    for _ in range(6):
        b.update("tested", 0.5)                                       # std collapses to 0
    assert b.most_informative_next(pool=["tested", "untested"]) == "untested"


# --- (b) GPBelief: pool restriction -----------------------------------------------

def test_gp_belief_next_respects_pool():
    gp = GPBelief(HashFeaturizer(dim=128), noise=0.02)
    for c in ["AAAA", "AAAB", "ZZZZ"]:
        gp.register(c)
    gp.update("AAAA", 0.2)
    gp.update("AAAB", 0.2)
    gp.update("ZZZZ", 0.9)
    gp.register("ZZZY")                       # untested, close to the best -> highest UCB
    assert gp.most_informative_next() == "ZZZY"
    pool = ["AAAA", "AAAB"]
    assert gp.most_informative_next(pool=pool) in pool
    assert gp.most_informative_next(pool=[]) is None


# --- (c) GPBelief: predict memoization --------------------------------------------

def _wrap_counter(monkeypatch, gp):
    calls = {"n": 0}
    orig = gp._predict_uncached

    def counted(c):
        calls["n"] += 1
        return orig(c)

    monkeypatch.setattr(gp, "_predict_uncached", counted)
    return calls


def test_gp_predict_memo_solves_once_per_candidate_per_fit(monkeypatch):
    gp = GPBelief(HashFeaturizer(dim=128))
    cands = [f"C{i}" for i in range(10)]
    for i, c in enumerate(cands):
        gp.register(c)
        gp.update(c, i / 10.0)
    calls = _wrap_counter(monkeypatch, gp)
    first = {c: gp.predict(c) for c in cands}
    for _ in range(3):                                                # the loop sorts the pool 3x a round
        for c in cands:
            assert gp.predict(c) == first[c]                          # identical Estimate objects
    assert calls["n"] == len(cands)                                   # one solve per candidate per epoch

    gp.update("C0", 1.0)                                              # changes the posterior
    after = gp.predict("C0")
    assert after.mean > first["C0"].mean and after.n == 2             # cache was invalidated
    assert calls["n"] == len(cands) + 1


def test_gp_predict_memo_matches_uncached_recompute():
    gp = GPBelief(HashFeaturizer(dim=128))
    for i in range(30):
        c = f"CAND{i:03d}"
        gp.register(c)
        gp.update(c, (i % 5) / 5.0)
    for c in ["CAND000", "CAND017", "CAND029", "UNSEEN-XYZ"]:
        cached = gp.predict(c)
        cached_again = gp.predict(c)
        fresh = gp._predict_uncached(c)
        assert cached is cached_again
        assert abs(cached.mean - fresh.mean) < 1e-12
        assert abs(cached.std - fresh.std) < 1e-12
        assert cached.n == fresh.n


def test_gp_register_after_predict_does_not_leave_stale_n():
    gp = GPBelief(HashFeaturizer(dim=64))
    gp.register("a"); gp.update("a", 0.3)
    assert gp.predict("b").n == 0
    gp.register("b")
    assert gp.predict("b").n == 0
    gp.update("b", 0.7)
    assert gp.predict("b").n == 1


# --- (d) GPBelief: replicate aggregation ------------------------------------------

def test_gp_replicates_collapse_to_one_row_per_candidate():
    gp = GPBelief(HashFeaturizer(dim=128))
    for c in ["x1", "x2", "x3"]:
        gp.register(c)
    for v in (0.4, 0.5, 0.6):
        gp.update("x1", v)                                            # 3 replicates
    gp.update("x2", 0.9)
    gp.update("x3", 0.1)
    gp.predict("x1")                                                  # forces the fit
    assert gp._X.shape[0] == 3                                        # distinct candidates, not 5 rows
    assert gp.predict("x1").n == 3


def test_gp_replicate_aggregation_equals_duplicate_row_posterior():
    """n noisy observations of one input == one observation of their mean with
    noise/n. The aggregated fit must reproduce the duplicate-row GP exactly."""
    gp = GPBelief(HashFeaturizer(dim=128), noise=0.08)
    obs = [("p", 0.4), ("q", 0.9), ("p", 0.6), ("r", 0.1), ("p", 0.5), ("q", 0.7)]
    for c, v in obs:
        gp.register(c)
        gp.update(c, v)
    # reference: the pre-aggregation model, duplicate rows + scalar jitter
    X = np.asarray([gp._feat(c) for c, _ in obs], dtype=np.float32)
    y = np.asarray([v for _, v in obs], dtype=np.float64)
    K = gp._tanimoto(X, X) + (gp.noise ** 2 + 1e-6) * np.eye(len(y))
    for cand in ["p", "q", "r", "UNSEEN"]:
        x = gp._feat(cand)[None, :]
        ks = gp._tanimoto(X, x)[:, 0]
        ref_mean = gp.prior_mean + ks @ np.linalg.solve(K, y - gp.prior_mean)
        ref_var = gp.signal_var - ks @ np.linalg.solve(K, ks)
        e = gp.predict(cand)
        assert e.mean == pytest.approx(ref_mean, abs=1e-9)
        assert e.std == pytest.approx(np.sqrt(max(ref_var, 1e-9)), abs=1e-9)


# --- SimpleBelief variance via Welford's running mean / m2 -----------------

def _sb(values):
    b = SimpleBelief()
    for v in values:
        b.update("x", v)
    return b.predict("x")


def test_simple_belief_std_survives_large_offset():
    e = _sb([1e8 + 1, 1e8 + 2, 1e8 + 3])
    assert e.mean == pytest.approx(1e8 + 2)
    assert abs(e.std - 0.5773502691896258) < 1e-6        # sumsq/n - mean**2 cancelled to 0.0


def test_simple_belief_identical_observations_have_zero_std():
    assert _sb([0.7, 0.7, 0.7]).std == 0.0               # was 9.1e-09 from cancellation


def test_simple_belief_std_is_finite_for_huge_values():
    import math
    # sumsq overflowed to inf and inf - inf made the std NaN. (Distinct values this large have
    # deviations whose square overflows any variance formula, so the case is identical values.)
    e = _sb([1e200, 1e200, 1e200])
    assert math.isfinite(e.std) and math.isfinite(e.mean)
    assert e.std == 0.0 and e.mean == 1e200


def test_simple_belief_welford_matches_two_pass_sem():
    import random
    import statistics
    rng = random.Random(3)
    for n in (2, 3, 7, 40):
        xs = [rng.random() for _ in range(n)]
        e = _sb(xs)
        assert e.mean == pytest.approx(statistics.fmean(xs), abs=1e-12)
        assert e.std == pytest.approx(statistics.stdev(xs) / n ** 0.5, abs=1e-12)
    assert _sb([0.4]).std == pytest.approx(1.0 / 2 ** 0.5)   # n == 1: prior_std / sqrt(2)


# --- Confidence weighs the runner-up's uncertainty -----------------------------
def test_simple_belief_uncertain_runner_up_blocks_confidence():
    # a=[0.7]*3 (std 0), b=[0.2, 0.9] (mean 0.55, SEM 0.35): the lead 0.15 clears the 0.1 margin
    # but not 2 combined standard deviations, so this is not a confident lead (was True).
    b = SimpleBelief()
    for v in (0.7, 0.7, 0.7):
        b.update("a", v)
    for v in (0.2, 0.9):
        b.update("b", v)
    assert b.confident_enough() is False


def test_simple_belief_clear_lead_stays_confident():
    b = SimpleBelief()
    for i in range(10):
        b.update("A", 0.9 + 0.01 * (i % 2))
        b.update("B", 0.5 + 0.01 * (i % 2))
        b.update("C", 0.3 + 0.01 * (i % 2))
    assert b.confident_enough() is True


def test_lead_is_confident_rule():
    from aiscience.reasoning.belief import Estimate, lead_is_confident
    assert lead_is_confident(Estimate(0.9, 0.05, 3), None) is True
    assert lead_is_confident(Estimate(0.9, 0.05, 0), None) is False
    assert lead_is_confident(Estimate(0.9, 0.3, 3), None) is False                  # std > max_std
    assert lead_is_confident(Estimate(float("nan"), 0.0, 3), Estimate(0.1, 0.0, 3)) is False
    assert lead_is_confident(Estimate(0.9, 0.01, 3), Estimate(0.5, 0.01, 3)) is True
    assert lead_is_confident(Estimate(0.9, 0.01, 3), Estimate(0.85, 0.0, 3)) is False  # < margin
    assert lead_is_confident(Estimate(0.9, 0.1, 3), Estimate(0.7, 0.1, 3)) is False    # < 2 sd
    assert lead_is_confident(Estimate(0.9, 0.1, 3), Estimate(0.7, float("nan"), 3)) is False


def test_gp_confidence_uses_the_shared_rule():
    # GPBelief applies the same rule: an uncertain runner-up blocks the verdict there too.
    from aiscience.reasoning.belief import Estimate, lead_is_confident
    b = GPBelief(HashFeaturizer(64))
    for c, vals in (("aa", (0.9, 0.9, 0.9)), ("zz", (0.2,))):
        b.register(c)
        for v in vals:
            b.update(c, v)
    top, second = b.predict("aa"), b.predict("zz")
    assert b.confident_enough() == lead_is_confident(top, second)
    assert b.confident_enough() == (top.mean - second.mean >= max(0.1, 2 * (top.std ** 2 + second.std ** 2) ** 0.5))


def test_gp_confidence_blocks_a_margin_only_lead():
    # The lead clears the 0.1 margin but not 2 combined standard deviations: the old
    # margin-only rule would stop here, the shared z=2 rule must not.
    b = GPBelief(HashFeaturizer(64))
    for c, vals in (("aa", (0.9, 0.9, 0.9)), ("zz", (0.75,))):
        b.register(c)
        for v in vals:
            b.update(c, v)
    top, second = b.predict("aa"), b.predict("zz")
    assert top.mean > second.mean                       # "aa" is the leader
    assert top.std <= 0.2                               # max_std is not what blocks it
    lead = top.mean - second.mean
    assert lead >= 0.1                                  # margin-only rule: confident
    assert lead < 2 * (top.std ** 2 + second.std ** 2) ** 0.5   # z=2 rule: not confident
    assert b.confident_enough() is False
