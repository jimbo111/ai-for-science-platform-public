"""Phase 3 — differential-privacy accountant + secure-aggregation skeleton."""
from __future__ import annotations

import math
import random

import pytest

from aiscience.federated.privacy import (
    DPAccountant,
    PrivacyBudgetExceeded,
    laplace_mean,
    secure_sum,
)


def test_accountant_spends_and_blocks_over_budget():
    acc = DPAccountant(epsilon_budget=1.0)
    acc.spend(0.4)
    assert math.isclose(acc.remaining(), 0.6)
    acc.spend(0.6)
    assert math.isclose(acc.remaining(), 0.0)
    with pytest.raises(PrivacyBudgetExceeded):
        acc.spend(0.01)                          # composition: epsilons add, budget is hard


def test_laplace_mean_is_unbiased_and_scales_with_epsilon():
    vals = [0.2, 0.4, 0.6, 0.8, 0.5, 0.3, 0.7, 0.5]
    true_mean = sum(vals) / len(vals)
    rng = random.Random(7)
    draws_hi = [laplace_mean(vals, epsilon=2.0, bounds=(0.0, 1.0), rng=rng) for _ in range(4000)]
    draws_lo = [laplace_mean(vals, epsilon=0.2, bounds=(0.0, 1.0), rng=rng) for _ in range(4000)]
    emp = sum(draws_hi) / len(draws_hi)
    assert abs(emp - true_mean) < 0.02                       # unbiased
    std = lambda xs, m: math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))
    assert std(draws_lo, true_mean) > std(draws_hi, true_mean)  # less epsilon -> more noise


def test_laplace_mean_clamps_out_of_range_values():
    # an out-of-bounds value can't blow up sensitivity — it's clamped into [lo, hi] first
    rng = random.Random(1)
    noiseless = [laplace_mean([0.5, 0.5], epsilon=1e9, bounds=(0.0, 1.0), rng=rng) for _ in range(50)]
    clamped = [laplace_mean([0.5, 99.0], epsilon=1e9, bounds=(0.0, 1.0), rng=rng) for _ in range(50)]
    assert abs(sum(noiseless) / 50 - 0.5) < 1e-3
    assert abs(sum(clamped) / 50 - 0.75) < 1e-3              # 99 -> clamped to 1.0 => mean (0.5+1)/2


def test_laplace_mean_is_finite_on_a_boundary_draw():
    # _laplace returned ±inf when rng.random() hit exactly 0.0 or 1.0
    # (log(0)), so one unlucky draw silently destroyed the DP release. Noise must stay finite.
    import math

    class _FixedRng:
        def __init__(self, v): self.v = v
        def random(self): return self.v
    for v in (0.0, 1.0):                                     # the two boundary draws (u = v - 0.5)
        out = laplace_mean([0.5, 0.5], epsilon=1.0, bounds=(0.0, 1.0), rng=_FixedRng(v))
        assert math.isfinite(out)


def test_secure_sum_equals_plain_sum():
    vals = [3.0, -1.5, 2.25, 10.0]
    total, shares = secure_sum(vals, rng=random.Random(42))
    assert abs(total - sum(vals)) < 1e-6
    assert len(shares) == len(vals)


def test_secure_sum_hides_each_partys_value():
    # the aggregator only sees masked shares; no masked share equals the party's true value
    vals = [3.0, -1.5, 2.25, 10.0]
    _, shares = secure_sum(vals, rng=random.Random(42))
    assert all(abs(y - x) > 1e-6 for y, x in zip(shares, vals))


def test_secure_sum_needs_at_least_two_parties():
    with pytest.raises(ValueError):
        secure_sum([1.0], rng=random.Random(0))             # can't aggregate-hide a lone party


def test_accountant_release_mean_spends_budget():
    acc = DPAccountant(epsilon_budget=1.0)
    rng = random.Random(3)
    acc.release_mean([0.5, 0.5, 0.5], epsilon=0.5, bounds=(0.0, 1.0), rng=rng)
    assert math.isclose(acc.remaining(), 0.5)


def test_release_mean_does_not_burn_budget_on_invalid_or_unaffordable_query():
    # A malformed query (no values) or an over-budget query must NOT debit epsilon
    acc = DPAccountant(epsilon_budget=1.0)
    with pytest.raises(ValueError):
        acc.release_mean([], epsilon=0.5, bounds=(0.0, 1.0), rng=random.Random(0))
    assert acc.remaining() == 1.0                        # invalid query burned nothing
    with pytest.raises(PrivacyBudgetExceeded):
        acc.release_mean([0.5], epsilon=2.0, bounds=(0.0, 1.0), rng=random.Random(0))
    assert acc.remaining() == 1.0                        # over-budget query burned nothing
    # Malformed bounds (hi < lo) must also be rejected BEFORE spending epsilon
    with pytest.raises(ValueError):
        acc.release_mean([0.5], epsilon=0.3, bounds=(1.0, 0.0), rng=random.Random(0))
    assert acc.remaining() == 1.0


# ---- Malformed inputs are refused before any budget is spent ----

_NAN, _INF = float("nan"), float("inf")
_GOOD = {"values": [0.5, 0.2], "epsilon": 0.5, "bounds": (0.0, 1.0)}


def _bad_queries():
    out = []
    for eps in (_NAN, _INF, "0.5", 0.0, -0.1, True):
        out.append(("epsilon", {**_GOOD, "epsilon": eps}))
    for vals in ((v for v in [0.5, 0.2]), ["0.5", "0.2"], [None, 0.2], "abc", [1.0, _NAN],
                 [1.0, _INF], [True, 0.2], {"a": 0.5}, b"ab", 0.5):
        out.append(("values", {**_GOOD, "values": vals}))
    for b in ((0.0, _INF), (_NAN, 1.0), (0.0, 1.0, 2.0), ("0", "1"), (1.0, 0.0), 1.0, (0.0,)):
        out.append(("bounds", {**_GOOD, "bounds": b}))
    return out


@pytest.mark.parametrize("what,q", _bad_queries(), ids=lambda x: x if isinstance(x, str) else None)
def test_malformed_query_raises_valueerror_and_spends_nothing(what, q):
    acc = DPAccountant(epsilon_budget=1.0)
    with pytest.raises(ValueError):
        acc.release_mean(q["values"], q["epsilon"], q["bounds"], random.Random(0))
    assert acc.spent == 0.0
    with pytest.raises(ValueError):                      # the bare mechanism refuses it too
        laplace_mean(q["values"], q["epsilon"], q["bounds"], random.Random(0))


def test_missing_rng_spends_nothing():
    acc = DPAccountant(epsilon_budget=1.0)
    with pytest.raises(ValueError):
        acc.release_mean([0.5, 0.2], 0.5, (0.0, 1.0), None)
    assert acc.spent == 0.0


def test_nan_spend_cannot_disable_the_accountant():
    # before: spend(nan) left spent=nan, after which every comparison was False and any spend passed
    acc = DPAccountant(epsilon_budget=1.0)
    for bad in (_NAN, _INF, "0.5", -0.1):
        with pytest.raises(ValueError):
            acc.spend(bad)
    assert acc.spent == 0.0
    with pytest.raises(PrivacyBudgetExceeded):
        acc.spend(100.0)


@pytest.mark.parametrize("budget", [_NAN, _INF, -1.0, "1.0", True])
def test_accountant_budget_must_be_finite_and_non_negative(budget):
    with pytest.raises(ValueError):
        DPAccountant(budget)


def test_zero_budget_admits_no_positive_spend():
    acc = DPAccountant(0.0)
    with pytest.raises(PrivacyBudgetExceeded):
        acc.release_mean([0.5], 1e-12, (0.0, 1.0), random.Random(0))
    assert acc.spent == 0.0


def test_numpy_values_are_accepted():
    np = pytest.importorskip("numpy")
    # numpy arrays are materialised to a list (a `not values` truthiness test would raise on them)
    acc = DPAccountant(1.0)
    out = acc.release_mean(np.array([0.5, 0.5]), 0.5, (0.0, 1.0), random.Random(0))
    assert math.isfinite(out) and acc.spent == 0.5
    assert abs(laplace_mean(np.array([0.5, 0.5]), 1e9, (0.0, 1.0), random.Random(0)) - 0.5) < 1e-6


# ---- The tests detect a wrong noise scale or a missing mask ----

def test_laplace_noise_has_the_calibrated_scale_and_shape():
    # Laplace(0, b) with b = (hi - lo) / (n * epsilon): variance 2b^2, median |X| = b ln 2, P(X>0) = 1/2.
    rng = random.Random(20261125)
    vals = [0.2, 0.4, 0.6, 0.8, 0.5, 0.3, 0.7, 0.5]           # all inside bounds: the clamp is a no-op
    n, eps, lo, hi = len(vals), 0.5, 0.0, 1.0
    mean = sum(vals) / n
    b = (hi - lo) / (n * eps)
    draws = 200_000
    noise = [laplace_mean(vals, eps, (lo, hi), rng) - mean for _ in range(draws)]
    var = sum(x * x for x in noise) / draws
    assert abs(var / (2 * b * b) - 1.0) < 0.05
    med = sorted(abs(x) for x in noise)[draws // 2]
    assert abs(med / (b * math.log(2)) - 1.0) < 0.03
    assert abs(sum(1 for x in noise if x > 0) / draws - 0.5) < 0.01


def test_secure_sum_shares_carry_mask_sized_offsets():
    vals = [3.0, -1.5, 2.25, 10.0]
    offs = []
    for seed in range(500):
        total, shares = secure_sum(vals, rng=random.Random(seed))
        assert abs(total - sum(vals)) < 1e-6
        offs.append(shares[0] - vals[0])
    m = sum(offs) / len(offs)
    sd = math.sqrt(sum((o - m) ** 2 for o in offs) / len(offs))
    assert sd > 1e5                                       # masked on the order of the 1e6 mask range
    assert abs(m) < 2e5                                   # zero-mean offsets (~4.5 standard errors)
