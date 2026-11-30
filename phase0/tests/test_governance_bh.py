"""The one Benjamini-Hochberg implementation (discovery/governance.py) validates its
arguments, coerces malformed p-values to "no evidence", keeps a p exactly on the step-up
boundary, and reports the unrounded portfolio threshold."""
import math

import numpy as np
import pytest

from aiscience.discovery.governance import _coerce_p, benjamini_hochberg, portfolio_fdr


@pytest.mark.parametrize("kwargs", [
    {"dependence": "arbitary"},          # a typo must not run plain BH silently
    {"dependence": "positive"},
    {"q": 2.0},                          # out of range (would reject everything)
    {"q": float("nan")},
    {"q": 0},
    {"q": 0.0},
    {"q": 1.0},
    {"q": -0.1},
    {"q": True},
    {"q": "0.05"},
    {"q": None},
])
def test_bh_rejects_invalid_q_and_dependence(kwargs):
    args = {"q": 0.05, "dependence": "independent", **kwargs}
    with pytest.raises(ValueError):
        benjamini_hochberg([0.01, 0.04, 0.03], **args)
    with pytest.raises(ValueError):                 # validated even for an empty family
        benjamini_hochberg([], **args)


def test_bh_accepts_numpy_q_and_both_dependence_values():
    assert benjamini_hochberg([0.01, 0.04, 0.03], np.float64(0.05)) == [True, True, True]
    assert benjamini_hochberg([0.01, 0.04, 0.03], 0.05, dependence="arbitrary") == [False, False, False]


def test_bh_keeps_a_p_exactly_on_the_boundary():
    # rank 7 of 10 at q=0.2: (7/10)*0.2 == 0.13999999999999999 in floats, so p=0.14 was lost
    p = [0.001] * 6 + [0.14] + [0.9] * 3
    rej = benjamini_hochberg(p, q=0.2)
    assert rej[6] is True
    assert rej == [True] * 7 + [False] * 3


@pytest.mark.parametrize("bad", [None, "0.01", b"0.01", True, False, np.bool_(True), np.bool_(False),
                                 float("nan"), float("inf"), -float("inf"), -0.01, 1.5, object()])
def test_coerce_p_maps_malformed_values_to_no_evidence(bad):
    assert _coerce_p(bad) == 1.0


def test_numpy_false_is_not_a_zero_p_value():
    # numpy 2 names the type `bool`, not `bool_`, so a name test let np.False_ through as p=0
    assert benjamini_hochberg([np.False_, 0.5], q=0.05) == [False, False]
    assert benjamini_hochberg([np.True_, 0.5], q=0.05) == [False, False]


def test_coerce_p_keeps_valid_values_including_exact_zero():
    assert _coerce_p(0.0) == 0.0               # binom_p_value_ge can legitimately underflow to 0
    assert _coerce_p(1) == 1.0
    assert _coerce_p(np.float32(0.25)) == 0.25
    assert _coerce_p(0.03) == 0.03
    assert _coerce_p(np.float64(0.0)) == 0.0
    assert _coerce_p(np.float32(0.0)) == 0.0
    assert _coerce_p(np.int64(0)) == 0.0 and _coerce_p(np.int64(1)) == 1.0
    assert _coerce_p(np.float64(0.04)) == 0.04


def test_bh_out_of_range_p_cannot_be_rejected():
    assert benjamini_hochberg([-0.5, 0.001, 7.0], q=0.05) == [False, True, False]


def test_portfolio_fdr_threshold_is_unrounded_or_none():
    assert portfolio_fdr([1e-12])["threshold"] == 1e-12      # was round(.., 6) -> 0.0 with 1 promoted
    assert portfolio_fdr([1e-12])["n_promoted"] == 1
    assert portfolio_fdr([0.9])["threshold"] is None         # was 0.0, indistinguishable from p=0
    assert portfolio_fdr([])["threshold"] is None
    res = portfolio_fdr([0.0123456789, float("nan"), 0.9], q=0.05)
    assert res["threshold"] == 0.0123456789 and res["rejected"] == [True, False, False]
    assert not math.isnan(res["threshold"])


def test_portfolio_fdr_validates_q():
    with pytest.raises(ValueError):
        portfolio_fdr([0.01], q=5)
