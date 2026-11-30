"""Phase 2 — Elo over Belief estimates (uncertainty-aware pairwise outcomes).

`rank_by_value` uses a hard 0/1 comparator on the means and ignores uncertainty.
`rank_by_belief` instead feeds Elo the probability of superiority
P(a > b) = Phi((mu_a - mu_b) / sqrt(sd_a^2 + sd_b^2)), so an uncertain lead
produces a soft (near-0.5) outcome and earns little rating.
"""
from __future__ import annotations

from aiscience.platform.elo import EloRanker
from aiscience.reasoning.belief import Estimate


# --- (a) the comparator -------------------------------------------------------

def test_belief_comparator_equal_estimates_is_a_tie():
    cmp = EloRanker.belief_comparator({"a": Estimate(0.5, 0.1, 3), "b": Estimate(0.5, 0.1, 3)})
    assert cmp("a", "b") == 0.5
    assert cmp("b", "a") == 0.5


def test_belief_comparator_favours_higher_mean_and_is_symmetric():
    cmp = EloRanker.belief_comparator({"a": Estimate(0.7, 0.1, 3), "b": Estimate(0.5, 0.1, 3)})
    pab = cmp("a", "b")
    assert pab > 0.5
    assert abs(pab + cmp("b", "a") - 1.0) < 1e-12               # P(a>b) + P(b>a) = 1


def test_belief_comparator_uncertainty_shrinks_the_outcome_toward_tie():
    tight = EloRanker.belief_comparator({"a": Estimate(0.7, 0.01, 5), "b": Estimate(0.5, 0.01, 5)})
    noisy = EloRanker.belief_comparator({"a": Estimate(0.7, 1.0, 1), "b": Estimate(0.5, 1.0, 1)})
    assert tight("a", "b") > 0.99                                 # same gap, tiny std -> near-certain win
    assert 0.5 < noisy("a", "b") < 0.6                            # same gap, large std -> soft outcome
    assert abs(noisy("a", "b") - 0.5) < abs(tight("a", "b") - 0.5)


def test_belief_comparator_exact_value_matches_normal_cdf():
    # mu diff 0.3, combined sd sqrt(0.3^2 + 0.4^2) = 0.5 -> z = 0.6 -> Phi(0.6) = 0.72575
    cmp = EloRanker.belief_comparator({"a": Estimate(0.8, 0.3, 2), "b": Estimate(0.5, 0.4, 2)})
    assert abs(cmp("a", "b") - 0.7257469) < 1e-6


def test_belief_comparator_handles_zero_std_and_unknown_items():
    cmp = EloRanker.belief_comparator({"a": Estimate(0.6, 0.0, 9), "b": Estimate(0.5, 0.0, 9)})
    assert cmp("a", "b") > 0.999                                  # sd floor, no ZeroDivisionError
    assert cmp("a", "zzz-unknown") == 0.5                         # unknown item -> tie
    assert cmp("zzz-unknown", "a") == 0.5
    assert cmp("x", "y") == 0.5


# --- (b) the ranking differs from a plain mean sort ---------------------------

def _case():
    # mean sort says: noisy (0.60) > tight (0.58) > mids (0.40).
    # Belief says: noisy is a 1-observation guess (std 5.0) -- every match it plays
    # is ~a coin flip; tight (std 0.01) beats every mid with ~certainty.
    est = {
        "noisy": Estimate(0.60, 5.0, 1),
        "tight": Estimate(0.58, 0.01, 20),
    }
    for k in range(4):
        est[f"mid{k}"] = Estimate(0.40, 0.01, 20)
    items = ["noisy", "tight", "mid0", "mid1", "mid2", "mid3"]
    return items, est


def test_rank_by_belief_demotes_an_uncertain_leader_below_a_tight_runner_up():
    items, est = _case()
    ranked = EloRanker().rank_by_belief(items, est, rounds=6)
    order = [x for x, _ in ranked]
    assert order[0] == "tight"                                    # not the top MEAN
    assert order.index("tight") < order.index("noisy")
    # a hard comparator on the means (rank_by_value) puts noisy first
    by_mean = [x for x, _ in EloRanker().rank_by_value(items, lambda x: est[x].mean, rounds=6)]
    assert by_mean[0] == "noisy"
    assert order != by_mean


def test_rank_by_belief_rating_spread_reflects_uncertainty():
    items, est = _case()
    rating = dict(EloRanker().rank_by_belief(items, est, rounds=6))
    base = EloRanker().base
    # tight earned a lot from certain wins; noisy barely moved from base
    assert rating["tight"] - base > 5 * abs(rating["noisy"] - base)
    assert abs(rating["noisy"] - base) < 10.0
    # noisy is still above the mids: a weak-but-positive signal is kept, not erased
    for k in range(4):
        assert rating["noisy"] > rating[f"mid{k}"]


# --- (c) determinism -----------------------------------------------------------

def test_rank_by_belief_is_deterministic():
    items, est = _case()
    r = EloRanker()
    assert r.rank_by_belief(items, est) == r.rank_by_belief(items, est)
    assert r.rank_by_belief(items, est) == EloRanker().rank_by_belief(items, est)


def test_rank_by_belief_edge_cases():
    r = EloRanker()
    assert r.rank_by_belief([], {}) == []
    assert r.rank_by_belief(["solo"], {"solo": Estimate(0.9, 0.1, 1)}) == [("solo", 1500.0)]
    # all-unknown items: every match is a tie, nobody moves
    ranked = r.rank_by_belief(["p", "q", "s"], {})
    assert all(rating == 1500.0 for _, rating in ranked)
