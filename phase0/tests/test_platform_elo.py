"""Phase 2 — Elo tournament ranking."""
from __future__ import annotations

import pytest

from aiscience.platform.elo import EloRanker


def test_elo_ranks_by_value():
    items = [f"i{k}" for k in range(8)]
    val = {f"i{k}": k / 8.0 for k in range(8)}                 # i7 best, i0 worst
    ranked = EloRanker().rank_by_value(items, lambda x: val[x], rounds=8)
    order = [x for x, _ in ranked]
    assert order[0] == "i7" and order[-1] == "i0"             # best/worst at the ends
    assert set(order[:3]) == {"i7", "i6", "i5"}               # top-3 Elo == top-3 by value
    assert ranked[0][1] > ranked[-1][1]                       # ratings spread


def test_elo_is_deterministic():
    items = ["a", "b", "c", "d"]
    val = {"a": 1, "b": 2, "c": 3, "d": 4}
    r = EloRanker()
    assert r.rank_by_value(items, lambda x: val[x]) == r.rank_by_value(items, lambda x: val[x])


def test_elo_robust_to_noisy_judge():
    # a mostly-correct but noisy comparator should still put the clear best on top
    items = [f"x{k}" for k in range(10)]
    val = {f"x{k}": k for k in range(10)}

    import hashlib

    def _stable(a, b):                       # deterministic across processes (Python hash() is salted)
        return int(hashlib.sha256(f"{a}|{b}".encode()).hexdigest()[:8], 16)

    def noisy(a, b):
        # correct 80% of the time, deterministically (stable hash, no RNG)
        flip = (_stable(a, b) % 5 == 0)
        better = val[a] > val[b]
        return 0.0 if (better == flip) else 1.0
    order = [x for x, _ in EloRanker().rank(items, noisy, rounds=12)]
    assert order[0] in ("x9", "x8")                           # clear winner near the top


def test_elo_edge_cases():
    r = EloRanker()
    assert r.rank([], lambda a, b: 0.5) == []
    assert r.rank(["solo"], lambda a, b: 0.5) == [("solo", 1500.0)]


def test_rank_detailed_defaults_match_rank_and_report_rd():
    # rank_detailed with defaults must give the SAME ratings as rank() (RD is tracked, not fed back
    # into the update) and expose a rating deviation that SHRINKS with more matches.
    items = [f"i{k}" for k in range(6)]
    val = {f"i{k}": k for k in range(6)}
    r = EloRanker()
    cmp = EloRanker.value_comparator(lambda x: val[x])
    plain = r.rank(items, cmp, rounds=6)
    detailed = r.rank_detailed(items, cmp, rounds=6)
    assert [(x, rt) for x, rt, _ in detailed] == plain          # identical ratings + order
    few = r.rank_detailed(items, cmp, rounds=1)
    many = r.rank_detailed(items, cmp, rounds=8)
    rd_few = dict((x, rd) for x, _, rd in few)
    rd_many = dict((x, rd) for x, _, rd in many)
    assert all(rd_many[x] < rd_few[x] for x in items)           # more matches -> lower uncertainty


def test_elo_asymmetric_k_weights_stronger_evidence_more():
    # a comparator may return (score, weight); a match backed by a real experimental outcome (weight
    # 3) should move ratings more than a cheap debate (weight 1) for the same verdict.
    def cheap(a, b):
        return (1.0, 1.0) if a == "A" else (0.0, 1.0)           # A always beats B, weak evidence
    def strong(a, b):
        return (1.0, 3.0) if a == "A" else (0.0, 3.0)           # same verdict, strong evidence
    a_cheap = dict((x, rt) for x, rt, _ in EloRanker().rank_detailed(["A", "B"], cheap, rounds=1))
    a_strong = dict((x, rt) for x, rt, _ in EloRanker().rank_detailed(["A", "B"], strong, rounds=1))
    assert a_strong["A"] > a_cheap["A"]                         # stronger evidence -> larger rating gain


def test_elo_swap_average_cancels_position_bias():
    # a judge that ALWAYS prefers whichever item is presented first is pure position bias; with
    # swap_average the two orders cancel to a draw, so neither item gains over the other.
    def first_wins(a, b):
        return 1.0                                              # "the first argument is better" — always
    ranked = EloRanker().rank_detailed(["A", "B"], first_wins, rounds=4, swap_average=True)
    ratings = dict((x, rt) for x, rt, _ in ranked)
    assert abs(ratings["A"] - ratings["B"]) < 1e-9             # bias cancelled -> tie


def test_elo_citation_integrity_penalty_demotes_shaky_provenance():
    # two equally-valued items; the one with fabricated/unverified citations is docked rating and
    # gains uncertainty, so a well-grounded hypothesis outranks an equally-rated sketchy one.
    val = {"good": 0.8, "shaky": 0.8}
    integrity = {"shaky": 1.0}                                  # fully fabricated citation set
    ranked = EloRanker(penalty_scale=150.0).rank_by_value_detailed(
        ["good", "shaky"], lambda c: val[c], rounds=4, integrity=integrity)
    by = {c: (rt, rd) for c, rt, rd in ranked}
    assert ranked[0][0] == "good"                              # penalty flips the tie to the grounded one
    assert by["shaky"][0] < by["good"][0] - 100                # ~penalty_scale points docked
    assert by["shaky"][1] > by["good"][1]                      # and higher rating deviation


def test_elo_weight_robustness_no_overflow_and_zero_weight_keeps_rd():
    # a huge evidence weight must not overflow the expected-score exponent
    # (10**x), and a zero-weight (non-decisive) match must not shrink rating deviation.
    def huge(a, b):
        return (1.0, 1e9) if a == "A" else (0.0, 1e9)
    ranked = EloRanker().rank_detailed(["A", "B"], huge, rounds=6)   # must NOT raise OverflowError
    assert ranked[0][0] == "A" and len(ranked) == 2
    def zero(a, b):
        return (0.5, 0.0)
    rz = EloRanker().rank_detailed(["A", "B"], zero, rounds=4)
    assert all(abs(rd - 350.0) < 1e-9 for _, _, rd in rz)          # rd0 untouched by non-decisive matches


def test_elo_degenerate_offset_round_plays_each_pair_once():
    # When off == n/2 (even n) the rotating schedule paired i with i+n/2
    # for ALL i, so each pair was played twice that round (the complement pairings skipped) —
    # wasted comparisons. A round must play each unordered pair at most once.
    n = 4
    items = [f"x{k}" for k in range(n)]
    calls: list = []
    EloRanker().rank(items, lambda a, b: (calls.append(frozenset((a, b))) or 0.5), rounds=2)
    # round 0 (off=1): 4 distinct pairs; round 1 (off=2 == n/2): 2 distinct pairs, NOT 4 (no replay)
    assert len(calls) == 4 + 2
    round1 = calls[4:]
    assert len(round1) == 2 and len(set(round1)) == 2          # the degenerate round: no duplicate
    # no self-pairings ever, for any n
    for m in range(2, 7):
        its = [f"y{k}" for k in range(m)]
        seen: list = []
        EloRanker().rank(its, lambda a, b: (seen.append((a, b)) or 0.5), rounds=6)
        assert all(a != b for a, b in seen)


def test_rank_expected_matches_the_mean_order_and_ignores_input_order():
    import random

    from aiscience.reasoning.belief import Estimate
    rng = random.Random(11)
    est = {f"i{k}": Estimate(rng.random(), 0.2, 3) for k in range(10)}
    cmp = EloRanker.belief_comparator(est)
    items = list(est)
    ref = EloRanker().rank_expected(items, cmp)
    assert [x for x, _ in ref] == sorted(est, key=lambda x: -est[x].mean)
    for _ in range(20):
        rng.shuffle(items)
        assert EloRanker().rank_expected(items, cmp) == ref


def test_rank_expected_edge_cases_and_scale():
    r = EloRanker()
    assert r.rank_expected([], lambda a, b: 0.5) == []
    assert r.rank_expected(["solo"], lambda a, b: 1.0) == [("solo", 1500.0)]
    ties = r.rank_expected(["b", "a"], lambda a, b: 0.5)
    assert ties == [("a", 1500.0), ("b", 1500.0)]                # ties broken by name
    # A beats B with probability 0.76 -> about +200 / -200 Elo (400 * log10(0.76/0.24))
    out = dict(r.rank_expected(["A", "B"], lambda a, b: 0.76 if a == "A" else 0.24))
    assert out["A"] == pytest.approx(1700.3, abs=0.5) and out["B"] == pytest.approx(1299.7, abs=0.5)
    sure = dict(r.rank_expected(["A", "B"], lambda a, b: 1.0 if a == "A" else 0.0))
    assert sure["A"] < 1500 + 400 * 6.1                          # clamped, finite
