"""Level-set boundary mapper: posterior math, straddle acquisition, and an end-to-end
map over the REAL baseline attack that must (a) concentrate evaluations on the boundary
and (b) recover a sensible n -> critical-h frontier.
"""
import math
import random

import pytest

from aiscience.discovery.boundary import (
    BoundaryMap,
    BoundaryMapper,
    ConfigStat,
    apply_fdr,
    binom_p_value_ge,
    conformalize_boundary,
)
from aiscience.discovery.lwe import LWEAttackSimulator, parse_config
from aiscience.discovery.lwe_instance import baseline_attack_backend


class FakeSim:
    """Bernoulli simulator from a truth table {candidate: p_crack}: evaluate returns 1.0 with
    probability p (deterministic per (candidate, seed)), 0.0 otherwise."""

    def __init__(self, truth, *, valid=None):
        self.truth = dict(truth)
        self.valid = valid
        self.calls = 0

    def is_valid(self, c):
        return (self.valid(c) if self.valid else parse_config(c) is not None)

    def true_value(self, c, objective="crack"):
        return self.truth.get(c, 0.0)

    def evaluate(self, c, *, objective="crack", seed=0, fidelity=None):
        self.calls += 1
        return 1.0 if random.Random(f"{c}|{seed}").random() < self.truth[c] else 0.0


def _old_binom(x, k, theta):
    x = max(0, min(int(x), int(k)))
    return sum(math.comb(k, j) * theta ** j * (1.0 - theta) ** (k - j) for j in range(x, k + 1))


def test_configstat_posterior_math():
    st = ConfigStat("x", trials=8, cracks=6)
    # Beta(1+6, 1+2) = Beta(7,3): mean = 7/10
    assert abs(st.mean - 0.7) < 1e-9
    assert st.std > 0
    lo, hi = st.interval()
    assert 0.0 <= lo < st.mean < hi <= 1.0
    # no trials -> uniform prior, mean 0.5
    assert abs(ConfigStat("y").mean - 0.5) < 1e-9


def test_straddle_prefers_boundary_over_settled():
    m = BoundaryMapper(LWEAttackSimulator(), threshold=0.5)
    near = ConfigStat("near", trials=10, cracks=5)      # p≈0.5 — on the boundary
    settled = ConfigStat("settled", trials=10, cracks=10)  # p≈1.0 — obviously crackable
    assert m._straddle(near) > m._straddle(settled)


def test_binom_p_value_ge():
    # all successes at theta=0.5: p = 0.5**k
    assert abs(binom_p_value_ge(7, 7, 0.5) - 0.5 ** 7) < 1e-12
    # x=0 is always P(X>=0)=1
    assert binom_p_value_ge(0, 10, 0.5) == 1.0
    # degenerate / guarded
    assert binom_p_value_ge(3, 0, 0.5) == 1.0
    # monotone: more successes (same k) => smaller (more significant) p-value
    assert binom_p_value_ge(9, 10, 0.5) < binom_p_value_ge(6, 10, 0.5)


def test_apply_fdr_controls_positives():
    # hand-built tallies: clearly-crackable, exactly-at-threshold, clearly-safe
    stats = [ConfigStat("crackable", trials=20, cracks=20),
             ConfigStat("threshold", trials=20, cracks=10),
             ConfigStat("safe", trials=20, cracks=2)]
    info = apply_fdr(stats, 0.5, q=0.1)
    by = {s.candidate: s for s in stats}
    assert by["crackable"].significant is True          # 20/20 >> 0.5 -> declared crackable
    assert by["threshold"].significant is False         # 10/20 == 0.5 -> cannot assert crackable
    assert by["safe"].significant is False              # 2/20 < 0.5 -> not crackable
    assert info["n_significant"] == 1 and info["method"] == "Benjamini-Hochberg"
    # SOUNDNESS: nothing below the threshold is ever declared crackable
    for s in stats:
        if s.significant:
            assert s.cracks / s.trials > 0.5


def test_empty_pool_returns_empty_map_without_hanging():
    # all-invalid pool -> no valid candidates; map must return promptly, not spin forever
    sim = LWEAttackSimulator(attack_backend=baseline_attack_backend)
    res = BoundaryMapper(sim).map(["garbage", "n=8,h=99", "also bad"], budget=50, batch=3)
    assert res.evaluations == 0 and res.stats == [] and res.frontier == []


def test_conformalize_boundary_bands_and_abstain():
    # a proxy that predicts each config's measured rate reasonably well -> finite, useful band
    stats = [ConfigStat(f"c{i}", trials=10, cracks=c) for i, c in enumerate([10, 9, 5, 1, 0, 8, 2, 7, 3, 6, 4, 10])]
    measured = {st.candidate: st.cracks / st.trials for st in stats}
    bmap = BoundaryMap(0.5, 120, stats)
    info = conformalize_boundary(bmap, lambda c: measured[c], alpha=0.1, min_trials=3)
    assert info["half_width"] is not None            # enough calib points -> finite q̂
    assert abs(info["coverage"] - 0.9) < 1e-9
    for st in stats:                                  # every config gets a valid [0,1] band
        assert st.cp_lo is not None and 0.0 <= st.cp_lo <= st.cp_hi <= 1.0

    # too few calibration points to promise 90% coverage -> abstain (infinite band -> [0,1])
    tiny = [ConfigStat("a", trials=5, cracks=5), ConfigStat("b", trials=5, cracks=0)]
    tmap = BoundaryMap(0.5, 10, tiny)
    tinfo = conformalize_boundary(tmap, lambda c: 0.5, alpha=0.1, min_trials=3)
    assert tinfo["half_width"] is None               # abstains
    assert tiny[0].cp_lo == 0.0 and tiny[0].cp_hi == 1.0


def test_maps_real_boundary_concentrates_and_extracts_frontier():
    sim = LWEAttackSimulator(attack_backend=baseline_attack_backend)
    pool = [f"n={n},h={h},beta=5" for n in (24, 32) for h in (1, 2, 3, 4, 5)]
    res = BoundaryMapper(sim, threshold=0.5, warmup=2).map(pool, budget=60, batch=3, seed0=0)

    assert res.evaluations == 60
    assert len(res.stats) == len(pool)
    assert all(st.trials >= 2 for st in res.stats)      # everyone got the warm-up

    # LEVEL-SET behaviour: the most-tested config sits near the threshold, and a clearly-easy
    # config gets fewer trials than it (evaluations concentrate ON the boundary).
    most = max(res.stats, key=lambda s: s.trials)
    assert 0.2 <= most.mean <= 0.8, f"most-tested config should be near the boundary, got p={most.mean}"
    easy = next(s for s in res.stats if s.candidate == "n=24,h=1,beta=5")
    assert easy.trials < most.trials

    # FRONTIER: at least one n -> critical-h crossing, each within its bracket, and the
    # crackable region shrinks as dimension grows (critical h must not increase with n).
    assert res.frontier
    crit = {}
    for n, hc, h_lo, h_hi in res.frontier:
        if hc is not None:
            assert h_lo <= hc <= h_hi
            crit[n] = hc
    if 24 in crit and 32 in crit:
        assert crit[24] >= crit[32]

    # FDR: the crackable verdict is false-discovery-controlled and sound — every config we
    # DECLARE crackable actually cracked more than half its (real) trials, and the near-0.5
    # boundary config is NOT asserted crackable (no manufacturing a positive from a straddle).
    assert res.fdr["method"] == "Benjamini-Hochberg" and res.fdr["q"] == 0.1
    assert set(res.crackable()) == {st.candidate for st in res.stats if st.significant}
    for st in res.stats:
        if st.significant:
            assert st.cracks / st.trials > res.threshold
    assert not most.significant, "the most-tested (near-0.5) config must not be declared crackable"

    # CONFORMAL: the proxy is calibrated against measured rates with a coverage guarantee, and every
    # config carries a valid [0,1] calibrated band.
    assert res.conformal and abs(res.conformal["coverage"] - 0.9) < 1e-9
    for st in res.stats:
        assert st.cp_lo is not None and 0.0 <= st.cp_lo <= st.cp_hi <= 1.0


# ---- Trial validation, failure accounting, log-space tail, selector validation ----

def test_binom_p_value_ge_large_k_and_matches_exact_sum():
    p = binom_p_value_ge(2500, 5000, 0.5)                # the comb float sum overflowed from k=1030
    assert isinstance(p, float) and 0.5 < p < 0.52
    for k in (1, 7, 50, 200):
        for theta in (0.1, 0.5, 0.8):
            for x in range(k + 1):
                assert abs(binom_p_value_ge(x, k, theta) - min(1.0, _old_binom(x, k, theta))) < 1e-12
    assert binom_p_value_ge(1, 5, 0.0) == 0.0 and binom_p_value_ge(5, 5, 1.0) == 1.0


def test_nan_backend_fails_evaluations_instead_of_reading_safe():
    pool = [f"n=32,h={h}" for h in range(1, 7)]
    sim = LWEAttackSimulator(attack_backend=lambda cfg, seed: float("nan"))
    res = BoundaryMapper(sim).map(pool, budget=12)       # exactly the warm-up
    assert all(st.trials == 0 for st in res.stats)
    assert res.failed == 12 == res.evaluations
    assert res.frontier == [] and res.frontier_rows == []   # failures are not "safe"
    # a longer budget: each config leaves acquisition after 3 consecutive failures, the loop stops
    res = BoundaryMapper(sim).map(pool, budget=30)
    assert res.failed == res.evaluations == 3 * len(pool)
    assert all(st.trials == 0 and st.errors == 3 for st in res.stats)
    assert "FAILED" in res.summary() and "ValueError" in res.summary()


def test_raising_backend_does_not_lose_the_run():
    calls = {"n": 0}

    def backend(cfg, seed):
        calls["n"] += 1
        if calls["n"] == 29:
            raise RuntimeError("GPU fell over")
        if cfg["h"] == 3:
            return float(seed % 2)                       # a threshold config keeps the budget busy
        return 1.0 if cfg["h"] <= 2 else 0.0

    pool = [f"n=32,h={h}" for h in range(1, 6)]
    res = BoundaryMapper(LWEAttackSimulator(attack_backend=backend)).map(pool, budget=40)
    assert res.evaluations == 40 and calls["n"] == 40
    assert sum(st.trials for st in res.stats) >= 28
    assert res.failed >= 1 and res.fdr
    assert res.first_error and "RuntimeError" in res.first_error
    assert "RuntimeError" in res.summary() and "GPU fell over" in res.summary()


def test_simulator_without_fidelity_runs():
    class NoFidelity(FakeSim):
        def evaluate(self, c, *, objective="crack", seed=0):
            return 1.0

    res = BoundaryMapper(NoFidelity({"n=32,h=1": 1.0, "n=32,h=2": 1.0})).map(
        ["n=32,h=1", "n=32,h=2"], budget=6)
    assert res.failed == 0 and sum(st.trials for st in res.stats) == 6


def test_selectors_and_threshold_validate():
    with pytest.raises(ValueError):
        apply_fdr([ConfigStat("a", trials=3, cracks=3)], 0.5, dependence="arbitary")
    with pytest.raises(ValueError):
        BoundaryMapper(LWEAttackSimulator()).map(["n=32,h=1"], budget=4, dependence="arbitary")
    for bad in (0.0, 1.0, -0.2, 1.5):
        with pytest.raises(ValueError):
            BoundaryMapper(LWEAttackSimulator(), threshold=bad)
    with pytest.raises(ValueError):
        BoundaryMapper(LWEAttackSimulator(), crack_at=0.0)
    sim = FakeSim({"n=32,h=1": 1.0})
    for bad_q in (0.0, -0.1, 1.5):
        with pytest.raises(ValueError):
            BoundaryMapper(sim).map(["n=32,h=1"], budget=4, fdr_q=bad_q)
        with pytest.raises(ValueError):
            apply_fdr([ConfigStat("a", trials=3, cracks=3)], 0.5, q=bad_q)
    assert sim.calls == 0                                 # rejected before any trial ran
    for bad_z in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            BoundaryMapper(sim, z=bad_z)
    for bad_m in (0, -1, 1.5, True):
        with pytest.raises(ValueError):
            BoundaryMapper(sim, confirm_mult=bad_m)


def test_gp_mode_scores_unparseable_valid_candidate():
    truth = {"n=24,h=1": 1.0, "n=24,h=3": 0.5, "n=32,h=2": 0.6, "n=32,h=4": 0.0, "custom-attack": 0.5}
    sim = FakeSim(truth, valid=lambda c: c in truth)
    res = BoundaryMapper(sim, surrogate="gp").map(list(truth), budget=30)
    assert res.evaluations == 30 and res.failed == 0


# ---- Frontier ignores untested configs, groups by the full config, reports every row ----

def test_zero_budget_has_no_frontier():
    pool = [f"n=32,h={h}" for h in range(1, 6)]
    res = BoundaryMapper(LWEAttackSimulator()).map(pool, budget=0)
    assert res.evaluations == 0 and res.frontier == [] and res.frontier_rows == []
    assert "no trials run" in res.summary()


def test_untested_configs_do_not_read_as_cracks():
    pool = [f"n=32,h={h}" for h in range(1, 6)]
    sim = FakeSim({c: 0.0 for c in pool})
    res = BoundaryMapper(sim).map(pool, budget=4)          # h=1,2 tested; h=3..5 untested
    assert len(res.frontier_rows) == 1
    row = res.frontier_rows[0]
    assert row["status"] == "all-safe" and row["n_untested"] == 3
    assert res.frontier == [(32.0, None, float("-inf"), 1.0)]
    assert "3 config(s) untested" in res.summary()


def test_non_monotone_row_is_reported_without_h_crit():
    truth = {f"n=32,h={h}": (1.0 if h in (2, 6) else 0.0) for h in range(1, 8)}
    stats = [ConfigStat(c, trials=15, cracks=15 if p == 1.0 else 0) for c, p in truth.items()]
    rows = BoundaryMapper(FakeSim(truth))._frontier_rows(stats)
    assert len(rows) == 1 and rows[0]["status"] == "non-monotone" and rows[0]["h_crit"] is None
    bmap = BoundaryMap(0.5, 105, stats, frontier_rows=rows)
    assert "non-monotone (crossings at h=1-2, 2-3, 5-6, 6-7)" in bmap.summary()


def test_rows_are_grouped_by_every_non_h_parameter():
    truth = {"n=32,h=3,beta=60": 1.0, "n=32,h=5,beta=60": 1.0,
             "n=32,h=3,beta=2": 0.0, "n=32,h=5,beta=2": 0.0}
    res = BoundaryMapper(FakeSim(truth)).map(list(truth), budget=20)
    statuses = sorted(r["status"] for r in res.frontier_rows)
    assert statuses == ["all-crack", "all-safe"]
    assert len(res.frontier) == 2
    text = res.summary()
    assert "n=32,beta=60" in text and "n=32,beta=2" in text


def test_duplicate_spellings_are_pooled_in_a_row():
    stats = [ConfigStat("n=32,h=1", trials=4, cracks=4), ConfigStat("h=1,n=32", trials=4, cracks=4),
             ConfigStat("n=32,h=2", trials=4, cracks=0)]
    rows = BoundaryMapper(LWEAttackSimulator())._frontier_rows(stats)
    assert len(rows) == 1 and rows[0]["status"] == "bracketed"
    assert rows[0]["crossings"][0] == (1.0, 9 / 10)          # 8/8 pooled -> Beta(9, 1) mean


# ---- Settled configs leave straddle; confirmation top-up; early stop; 'undetermined' ----

def _mixed_truth(n_half, n_one, n_zero):
    truth, i = {}, 0
    for p, k in ((0.5, n_half), (1.0, n_one), (0.0, n_zero)):
        for _ in range(k):
            truth[f"n={24 + i},h=1"] = p
            i += 1
    return truth


def test_threshold_configs_no_longer_starve_easy_ones():
    # 5 configs at the threshold must not absorb the budget (an earlier allocation gave them a max
    # share of ~0.89 and left the 8 always-crack configs at 2 trials, never significant). BH after adaptive stopping has no
    # proof, so the empirical FDR is asserted here.
    truth = _mixed_truth(5, 8, 7)
    power, max_share, false_rej, rej = [], 0.0, 0, 0
    for r in range(20):
        res = BoundaryMapper(FakeSim(truth)).map(list(truth), budget=600, seed0=r * 100003)
        sig = {st.candidate for st in res.stats if st.significant}
        power.append(sum(truth[c] == 1.0 for c in sig) / 8)
        false_rej += sum(truth[c] <= 0.5 for c in sig)
        rej += len(sig)
        max_share = max(max_share, max(st.trials for st in res.stats) / 600)
        assert res.evaluations <= 600
    assert sum(power) / len(power) >= 0.8
    assert max_share <= 0.45
    assert rej and false_rej / rej <= 0.1


def test_easy_pool_declares_everything_and_stops_early():
    truth = _mixed_truth(0, 8, 12)                       # nothing near the threshold
    res = BoundaryMapper(FakeSim(truth)).map(list(truth), budget=200)
    assert {st.candidate for st in res.stats if st.significant} == {c for c, p in truth.items() if p == 1.0}
    assert res.stopped_early and res.evaluations < 200
    assert len(res.settled_safe) == 12
    text = res.summary()
    assert "stopped early" in text
    assert "12 config(s) with crack rate measured below the threshold at this budget" in text
    assert "not cracked" not in text


def test_short_budget_reports_undetermined_not_safe():
    truth = _mixed_truth(5, 8, 7)
    res = BoundaryMapper(FakeSim(truth)).map(list(truth), budget=60)
    text = res.summary()
    assert res.confirm_block == 8                        # ceil(log(0.1/20)/log(0.5)) = 8
    assert "undetermined" in text and "confirmation block of 8 trials" in text
    assert "unsupported, not safe" in text


class _CanonSim(FakeSim):
    def canonical(self, c):
        cfg = parse_config(c)
        return None if cfg is None else f"n={cfg['n']:g},h={cfg['h']:g}"


def test_pool_is_deduped_by_canonical_key_when_available():
    truth = {"n=32,h=1": 1.0, "h=1,n=32": 1.0, "n=32.0,h=1": 1.0, "n=32,h=2": 0.0}
    res = BoundaryMapper(_CanonSim(truth)).map(list(truth), budget=10)
    assert [st.candidate for st in res.stats] == ["n=32,h=1", "n=32,h=2"]
    res = BoundaryMapper(FakeSim(truth)).map(list(truth), budget=10)     # no canonical: unchanged
    assert len(res.stats) == 4


# ---- confirmation blocks: the p-value never decides whether a config keeps being sampled ----

def _null_rejection_rate(p, seeds=100):
    truth = {f"n={24 + i},h=1": p for i in range(10)}
    hits = 0
    for r in range(seeds):
        res = BoundaryMapper(FakeSim(truth)).map(list(truth), budget=1000, seed0=r * 100003)
        hits += any(st.significant for st in res.stats)
    return hits / seeds


def test_global_null_at_threshold_rarely_rejects():
    # every config exactly at the threshold: BH under the global null rejects anything with
    # probability <= q. Retesting until the all-trials p-value cleared q/m reached 0.50.
    assert _null_rejection_rate(0.5) <= 0.17


def test_global_null_below_threshold_rarely_rejects():
    # strictly inside H0 (p = 0.45): the bound is q itself; sample-until-significant reached 0.13.
    assert _null_rejection_rate(0.45) <= 0.1


def test_mixed_pool_false_discovery_proportion():
    truth = {f"n={24 + i},h=1": 0.5 for i in range(10)}
    truth.update({f"n={40 + i},h=1": 1.0 for i in range(3)})
    false_rej = rej = 0
    for r in range(100):
        res = BoundaryMapper(FakeSim(truth)).map(list(truth), budget=1000, seed0=r * 100003)
        sig = [st.candidate for st in res.stats if st.significant]
        rej += len(sig)
        false_rej += sum(truth[c] <= 0.5 for c in sig)
    assert rej and false_rej / rej <= 0.1                # was 0.15 with sample-until-significant


def test_pvalue_comes_from_one_fixed_confirmation_block():
    truth = _mixed_truth(3, 4, 3)
    res = BoundaryMapper(FakeSim(truth)).map(list(truth), budget=400)
    assert res.confirm_block == 7                        # ceil(log(0.1/10)/log(0.5))
    for st in res.stats:
        assert st.confirm_trials <= res.confirm_block    # a block is never extended
        if st.confirm_trials:
            assert st.confirmed
            assert st.pvalue == binom_p_value_ge(st.confirm_cracks, st.confirm_trials, 0.5)
        else:
            assert st.pvalue == 1.0 and not st.significant
    assert {st.candidate for st in res.stats if st.significant} == {c for c, p in truth.items() if p == 1.0}


def test_apply_fdr_prefers_confirmation_tallies():
    st = ConfigStat("a", trials=40, cracks=40, confirm_trials=3, confirm_cracks=1)
    plain = ConfigStat("b", trials=10, cracks=10)
    apply_fdr([st, plain], 0.5, q=0.1)
    assert st.pvalue == binom_p_value_ge(1, 3, 0.5) and plain.pvalue == 0.5 ** 10
    apply_fdr([st, plain], 0.5, q=0.1, confirmation_only=True)
    assert plain.pvalue == 1.0 and not plain.significant


def test_band_containing_threshold_is_not_settled_safe():
    class OneInFour(FakeSim):
        def evaluate(self, c, *, objective="crack", seed=0, fidelity=None):
            return 1.0 if seed % 4 == 0 else 0.0         # 1 crack in each config's 4 warm-up trials

    pool = ["n=32,h=1", "n=32,h=2"]
    res = BoundaryMapper(OneInFour({}), warmup=4, settle_eps=0.5).map(pool, budget=8)
    for st in res.stats:
        lo, hi = st.interval()
        assert st.cracks == 1 and st.mean < 0.5 and lo <= 0.5 <= hi
    assert res.settled_safe == [] and res.settled_at_threshold == pool
    text = res.summary()
    assert "not cracked" not in text and "2 config(s) at the threshold" in text


def test_summary_tolerates_fdr_dict_without_dependence():
    stats = [ConfigStat("n=32,h=1", trials=4, cracks=4)]
    bmap = BoundaryMap(0.5, 4, stats, fdr={"method": "Benjamini-Hochberg", "q": 0.1, "theta": 0.5,
                                           "n_tested": 1, "n_significant": 0})
    assert "undetermined" in bmap.summary()


# ---- map() validates exactly what the FDR step will accept, before any trial ----------

def test_map_rejects_q_that_bh_would_reject_before_any_trial():
    from decimal import Decimal
    import numpy as np
    for bad_q in (Decimal("0.1"), np.array(0.1), "0.1", True, float("nan")):
        sim = FakeSim({"n=32,h=1": 1.0, "n=32,h=2": 0.0})
        with pytest.raises(ValueError):
            BoundaryMapper(sim).map(["n=32,h=1", "n=32,h=2"], budget=6, fdr_q=bad_q)
        # before: a Decimal / 0-d array passed the range check, the whole budget ran, and only
        # the BH step at the end raised; a str raised TypeError
        assert sim.calls == 0, bad_q
        with pytest.raises(ValueError):
            apply_fdr([ConfigStat("a", trials=3, cracks=3)], 0.5, q=bad_q)
    sim = FakeSim({"n=32,h=1": 1.0})
    res = BoundaryMapper(sim).map(["n=32,h=1"], budget=4, fdr_q=np.float64(0.2))
    assert res.fdr["q"] == 0.2                            # a numpy real is still accepted


def test_apply_fdr_reports_unrounded_p_threshold_or_none():
    stats = [ConfigStat("a", confirm_trials=10, confirm_cracks=10),
             ConfigStat("b", confirm_trials=10, confirm_cracks=9)]
    audit = apply_fdr(stats, 0.5, q=0.1)
    passing = [st.pvalue for st in stats if st.significant]
    assert passing and audit["p_threshold"] == max(passing)    # before: rounded to 6 places
    assert audit["p_threshold"] != round(max(passing), 6)
    none = apply_fdr([ConfigStat("c", confirm_trials=4, confirm_cracks=0)], 0.5, q=0.1)
    assert none["n_significant"] == 0 and none["p_threshold"] is None    # before: 0.0
