"""Phase 1 completion — multi-objective, multi-fidelity, and governance
(pre-registration + statistical/FDR gate)."""
from __future__ import annotations

from aiscience.discovery.governance import (
    benjamini_hochberg, portfolio_fdr, preregister, statistical_gate)
from aiscience.discovery.loop import DiscoveryLoop
from aiscience.discovery.simulator import StubSimulator
from aiscience.reasoning.belief import Estimate
from aiscience.reasoning.scheduler import Experiment


# ---------- portfolio FDR (A2: Benjamini-Hochberg) ----------
def test_benjamini_hochberg_matches_canonical_1995_example():
    # The Benjamini & Hochberg (1995) worked example: 15 p-values, q=0.05 -> reject the
    # first 4 (the largest rank i with p(i) <= (i/n)*q is i=4).
    p = [0.0001, 0.0004, 0.0019, 0.0095, 0.0201, 0.0278, 0.0298, 0.0344, 0.0459,
         0.3240, 0.4262, 0.5719, 0.6528, 0.7590, 1.000]
    rejected = benjamini_hochberg(p, q=0.05)
    assert sum(rejected) == 4                              # exactly the 4 smallest are rejected
    assert rejected[:4] == [True, True, True, True]
    assert not any(rejected[4:])
    # order-independent: shuffle preserves which p-values are rejected
    idx = [3, 0, 14, 7, 1, 9, 2, 8, 5, 13, 4, 11, 6, 12, 10]
    shuf = [p[i] for i in idx]
    rej_shuf = benjamini_hochberg(shuf, q=0.05)
    assert [rej_shuf[idx.index(i)] for i in range(15)] == rejected


def test_bh_is_more_powerful_than_bonferroni_at_same_q():
    # BH rejects at least as many true effects as Bonferroni (it's step-up, less conservative)
    p = [0.001, 0.002, 0.012, 0.013, 0.014] + [0.6, 0.7, 0.8, 0.9, 0.95]
    bh = sum(benjamini_hochberg(p, q=0.05))
    bonf = sum(pi < 0.05 / len(p) for pi in p)             # 0.005 threshold
    assert bh >= bonf and bh >= 4                          # BH recovers the cluster of real effects


def test_portfolio_fdr_reports_threshold_and_decisions():
    res = portfolio_fdr([0.001, 0.04, 0.2, 0.9], q=0.05)
    assert res["n"] == 4 and res["q"] == 0.05
    assert isinstance(res["rejected"], list) and len(res["rejected"]) == 4
    assert 0.0 <= res["threshold"] <= 1.0
    assert portfolio_fdr([], q=0.05)["rejected"] == []     # empty portfolio is safe


import pytest


@pytest.mark.parametrize("p,expected", [
    ([0.001, 0.04, 0.045], [True, True, True]),            # step-UP rescue (a step-DOWN would stop at 0.04)
    ([0.02, 0.02, 0.02, 0.9], [True, True, True, False]),  # ties at the threshold
    ([0.9, 0.8, 1.0], [False, False, False]),              # all-null -> no rejections
    ([0.04, 1.0], [False, False]),                         # an alpha<0.05 claim is DEMOTED by portfolio BH
])
def test_bh_edge_cases(p, expected):
    assert benjamini_hochberg(p, q=0.05) == expected


def test_bh_rejects_invalid_pvalues_safely():
    # a NaN/inf p-value must not silently corrupt the sort (it's coerced to "no evidence")
    nan = float("nan")
    assert benjamini_hochberg([0.001, nan, 0.9], q=0.05) == [True, False, False]


def test_bh_controls_fdr_under_null_mixture():
    # the A2 guarantee, asserted in pytest (not just the benchmark): BH holds the realized
    # FDR <= q over a mixture of real effects (tiny p) and nulls (uniform p). Seed-fixed.
    import random
    rng = random.Random(0)
    P, M, n_real, q = 2000, 20, 4, 0.05
    fdps = []
    for _ in range(P):
        truth = [True] * n_real + [False] * (M - n_real)
        pv = [rng.uniform(0, 1e-5) if t else rng.uniform(0, 1) for t in truth]
        rej = benjamini_hochberg(pv, q=q)
        tot = sum(rej)
        fdps.append((sum(1 for r, t in zip(rej, truth) if r and not t) / tot) if tot else 0.0)
    assert sum(fdps) / len(fdps) <= q                       # mean false-discovery proportion <= q


# ---------- multi-objective ----------
def test_multi_objective_returns_pareto_front():
    sim = StubSimulator(noise=0.03, objectives=("o1", "o2"))
    cands = [f"m{i}" for i in range(14)]
    d = DiscoveryLoop(sim, replicates=3).run(cands, objectives=["o1", "o2"], rounds=4, early_stop=False)
    assert d.objectives == ["o1", "o2"]
    assert d.pareto and d.best in cands
    # the reported front must actually be non-dominated
    means = {c: m for c, m, _ in d.pareto}
    front = list(means)
    for c in front:
        for e in front:
            if c == e:
                continue
            dominates = (all(means[e][o] >= means[c][o] for o in d.objectives)
                         and any(means[e][o] > means[c][o] for o in d.objectives))
            assert not dominates


def test_single_objective_path_still_scalar():
    sim = StubSimulator(noise=0.0)
    d = DiscoveryLoop(sim).run(["a", "b", "c"], objective="quality", rounds=2)
    assert d.objectives == ["quality"] and d.pareto == []


# ---------- multi-fidelity ----------
def test_stub_fidelity_levels_differ_and_are_deterministic():
    sim = StubSimulator(noise=0.1)
    lo, hi = sim.evaluate("x", seed=1, fidelity="low"), sim.evaluate("x", seed=1, fidelity="high")
    assert lo != hi                                            # low fidelity is noisier (2x sigma)
    assert sim.evaluate("x", seed=1, fidelity="low") == lo     # deterministic per (cand,obj,seed,fidelity)
    assert sim.evaluate("x", seed=1) == hi                     # default == high (unbiased)


def test_conformal_point_matches_the_winner_estimate():
    # The conformal point was the train-fold predictor's value, contradicting the
    # winner's reported estimate (0.5 prior on SimpleBelief, a regressed value on the GP). The band
    # is now centered on the FULL belief's estimate for `best` with a calibrated width, on BOTH
    # paths, so the calibration report never shows a number that disagrees with `best`.
    from aiscience.discovery.surrogate import GPBelief, HashFeaturizer
    sim = StubSimulator(noise=0.05, landscape="structured")
    pool = [f"c{i:03d}" for i in range(40)]
    for bf in (None, lambda: GPBelief(HashFeaturizer(64))):
        d = DiscoveryLoop(sim, replicates=2, belief_factory=bf).run(
            pool, objective="quality", rounds=4, batch=10, early_stop=False)
        cal = d.calibrated
        if cal and not cal.get("abstained"):
            assert cal["point"] == round(d.estimate.mean, 4)         # point IS the winner's estimate
            lo, hi = cal["interval"]
            assert lo <= cal["point"] <= hi                          # band brackets it


def test_deterministically_failing_candidate_is_not_reselected_every_round():
    # A candidate whose every eval fails kept count==0, so it was re-acquired/re-picked
    # every round (UCB on a count-0 candidate is maximal). It must be marked dead and excluded.
    attempts = {"n": 0}

    class _FailBad(StubSimulator):
        name = "failbad"

        def evaluate(self, candidate, *, objective="quality", seed=0, fidelity=None):
            if candidate == "BAD":
                attempts["n"] += 1
                raise RuntimeError("oracle failure")
            return StubSimulator.evaluate(self, candidate, objective=objective, seed=seed, fidelity=fidelity)
    DiscoveryLoop(_FailBad(noise=0.02), replicates=2).run(
        ["BAD"] + [f"c{i}" for i in range(10)], objective="quality", rounds=5, batch=6, early_stop=False)
    # Dead-marking is now bounded-retry (max_fail_rounds=2) so a TRANSIENTLY-failing good
    # candidate gets one fresh-seed retry. A deterministically-failing one therefore costs 2 rounds
    # (round-0 + one retry round) of 2 replicates = 4 attempts, then dead — still bounded, NOT 5x2.
    assert attempts["n"] == 4          # round-0 + one retry round; dead afterward (was every-round 5x2)


def test_transiently_failing_good_candidate_is_retried_not_blacklisted():
    # A candidate whose every eval failed in ONE round was marked dead FOREVER and
    # excluded from re-selection, defeating the scheduler's deliberate no-cache-on-failure retry. For a
    # flaky EXPENSIVE oracle (vina/shape genuinely crash transiently on a bad conformer — pool-AL's
    # target use case) the true winner could fail its one acquisition round and be lost, returning a
    # WRONG winner. Dead-marking is now bounded (max_fail_rounds), so a transient failure gets retried.
    class _FlakyWin(StubSimulator):
        name = "flakywin"

        def __init__(self, **kw):
            super().__init__(**kw)
            self._win_calls = 0

        def evaluate(self, candidate, *, objective="quality", seed=0, fidelity=None):
            if candidate == "WIN":
                self._win_calls += 1
                if self._win_calls <= 2:                     # crash WIN's first round (2 replicates)
                    raise RuntimeError("transient conformer failure")
                return 0.97                                   # then it is clearly the best
            return 0.2
    d = DiscoveryLoop(_FlakyWin(noise=0.0), replicates=2).run(
        ["WIN"] + [f"c{i}" for i in range(8)], objective="quality", rounds=4, batch=9, early_stop=False)
    assert d.best == "WIN"             # recovered on retry (was a 0.2 candidate when WIN was blacklisted)


def test_pool_al_disabled_for_nongeneralizing_belief_finds_true_best_outside_seed():
    # Pool-AL ("seed N, then acquire the top-UCB UNTESTED") is
    # coherent ONLY for a belief that GENERALIZES. A non-generalizing SimpleBelief (the DEFAULT)
    # predicts the flat prior for untested candidates, so acquisition is blind; an earlier fix that
    # merely gated the stop-guard let such a run early-stop after the seed batch and return a
    # SUBOPTIMAL winner (a seed leader) while a better candidate sat untested OUTSIDE the seed window.
    # seed_size with a non-generalizing belief now falls back to standard screen-a-pool (test the
    # whole pool, then refine): it finds the TRUE best regardless of seed position, and still early-stops.
    class _Spike(StubSimulator):
        name = "spike"

        def evaluate(self, candidate, *, objective="quality", seed=0, fidelity=None):
            if candidate == "WIN":
                return 0.97
            if candidate == "SEEDLEAD":
                return 0.80
            return 0.2
    # SEEDLEAD leads the seed window; WIN (the true best) sits OUTSIDE it
    pool = ["SEEDLEAD", "s1", "s2", "s3"] + [f"c{i}" for i in range(10)] + ["WIN"]
    d = DiscoveryLoop(_Spike(noise=0.0), replicates=2, seed_size=4).run(
        pool, objective="quality", rounds=10, batch=6, early_stop=True)
    assert d.best == "WIN"             # explored the whole pool -> true best (was 'SEEDLEAD' pre-fix)
    assert d.rounds < 10               # still early-stops once confident (not a runaway)


def test_pool_al_still_active_and_sample_efficient_for_a_generalizing_gp():
    # The fallback above must NOT disable pool-AL for a GP (which DOES generalize) — that is the whole
    # sample-efficiency feature. A GP+seed_size run must still test far fewer candidates than the pool.
    from aiscience.discovery.surrogate import GPBelief, HashFeaturizer
    sim = StubSimulator(noise=0.02, landscape="structured")
    pool = [f"c{i:03d}" for i in range(60)]
    al = DiscoveryLoop(sim, replicates=1, seed_size=6,
                       belief_factory=lambda: GPBelief(HashFeaturizer(64))).run(
        pool, objective="quality", rounds=8, batch=6, early_stop=True)
    assert al.evaluations < len(pool)             # acquired a subset, did NOT test the whole pool
    assert al.best and sim.true_value(al.best) > 0.6


def test_nan_but_ok_evaluation_is_counted_as_failed_not_silently_absorbed():
    # A sim returning NaN WITHOUT raising (res.ok=True) was ignored by the
    # belief yet counted as a successful `evaluation`/comparison with no caveat — a candidate that
    # produced only NaNs vanished silently. It must be counted as `failed` and surfaced in a caveat.
    class _NaNSim(StubSimulator):
        name = "nan"

        def evaluate(self, candidate, *, objective="quality", seed=0, fidelity=None):
            if candidate == "NANC":
                return float("nan")                          # ok=True but non-finite
            return StubSimulator.evaluate(self, candidate, objective=objective, seed=seed, fidelity=fidelity)
    d = DiscoveryLoop(_NaNSim(noise=0.05), replicates=2).run(
        ["NANC"] + [f"c{i}" for i in range(8)], objective="quality", rounds=2, batch=9, early_stop=False)
    assert d.best != "NANC"                                   # never wins on garbage
    assert any("fail" in cav.lower() for cav in d.caveats)   # the dropped NaN evals are surfaced


def test_gp_surrogate_heldout_diagnostic_is_the_calibrate_belief_result():
    # The winner's band is the replicate-residual band; for a generalizing surrogate the
    # held-out split-conformal fit (both leaders held out of training) is recorded as a diagnostic
    # only, and it is exactly what calibrate_belief returned.
    import math as _m

    from aiscience.discovery import conformal as _conf
    from aiscience.discovery.surrogate import GPBelief, HashFeaturizer
    captured = {}
    real = _conf.calibrate_belief

    def spy(belief_factory, observations, **kw):
        out = real(belief_factory, observations, **kw)
        captured["out"] = out
        captured["query"] = kw.get("query")
        return out
    _conf.calibrate_belief = spy
    try:
        sim = StubSimulator(noise=0.05, landscape="structured")
        d = DiscoveryLoop(sim, replicates=2, belief_factory=lambda: GPBelief(HashFeaturizer(64))).run(
            [f"c{i:03d}" for i in range(40)], objective="quality", rounds=4, batch=10, early_stop=False)
    finally:
        _conf.calibrate_belief = real
    cal = d.calibrated
    calib, _ = captured["out"]
    assert _m.isfinite(calib.quantile)
    assert cal["surrogate_heldout"]["quantile"] == round(calib.quantile, 6)
    assert captured["query"] == [c for c, _, _ in d.leaderboard[:2]]     # both leaders held out
    assert cal["method"] == _conf.REPLICATE_METHOD                       # the band is the replicate one
    assert cal["half_width"] == round(cal["quantile"], 4)


def test_nongeneralizing_belief_records_no_surrogate_diagnostic():
    d = DiscoveryLoop(StubSimulator(noise=0.05), replicates=3).run(
        [f"c{i:02d}" for i in range(20)], objective="quality", rounds=2, early_stop=False)
    assert "surrogate_heldout" not in d.calibrated


def test_calibrate_belief_holds_the_reported_winner_out_of_training():
    # calibrate_belief's `query` must get a HELD-OUT sigma. If the stable hash
    # split (_calib_fold) placed the query in the TRAIN fold, a GP that trained on it returns a tiny
    # (confident) sigma, but q-hat was calibrated on held-out sigma, so a band built from the two
    # would collapse. Forcing the query out of training makes its cpredict sigma the generalization
    # scale (larger). The loop no longer builds a winner band from this (it reports the replicate
    # band and keeps calibrate_belief's fit only as the `surrogate_heldout` diagnostic).
    from aiscience.discovery.conformal import calibrate_belief
    from aiscience.discovery.surrogate import GPBelief, HashFeaturizer
    obs = {f"c{i:02d}": [0.5 + 0.01 * i, 0.52 + 0.01 * i] for i in range(20)}
    q = "c05"
    bf = lambda: GPBelief(HashFeaturizer(64))
    res = calibrate_belief(bf, obs, query=q)
    assert res is not None
    _, cpredict = res
    sigma_held_out = cpredict(q)[1]                          # q's conformal sigma (held out of training)
    full = bf()                                              # a belief trained on ALL candidates incl. q
    for c, ys in obs.items():
        full.register(c)
        for y in ys:
            full.update(c, y)
    assert sigma_held_out > full.predict(q).std             # held-out scale, NOT the tiny trained sigma


def test_calibrate_belief_holds_winner_and_runner_out_for_matched_scale_lead():
    # With several queries (the loop passes its winner and runner-up) EVERY query
    # is held out of training, so both get the held-out sigma scale. Holding out only the winner left
    # the runner-up in the TRAIN fold whenever the hash split put it there, with a collapsed sigma.
    # (The lead_is_real comparison this once fed has been removed from the loop.)
    from aiscience.discovery.conformal import calibrate_belief
    from aiscience.discovery.surrogate import GPBelief, HashFeaturizer
    obs = {f"c{i:02d}": [0.5 + 0.01 * i, 0.52 + 0.01 * i] for i in range(20)}
    bf = lambda: GPBelief(HashFeaturizer(64))
    res = calibrate_belief(bf, obs, query=["c05", "c11"])           # winner + runner, both held out
    assert res is not None
    _, cpredict = res
    full = bf()
    for c, ys in obs.items():
        full.register(c)
        for y in ys:
            full.update(c, y)
    for q in ("c05", "c11"):
        assert cpredict(q)[1] > full.predict(q).std                # BOTH on the held-out (larger) scale


def test_next_experiment_never_recommends_a_blacklisted_dead_candidate():
    # most_informative_next ignored the loop's `dead` set, so it could recommend a
    # deterministically-failing (blacklisted) candidate as "the most informative next test" — an
    # experiment guaranteed to fail. The recommendation must exclude dead candidates.
    class _FailBad(StubSimulator):
        name = "failbad"

        def evaluate(self, candidate, *, objective="quality", seed=0, fidelity=None):
            if candidate == "POISON":
                raise RuntimeError("always fails")
            return StubSimulator.evaluate(self, candidate, objective=objective, seed=seed, fidelity=fidelity)
    d = DiscoveryLoop(_FailBad(noise=0.02), replicates=2, exploration=2.0).run(
        ["POISON"] + [f"c{i}" for i in range(8)], objective="quality", rounds=4, batch=9, early_stop=False)
    assert d.next_experiment != "POISON"                           # never recommend a blacklisted candidate


def test_obs_feeding_conformal_never_contains_nonfinite():
    # obs.append lacked the isfinite guard that belief.update has. A sim returning
    # NaN WITHOUT raising (ok=True) -> the belief ignores it (count stays 0) yet obs recorded it, and
    # the NaN flowed into the conformal calibration means (belief/obs divergence). Guard obs too.
    import math as _m

    from aiscience.discovery import conformal as _conf
    captured = {}
    real = _conf.calibrate_replicates

    def spy(observations, **kw):
        captured["obs"] = observations
        return real(observations, **kw)
    _conf.calibrate_replicates = spy

    class _NaNSim(StubSimulator):
        name = "nan"

        def evaluate(self, candidate, *, objective="quality", seed=0, fidelity=None):
            if candidate == "NANC":
                return float("nan")                          # ok=True but non-finite
            return StubSimulator.evaluate(self, candidate, objective=objective, seed=seed, fidelity=fidelity)
    try:
        DiscoveryLoop(_NaNSim(noise=0.05), replicates=2).run(
            ["NANC"] + [f"c{i}" for i in range(8)], objective="quality", rounds=3, batch=9, early_stop=False)
    finally:
        _conf.calibrate_replicates = real
    vals = [v for ys in captured.get("obs", {}).values() for v in ys]
    assert vals and all(_m.isfinite(v) for v in vals)        # no NaN ever reached the conformal data


def test_pool_based_al_is_far_more_sample_efficient_than_test_all():
    # Phase 1.5 (accuracy/efficiency): for an EXPENSIVE oracle, seeding small + acquiring the
    # top-UCB UNTESTED pool candidates uses far fewer oracle calls than testing the whole pool in
    # round 0 (the default screen-a-pool), while still finding a good candidate.
    from aiscience.discovery.surrogate import GPBelief, HashFeaturizer
    sim = StubSimulator(noise=0.02, landscape="structured")
    pool = [f"c{i:03d}" for i in range(60)]

    def bf():
        return GPBelief(HashFeaturizer(64))
    default = DiscoveryLoop(sim, replicates=1, belief_factory=bf).run(
        pool, objective="quality", rounds=8, batch=6, early_stop=True)
    al = DiscoveryLoop(sim, replicates=1, seed_size=6, belief_factory=bf).run(
        pool, objective="quality", rounds=8, batch=6, early_stop=True)
    assert al.evaluations <= default.evaluations * 0.6       # notably fewer oracle calls
    assert al.best and sim.true_value(al.best) > 0.6         # still finds a good candidate (near-optimal)
    # default mode untouched when seed_size=0 (the whole pool is tested in round 0)
    assert default.evaluations >= len(pool)


def test_runner_masks_only_a_missing_fidelity_kwarg_not_a_real_error():
    # _runner discriminated 'sim lacks a fidelity kwarg' by the bare
    # substring 'fidelity'. A genuine internal TypeError that merely mentions 'fidelity' was
    # swallowed and silently retried WITHOUT fidelity, substituting a wrong-fidelity value.
    import pytest

    class _BadFidSim(StubSimulator):
        def evaluate(self, candidate, *, objective="quality", seed=0, fidelity=None):
            if fidelity == "high":
                raise TypeError("unsupported operand for fidelity-tier scaling")   # real bug
            return 0.123                                                            # cheap path
    loop = DiscoveryLoop(_BadFidSim())
    exp = Experiment(domain="generic", simulator_id="bad",
                     params={"candidate": "x", "objective": "quality", "fidelity": "high"}, seed=1)
    with pytest.raises(TypeError, match="fidelity-tier"):       # the real error must propagate
        loop._runner(exp)

    class _NoFidSim(StubSimulator):                              # legitimately lacks the kwarg
        def evaluate(self, candidate, *, objective="quality", seed=0):
            return 0.456
    ok = DiscoveryLoop(_NoFidSim())._runner(exp)                 # falls back gracefully
    assert ok["objective"] == 0.456


def test_multifidelity_loop_screens_and_confirms():
    sim = StubSimulator(noise=0.08)
    cands = [f"m{i}" for i in range(12)]
    d = DiscoveryLoop(sim, replicates=2, fidelity="low",
                      confirm_fidelity="high", confirm_top=3).run(
        cands, objective="quality", rounds=4, batch=6, early_stop=False)
    assert d.best in cands and d.evaluations > 0               # runs end-to-end with screen+confirm


def test_multifidelity_confirms_the_gate_runner_up_at_high_fidelity():
    # The A2 gate must compare winner vs runner-up at the SAME fidelity. With a
    # BIASED cheap fidelity, a runner-up screened only at low fidelity carries an inflated estimate;
    # confirming the top-2 at high fidelity pulls it toward truth so the comparison is valid.
    class _FidSim(StubSimulator):
        def evaluate(self, c, *, objective="quality", seed=0, fidelity=None):
            return ({"A": 0.95, "B": 0.30}.get(c, 0.2)) if fidelity == "high" else 0.9  # cheap=biased-high

    base = DiscoveryLoop(_FidSim(noise=0.0), fidelity="low").run(
        ["A", "B"], objective="quality", rounds=2, early_stop=False)
    conf = DiscoveryLoop(_FidSim(noise=0.0), fidelity="low",
                         confirm_fidelity="high", confirm_top=1).run(
        ["A", "B"], objective="quality", rounds=2, early_stop=False)
    base_b = dict((c, m) for c, m, _ in base.leaderboard)["B"]
    conf_b = dict((c, m) for c, m, _ in conf.leaderboard)["B"]
    assert base_b > 0.85                                       # low-fidelity-only sees the biased 0.9
    assert conf_b < base_b - 0.1                               # confirmation pulls the runner-up toward truth
    assert conf.best == "A"


# ---------- governance: pre-registration ----------
def test_preregistration_is_deterministic_and_plan_sensitive():
    plan = {"objectives": ["qed"], "pool": 16, "rounds": 5}
    assert preregister(plan) == preregister(dict(plan))        # same plan -> same hash
    assert preregister(plan) != preregister({**plan, "rounds": 6})
    assert preregister(plan).startswith("preg:")


def test_discovery_carries_prereg_and_gate():
    d = DiscoveryLoop(StubSimulator(noise=0.05)).run(["a", "b", "c"], objective="quality", rounds=2)
    assert d.preregistration.startswith("preg:")
    assert "pass" in d.stat_gate and "p_bonferroni" in d.stat_gate


# ---------- governance: statistical gate (A2 control) ----------
def test_stat_gate_passes_a_clear_winner():
    g = statistical_gate(Estimate(0.95, 0.01, 9), Estimate(0.20, 0.01, 9), n_compared=20)
    assert g["pass"] is True


def test_stat_gate_rejects_a_marginal_lead_under_correction():
    # tiny margin, decent uncertainty, 50 candidates compared -> Bonferroni kills it
    g = statistical_gate(Estimate(0.71, 0.02, 5), Estimate(0.70, 0.02, 5), n_compared=50)
    assert g["pass"] is False


def test_stat_gate_controls_typeI_under_null_with_few_replicates():
    # The gate used a NORMAL tail on a standard error estimated from
    # as few as 2 replicates. The statistic is t-distributed with ~1-2 df (heavy tails), so the
    # normal approximation understated the tail -> realized type-I ~0.30 at 2 replicates, making
    # the null p-values feeding the federated FDR family sub-uniform (breaching FDR end-to-end).
    # A Student-t tail must control type-I near alpha even at small replicate counts.
    import random

    from aiscience.reasoning.belief import SimpleBelief
    rng = random.Random(20260630)
    alpha, N = 0.05, 8000
    for reps in (2, 3):
        fires = 0
        for _ in range(N):
            b = SimpleBelief()
            for cand in ("A", "B"):                              # global null: identical true value
                b.register(cand, prior_mean=0.5, prior_std=0.5)
                for _ in range(reps):
                    b.update(cand, 0.5 + rng.gauss(0, 0.2))
            r = sorted(["A", "B"], key=lambda c: b.predict(c).mean, reverse=True)
            fires += statistical_gate(b.predict(r[0]), b.predict(r[1]),
                                      n_compared=2, alpha=alpha)["pass"]
        assert fires / N <= 0.09, f"reps={reps}: realized type-I {fires/N:.3f} not controlled near {alpha}"


def test_stat_gate_pvalue_is_never_exactly_zero():
    # a p that rounds to exactly 0.0 makes BH / LORD++ reject it unconditionally (an artifact,
    # not evidence). Even an overwhelming lead must keep p_bonferroni strictly positive.
    g = statistical_gate(Estimate(0.99, 1e-9, 30), Estimate(0.01, 1e-9, 30), n_compared=5)
    assert g["pass"] is True and g["p_bonferroni"] > 0.0


class _FlatSim(StubSimulator):
    def true_value(self, candidate, objective="quality"):
        return 0.5                                            # NULL landscape: no real winner


def test_stat_gate_rejects_null_landscape_in_loop():
    d = DiscoveryLoop(_FlatSim(noise=0.1), replicates=3).run(
        [f"c{i}" for i in range(10)], objective="quality", rounds=4, early_stop=False)
    assert d.stat_gate["pass"] is False                       # false-discovery control holds
    assert any("statistical gate NOT passed" in c for c in d.caveats)


class _SpikeSim(StubSimulator):
    def true_value(self, candidate, objective="quality"):
        return 0.95 if candidate == "winner" else 0.2          # one clear winner


def test_stat_gate_passes_clear_winner_in_loop():
    d = DiscoveryLoop(_SpikeSim(noise=0.03), replicates=4).run(
        ["winner"] + [f"c{i}" for i in range(9)], objective="quality", rounds=5, early_stop=False)
    assert d.best == "winner" and d.stat_gate["pass"] is True


# ---------- confidence, gate standard-error floor, multi-objective gate ----------
def test_h1_confidence_only_counts_tested_candidates():
    """Untested (n=0) proposals must not affect the confidence verdict — even when
    the GP gives them a small posterior std."""
    from aiscience.discovery.surrogate import GPBelief, HashFeaturizer
    b = GPBelief(HashFeaturizer(64), noise=0.02)
    b.register("a"); b.update("a", 0.5)
    base = GPBelief(HashFeaturizer(64), noise=0.02)
    base.register("a"); base.update("a", 0.5)
    for g in ["aa", "aaa", "aaaa"]:        # untested neighbours of 'a' (low GP std)
        b.register(g)
    assert b.confident_enough() == base.confident_enough()   # untested don't change the verdict


def test_h3_stat_gate_floors_se_no_overconfident_false_positive():
    from aiscience.discovery.governance import statistical_gate
    from aiscience.reasoning.belief import Estimate
    # near-zero std and a trivial lead must be rejected (unfloored, z would be inf)
    assert statistical_gate(Estimate(0.701, 1e-9, 5), Estimate(0.700, 1e-9, 5), n_compared=10)["pass"] is False
    # a genuine lead still passes
    assert statistical_gate(Estimate(0.9, 1e-9, 5), Estimate(0.2, 1e-9, 5), n_compared=10)["pass"] is True


class _MOSim(StubSimulator):
    _V = {"W": {"a": 0.95, "b": 0.20}, "Q": {"a": 0.60, "b": 0.95}}

    def __init__(self, noise=0.01):
        super().__init__(noise=noise, objectives=("a", "b"))

    def true_value(self, candidate, objective="a"):
        return self._V.get(candidate, {}).get(objective, 0.30)


def test_h2_multiobjective_gate_uses_primary_ranking():
    """The gate must compare the top-2 on the PRIMARY objective, not the scalarized
    average — so its margin is the real primary-axis lead (positive), not negative."""
    sim = _MOSim(noise=0.01)
    d = DiscoveryLoop(sim, replicates=3).run(
        ["W", "Q", "R1", "R2", "R3"], objectives=["a", "b"], rounds=4, early_stop=False)
    assert d.stat_gate["margin"] > 0          # primary-axis leader is ahead of its runner-up


def test_run_rejects_unknown_objective():
    # An objective the simulator does not implement must be REJECTED, not silently
    # turned into a full authoritative report over a fabricated landscape (the stub hashes any string).
    import pytest
    sim = StubSimulator(noise=0.0)                            # declares only ["quality"]
    with pytest.raises(ValueError, match="unknown objective"):
        DiscoveryLoop(sim).run(["a", "b", "c"], objective="pote", rounds=2)
    with pytest.raises(ValueError, match="unknown objective"):
        DiscoveryLoop(sim).run(["a", "b"], objectives=["quality", "binding_affinity"], rounds=2)


def test_prereg_hash_binds_acquisition_and_measurement_knobs():
    # Pre-registration is an A2 guardrail — the hash must change when a knob that
    # materially changes acquisition/measurement/the winner changes, else a user can re-run with a
    # different seed_size/fidelity until the gate passes yet present the same prereg hash.
    from aiscience.discovery.surrogate import GPBelief, HashFeaturizer
    cands = [f"c{i:02d}" for i in range(12)]

    def preg(**kw):
        sim = StubSimulator(noise=0.05, landscape="structured")
        return DiscoveryLoop(sim, belief_factory=lambda: GPBelief(HashFeaturizer(64)), **kw).run(
            cands, objective="quality", rounds=3, early_stop=False).preregistration
    base = preg()
    assert preg() == base                                     # identical config reproduces
    assert preg(seed_size=6) != base                          # switches to pool-AL -> different plan
    assert preg(fidelity="low") != base                       # different measurement instrument
    assert preg(confirm_fidelity="high", confirm_top=3) != base
    assert preg(max_pool=10) != base
    assert preg(max_fail_rounds=1) != base


def test_generation_reproducible_within_process():
    """A reused loop with the same seed0 must produce identical proposals
    (generator state is reset from seed0), so the prereg hash actually reproduces."""
    from aiscience.discovery.generators import StringMutationGenerator
    loop = DiscoveryLoop(StubSimulator(noise=0.0), generator=StringMutationGenerator(), generate_k=6)
    d1 = loop.run(["s1", "s2", "s3"], objective="quality", rounds=4, seed0=0, early_stop=False)
    d2 = loop.run(["s1", "s2", "s3"], objective="quality", rounds=4, seed0=0, early_stop=False)
    assert d1.preregistration == d2.preregistration
    assert d1.generated == d2.generated and d1.leaderboard == d2.leaderboard


def test_n_compared_counts_all_screened_including_pruned():
    """With pruning, n_compared (the Bonferroni K) must count ALL screened
    candidates, not just those surviving in the pool — else the gate is too lenient."""
    from aiscience.discovery.generators import StringMutationGenerator
    d = DiscoveryLoop(StubSimulator(noise=0.1), generator=StringMutationGenerator(),
                      generate_k=12, max_pool=10).run(
        [f"s{i}" for i in range(6)], objective="quality", rounds=5, batch=6, early_stop=False)
    assert d.generated > 0
    assert d.stat_gate["n_compared"] > d.pool_size           # counts pruned-but-tested candidates


def test_m2_failed_evaluations_are_counted_and_caveated():
    class _FlakySim(StubSimulator):
        def evaluate(self, candidate, *, objective="quality", seed=0, fidelity=None):
            if candidate == "boom":
                raise RuntimeError("sim crash")
            return super().evaluate(candidate, objective=objective, seed=seed, fidelity=fidelity)
    d = DiscoveryLoop(_FlakySim(noise=0.0), replicates=2).run(
        ["good1", "good2", "boom"], objective="quality", rounds=2, early_stop=False)
    assert any("evaluation(s) failed" in c for c in d.caveats)   # surfaced, not silent
    assert d.best in ("good1", "good2")


def test_total_simulator_failure_names_no_winner_not_a_fabricated_one():
    # hardening: if EVERY evaluation fails (e.g. a misconfigured vina receptor/center), there is no
    # measured candidate -> best must be "" (no discovery), NOT a flat-prior molecule from `tested or valid`.
    from aiscience.discovery.loop import DiscoveryLoop
    from aiscience.discovery.simulator import StubSimulator

    class _AllFail(StubSimulator):
        def evaluate(self, candidate, *, objective="quality", seed=0, fidelity=None):
            raise RuntimeError("misconfigured simulator")

    disc = DiscoveryLoop(_AllFail(), replicates=2).run(["CCO", "c1ccccc1", "CCN"], rounds=2)
    assert disc.best == ""                                       # cannot name a winner
    assert disc.evaluations == 0
    assert any("All evaluations failed" in c for c in disc.caveats)


# ---------- The gate refuses data that cannot carry a noise estimate ----------
def test_stat_gate_refuses_non_finite_estimates():
    import math as _m
    for top1, top2 in ((Estimate(1.0, float("nan"), 3), Estimate(0.0, 0.1, 3)),
                       (Estimate(float("inf"), 0.1, 3), Estimate(0.0, 0.1, 3)),
                       (Estimate(1.0, 0.1, 3), Estimate(float("nan"), 0.1, 3))):
        g = statistical_gate(top1, top2, 5)
        assert g["pass"] is False and g["reason"] == "non-finite estimate"
        assert all(not isinstance(v, float) or _m.isfinite(v) for v in g.values())
        assert "inf" not in g.values()


def test_stat_gate_refuses_a_single_measurement_per_leader():
    for n1, n2 in ((1, 5), (5, 1), (0, 0)):
        g = statistical_gate(Estimate(0.95, 0.01, n1), Estimate(0.2, 0.01, n2), 2)
        assert g["pass"] is False and "2 measurements" in g["reason"]
        assert g["n_compared"] == 2


def test_gp_gate_controls_type_one_error_on_a_global_null():
    # Global null (every true value 0.5) at noise 0.3 with 2 replicates: the GP's posterior std
    # comes from a fixed noise hyperparameter (0.08), so using it as the SE passed ~25% of runs.
    from aiscience.discovery.surrogate import GPBelief, HashFeaturizer
    passes, runs = 0, 300
    for r in range(runs):
        d = DiscoveryLoop(_FlatSim(noise=0.3), replicates=2,
                          belief_factory=lambda: GPBelief(HashFeaturizer())).run(
            [f"p{r}a", f"p{r}b"], objective="quality", rounds=3, seed0=100 * r)
        passes += bool(d.stat_gate.get("pass"))
    assert passes / runs <= 0.08, passes / runs


def test_single_replicate_runs_cannot_pass_the_gate():
    # replicates=1 with SimpleBelief: a leader measured once reports prior_std/sqrt(2), not a
    # data-derived SE, so the gate must refuse rather than test (it passed ~13% at noise 3).
    passes, reasons = 0, set()
    for r in range(200):
        d = DiscoveryLoop(_FlatSim(noise=3.0), replicates=1).run(
            [f"s{r}a", f"s{r}b"], objective="quality", rounds=1, seed0=10 * r)
        passes += bool(d.stat_gate.get("pass"))
        reasons.add(d.stat_gate.get("reason"))
    assert passes == 0
    assert any(r and "2 measurements" in r for r in reasons)
    assert any("2 measurements" in c for c in d.caveats)    # the caveat names the reason


def test_preregistration_does_not_collide_on_elided_arrays():
    # default=str elides the middle of a large array, so two plans differing there
    # shared a hash. canonicalize hashes the array bytes instead.
    import numpy as np
    a = np.arange(5000)
    b = a.copy()
    b[2500] = -1
    assert str(a) == str(b)                                   # what default=str would see
    assert preregister({"x": a}) != preregister({"x": b})
    assert preregister({"x": {2, 1}}) == preregister({"x": [1, 2]})


# ---------- Multi-fidelity confirms the real gate candidates ----------
class _FidRecSim(StubSimulator):
    """Records (candidate, fidelity) per call; low fidelity adds `bias` to listed candidates."""

    def __init__(self, table, bias=None, noise=0.0):
        super().__init__(noise=noise)
        self._t, self._bias, self.calls = table, bias or {}, []

    def true_value(self, candidate, objective="quality"):
        return self._t.get(candidate, 0.1)

    def evaluate(self, candidate, *, objective="quality", seed=0, fidelity=None):
        self.calls.append((candidate, fidelity))
        v = StubSimulator.evaluate(self, candidate, objective=objective, seed=seed)
        return v + (self._bias.get(candidate, 0.0) if fidelity == "low" else 0.0)


def _high(sim):
    return {c for c, f in sim.calls if f == "high"}


def test_confirm_pass_follows_the_gate_candidates_after_reranking():
    # B looks good only at low fidelity. Confirming the old top-2 (A, B) dropped B below C, and the
    # gate then compared A with C, which never saw high fidelity, under a "were confirmed" caveat.
    sim = _FidRecSim({"A": 0.80, "B": 0.60, "C": 0.75}, bias={"B": 0.25}, noise=0.01)
    d = DiscoveryLoop(sim, replicates=3, fidelity="low", confirm_fidelity="high").run(
        ["A", "B", "C"], objective="quality", rounds=1)
    top2 = [c for c, _, _ in d.leaderboard[:2]]
    assert "C" in _high(sim)
    assert set(top2) <= _high(sim)
    assert any("were confirmed" in c for c in d.caveats)


def test_round_zero_does_not_confirm_alphabetical_candidates():
    # round 0 tests the sorted pool, so selected[:confirm_top] was C00, C01, C02 by name
    t = {f"C{i:02d}": 0.2 + 0.01 * i for i in range(16)}
    sim = _FidRecSim(t, noise=0.0)
    d = DiscoveryLoop(sim, replicates=1, confirm_fidelity="high", confirm_top=3).run(
        list(t), objective="quality", rounds=1)
    assert _high(sim) == {c for c, _, _ in d.leaderboard[:2]}


def test_no_fidelity_parameter_is_caveated_not_claimed_confirmed():
    class _NoFid(StubSimulator):
        name = "nofid"

        def evaluate(self, candidate, *, objective="quality", seed=0):
            return StubSimulator.evaluate(self, candidate, objective=objective, seed=seed)
    d = DiscoveryLoop(_NoFid(noise=0.01), confirm_fidelity="high", fidelity="low").run(
        ["a", "b", "c"], objective="quality", rounds=2)
    assert not any("were confirmed" in c for c in d.caveats)
    assert any("no fidelity parameter" in c for c in d.caveats)


def test_single_candidate_gets_no_confirmation_caveat():
    d = DiscoveryLoop(StubSimulator(noise=0.01), confirm_fidelity="high").run(
        ["A"], objective="quality", rounds=2)
    assert not any("were confirmed" in c for c in d.caveats)


def test_type_error_at_high_fidelity_is_a_failed_eval_not_a_retry():
    class _Raises(StubSimulator):
        def __init__(self):
            super().__init__(noise=0.01)
            self.calls = []

        def evaluate(self, candidate, *, objective="quality", seed=0, fidelity=None):
            self.calls.append(fidelity)
            if fidelity == "high":
                raise TypeError("f() got an unexpected keyword argument x")
            return StubSimulator.evaluate(self, candidate, objective=objective, seed=seed)
    sim = _Raises()
    d = DiscoveryLoop(sim, replicates=2, fidelity="low", confirm_fidelity="high").run(
        ["a", "b", "c"], objective="quality", rounds=1)
    assert None not in sim.calls                       # never silently re-run at default fidelity
    assert any("evaluation(s) failed" in c for c in d.caveats)
    assert not any("were confirmed" in c for c in d.caveats)
    assert any("mixed fidelities" in c for c in d.caveats)
