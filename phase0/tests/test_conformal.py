"""Phase 1.4 — split-conformal calibration of the belief's predictive uncertainty.

The belief reports a posterior std, but nothing validates it (a fixed, unfit kernel mis-scales
it). Split conformal gives a DISTRIBUTION-FREE finite-sample coverage guarantee with NO assumption
on the model: these tests pin the guarantee down by Monte-Carlo, including the case the review
exposed (a badly mis-scaled model sigma) where the conformal interval still attains coverage.
"""
from __future__ import annotations

import math
import random

import numpy as np
import pytest

from aiscience.discovery.conformal import (
    ConformalCalibrator, _calib_fold, calibrate_belief, calibrate_replicates, fit_split_conformal)
from aiscience.discovery.loop import DiscoveryLoop
from aiscience.discovery.simulator import StubSimulator


def test_absolute_conformal_attains_marginal_coverage_despite_wrong_sigma():
    # the core guarantee: a (1-alpha) split-conformal interval covers a fresh exchangeable y with
    # probability ~ 1-alpha, REGARDLESS of how mis-scaled the model's own sigma is. Here the model
    # is wildly overconfident (sigma=0.01 vs true sd 0.2) yet absolute-score conformal still covers.
    rng = random.Random(0)
    alpha = 0.1

    def predict(_c):
        return (0.5, 0.01)                       # constant mean, 20x-too-small sigma (overconfident)

    def sample():
        return 0.5 + rng.gauss(0.0, 0.2)         # truth: spread is 0.2, the model ignores it

    covered = total = 0
    for _ in range(3000):
        cal = fit_split_conformal(predict, [(i, sample()) for i in range(200)],
                                  alpha=alpha, normalized=False)
        lo, hi = cal.interval(*predict(0))
        y = sample()
        covered += lo <= y <= hi
        total += 1
    cov = covered / total
    assert 1 - alpha - 0.03 <= cov <= 1 - alpha + 0.05    # ~0.90 despite the broken sigma


def test_normalized_conformal_attains_coverage_and_adapts_width():
    # normalized (Mondrian) scores keep the model's RELATIVE uncertainty shape while calibrating the
    # SCALE: coverage ~ 1-alpha, and the interval is WIDER where the model says it's less sure.
    rng = random.Random(1)
    alpha = 0.1

    def predict(c):
        sd = 0.05 if c % 2 == 0 else 0.20        # heteroscedastic model (relative shape is right)
        return (0.5, sd)

    def sample(c):
        sd = 0.05 if c % 2 == 0 else 0.20
        return 0.5 + rng.gauss(0.0, sd)

    cal = fit_split_conformal(predict, [(i, sample(i)) for i in range(600)],
                              alpha=alpha, normalized=True)
    covered = total = 0
    for c in range(4000):
        lo, hi = cal.interval(*predict(c))
        y = sample(c)
        covered += lo <= y <= hi
        total += 1
    assert 1 - alpha - 0.03 <= covered / total <= 1 - alpha + 0.05
    # the high-sigma arm gets a wider calibrated interval than the low-sigma arm
    assert cal.half_width(0.20) > 3 * cal.half_width(0.05)


def test_finite_sample_quantile_abstains_with_too_few_points():
    # with fewer than ceil(1/alpha)-1 calibration points the (1-alpha) conformal quantile is the
    # +inf rank -> an INFINITE (abstaining) interval, never a falsely-narrow one.
    cal = fit_split_conformal(lambda c: (0.5, 0.1), [(0, 0.4), (1, 0.6)],
                              alpha=0.1, normalized=False)        # n=2 < ceil(1/0.1)-1 = 9
    lo, hi = cal.interval(0.5, 0.1)
    assert lo == float("-inf") and hi == float("inf")


def test_calibrate_belief_calibrates_a_generalizing_gp_end_to_end():
    # end-to-end on the real GP: the RAW posterior std is mis-scaled, but the split-conformal
    # interval attains ~ (1-alpha) coverage on held-out candidates. Compare raw-std coverage
    # (should miss the target) against the calibrated coverage (should hit it).
    import math as _m
    import random

    import numpy as np

    from aiscience.discovery.surrogate import GPBelief, HashFeaturizer
    feat = HashFeaturizer(dim=64, ngram=3)
    w = np.random.RandomState(2).randn(64)
    rng = random.Random(5)

    def cand(i):
        return f"M{i:04d}-" + "".join(rng.choice("ABCDEFGH") for _ in range(6))

    def truth(c):
        x = feat.featurize(c); x = x / (np.linalg.norm(x) + 1e-9)
        return 1.0 / (1.0 + _m.exp(-(x @ w)))

    pool = [cand(i) for i in range(220)]
    obs = {c: [truth(c) + rng.gauss(0, 0.05) for _ in range(3)] for c in pool[:150]}
    out = calibrate_belief(lambda: GPBelief(feat), obs, alpha=0.1, normalized=True)
    assert out is not None
    cal, predict = out
    assert cal.coverage == 0.9 and cal.quantile > 0

    # coverage on FRESH held-out candidates (not in obs at all)
    cov_cal = cov_raw = 0
    test = pool[150:]
    for c in test:
        mu, sd = predict(c)
        lo, hi = cal.interval(mu, sd)
        t = truth(c)
        cov_cal += lo <= t <= hi
        cov_raw += (mu - 1.96 * sd) <= t <= (mu + 1.96 * sd)     # raw-std 95% band
    cov_cal /= len(test)
    cov_raw /= len(test)
    assert cov_cal >= 0.82                                       # calibrated ~ 0.90 (MC slack)
    # the raw-std band is mis-calibrated (the whole motivation): it does NOT sit near its nominal
    assert abs(cov_raw - 0.95) > abs(cov_cal - 0.90)             # calibrated is closer to its target


def test_calibrate_belief_covers_fresh_candidates_for_a_non_generalizing_belief():
    # regression: an independent belief returns a DIFFERENT default for unregistered candidates,
    # so without register-on-demand the predictor treated calibration (registered) and fresh
    # (unregistered) candidates inconsistently -> coverage collapsed (~31%). The conformal
    # predictor must register-on-demand so a fresh candidate gets the same prior -> ~90% coverage.
    import random

    from aiscience.reasoning.belief import SimpleBelief
    rng = random.Random(3)
    obs = {f"c{i}": [0.5 + rng.gauss(0, 0.2)] for i in range(200)}   # centred at 0.5, spread 0.2
    out = calibrate_belief(lambda: SimpleBelief(), obs, alpha=0.1, normalized=False)
    assert out is not None
    cal, predict = out
    covered = total = 0
    for i in range(2000):
        c = f"fresh{i}"                                     # never seen during calibration
        mu, sd = predict(c)
        lo, hi = cal.interval(mu, sd)
        y = 0.5 + rng.gauss(0, 0.2)
        covered += lo <= y <= hi
        total += 1
    assert covered / total >= 0.84                          # ~0.90 (not the broken ~0.31)


def test_calibrate_belief_abstains_when_it_cannot_split():
    out = calibrate_belief(lambda: None, {}, alpha=0.1)          # no data -> no folds
    assert out is None


def test_calibrate_belief_abstains_not_none_when_score_fold_is_all_leaders():
    # double-check regression: excluding the reported leaders from the q-hat SCORE set can empty it
    # while training data remains. That must yield an ABSTAINING calibrator (q-hat=inf), NOT None, so
    # a caller can tell "too few calibration points" from "no predictor could be fit". (When the loop
    # reported this calibrator's band, None silently dropped its 'ABSTAINED' caveat.)
    import math

    from aiscience.discovery.conformal import _calib_fold
    from aiscience.reasoning.belief import SimpleBelief
    obs = {"toluene": [0.9, 0.91], "paracetamol": [0.6, 0.61],
           "naproxen": [0.5, 0.51], "benzene": [0.4, 0.41]}
    leaders = [c for c in obs if _calib_fold(c) < 0.4]           # the whole calib fold
    assert leaders and [c for c in obs if _calib_fold(c) >= 0.4]  # (fixture sanity: both folds non-empty)
    out = calibrate_belief(lambda: SimpleBelief(), obs, alpha=0.1, query=leaders)
    assert out is not None                                       # NOT dropped
    cal, _ = out
    assert not math.isfinite(cal.quantile)                       # abstains (infinite band) instead


def test_discovery_loop_reports_a_calibrated_interval_for_the_winner():
    # the loop wires conformal calibration end-to-end: a GP run over a structured landscape
    # reports a calibrated interval that BRACKETS the winner's point estimate, and the band is
    # surfaced as a caveat. (StubSimulator 'structured' is feature-smooth so the GP generalizes.)
    from aiscience.discovery.loop import DiscoveryLoop
    from aiscience.discovery.simulator import StubSimulator
    from aiscience.discovery.surrogate import GPBelief, HashFeaturizer
    sim = StubSimulator(noise=0.06, landscape="structured")
    loop = DiscoveryLoop(sim, replicates=3,
                         belief_factory=lambda: GPBelief(HashFeaturizer(64)))
    d = loop.run([f"cand{i:03d}" for i in range(40)], objective="quality",
                 rounds=4, batch=10, early_stop=False)
    cal = d.calibrated
    assert cal and not cal.get("abstained")
    lo, hi = cal["interval"]
    assert lo <= cal["point"] <= hi                            # the band brackets the point estimate
    assert cal["coverage"] == 0.9 and cal["n_calib"] >= 1
    assert any(c.startswith("Measurement repeatability") for c in d.caveats)


def test_discovery_loop_calibration_is_hashseed_independent():
    # the replicate band scores candidates in sorted order and the GP diagnostic's train/calib split
    # is a stable sha256 hash, so the calibrated interval is reproducible across processes (the
    # determinism the platform promises).
    from aiscience.discovery.loop import DiscoveryLoop
    from aiscience.discovery.simulator import StubSimulator
    from aiscience.discovery.surrogate import GPBelief, HashFeaturizer

    def run():
        loop = DiscoveryLoop(StubSimulator(noise=0.05, landscape="structured"), replicates=3,
                             belief_factory=lambda: GPBelief(HashFeaturizer(64)))
        return loop.run([f"m{i:03d}" for i in range(30)], objective="quality",
                        rounds=3, batch=10, early_stop=False).calibrated.get("interval")
    assert run() == run()


def test_calibrator_interval_is_symmetric_and_uses_the_quantile():
    cal = ConformalCalibrator(quantile=2.0, normalized=True, n_calib=50, alpha=0.1)
    assert cal.interval(1.0, 0.5) == (1.0 - 1.0, 1.0 + 1.0)       # half = q*sigma = 2*0.5
    cal_abs = ConformalCalibrator(quantile=0.3, normalized=False, n_calib=50, alpha=0.1)
    assert cal_abs.interval(1.0, 0.5) == (0.7, 1.3)               # half = q (sigma ignored)


# ---------- Input validation ----------
@pytest.mark.parametrize("alpha", [0, 1, 1.5, -0.5, float("nan"), True, "0.1"])
def test_fit_split_conformal_rejects_alpha_outside_the_open_unit_interval(alpha):
    calib = [(i, float(i)) for i in range(10)]
    with pytest.raises(ValueError):
        fit_split_conformal(lambda c: (0.0, 1.0), calib, alpha=alpha, normalized=False)


def test_non_finite_calibration_scores_are_skipped_not_counted():
    calib = [(i, 0.1 * i) for i in range(19)] + [(19, float("nan"))]
    cal = fit_split_conformal(lambda c: (0.0, 1.0), calib, alpha=0.1, normalized=False)
    assert cal.n_calib == 19 and math.isfinite(cal.quantile)


def test_normalized_point_with_zero_sigma_is_skipped():
    calib = [(i, 0.1 * i) for i in range(20)]
    cal = fit_split_conformal(lambda c: (0.0, 0.0 if c == 0 else 1.0), calib, alpha=0.1,
                              normalized=True)
    assert cal.n_calib == 19 and cal.quantile < 10.0       # no 1e9-scale score from sd=0


def test_calib_fold_is_strictly_below_one(monkeypatch):
    assert all(0.0 <= _calib_fold(f"x{i}") < 1.0 for i in range(2000))
    # drive _calib_fold itself with the largest 32-bit prefix: dividing by 0xFFFFFFFF gave exactly
    # 1.0 (outside the [0, 1) split), the 2**32 divisor gives 1 - 2**-32
    import types

    from aiscience.discovery import conformal as conf

    class _Digest:
        def __init__(self, *_):
            pass

        def hexdigest(self):
            return "ffffffff" + "0" * 56
    monkeypatch.setattr(conf, "hashlib", types.SimpleNamespace(sha256=_Digest))
    top = conf._calib_fold("anything")
    assert top < 1.0 and top == 1.0 - 2 ** -32


@pytest.mark.parametrize("alpha", [np.float32(0.1), np.float64(0.1), np.float16(0.25)])
def test_alpha_accepts_numpy_real_scalars(alpha):
    # before: _check_alpha took only int/float, so np.float32(0.1) raised ValueError
    calib = [(i, float(i)) for i in range(20)]
    cal = fit_split_conformal(lambda c: (0.0, 1.0), calib, alpha=alpha, normalized=False)
    assert type(cal.alpha) is float and abs(cal.alpha - float(alpha)) < 1e-12
    rep = calibrate_replicates({f"c{i}": [0.1 * i, 0.1 * i + 0.01] for i in range(20)}, alpha=alpha)
    assert type(rep.alpha) is float and math.isfinite(rep.quantile)


@pytest.mark.parametrize("alpha", [np.bool_(True), True, 0, 1.0, "0.1"])
def test_calibrate_replicates_rejects_bad_alpha(alpha):
    with pytest.raises(ValueError):
        calibrate_replicates({"a": [0.1, 0.2], "b": [0.3, 0.4]}, alpha=alpha)


# ---------- The loop's replicate-residual band ----------
class _TableSim(StubSimulator):
    """Truth table plus seed-deterministic gaussian noise (identical draws for a shifted table)."""
    name = "table"

    def __init__(self, table, noise=0.02, shift=0.0):
        super().__init__(noise=noise)
        self.table = dict(table)
        self.shift = shift

    def value_range(self, objective="quality"):
        return (-10.0, 10.0)

    def true_value(self, candidate, objective="quality"):
        return self.table[candidate] + self.shift


def _shift_table():
    t = {f"r{i:02d}": 0.50 for i in range(28)}
    t["runner"] = 0.60
    t["winner"] = 0.75
    return t


def test_band_width_does_not_move_when_every_value_is_shifted():
    # the old band's SimpleBelief width was the pool's distance from the 0.5 prior: 0.0219 -> 0.2022
    # for a +0.2 shift with identical noise and margins
    t = _shift_table()
    a = DiscoveryLoop(_TableSim(t), replicates=3).run(list(t), objective="quality", rounds=2,
                                                      early_stop=False).calibrated
    b = DiscoveryLoop(_TableSim(t, shift=0.2), replicates=3).run(list(t), objective="quality", rounds=2,
                                                                 early_stop=False).calibrated
    assert a["half_width"] == b["half_width"] and a["half_width"] < 0.1
    assert "lead_is_real" not in a and "lead_is_real" not in b


def test_simple_belief_clear_winner_gets_an_interval_at_14_candidates():
    t = {f"r{i:02d}": 0.1 + 0.02 * i for i in range(13)}
    t["winner"] = 0.95
    d = DiscoveryLoop(_TableSim(t, noise=0.05), replicates=3).run(
        list(t), objective="quality", rounds=3, early_stop=False)
    cal = d.calibrated
    assert d.best == "winner"
    assert not cal.get("abstained") and cal["half_width"] < 0.3
    assert cal["method"] == "absolute split-conformal over held-out replicates"
    assert "lead_is_real" not in cal


def test_two_candidates_abstain_explicitly_with_a_caveat():
    d = DiscoveryLoop(StubSimulator(noise=0.05), replicates=3).run(["A", "B"], objective="quality",
                                                                   rounds=2)
    assert d.calibrated["abstained"] is True
    assert any(c.startswith("Calibrated uncertainty: ABSTAINED") for c in d.caveats)


def test_small_pool_abstain_caveat_states_the_count_needed():
    # 8 candidates -> 6 non-leaders in the score set, below the 9 a 90% band needs. Replicates do
    # not add calibration points, so the caveat must not advise adding them.
    d = DiscoveryLoop(StubSimulator(noise=0.05), replicates=3).run(
        [f"c{i:02d}" for i in range(8)], objective="quality", rounds=2)
    cav = [c for c in d.caveats if c.startswith("Calibrated uncertainty: ABSTAINED")]
    assert cav, d.calibrated
    assert d.calibrated["n_calib"] == 6
    assert "need at least 9" in cav[0] and "add replicates" not in cav[0]


def test_default_library_now_gets_an_interval():
    # the old train-fold band always abstained on the shipped 16-molecule library (n_calib 8)
    from aiscience.discovery.library import default_library
    d = DiscoveryLoop(StubSimulator()).run(default_library(), objective="quality")
    assert not d.calibrated.get("abstained") and d.calibrated["n_calib"] == 14


def test_single_replicate_abstain_caveat_asks_for_two_replicates():
    d = DiscoveryLoop(StubSimulator(noise=0.05), replicates=1).run(
        [f"c{i:02d}" for i in range(6)], objective="quality", rounds=1)
    cav = [c for c in d.caveats if c.startswith("Calibrated uncertainty: ABSTAINED")]
    assert cav and "replicates >= 2" in cav[0]


def test_replicate_band_covers_a_fresh_measurement_of_the_winner():
    # 60 seeded runs over a random 16-candidate landscape: a fresh measurement of `best` lands within
    # the band around the mean of its observations in >= 80% of runs (prototype: 0.85-0.975)
    hits = runs = 0
    for r in range(60):
        sim = StubSimulator(noise=0.05)
        pool = [f"s{r}-{i:02d}" for i in range(16)]
        obs = {}

        class _Rec(StubSimulator):
            name = "stub"

            def evaluate(self, candidate, *, objective="quality", seed=0, fidelity=None):
                v = sim.evaluate(candidate, objective=objective, seed=seed, fidelity=fidelity)
                obs.setdefault(candidate, []).append(v)
                return v
        d = DiscoveryLoop(_Rec(noise=0.05), replicates=3).run(pool, objective="quality", rounds=3,
                                                              batch=4, seed0=r, early_stop=False)
        cal = d.calibrated
        assert not cal.get("abstained")
        ys = obs[d.best]
        y = sim.evaluate(d.best, seed=10 ** 6 + r)
        hits += abs(y - sum(ys) / len(ys)) <= cal["half_width"]
        runs += 1
    assert hits / runs >= 0.8


def test_calibrate_replicates_excludes_leaders_and_single_replicate_candidates():
    obs = {"a": [0.1, 0.2], "b": [0.5], "lead": [0.9, 0.0]}
    cal = calibrate_replicates(obs, alpha=0.5, exclude=["lead"])
    assert cal.n_calib == 1 and cal.quantile == pytest.approx(0.1)
