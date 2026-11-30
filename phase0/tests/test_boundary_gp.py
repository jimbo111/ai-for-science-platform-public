"""GP surrogate over LWE configs: interpolation/uncertainty sanity, and the boundary mapper's
surrogate='gp' mode generalizing to an UNTESTED (n, h).
"""
import math
import random

import numpy as np

from aiscience.discovery.boundary import BoundaryMapper, ConfigStat
from aiscience.discovery.boundary_gp import BoundaryGP, fit_boundary_gp
from aiscience.discovery.lwe import LWEAttackSimulator, parse_config
from aiscience.discovery.lwe_instance import baseline_attack_backend


def _rate(n, h):
    return 1.0 / (1.0 + math.exp(0.06 * (n + 20 * h) - 6))


def _grid_stats():
    stats = []
    for n in (24, 48, 96):
        for h in (1, 3, 5):
            r = _rate(n, h)
            stats.append(ConfigStat(f"n={n},h={h},beta=5", trials=20, cracks=int(round(r * 20))))
    return stats


def test_gp_interpolates_untested_config():
    gp = fit_boundary_gp(_grid_stats())
    assert gp is not None
    # an UNTESTED point between training configs is predicted close to truth
    m, s = gp.predict(48, 2)
    assert abs(m - _rate(48, 2)) < 0.15
    assert 0.0 <= m <= 1.0 and s > 0
    # monotone corners, and uncertainty grows away from the training support
    assert gp.predict(24, 1)[0] > gp.predict(96, 5)[0]
    assert gp.predict(48, 3)[1] < gp.predict(300, 20)[1]


def test_fit_boundary_gp_needs_enough_points():
    assert fit_boundary_gp([ConfigStat("n=24,h=1,beta=5", trials=5, cracks=5)]) is None
    assert fit_boundary_gp([]) is None


def test_gp_predict_before_fit_raises():
    try:
        BoundaryGP().predict(64, 3)
        assert False, "expected RuntimeError"
    except RuntimeError:
        pass


def test_surrogate_must_be_valid():
    try:
        BoundaryMapper(LWEAttackSimulator(), surrogate="bogus")
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_gp_mode_maps_and_generalizes():
    sim = LWEAttackSimulator(attack_backend=baseline_attack_backend)
    pool = [f"n={n},h={h},beta=5" for n in (24, 32) for h in (1, 2, 3, 4, 5)]
    res = BoundaryMapper(sim, threshold=0.5, warmup=2, surrogate="gp").map(pool, budget=60, batch=3, seed0=0)

    assert res.evaluations == 60
    assert res.gp is not None                            # a surrogate was fit
    # every tested config carries a GP prediction...
    assert all(st.gp_mean is not None for st in res.stats)
    # ...and the map GENERALIZES: predict a config NOT in the pool
    pred = res.predict(40, 2)
    assert pred is not None and 0.0 <= pred[0] <= 1.0 and pred[1] > 0
    # the FDR and conformal layers still ran under GP acquisition
    assert res.fdr and res.conformal


# ---- Per-config noise from trial counts, constant-feature guard, vectorised predict ----

def _logistic(n, h):
    return 1.0 / (1.0 + math.exp(0.15 * (n - 32) + 1.2 * (h - 3)))


class _LogisticSim:
    """Bernoulli trials from a logistic crack-rate surface, deterministic per (candidate, seed)."""

    def is_valid(self, c):
        return parse_config(c) is not None

    def true_value(self, c, objective="crack"):
        cfg = parse_config(c)
        return _logistic(cfg["n"], cfg["h"])

    def evaluate(self, c, *, objective="crack", seed=0, fidelity=None):
        return 1.0 if random.Random(f"{c}|{seed}").random() < self.true_value(c) else 0.0


def test_gp_mode_spreads_acquisition():
    # 24-config grid: with a fixed GP noise the std of a retested config never shrank, so gp-mode
    # straddle put ~74% of the budget on one config; with Beta-variance noise it spreads (~0.35).
    # settle_eps=0 turns off the narrow-band settling rule, which on its own caps the share (~0.47),
    # so this measures the per-row noise alone.
    pool = [f"n={n},h={h}" for n in (24, 32, 40, 48) for h in range(1, 7)]
    shares = []
    for r in range(5):
        res = BoundaryMapper(_LogisticSim(), surrogate="gp", settle_eps=0.0).map(
            pool, budget=200, seed0=r * 10000)
        shares.append(max(st.trials for st in res.stats) / 200)
    assert sum(shares) / len(shares) <= 0.5, shares


def test_gp_target_is_posterior_mean_with_beta_variance_noise(monkeypatch):
    seen = {}
    orig = BoundaryGP.fit

    def spy(self, feats, y, noise_var=None):
        seen["y"], seen["nv"] = list(y), noise_var
        return orig(self, feats, y, noise_var=noise_var)

    monkeypatch.setattr(BoundaryGP, "fit", spy)
    stats = _grid_stats()
    fit_boundary_gp(stats)
    for st, y, nv in zip(stats, seen["y"], seen["nv"]):
        assert abs(y - st.mean) < 1e-12                  # (1+cracks)/(2+trials), not cracks/trials
        assert abs(nv - st.std ** 2) < 1e-12
    assert any(abs(y - st.cracks / st.trials) > 1e-6 for st, y in zip(stats, seen["y"]))


def test_gp_std_shrinks_with_trials():
    stats = [ConfigStat("n=40,h=4", trials=150, cracks=123)]
    stats += [ConfigStat(f"n={n},h={h}", trials=2, cracks=1)
              for n, h in ((32, 3), (32, 4), (40, 3), (40, 5), (48, 4), (48, 5))]
    gp = fit_boundary_gp(stats)
    m, s = gp.predict(40, 4)
    assert s < 0.08
    assert abs(m - 124 / 152) < 0.1                     # anchored near the 150-trial posterior mean


def test_single_n_pool_generalizes_one_unit_away():
    stats = [ConfigStat("n=32,h=1", trials=20, cracks=20), ConfigStat("n=32,h=3", trials=20, cracks=10),
             ConfigStat("n=32,h=5", trials=20, cracks=0)]
    gp = fit_boundary_gp(stats)
    m, s = gp.predict(33, 1)
    assert s < math.sqrt(gp.var)                       # not the prior std one unit of n away
    assert abs(m - 0.5) > 0.1                           # pulled toward the 20/20 neighbour


def test_predict_many_matches_predict():
    gp = fit_boundary_gp(_grid_stats())
    q = [[n, h] for n in (20, 24, 50, 96, 200) for h in (0, 1, 2.5, 5, 9)]
    means, stds = gp.predict_many(q)
    for (n, h), mm, ss in zip(q, means, stds):
        m, s = gp.predict(n, h)
        assert abs(m - mm) < 1e-12 and abs(s - ss) < 1e-12


def test_fit_rejects_bad_noise_shape():
    try:
        BoundaryGP().fit(np.array([[1.0, 2.0], [2.0, 3.0]]), np.array([0.1, 0.2]), noise_var=np.ones(3))
        assert False, "expected ValueError"
    except ValueError:
        pass
