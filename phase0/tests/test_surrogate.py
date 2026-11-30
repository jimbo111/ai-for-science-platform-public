"""Phase 1.2 — the generalizing GP surrogate (GPBelief)."""
from __future__ import annotations

import pytest

from aiscience.discovery.surrogate import GPBelief, HashFeaturizer


def test_gp_posterior_variance_matches_brute_force_definition():
    # predict()'s posterior variance must equal the GP definition
    # var = signal_var - ks^T K^{-1} ks, computed here independently with np.linalg.inv
    # (guards the O(m^3)->O(m^2) optimization — same numerics, faster path).
    import numpy as np
    b = GPBelief(HashFeaturizer(dim=64), noise=0.05)
    for c, v in [("AAAA", 0.9), ("AABA", 0.8), ("ZZZZ", 0.1), ("ZZYZ", 0.2), ("MMMM", 0.5)]:
        b.register(c); b.update(c, v)
    b._fit()
    X = b._X
    K = b._tanimoto(X, X) + (b.noise ** 2 + 1e-6) * np.eye(len(b._y))
    Kinv = np.linalg.inv(K)
    for cand in ["AAAA", "AACA", "ZZZZ", "QQQQ"]:           # tested + unseen
        x = b._feat(cand)[None, :]
        ks = b._tanimoto(X, x)
        var_ref = float(b.signal_var - ks[:, 0] @ (Kinv @ ks[:, 0]))
        got = b.predict(cand).std ** 2
        assert abs(got - max(var_ref, 1e-9)) < 1e-6        # matches the definition
        # MEAN pin: alpha is a matvec against the dense K^{-1} built from numpy inv(L);
        # it must match K^{-1}(y - prior)
        mean_ref = float(b.prior_mean + ks[:, 0] @ (Kinv @ (np.asarray(b._y) - b.prior_mean)))
        assert abs(b.predict(cand).mean - mean_ref) < 1e-6


def test_belief_similarity_seam():
    # batch diversity needs a feature-aware similarity. GPBelief: Tanimoto of features in
    # [0,1], self-similarity 1, similar strings > dissimilar. SimpleBelief: 0 (no features).
    from aiscience.reasoning.belief import SimpleBelief
    g = GPBelief(HashFeaturizer(dim=128))
    assert abs(g.similarity("ABCDEFGH", "ABCDEFGH") - 1.0) < 1e-6      # identical -> 1
    near = g.similarity("ABCDEFGH", "ABCDEFGX")
    far = g.similarity("ABCDEFGH", "ZZZZZZZZ")
    assert 0.0 <= far < near <= 1.0                                   # similar > dissimilar
    assert SimpleBelief().similarity("a", "b") == 0.0                 # no feature info -> no-op


def test_predict_mean_matches_predict_and_count_matches_n():
    # A cheaper mean-only path (no variance solve) for the sort sites that
    # discard std, and a count() accessor so the `tested` filter need not do a GP solve
    # just to read n. Both must agree with predict().
    from aiscience.reasoning.belief import SimpleBelief
    for b in (GPBelief(HashFeaturizer(dim=64), noise=0.05), SimpleBelief()):
        for c, v in [("AAAA", 0.9), ("AABA", 0.7), ("ZZZZ", 0.1)]:
            b.register(c); b.update(c, v)
        for cand in ["AAAA", "ZZZZ", "UNSEEN"]:
            assert abs(b.predict_mean(cand) - b.predict(cand).mean) < 1e-9
            assert b.count(cand) == b.predict(cand).n


def test_ucb_predicts_once_per_objective():
    # Ranking calls _ucb per candidate; it must read mean+std from ONE
    # Estimate, not call predict() twice (each GP predict is an O(m^2) solve).
    from aiscience.discovery.loop import DiscoveryLoop
    from aiscience.reasoning.belief import Estimate

    class _CountingBelief:
        def __init__(self):
            self.n = 0

        def predict(self, c):
            self.n += 1
            return Estimate(0.5, 0.1, 1)

    b = _CountingBelief()
    DiscoveryLoop()._ucb({"o": b}, ["o"], [1.0], "cand")
    assert b.n == 1                                      # one predict per objective, not two


def test_gpbelief_generalizes_to_unseen_candidates():
    """The whole point: predict UNSEEN candidates from their features."""
    b = GPBelief(HashFeaturizer(dim=256), noise=0.01)
    for c in ["AAAA", "AAAB", "AAAC"]:
        b.register(c); b.update(c, 0.9)
    for c in ["ZZZZ", "ZZZY", "ZZZX"]:
        b.register(c); b.update(c, 0.1)
    # never-tested candidates inherit value from feature-similar neighbours
    assert b.predict("AAAD").mean > b.predict("ZZZW").mean
    assert b.predict("AAAD").n == 0                      # genuinely unseen


def test_gpbelief_uncertainty_is_higher_for_novel():
    b = GPBelief(HashFeaturizer(dim=256), noise=0.01)
    for c in ["AAAA", "AAAB", "AAAC"]:
        b.register(c); b.update(c, 0.9)
    # a far-novel candidate is less certain than an observed one
    assert b.predict("QWERTY").std > b.predict("AAAA").std


def test_ensemble_belief_decomposes_uncertainty_and_satisfies_protocol():
    # borrowed feature (GNoME query-by-committee): an ensemble of GPs under different feature hashings
    # combines each member's posterior variance with the between-member DISAGREEMENT, so uncertainty
    # rises where the committee disagrees (mis-specification the single kernel can't see).
    import numpy as np
    from aiscience.discovery.surrogate import build_belief_factory, EnsembleGPBelief
    from aiscience.discovery.simulator import StubSimulator

    class _S:
        surrogate = "ensemble"
    b = build_belief_factory(_S(), StubSimulator())()
    assert isinstance(b, EnsembleGPBelief) and len(b.members) >= 2 and b.generalizes
    for c in ["AAAA", "AAAB", "AAAC", "AABA"]:
        b.register(c); b.update(c, 0.9)

    # variance decomposition identity: ensemble std^2 == mean(member var) + var(member means)
    for cand in ["AAAD", "ZZZZ", "QWER"]:
        mus = [m.predict(cand).mean for m in b.members]
        vs = [m.predict(cand).std ** 2 for m in b.members]
        e = b.predict(cand)
        assert abs(e.std ** 2 - (np.mean(vs) + np.var(mus))) < 1e-9
        assert e.std ** 2 >= np.mean(vs) - 1e-12                 # disagreement only ADDS uncertainty
        # predict_batch agrees with per-candidate predict
        mb, sb = b.predict_batch([cand])
        assert abs(mb[0] - e.mean) < 1e-9 and abs(sb[0] - e.std) < 1e-9

    # Protocol parity: count / most_informative_next / confident_enough all work
    assert b.count("AAAA") == 1 and b.count("nope") == 0
    assert b.most_informative_next() in b._c0()._counts
    assert isinstance(b.confident_enough(), bool)


def test_ensemble_surrogate_runs_in_the_loop():
    from aiscience.discovery.loop import DiscoveryLoop
    from aiscience.discovery.simulator import StubSimulator
    from aiscience.discovery.surrogate import build_belief_factory

    class _S:
        surrogate = "ensemble"
    sim = StubSimulator(noise=0.05, landscape="structured")
    d = DiscoveryLoop(sim, replicates=2, belief_factory=build_belief_factory(_S(), sim)).run(
        [f"c{i:02d}" for i in range(20)], objective="quality", rounds=4, batch=6, early_stop=False)
    assert d.best.startswith("c") and d.evaluations > 0 and d.leaderboard


def test_gp_replicate_aggregation_is_posterior_equivalent():
    # _fit collapses duplicate feature rows (g observations of a candidate) into one
    # sufficient-statistic row with noise tau^2/g, shrinking the O(m^3) solve from #observations to
    # #distinct. It must be POSTERIOR-IDENTICAL to fitting on the full replicated matrix.
    import numpy as np
    feat = HashFeaturizer(dim=64)
    reps = {"AAAA": 3, "AABA": 2, "ZZZZ": 4, "ZZYZ": 1, "MMMM": 3}
    vals = {"AAAA": 0.9, "AABA": 0.8, "ZZZZ": 0.1, "ZZYZ": 0.2, "MMMM": 0.5}
    b = GPBelief(feat, noise=0.05)
    for c, r in reps.items():
        b.register(c)
        for _ in range(r):
            b.update(c, vals[c])
    b._fit()
    assert b._X.shape[0] == len(reps) < sum(reps.values())      # collapsed to distinct rows
    # 8 replicate dof with zero scatter -> the estimated noise sits at its floor
    assert b.fit_noise == pytest.approx(0.01)

    # independent full-matrix GP over every replicated observation (the pre-aggregation model),
    # with the same observation noise the fit used
    X = np.stack([feat.featurize(c) for c in reps for _ in range(reps[c])]).astype(np.float32)
    y = np.array([vals[c] for c in reps for _ in range(reps[c])], dtype=np.float64)
    Kt = b._tanimoto(X, X) + (b.fit_noise ** 2 + 1e-6) * np.eye(len(y))
    Kinv = np.linalg.inv(Kt)
    for cand in ["AAAA", "ZZZZ", "MMMM", "UNSEEN", "QWER"]:
        x = feat.featurize(cand).astype(np.float32)[None, :]
        ks = b._tanimoto(X, x)[:, 0]
        mean_ref = float(b.prior_mean + ks @ (Kinv @ (y - b.prior_mean)))
        var_ref = float(b.signal_var - ks @ (Kinv @ ks))
        e = b.predict(cand)
        assert abs(e.mean - mean_ref) < 1e-6
        assert abs(e.std ** 2 - max(var_ref, 1e-9)) < 1e-6


def test_gpbelief_drops_into_loop():
    """Satisfies the Belief Protocol — runs as the loop's belief with no other change."""
    from aiscience.discovery.loop import DiscoveryLoop
    from aiscience.discovery.simulator import StubSimulator
    sim = StubSimulator(noise=0.0)
    cands = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot",
             "golf", "hotel", "india", "juliet", "kilo", "lima"]   # distinct -> low cross-talk
    truth = max(cands, key=lambda c: sim.true_value(c, "quality"))
    loop = DiscoveryLoop(sim, replicates=2,
                         belief_factory=lambda: GPBelief(HashFeaturizer(128), noise=0.02))
    d = loop.run(cands, objective="quality", rounds=3, batch=6)
    assert d.best in cands
    assert truth in [c for c, _, _ in d.leaderboard[:3]]   # GP ranks the true argmax near the top


def test_morgan_featurizer_real_fingerprints():
    pytest.importorskip("rdkit")
    from aiscience.discovery.surrogate import MorganFeaturizer
    f = MorganFeaturizer(dim=512)
    v = f.featurize("CC(=O)Oc1ccccc1C(=O)O")             # aspirin
    assert v.shape == (512,) and v.sum() > 0             # some bits set
    assert f.featurize("not_a_molecule((").sum() == 0    # invalid -> empty vector


def _fitted_gp(n=60):
    gp = GPBelief(HashFeaturizer())
    for i in range(n):
        c = f"CAND{i:03d}"
        gp.register(c)
        gp.update(c, (i % 7) / 7.0)
    return gp


# Pinned posterior values. Any change to the fit/predict path that is meant to be numerically
# inert (K^-1 is formed once per fit from numpy inv(L); alpha and the variance are matvecs against
# it) must reproduce them. Re-pinned once when HashFeaturizer switched to crc32 n-gram hashing
#; no replicates here, so the replicate noise estimate does not apply.
_REFERENCE = [
    ("CAND000", 0.025253333079201468, 0.07736175978037271),
    ("CAND017", 0.43122343735505786, 0.077361759780372),
    ("CAND059", 0.4259101897462215, 0.07736175978037936),
    ("UNSEEN-XYZ", 0.45358653127632703, 0.4815309319632189),
]


def test_gp_predict_is_numerically_unchanged_by_the_fast_path():
    gp = _fitted_gp()
    for cand, mean, std in _REFERENCE:
        e = gp.predict(cand)
        assert e.mean == pytest.approx(mean, abs=1e-9)
        assert e.std == pytest.approx(std, abs=1e-9)


def test_gp_refits_after_new_observations():
    """The cached factorization must be invalidated by `update` — a stale
    K^-1 would silently freeze the posterior."""
    gp = _fitted_gp()
    before = gp.predict("CAND000").mean
    for _ in range(5):
        gp.update("CAND000", 1.0)
    assert gp.predict("CAND000").mean > before


# ---------- Tanimoto defined for all-zero feature rows ----------
class _ZeroFeat:
    """'Z' featurizes to all zeros (like Morgan on '' or bad SMILES); others to a one-hot."""
    name = "zero-test"
    dim = 16

    def featurize(self, c):
        import numpy as np
        v = np.zeros(self.dim, dtype=np.float32)
        if c != "Z":
            v[sum(map(ord, c)) % self.dim] = 1.0
        return v


def test_all_zero_feature_row_is_learnable():
    b = GPBelief(_ZeroFeat())
    b.update("Z", 0.9)
    b.update("Z", 0.9)
    e = b.predict("Z")
    assert e.mean > 0.8 and e.std < 0.2          # was Estimate(0.5, 0.5): never learned
    assert b.similarity("Z", "Z") == pytest.approx(1.0)
    assert b.similarity("Z", "A") == 0.0         # zero row vs non-zero row stays dissimilar


def test_all_zero_row_does_not_change_nonzero_predictions():
    with_z, without = GPBelief(_ZeroFeat()), GPBelief(_ZeroFeat())
    for b in (with_z, without):
        b.update("A", 0.7)
        b.update("B", 0.2)
    with_z.update("Z", 0.9)
    for c in ("A", "B", "C"):
        assert with_z.predict(c).mean == pytest.approx(without.predict(c).mean, abs=1e-12)
        assert with_z.predict(c).std == pytest.approx(without.predict(c).std, abs=1e-12)
    mb, sb = with_z.predict_batch(["Z", "A"])     # batched kernel takes the same guard
    assert mb[0] == pytest.approx(with_z.predict("Z").mean, abs=1e-9)
    assert sb[1] == pytest.approx(with_z.predict("A").std, abs=1e-9)


# ---------- HashFeaturizer mixes the n-gram hash ----------
def test_hash_featurizer_rows_are_mostly_distinct():
    h = HashFeaturizer()
    rows = {h.featurize(f"c{i:03d}").tobytes() for i in range(1000)}
    assert len(rows) >= 980                      # was 680: c060 and c200 collided, etc.


# ---------- Replicate-estimated observation noise ----------
def _replicated_gp(sd, reps=4, n=12, seed=0):
    import random
    rng = random.Random(seed)
    b = GPBelief(HashFeaturizer())
    truth = {f"cand{i:02d}": 0.2 + 0.05 * i for i in range(n)}
    for c, t in truth.items():
        b.register(c)
        for _ in range(reps):
            b.update(c, t + rng.gauss(0.0, sd))
    return b, truth


def test_gp_noise_is_estimated_from_replicate_scatter():
    b, _ = _replicated_gp(0.3)
    e = b.predict("cand03")
    assert e.std > 0.1                           # fixed noise 0.08 gave ~0.04 whatever the scatter
    assert 0.2 <= b.fit_noise <= 0.4
    assert b.noise == 0.08                       # the prior is not mutated


def test_gp_identical_replicates_give_tight_unshrunk_posterior():
    b, truth = _replicated_gp(0.0)
    e = b.predict("cand03")
    assert e.std < 0.02
    assert abs(e.mean - truth["cand03"]) < 1e-3  # fixed noise shrank it toward the 0.5 prior


def test_gp_few_replicates_keep_the_noise_prior():
    import numpy as np
    b = GPBelief(HashFeaturizer(dim=64), noise=0.05)
    obs = [("AAAA", 0.9), ("AAAA", 0.7), ("ZZZZ", 0.1), ("ZZZZ", 0.3), ("MMMM", 0.5)]  # dof = 2
    for c, v in obs:
        b.update(c, v)
    b._fit()
    assert b.fit_noise == b.noise
    feat = b.featurizer
    X = np.stack([feat.featurize(c) for c, _ in obs]).astype(np.float32)
    y = np.array([v for _, v in obs])
    Kinv = np.linalg.inv(b._tanimoto(X, X) + (b.noise ** 2 + 1e-6) * np.eye(len(y)))
    for cand in ("AAAA", "ZZZZ", "QWER"):
        ks = b._tanimoto(X, feat.featurize(cand)[None, :])[:, 0]
        assert b.predict(cand).mean == pytest.approx(b.prior_mean + ks @ (Kinv @ (y - b.prior_mean)),
                                                     abs=1e-9)


def test_gp_winner_interval_covers_truth_under_real_noise():
    # Seeded calibration check: 24-candidate structured stub, oracle noise 0.2, 3 replicates.
    # With the fixed 0.08 noise the winner's mean +/- 1.96 std covered its true value in 5 of 30
    # runs; with the replicate estimate, 22 of 30.
    from aiscience.discovery.loop import DiscoveryLoop
    from aiscience.discovery.simulator import StubSimulator
    sim = StubSimulator(noise=0.2, landscape="structured")
    covered = 0
    for r in range(30):
        cands = [f"r{r}c{i:02d}" for i in range(24)]
        d = DiscoveryLoop(sim, replicates=3, belief_factory=lambda: GPBelief(HashFeaturizer())).run(
            cands, objective="quality", seed0=1000 * r)
        covered += abs(sim.true_value(d.best, "quality") - d.estimate.mean) <= 1.96 * d.estimate.std
    assert covered / 30 >= 0.5


# ---------- confident_enough uses one batched prediction ----------
def _old_confident(belief, counts, margin=0.1, max_std=0.2):
    """The earlier per-candidate implementation, kept to pin behaviour."""
    import math
    tested = [c for c in counts if counts[c] > 0]
    if not tested:
        return False
    ranked = sorted(tested, key=lambda c: belief.predict(c).mean, reverse=True)
    top = belief.predict(ranked[0])
    if not (math.isfinite(top.std) and math.isfinite(top.mean)) or top.std > max_std:
        return False
    if len(ranked) == 1:
        return top.n > 0
    second = belief.predict(ranked[1])
    lead = top.mean - second.mean          # the runner-up's std counts too (z=2)
    return lead >= margin and lead >= 2.0 * math.sqrt(top.std ** 2 + second.std ** 2)


def test_confident_enough_batched_matches_per_candidate_rule():
    import random
    from aiscience.discovery.surrogate import EnsembleGPBelief, _ensemble_featurizers
    seen = set()
    for seed in range(50):
        rng = random.Random(seed)
        ens = seed % 2 == 1
        b = (EnsembleGPBelief(members=[GPBelief(f) for f in _ensemble_featurizers(False)]) if ens
             else GPBelief(HashFeaturizer(dim=64)))
        n = rng.randint(1, 40)
        cands = [f"x{rng.randrange(10**6):06d}" for _ in range(n)]
        for c in cands:
            for _ in range(rng.randint(1, 3)):
                b.update(c, rng.random())
        if seed % 5 == 0 and n > 1:              # near-tie: duplicate the leader's data on another name
            for _ in range(6):
                b.update(cands[1], 0.99)
                b.update(cands[0], 0.99)
        counts = (b._c0() if ens else b)._counts
        for margin, max_std in ((0.1, 0.2), (0.0, 0.5), (0.01, 1.0)):
            got = b.confident_enough(margin=margin, max_std=max_std)
            assert got == _old_confident(b, counts, margin, max_std)
            seen.add(got)
    assert seen == {True, False}                 # both outcomes exercised


def test_confident_from_keeps_first_candidate_on_ties():
    from aiscience.discovery.surrogate import _confident_from
    # equal leading means: the first in order is the leader, the tie gives zero lead
    assert _confident_from(["a", "b"], [0.8, 0.8], [0.0, 0.0], [1, 1], margin=0.0, max_std=0.2)
    assert not _confident_from(["b", "a"], [0.8, 0.8], [0.9, 0.0], [1, 1], margin=0.0, max_std=0.2)
    assert not _confident_from([], [], [], [], margin=0.1, max_std=0.2)


# ---------- Factory and GP hygiene ----------
def test_belief_factory_rejects_unknown_surrogate():
    from types import SimpleNamespace
    from aiscience.discovery.simulator import StubSimulator
    from aiscience.discovery.surrogate import build_belief_factory
    with pytest.raises(ValueError, match="unknown surrogate 'GP'"):
        build_belief_factory(SimpleNamespace(surrogate="GP"), StubSimulator())
    from aiscience.reasoning.belief import SimpleBelief
    assert isinstance(build_belief_factory(object(), StubSimulator())(), SimpleBelief)  # default


def test_belief_factory_passes_exploration():
    from types import SimpleNamespace
    from aiscience.discovery.simulator import StubSimulator
    from aiscience.discovery.surrogate import build_belief_factory
    for name in ("independent", "gp", "ensemble"):
        b = build_belief_factory(SimpleNamespace(surrogate=name), StubSimulator(), exploration=2.0)()
        assert b.exploration == 2.0
        for m in getattr(b, "members", []):
            assert m.exploration == 2.0


def test_gp_jitter_escalation_is_recorded_and_logged(monkeypatch, caplog):
    import logging
    import numpy as np
    real = np.linalg.cholesky
    fails = {"left": 2}

    def flaky(a):
        if fails["left"]:
            fails["left"] -= 1
            raise np.linalg.LinAlgError("forced")
        return real(a)

    b = GPBelief(HashFeaturizer(dim=64))
    b.update("AAAA", 0.9)
    b.update("ZZZZ", 0.1)
    monkeypatch.setattr(np.linalg, "cholesky", flaky)
    with caplog.at_level(logging.WARNING, logger="aiscience.discovery.surrogate"):
        b._fit()
    assert b.fit_jitter_scale == 100.0
    assert any("multiplied by 100" in r.getMessage() for r in caplog.records)


def test_gp_fit_raises_when_cholesky_never_succeeds(monkeypatch):
    import numpy as np

    real = np.linalg.cholesky

    def broken(a):                                 # fails for any non-diagonal kernel matrix
        if np.count_nonzero(a - np.diag(np.diag(a))):
            raise np.linalg.LinAlgError("forced")
        return real(a)

    b = GPBelief(HashFeaturizer(dim=64))
    b.update("AAAA", 0.9)
    b.update("AAAB", 0.8)
    monkeypatch.setattr(np.linalg, "cholesky", broken)
    with pytest.raises(np.linalg.LinAlgError):     # was: silently fit a diagonal (prior-only) model
        b._fit()


def test_morgan_generator_bits_match_legacy_api():
    pytest.importorskip("rdkit")
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from aiscience.discovery.surrogate import MorganFeaturizer
    for dim, radius in ((1024, 2), (2048, 3)):
        f = MorganFeaturizer(dim=dim, radius=radius)
        for smi in ("CC(=O)Oc1ccccc1C(=O)O", "c1ccccc1", "CCO", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
                    "C1CCCCC1N"):
            legacy = AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(smi), radius, nBits=dim)
            assert sorted(int(i) for i in f.featurize(smi).nonzero()[0]) == list(legacy.GetOnBits())
