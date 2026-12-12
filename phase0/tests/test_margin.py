"""Attack-reach margin: the arithmetic, the envelope reading, and the honesty constraints."""
import math

import pytest

from aiscience.discovery.margin import (PUBLISHED_ML_ATTACK_REACH, REFERENCE_SETS,
                                        attack_reach_margin, cbd_nonzero_fraction, reach_of,
                                        uniform_nonzero_fraction)


class _Map:
    """The slice of BoundaryMap that attack_reach_margin reads.

    `confirmed` is what BoundaryMap.crackable() returns: the FDR-confirmed configs, NOT every
    config whose mean cleared the threshold. `pool` is the whole pool, so the report can say how
    many configs bound nothing.
    """

    def __init__(self, confirmed, pool=None, threshold=0.5, evaluations=100):
        self._confirmed = list(confirmed)
        self.stats = list(pool if pool is not None else self._confirmed)
        self.threshold = threshold
        self.evaluations = evaluations

    def crackable(self):
        return list(self._confirmed)


# ---- the secret-weight arithmetic, against the closed forms ----
def test_cbd_nonzero_fraction_matches_the_binomial_formula():
    # P(coefficient = 0) = C(2 eta, eta) / 2**(2 eta)
    assert cbd_nonzero_fraction(2) == pytest.approx(1 - 6 / 16)      # 0.625
    assert cbd_nonzero_fraction(3) == pytest.approx(1 - 20 / 64)     # 0.6875
    # a wider distribution puts less mass on zero, so more coefficients are non-zero
    fracs = [cbd_nonzero_fraction(e) for e in range(1, 8)]
    assert fracs == sorted(fracs)
    assert all(0.0 < f < 1.0 for f in fracs)
    with pytest.raises(ValueError):
        cbd_nonzero_fraction(0)


def test_uniform_nonzero_fraction_matches_the_interval_formula():
    # ML-DSA's secret is uniform on the 2 eta + 1 integers of [-eta, eta] (FIPS 204 Algorithm 31),
    # so P(coefficient = 0) = 1 / (2 eta + 1)
    assert uniform_nonzero_fraction(2) == pytest.approx(1 - 1 / 5)   # 0.8
    assert uniform_nonzero_fraction(4) == pytest.approx(1 - 1 / 9)   # 0.888...
    # a uniform secret is DENSER than a centred-binomial one at the same eta, which is the whole
    # reason the two are not computed with the same formula
    for eta in (2, 3, 4):
        assert uniform_nonzero_fraction(eta) > cbd_nonzero_fraction(eta)
    with pytest.raises(ValueError):
        uniform_nonzero_fraction(0)


# ---- the reference table states what it claims to state ----
def test_reference_sets_are_internally_consistent_and_cited():
    assert {"ML-KEM-512", "ML-KEM-768", "ML-KEM-1024"} <= set(REFERENCE_SETS)
    assert {"ML-DSA-44", "ML-DSA-65", "ML-DSA-87"} <= set(REFERENCE_SETS)
    for name, ref in REFERENCE_SETS.items():
        assert ref.name == name
        assert ref.dimension > 0 and ref.expected_weight > 0
        assert ref.expected_weight <= ref.dimension
        assert ref.source.strip(), f"{name} must cite where its parameters come from"
        assert 0 < ref.weight_fraction <= 1
        # no fabricated parameters: a modulus is either a real one or absent, never a filler 0
        assert ref.modulus is None or ref.modulus > 1
    # ML-KEM is Module-LWE over a degree-256 ring: dimension = 256 * module rank k (FIPS 203 Tab. 2)
    for name, k, eta in (("ML-KEM-512", 2, 3), ("ML-KEM-768", 3, 2), ("ML-KEM-1024", 4, 2)):
        ref = REFERENCE_SETS[name]
        assert ref.dimension == 256 * k
        assert ref.modulus == 3329
        assert ref.expected_weight == pytest.approx(ref.dimension * cbd_nonzero_fraction(eta))
        assert ref.sparse is False              # the whole point: these secrets are dense
    # ML-DSA's s1 lives in R^ell with coefficients UNIFORM on [-eta, eta] (FIPS 204 Table 1 and
    # Algorithm 31) -- not centred binomial, and denser than ML-KEM's secret
    for name, ell, eta in (("ML-DSA-44", 4, 2), ("ML-DSA-65", 5, 4), ("ML-DSA-87", 7, 2)):
        ref = REFERENCE_SETS[name]
        assert ref.dimension == 256 * ell
        assert ref.modulus == 8380417
        assert ref.expected_weight == pytest.approx(ref.dimension * uniform_nonzero_fraction(eta))
        assert ref.sparse is False
        assert "uniform" in ref.secret and "binomial" not in ref.secret
    # the sparse regime is marked sparse, and is the only one that is
    assert REFERENCE_SETS["FHE-bootstrap-sparse"].sparse is True
    assert sum(r.sparse for r in REFERENCE_SETS.values()) == 1
    assert len(PUBLISHED_ML_ATTACK_REACH) >= 3


# ---- the envelope comes from the CONFIRMED set only ----
def test_reach_takes_the_largest_confirmed_n_and_h_independently():
    reach = reach_of(["n=24,h=4", "n=48,h=3", "n=32,h=9"])
    assert (reach.n, reach.h) == (48.0, 9.0)        # per axis, from two different configs
    assert reach.configs == 3
    assert reach.one_config is False                # and the report must say so
    assert reach.weight_fraction == pytest.approx(9.0 / 48.0)


def test_reach_marks_an_envelope_one_config_actually_achieved():
    reach = reach_of(["n=48,h=9", "n=24,h=2"])
    assert (reach.n, reach.h) == (48.0, 9.0) and reach.one_config is True


def test_nothing_confirmed_means_no_envelope():
    assert reach_of([]) is None
    assert reach_of(["not an lwe config", ""]) is None      # unparseable, not guessed at
    reach = reach_of(["n=24,h=2", "junk"], unconfirmed=5)
    assert (reach.n, reach.h) == (24.0, 2.0)
    assert reach.configs == 1 and reach.unconfirmed == 5


def test_the_secret_type_is_read_off_the_confirmed_configs():
    assert reach_of(["n=32,h=2,secret=ternary"]).secret == "ternary"
    assert reach_of(["n=32,h=2", "n=48,h=2,secret=ternary"]).secret == "binary/ternary"


def test_a_mean_above_the_threshold_is_not_a_crack():
    """The regression this module exists to prevent: an envelope read off unconfirmed means.

    A pool is a multiple-comparisons problem, so the reach may only use what the false-discovery
    control confirmed. Here 4 configs look crackable and none was confirmed.
    """
    bm = _Map(confirmed=[], pool=["n=192,h=3", "n=128,h=3", "n=64,h=2", "n=32,h=1"])
    report = attack_reach_margin(bm, attack="proxy")
    assert report.reach is None and report.rows == []
    text = report.summary()
    assert "no configuration was confirmed crackable" in text
    assert "192" not in text                      # no envelope, so no dimension is claimed
    assert "x short" not in text                  # and no gap factor is printed at all


# ---- the margin arithmetic ----
def test_margin_reports_both_gaps_and_calls_nothing_reached():
    report = attack_reach_margin(_Map(["n=48,h=3"]), attack="brute force")
    assert report.reach.n == 48.0
    by_name = {r.reference: r for r in report.rows}
    assert set(by_name) == set(REFERENCE_SETS)
    row = by_name["ML-KEM-768"]
    assert row.dimension_factor == pytest.approx(768 / 48)          # 16x
    assert row.weight_factor == pytest.approx(480 / 3)              # 160x
    assert row.within_dimension is False and row.within_weight is False
    assert row.reached is False
    assert all(not r.reached for r in report.rows)


def test_both_directions_must_close_for_a_set_to_be_in_reach():
    # a dimension large enough for ML-KEM-512 but a sparse secret: still not in reach
    report = attack_reach_margin(_Map(["n=4096,h=8"]))
    row = {r.reference: r for r in report.rows}["ML-KEM-512"]
    assert row.within_dimension is True and row.dimension_factor is None
    assert row.within_weight is False and row.reached is False
    # covering the expected weight as well is what flips it
    report = attack_reach_margin(_Map(["n=4096,h=400"]))
    row = {r.reference: r for r in report.rows}["ML-KEM-512"]
    assert row.within_weight is True and row.reached is True


def test_a_zero_weight_reach_reports_an_unbounded_gap_rather_than_dividing_by_zero():
    # h = 0 is a valid config: no non-zero secret coefficient was ever recovered, so the weight
    # gap has no finite ratio. It must not raise, and must not read as "covered".
    report = attack_reach_margin(_Map(["n=32,h=0"]))
    row = {r.reference: r for r in report.rows}["ML-KEM-512"]
    assert row.within_weight is False and row.weight_factor == math.inf
    assert row.reached is False
    assert "unbounded" in report.summary()


def test_an_empty_run_reports_no_reach_rather_than_a_safety_claim():
    report = attack_reach_margin(_Map([]), attack="brute force")
    assert report.reach is None and report.rows == []
    text = report.summary()
    assert "no configuration was confirmed crackable" in text
    assert "not confirmed is not uncrackable" in text


# ---- the honesty constraints the summary has to carry ----
def test_summary_never_reads_as_a_security_claim():
    report = attack_reach_margin(_Map(["n=48,h=3"], pool=["n=48,h=3", "n=64,h=9"],
                                      threshold=0.5, evaluations=180),
                                 attack="brute-force sparse search")
    text = report.summary()
    assert "brute-force sparse search" in text and "180 evaluations" in text
    assert "not a security margin" in text
    assert "architecture/11 A1" in text
    assert "unsupported at this budget, not safe" in text
    assert "secret is not sparse" in text            # flagged on every dense reference row
    assert "16.0x short" in text and "160.0x short" in text
    assert "1 config(s) in the pool were not confirmed" in text
    for ref in ("ML-KEM-512", "ML-KEM-768", "ML-KEM-1024", "ML-DSA-44", "ML-DSA-87"):
        assert ref in text
    assert len(report.caveats) >= 5


def test_custom_reference_sets_replace_the_builtin_table():
    from aiscience.discovery.margin import ReferenceSet
    mine = {"toy": ReferenceSet("toy", dimension=64, modulus=97, secret="sparse binary",
                                expected_weight=4.0, sparse=True, source="made up for this test")}
    report = attack_reach_margin(_Map(["n=32,h=2"]), references=mine)
    assert [r.reference for r in report.rows] == ["toy"]
    assert report.rows[0].dimension_factor == pytest.approx(2.0)
    assert report.rows[0].weight_factor == pytest.approx(2.0)


# ---- against a real boundary map ----
def test_margin_reads_a_real_boundary_map():
    from aiscience.discovery.boundary import BoundaryMapper
    from aiscience.discovery.lwe import LWEAttackSimulator
    from aiscience.discovery.lwe_instance import baseline_attack_backend
    sim = LWEAttackSimulator(attack_backend=baseline_attack_backend)
    pool = [f"n={n},h={h},beta=5" for n in (16, 24) for h in (1, 2, 6)]
    bm = BoundaryMapper(sim, threshold=0.5, warmup=2).map(pool, budget=60, batch=3)
    report = attack_reach_margin(bm, attack="baseline sparse search")
    assert report.evaluations == bm.evaluations
    assert report.threshold == bm.threshold
    # whatever it reports must be exactly what the FDR confirmed, never more
    assert (report.reach is None) == (not bm.crackable())
    if report.reach is not None:                    # the baseline cracks the easy corner
        assert report.reach.n <= 24 and math.isfinite(report.reach.h)
        assert report.reach.configs == len(bm.crackable())
        assert all(not r.reached for r in report.rows)   # toy dimensions reach nothing standardised
    assert "not a security margin" in report.summary()
