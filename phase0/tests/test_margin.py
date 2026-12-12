"""Attack-reach margin: the arithmetic, the envelope reading, and the honesty constraints."""
import math

import pytest

from aiscience.discovery.margin import (PUBLISHED_ML_ATTACK_REACH, REFERENCE_SETS,
                                        attack_reach_margin, cbd_nonzero_fraction, reach_of)


class _Map:
    """The slice of BoundaryMap that attack_reach_margin reads."""

    def __init__(self, rows, threshold=0.5, evaluations=100):
        self.frontier_rows = rows
        self.threshold = threshold
        self.evaluations = evaluations


def _row(n, h_last_crack, status="bracketed", secret="binary"):
    return {"group": (("beta", 5.0), ("q", 3329.0), ("secret", secret)), "n": float(n),
            "status": status, "h_crit": None, "h_last_crack": h_last_crack,
            "h_first_safe": None, "n_untested": 0, "crossings": [], "threshold": 0.5}


# ---- the centred-binomial weight, against the closed form ----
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


# ---- the reference table states what it claims to state ----
def test_reference_sets_are_internally_consistent_and_cited():
    assert {"ML-KEM-512", "ML-KEM-768", "ML-KEM-1024"} <= set(REFERENCE_SETS)
    for name, ref in REFERENCE_SETS.items():
        assert ref.name == name
        assert ref.dimension > 0 and ref.expected_weight > 0
        assert ref.expected_weight <= ref.dimension
        assert ref.source.strip(), f"{name} must cite where its parameters come from"
        assert 0 < ref.weight_fraction <= 1
    # ML-KEM is Module-LWE over a degree-256 ring: dimension = 256 * module rank
    for name, k, eta in (("ML-KEM-512", 2, 3), ("ML-KEM-768", 3, 2), ("ML-KEM-1024", 4, 2)):
        ref = REFERENCE_SETS[name]
        assert ref.dimension == 256 * k
        assert ref.modulus == 3329
        assert ref.expected_weight == pytest.approx(ref.dimension * cbd_nonzero_fraction(eta))
        assert ref.sparse is False              # the whole point: these secrets are dense
    # the sparse regime is marked sparse, and is the only one that is
    assert REFERENCE_SETS["FHE-bootstrap-sparse"].sparse is True
    assert sum(r.sparse for r in REFERENCE_SETS.values()) == 1
    assert len(PUBLISHED_ML_ATTACK_REACH) >= 3


# ---- the envelope ----
def test_reach_is_the_largest_cracked_dimension_and_its_largest_weight():
    rows = [_row(24, 4.0), _row(48, 3.0), _row(48, 5.0), _row(32, 9.0)]
    reach = reach_of(rows)
    assert (reach.n, reach.h) == (48.0, 5.0)        # largest n, then largest h AT that n
    assert reach.groups == 4 and reach.n_safe_only == 0
    assert reach.weight_fraction == pytest.approx(5.0 / 48.0)


def test_rows_that_cracked_nothing_bound_nothing():
    # 'all-safe' carries h_last_crack = -inf, 'untested' carries None; neither is a crack
    rows = [_row(64, float("-inf"), status="all-safe"), _row(96, None, status="untested"),
            _row(128, float("-inf"), status="non-monotone")]
    assert reach_of(rows) is None
    assert reach_of([]) is None
    rows.append(_row(24, 2.0))
    reach = reach_of(rows)
    assert (reach.n, reach.h) == (24.0, 2.0)
    assert reach.n_safe_only == 2                   # all-safe and non-monotone, not the untested one


def test_an_all_crack_row_contributes_its_largest_tested_weight():
    reach = reach_of([_row(64, 6.0, status="all-crack")])
    assert (reach.n, reach.h) == (64.0, 6.0)


def test_the_secret_type_is_read_off_the_config_group():
    reach = reach_of([_row(32, 2.0, secret="ternary")])
    assert reach.secret == "ternary"
    reach = reach_of([_row(32, 2.0, secret="binary"), _row(48, 2.0, secret="ternary")])
    assert reach.secret == "binary/ternary"


# ---- the margin arithmetic ----
def test_margin_reports_both_gaps_and_calls_nothing_reached():
    report = attack_reach_margin(_Map([_row(48, 3.0)]), attack="brute force")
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
    report = attack_reach_margin(_Map([_row(4096, 8.0, status="all-crack")]))
    row = {r.reference: r for r in report.rows}["ML-KEM-512"]
    assert row.within_dimension is True and row.dimension_factor is None
    assert row.within_weight is False and row.reached is False
    # covering the expected weight as well is what flips it
    report = attack_reach_margin(_Map([_row(4096, 400.0, status="all-crack")]))
    row = {r.reference: r for r in report.rows}["ML-KEM-512"]
    assert row.within_weight is True and row.reached is True


def test_an_empty_run_reports_no_reach_rather_than_a_safety_claim():
    report = attack_reach_margin(_Map([]), attack="brute force")
    assert report.reach is None and report.rows == []
    text = report.summary()
    assert "nothing cracked" in text
    assert "not cracked is not uncrackable" in text


# ---- the honesty constraints the summary has to carry ----
def test_summary_never_reads_as_a_security_claim():
    report = attack_reach_margin(_Map([_row(48, 3.0)], threshold=0.5, evaluations=180),
                                 attack="brute-force sparse search")
    text = report.summary()
    assert "brute-force sparse search" in text and "180 evaluations" in text
    assert "not a security margin" in text
    assert "architecture/11 A1" in text
    assert "unsupported at this budget, not safe" in text
    assert "secret is not sparse" in text            # flagged on every dense reference row
    assert "16.0x short" in text and "160.0x short" in text
    for ref in ("ML-KEM-512", "ML-KEM-768", "ML-KEM-1024"):
        assert ref in text
    assert len(report.caveats) >= 4


def test_custom_reference_sets_replace_the_builtin_table():
    from aiscience.discovery.margin import ReferenceSet
    mine = {"toy": ReferenceSet("toy", dimension=64, modulus=97, secret="sparse binary",
                                expected_weight=4.0, sparse=True, source="made up for this test")}
    report = attack_reach_margin(_Map([_row(32, 2.0)]), references=mine)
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
    if report.reach is not None:                    # the baseline cracks the easy corner
        assert report.reach.n <= 24 and math.isfinite(report.reach.h)
        assert all(not r.reached for r in report.rows)   # toy dimensions reach nothing standardised
    assert "not a security margin" in report.summary()
