"""Phase 3 — cumulative cross-site/cross-sweep FDR ledger.

This closes the one explicitly-deferred governance item (A2 in architecture/11):
the Phase-2 `portfolio_fdr` controls FDR *within one sweep*,
but a federation pools asserted discoveries across MANY sites and sessions — so the
false-discovery rate must be controlled over the CUMULATIVE family, not per-sweep.
"""
from __future__ import annotations

import math
import random

import pytest as _pytest

from aiscience.discovery.governance import portfolio_fdr
from aiscience.federated.ledger import CumulativeFDRLedger


def test_promotes_a_strong_claim_among_nulls():
    led = CumulativeFDRLedger(q=0.05)
    led.submit("real", 0.0001)
    for i in range(10):
        led.submit(f"null{i}", 0.6 + 0.03 * i)
    assert "real" in led.promoted()
    assert all(f"null{i}" not in led.promoted() for i in range(10))


def test_empty_ledger_promotes_nothing():
    led = CumulativeFDRLedger()
    assert led.promoted() == set()
    assert led.verdict()["n"] == 0


def test_clean_maps_invalid_p_to_no_evidence_and_floors_valid_tiny_p():
    # An earlier "floor p<=0 to 1e-12" rule was INCOHERENT — 1e-12 << q/n for any
    # realistic family, so an invalid p<=0 (a real p-value is strictly positive) was still auto-
    # promoted. Corrected: an invalid/non-finite p maps to 1.0 ('no evidence', never promoted); a
    # VALID tiny p is kept strong, floored only off exact-0 for BH safety.
    from aiscience.federated.ledger import _clean as clean_snapshot
    from aiscience.federated.online_fdr import _clean as clean_online
    for clean in (clean_snapshot, clean_online):
        assert clean(0.0) == 1.0 and clean(-5.0) == 1.0          # invalid -> no evidence (fail-safe)
        assert clean(0.5) == 0.5 and clean(2.0) == 1.0
        assert clean(1e-15) == 1e-12                              # valid-tiny kept strong (off exact-0)
    # a p=0 (invalid) is NOT promoted, even alone in a large all-null family
    led = CumulativeFDRLedger(q=0.05)
    led.submit("z", 0.0)
    for i in range(1000):
        led.submit(f"n{i}", 0.99)
    assert "z" not in led.promoted()                             # invalid input is fail-safe, not promoted


def test_resubmitting_a_claim_dedups_and_combines_with_fisher():
    # the SAME finding re-discovered at another site is ONE hypothesis (corroboration), not two
    # comparisons; the family counts it ONCE and combines the independent per-site p-values with
    # Fisher's method — which STRENGTHENS a reproduced finding, unlike the old Bonferroni
    # min which GREW the combined p with each confirming site (penalizing reproduction).
    led = CumulativeFDRLedger(q=0.05)
    led.submit("c", 0.001, site="A")
    led.submit("c", 0.001, site="B")          # reproduced at a second site -> STRONGER, not weaker
    assert led.verdict()["n"] == 1            # one hypothesis, not two
    assert led.claims["c"]["count"] == 2
    assert led.claims["c"]["pvalue"] < 0.001  # corroboration strengthens (Fisher), not 2*0.001=0.002
    assert "c" in led.promoted()
    # a WEAK second site dilutes rather than strengthens (Fisher reflects the weak evidence)
    led2 = CumulativeFDRLedger(q=0.05)
    led2.submit("d", 0.001, site="A")
    led2.submit("d", 0.40, site="B")
    assert led2.claims["d"]["pvalue"] > 0.001


def test_corroborated_null_claim_is_not_anticonservative():
    # REGRESSION: a single NULL claim corroborated R times must not be promoted
    # more than ~q of the time. Bare min(R uniforms) leaks ~1-(1-q)^R (=0.23 at R=5). The ledger
    # combines with Fisher; the test passes because Fisher of INDEPENDENT nulls is valid (for
    # duplicated evidence see test_fisher_is_anticonservative_on_duplicated_evidence).
    rng = random.Random(3)
    promoted = trials = 2000
    promoted = 0
    for _ in range(trials):
        led = CumulativeFDRLedger(q=0.05)
        for _ in range(5):
            led.submit("X", rng.random())      # same null claim, 5 independent p ~ U(0,1)
        promoted += 1 if led.promoted() else 0
    assert promoted / trials <= 0.08           # ~q, not the ~0.23 the bare-min bug gives


def test_nan_pvalue_does_not_poison_a_claim():
    # REGRESSION: a non-finite first submission must not permanently poison a
    # claim_id so later strong corroboration can't rescue it.
    led = CumulativeFDRLedger(q=0.05)
    led.submit("c", float("nan"))
    led.submit("c", 0.0001)                    # strong, real evidence must win
    assert math.isfinite(led.claims["c"]["pvalue"])
    assert "c" in led.promoted()


def test_benjamini_yekutieli_is_more_conservative_than_bh():
    # under arbitrary dependence (cross-site claims are NOT independent) BY corrects by
    # the harmonic factor — so its promoted set is a subset of BH's at the same q.
    pvals = {f"c{i}": p for i, p in enumerate([0.001, 0.008, 0.02, 0.04, 0.5, 0.9])}
    bh = CumulativeFDRLedger(q=0.05, dependence="independent")
    by = CumulativeFDRLedger(q=0.05, dependence="arbitrary")
    for cid, p in pvals.items():
        bh.submit(cid, p)
        by.submit(cid, p)
    assert by.promoted() <= bh.promoted()
    assert len(by.promoted()) < len(bh.promoted())     # strictly tighter on this set


def test_persistence_roundtrip(tmp_path):
    led = CumulativeFDRLedger(q=0.05)
    led.submit("a", 0.001, site="S1", domain="chemistry", candidate="CCO")
    led.submit("b", 0.5, site="S2", domain="biology")
    p = tmp_path / "ledger.json"
    led.save(p)
    back = CumulativeFDRLedger.load(p)
    assert back.q == led.q and back.dependence == led.dependence
    assert back.claims == led.claims
    assert back.promoted() == led.promoted()


def test_cumulative_control_beats_per_sweep_under_the_null():
    # THE money test for the deferred item. Many sweeps each assert ONE null finding
    # (true p ~ Uniform). A per-sweep gate (size-1 portfolio_fdr == "promote if p<q")
    # leaks ~q*sweeps false discoveries cumulatively; the cumulative ledger holds the
    # realized FDR over the WHOLE pooled family at <= q. So cumulative << per-sweep.
    q, trials, sweeps = 0.05, 200, 30
    rng = random.Random(20260629)
    per_sweep_false = cumulative_false = cumulative_trials_with_any = 0
    for _ in range(trials):
        led = CumulativeFDRLedger(q=q)
        for s in range(sweeps):
            p = rng.random()                            # null: p ~ Uniform(0,1)
            if portfolio_fdr([p], q=q)["rejected"][0]:  # the OLD per-sweep behaviour
                per_sweep_false += 1
            led.submit(f"s{s}", p)
        promoted = led.promoted()                       # the NEW cumulative behaviour
        cumulative_false += len(promoted)
        cumulative_trials_with_any += 1 if promoted else 0
    # per-sweep leaks roughly q*sweeps*trials false promotions; cumulative is far fewer
    assert per_sweep_false > 100
    assert cumulative_false < per_sweep_false / 5
    # all-null: P(any false promotion) is controlled near q (BH bound), not ~64%
    assert cumulative_trials_with_any / trials <= q * 2


def test_invalid_pvalue_is_no_evidence_not_auto_promotion():
    # A p<=0 (invalid) was floored to 1e-12 -> still below (1/n)*q for any realistic
    # family -> UNCONDITIONALLY BH-promoted. An invalid/non-finite p must map to 1.0 ('no evidence') in
    # BOTH ledgers; a VALID tiny p is still kept strong (floored only off exact-0 for BH safety).
    from aiscience.federated.ledger import CumulativeFDRLedger, _clean
    from aiscience.federated.online_fdr import _clean as _clean_online
    for bad in (0.0, -1.0, -1e9, float("nan"), float("inf")):
        assert _clean(bad) == 1.0
        assert _clean_online(bad) == 1.0
    assert _clean(1e-15) == 1e-12 and _clean_online(1e-15) == 1e-12   # valid-tiny kept strong
    led = CumulativeFDRLedger(q=0.05)
    led.submit("claim:poison", 0.0)
    assert led.promoted() == set()                                   # invalid p alone is NOT promoted


def test_fdr_knobs_are_bounds_validated():
    # Out-of-range FDR/privacy knobs silently void the guarantee (q/alpha outside
    # (0,1); w0>alpha makes alpha_t exceed alpha -> over-rejects). Validate in the constructors.
    import pytest

    from aiscience.federated.frontier import FederatedFrontier
    from aiscience.federated.ledger import CumulativeFDRLedger
    from aiscience.federated.online_fdr import OnlineFDRLedger
    for q in (0.0, 1.0, -0.1, 1.5):
        with pytest.raises(ValueError):
            CumulativeFDRLedger(q=q)
        with pytest.raises(ValueError):
            FederatedFrontier(q=q)
    for a in (0.0, 1.0, 1.5):
        with pytest.raises(ValueError):
            OnlineFDRLedger(alpha=a)
    with pytest.raises(ValueError):
        OnlineFDRLedger(alpha=0.05, w0=0.1)                          # w0 > alpha
    with pytest.raises(ValueError):
        OnlineFDRLedger(alpha=0.05, w0=0.0)                          # w0 <= 0


# ---- validated load ----

def _saved_ledger(tmp_path):
    import json

    led = CumulativeFDRLedger(q=0.05)
    led.submit("a", 0.001, domain="chemistry")
    led.submit("b", 0.5)
    led.submit("b", 0.2)                                 # a corroborated (Fisher) claim
    p = tmp_path / "ledger.json"
    led.save(p)
    return p, json.loads(p.read_text(encoding="utf-8"))


def _set_claim(cid, **fields):
    def mutate(d):
        d["claims"][cid].update(fields)
    return mutate


def _drop_claim_field(cid, field):
    def mutate(d):
        del d["claims"][cid][field]
    return mutate


def _set_top(key, value):
    def mutate(d):
        d[key] = value
    return mutate



@_pytest.mark.parametrize("mutate,field", [
    (_set_claim("a", pvalue=-0.5), "pvalue"),
    (_set_claim("a", pvalue="0.01"), "pvalue"),
    (_set_claim("a", pvalue=True), "pvalue"),
    (_set_claim("a", pvalue=1.5), "pvalue"),
    (_set_claim("a", min_p=0.5, count=1, sum_lnp=-50.0, pvalue=0.5), "sum_lnp"),
    (_set_claim("a", pvalue=0.0005), "pvalue"),         # count 1: pvalue must equal min_p
    (_set_claim("a", count=0), "count"),
    (_set_claim("a", count=1.0), "count"),
    (_set_claim("b", pvalue=1e-12), "pvalue"),          # stronger than its own Fisher evidence
    (_set_claim("b", sum_lnp=float("nan")), "sum_lnp"),
    (_drop_claim_field("a", "min_p"), "min_p"),
    (_set_top("claims", {"a": [1, 2]}), "a"),
    (_set_top("q", "0.05"), "q"),
])
def test_impossible_claim_state_is_refused(tmp_path, mutate, field):
    import json

    p, data = _saved_ledger(tmp_path)
    mutate(data)
    p.write_text(json.dumps(data), encoding="utf-8")
    with _pytest.raises(ValueError, match=field):
        CumulativeFDRLedger.load(p)


def test_negative_stored_pvalue_is_not_promoted_via_load():
    # before validation, a stored pvalue of -0.5 was BH-promoted unconditionally
    with _pytest.raises(ValueError):
        CumulativeFDRLedger.from_dict({"q": 0.05, "claims": {
            "x": {"min_p": 0.5, "count": 1, "pvalue": -0.5}}})


def test_pre_fisher_claims_without_sum_lnp_still_load():
    led = CumulativeFDRLedger.from_dict({"q": 0.05, "claims": {
        "old": {"min_p": 0.01, "count": 3, "pvalue": 0.03},
        "single": {"min_p": 0.2, "count": 1, "pvalue": 0.2}}})
    assert set(led.claims) == {"old", "single"}
    led.submit("old", 0.02)                              # a resumed pre-Fisher claim still corroborates
    assert led.claims["old"]["count"] == 4


def test_to_dict_from_dict_round_trip():
    led = CumulativeFDRLedger(q=0.1, dependence="arbitrary")
    for i, p in enumerate((0.001, 0.3, 0.04)):
        led.submit(f"c{i}", p)
    led.submit("c0", 0.02)
    back = CumulativeFDRLedger.from_dict(led.to_dict())
    assert back.to_dict() == led.to_dict()


def test_q_must_be_a_real_number():
    for bad in ("0.05", True, None):
        with _pytest.raises((ValueError, TypeError)):
            CumulativeFDRLedger(q=bad)
    with _pytest.raises(ValueError, match="q"):
        CumulativeFDRLedger(q="0.05")


# ---- Dependence='arbitrary' combines with per-claim Bonferroni -------------

def test_arbitrary_dependence_combines_with_bonferroni():
    led = CumulativeFDRLedger(dependence="arbitrary")
    for _ in range(3):
        led.submit("c", 0.01)
    assert led.claims["c"]["pvalue"] == _pytest.approx(0.03)          # Fisher gave 1.10e-4
    led2 = CumulativeFDRLedger(q=0.05, dependence="arbitrary")
    for _ in range(3):
        led2.submit("c", 0.12)                 # one non-significant measurement counted three times
    assert led2.claims["c"]["pvalue"] == _pytest.approx(0.36)         # Fisher gave 0.048
    assert led2.claims["c"]["sum_lnp"] == _pytest.approx(3 * math.log(0.12))   # still stored
    assert led2.claims["c"]["min_p"] == 0.12
    big = CumulativeFDRLedger(dependence="arbitrary")
    for _ in range(4):
        big.submit("c", 0.5)
    assert big.claims["c"]["pvalue"] == 1.0                           # capped at 1
    ind = CumulativeFDRLedger(q=0.05)                                 # 'independent' keeps Fisher
    ind.submit("c", 0.01)
    ind.submit("c", 0.01)
    assert ind.claims["c"]["pvalue"] == _pytest.approx(0.0010210340371976192)


def _duplicated_null_promotion_rate(dependence, trials=2000):
    rng = random.Random(11)
    hit = 0
    for _ in range(trials):
        led = CumulativeFDRLedger(q=0.05, dependence=dependence)
        for k in range(10):
            p = rng.random()
            for _ in range(3):                 # three sites report the SAME p (shared oracle)
                led.submit(f"n{k}", p)
        hit += bool(led.promoted())
    return hit / trials


def test_arbitrary_dependence_controls_duplicated_null_evidence():
    assert _duplicated_null_promotion_rate("arbitrary") <= 0.05       # was 0.26 with Fisher + BY


def test_fisher_is_anticonservative_on_duplicated_evidence():
    # Known limitation, pinned: 'independent' (Fisher) is valid only when a claim's site reports
    # are independent. Fed duplicated evidence, it promotes all-null families far above q.
    assert _duplicated_null_promotion_rate("independent") > 0.05


def test_verdict_names_the_combination_rule():
    assert "Bonferroni" in CumulativeFDRLedger(dependence="arbitrary").verdict()["method"]
    assert "Yekutieli" in CumulativeFDRLedger(dependence="arbitrary").verdict()["method"]
    m = CumulativeFDRLedger().verdict()["method"]
    assert "Fisher" in m and "Benjamini-Hochberg" in m


def test_loading_an_arbitrary_file_recomputes_bonferroni(tmp_path):
    from aiscience.federated.ledger import _fisher_combined_p
    s = 3 * math.log(0.12)
    state = {"q": 0.05, "dependence": "arbitrary", "claims": {
        "c": {"min_p": 0.12, "sum_lnp": s, "count": 3, "pvalue": _fisher_combined_p(s, 3)},
        "d": {"min_p": 0.2, "sum_lnp": math.log(0.2), "count": 1, "pvalue": 0.2},
        # Bonferroni can be below Fisher (0.02 < 0.056): such a file must still load
        "e": {"min_p": 0.01, "sum_lnp": math.log(0.01), "count": 2, "pvalue": 0.02}}}
    led = CumulativeFDRLedger.from_dict(state)
    assert led.claims["c"]["pvalue"] == _pytest.approx(0.36)          # Fisher-era 0.048 replaced
    assert led.claims["d"]["pvalue"] == 0.2
    assert led.claims["e"]["pvalue"] == _pytest.approx(0.02)
    assert state["claims"]["c"]["pvalue"] < 0.05                      # the caller's dict untouched
    path = tmp_path / "by.json"
    led.save(path)
    assert CumulativeFDRLedger.load(path).claims["c"]["pvalue"] == _pytest.approx(0.36)
    # 'independent' still refuses a stored p below what Fisher implies
    with _pytest.raises(ValueError, match="Fisher"):
        CumulativeFDRLedger.from_dict({**state, "dependence": "independent"})


# ---- Verdict threshold is unrounded, None when nothing is promoted -----------------

def test_verdict_threshold_is_unrounded_or_none():
    assert CumulativeFDRLedger().verdict()["threshold"] is None
    led = CumulativeFDRLedger()
    led.submit("c", 1e-9)
    assert led.verdict()["threshold"] == 1e-9                          # was round(.., 6) == 0.0
    led.submit("n", 0.9)
    assert led.verdict()["threshold"] == 1e-9


# ---- Pin the Fisher rule and the pre-Fisher branch of submit -----------------------

def test_fisher_combined_p_matches_exact_values():
    from aiscience.federated.ledger import _fisher_combined_p
    lp = math.log(0.01) + math.log(0.02) + math.log(0.03)
    assert _fisher_combined_p(lp, 3) == _pytest.approx(0.0005118542772640734, rel=1e-12)
    assert _fisher_combined_p(2 * math.log(0.01), 2) == _pytest.approx(0.0010210340371976192,
                                                                        rel=1e-12)
    led = CumulativeFDRLedger()
    for p in (0.01, 0.02, 0.03):
        led.submit("c", p)
    assert led.claims["c"]["pvalue"] == _pytest.approx(0.0005118542772640734, rel=1e-12)


def test_pre_fisher_claim_corroborates_from_its_min_p():
    from aiscience.federated.ledger import _fisher_combined_p
    led = CumulativeFDRLedger()
    led.claims["c"] = {"min_p": 1e-3, "count": 2, "pvalue": 2e-3}     # no sum_lnp (pre-Fisher)
    led.submit("c", 0.5)
    got = led.claims["c"]
    assert got["count"] == 3
    assert got["pvalue"] == _pytest.approx(_fisher_combined_p(math.log(1e-3) + math.log(0.5), 3))
    # treating the unknown second report as p=1 is conservative: never below the true 3-way Fisher p
    for second in (1e-3, 0.01, 0.2, 0.7, 1.0):
        true = _fisher_combined_p(math.log(1e-3) + math.log(second) + math.log(0.5), 3)
        assert got["pvalue"] >= true - 1e-15
