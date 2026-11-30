"""Phase 3 — privacy-preserving finding export + redaction policy."""
from __future__ import annotations

from aiscience.discovery.loop import DiscoveryLoop
from aiscience.discovery.simulator import StubSimulator
from aiscience.federated.records import FederatedRecord, RedactionPolicy
from aiscience.platform.campaign import DiscoveryCampaign
from aiscience.platform.domains import Domain


class _SpikeSim(StubSimulator):
    def true_value(self, c, objective="quality"):
        return 0.95 if c == "WIN" else 0.2


def _spike_domain():
    return Domain("spike", _SpikeSim(noise=0.03), ["WIN"] + [f"c{i}" for i in range(9)], ["quality"])


def _campaign(**kw):
    return DiscoveryCampaign(build_loop=lambda sim: DiscoveryLoop(sim, replicates=4), rounds=5, **kw)


def test_private_record_hides_structure_but_keeps_governance_signal():
    rec = FederatedRecord(site="pharmaA", domain="chemistry", objective="qed",
                          candidate="CCO", pvalue=0.001, score=0.9, accepted=True)
    pub = rec.redacted(RedactionPolicy.PRIVATE)
    assert pub.candidate is None                       # the crown jewel never crosses the boundary
    assert pub.pvalue == 0.001 and pub.score == 0.9    # but the FDR + ranking signal does
    assert pub.claim_id == rec.claim_id                # identity preserved (a content hash)


def test_shared_policy_includes_structure_for_precompetitive_consortia():
    rec = FederatedRecord(site="pharmaA", domain="chemistry", objective="qed",
                          candidate="CCO", pvalue=0.001, score=0.9, accepted=True)
    shared = rec.redacted(RedactionPolicy.SHARED)
    assert shared.candidate == "CCO"                   # opt-in: the lead is shared


def test_same_candidate_collides_across_sites_without_revealing_it():
    # cross-site dedup (corroboration) works on the hashed id even at PRIVATE — two sites
    # that independently find the same molecule map to the same claim_id, structure hidden.
    a = FederatedRecord(site="A", domain="chemistry", objective="qed", candidate="c1c...",
                        pvalue=0.01, score=0.8).redacted(RedactionPolicy.PRIVATE)
    b = FederatedRecord(site="B", domain="chemistry", objective="qed", candidate="c1c...",
                        pvalue=0.02, score=0.7).redacted(RedactionPolicy.PRIVATE)
    assert a.claim_id == b.claim_id and a.candidate is None and b.candidate is None
    other = FederatedRecord(site="A", domain="chemistry", objective="qed", candidate="DIFF",
                            pvalue=0.01, score=0.8)
    assert other.claim_id != a.claim_id


def test_claim_id_is_objective_scoped():
    # the same molecule optimized for a DIFFERENT objective is a different claim
    a = FederatedRecord(site="A", domain="chemistry", objective="qed", candidate="CCO", pvalue=0.1)
    b = FederatedRecord(site="A", domain="chemistry", objective="logp", candidate="CCO", pvalue=0.1)
    assert a.claim_id != b.claim_id


def test_claim_id_delimiter_safe_no_collision():
    # The claim_id flattened (domain, objective, candidate) with a raw '|', so two distinct
    # tuples collided whenever a field contained '|'. claim_id is the FDR-FAMILY + dedup key, so a
    # collision undercounts the BH denominator and loosens cumulative-FDR control.
    from aiscience.federated.records import _claim_id
    assert _claim_id("d", "o", "a|b") != _claim_id("d", "o|a", "b")
    assert _claim_id("chem|istry", "qed", "X") != _claim_id("chem", "istry|qed", "X")


def test_serialization_roundtrip():
    rec = FederatedRecord(site="A", domain="d", objective="o", candidate="X",
                          pvalue=0.01, score=0.5, accepted=True).redacted(RedactionPolicy.PRIVATE)
    back = FederatedRecord.from_dict(rec.to_dict())
    assert back == rec


def test_from_campaign_result_defaults_to_private():
    res = _campaign().run(_spike_domain(), objective="quality")
    rec = FederatedRecord.from_campaign_result(res, site="pharmaA")
    assert rec.site == "pharmaA" and rec.domain == "spike" and rec.objective == "quality"
    assert rec.candidate is None                       # privacy-maximal by default
    assert rec.accepted == res.accepted
    assert 0.0 <= rec.pvalue <= 1.0
    shared = FederatedRecord.from_campaign_result(res, site="pharmaA", policy=RedactionPolicy.SHARED)
    assert shared.candidate == res.discovery.best      # opt-in reveals the winner


def test_claim_id_hmac_secret_blocks_dictionary_attack_by_nonmembers(monkeypatch):
    # Without a consortium secret the claim_id is sha256([domain,objective,candidate])
    # with domain+objective in the CLEAR -> anyone who can compute the hash and enumerate the candidate
    # space recovers the structure by dictionary attack. An optional per-consortium HMAC secret makes the
    # id unreproducible to a party WITHOUT the secret (external aggregator / wire / non-member), while
    # members sharing the secret still dedup the same candidate to the same id. The secret never crosses.
    from aiscience.federated.records import _claim_id
    monkeypatch.setenv("AISCI_FED_SECRET", "consortium-key-XYZ")
    a = FederatedRecord(site="A", domain="chem", objective="qed", candidate="MOL1", pvalue=0.01)
    b = FederatedRecord(site="B", domain="chem", objective="qed", candidate="MOL1", pvalue=0.02)
    assert a.claim_id == b.claim_id                                  # members dedup the same candidate
    assert "MOL1" not in a.claim_id                                  # the id itself reveals nothing
    # an attacker WITHOUT the secret cannot reproduce the id from the (known) cleartext fields
    assert _claim_id("chem", "qed", "MOL1") != a.claim_id
    assert _claim_id("chem", "qed", "MOL1", secret=b"wrong-key") != a.claim_id
    # ...but WITH the right secret it is reproducible (that is exactly how members dedup)
    assert _claim_id("chem", "qed", "MOL1", secret=b"consortium-key-XYZ") == a.claim_id


def test_record_boundary_coerces_an_invalid_pvalue_to_no_evidence():
    # A p-value outside (0,1] (a buggy/hostile site sending p<=0 or p>1, or NaN) must
    # be coerced to 1.0 at the trust boundary so it cannot manufacture a downstream promotion.
    for bad in (-5.0, 0.0, 2.0, float("nan"), float("inf")):
        r = FederatedRecord(site="X", domain="d", objective="o", candidate="C", pvalue=bad)
        assert r.pvalue == 1.0
    r = FederatedRecord(site="X", domain="d", objective="o", candidate="C", pvalue=0.01)
    assert r.pvalue == 0.01                                          # a valid p is untouched


# ---- trust-boundary validation ----

import math as _math

import pytest as _pytest


def _full(**kw):
    base = dict(site="A", domain="chemistry", objective="qed", candidate="M", pvalue=0.01,
                score=0.5, accepted=True)
    base.update(kw)
    return FederatedRecord(**base)


def test_policy_typo_is_refused_not_stored_as_a_new_label():
    # a typo is refused, not stored as a record labelled 'pirvate' that the frontier treats as non-SHARED
    with _pytest.raises(ValueError, match="policy"):
        _full(policy="pirvate")
    with _pytest.raises(ValueError, match="policy"):
        _full(candidate=None, claim_id="claim:0123456789abcdef", policy="Shared")


def test_private_record_carrying_a_structure_is_refused():
    # labelled PRIVATE yet carrying the structure: warm_start served it while contributing_sites
    # hid the site. The constructor no longer strips or trusts the label silently.
    with _pytest.raises(ValueError, match="PRIVATE"):
        _full(policy=RedactionPolicy.PRIVATE)
    ok = _full(candidate=None, claim_id=_full().claim_id, policy=RedactionPolicy.PRIVATE)
    assert ok.candidate is None and ok.policy == RedactionPolicy.PRIVATE


def test_redacted_validates_the_policy():
    rec = _full()
    for bad in ("Shared", "PRIVATE", "", None, "public"):
        with _pytest.raises(ValueError, match="policy"):
            rec.redacted(bad)


def test_shared_record_cannot_borrow_another_claims_id():
    # hijack: a record carrying the victim's claim_id but its own structure took the victim's
    # attribution, seeded warm_start with POISON and rewrote the ledger's domain.
    victim = _full(candidate="VICTIM")
    with _pytest.raises(ValueError, match="claim_id"):
        _full(site="attacker", candidate="POISON", claim_id=victim.claim_id, score=5.0)
    with _pytest.raises(ValueError, match="claim_id"):
        _full(domain="other", candidate="VICTIM", claim_id=victim.claim_id)
    # a consistent explicit claim_id is fine (this is what redacted()/from_dict produce)
    assert _full(candidate="VICTIM", claim_id=victim.claim_id).claim_id == victim.claim_id


def test_claim_id_check_uses_the_consortium_secret(monkeypatch):
    monkeypatch.setenv("AISCI_FED_SECRET", "k1")
    rec = _full()
    assert FederatedRecord.from_dict(rec.to_dict()) == rec       # same key: consistent
    monkeypatch.setenv("AISCI_FED_SECRET", "k2")
    with _pytest.raises(ValueError, match="claim_id"):           # rebuilt under another key
        FederatedRecord.from_dict(rec.to_dict())


def test_candidate_must_be_a_string():
    with _pytest.raises(ValueError, match="candidate"):
        _full(candidate=123)
    with _pytest.raises(ValueError, match="candidate"):
        _full(candidate=["C", "C"])


def test_score_must_be_a_finite_real_number():
    # NaN scrambled the warm_start ranking for good; a string crashed the frontier merge.
    for bad in (float("nan"), float("inf"), -float("inf"), "9", None, True):
        with _pytest.raises(ValueError, match="score"):
            _full(score=bad)
    assert _full(score=3).score == 3.0 and isinstance(_full(score=3).score, float)


def test_accepted_must_be_a_real_bool():
    # the string 'False' is rejected, not read as truthy (which would promote a claim its site rejected)
    for bad in ("False", "true", 1, 0, None):
        with _pytest.raises(ValueError, match="accepted"):
            _full(accepted=bad)
    assert _full(accepted=False).accepted is False


def test_claim_id_must_be_a_string():
    with _pytest.raises(ValueError, match="claim_id"):
        _full(candidate=None, claim_id=12345, policy=RedactionPolicy.PRIVATE)


def test_claim_id_is_a_hash_of_the_exact_string_not_a_canonical_structure():
    # no SMILES (or any) canonicalisation: two spellings of one molecule are two claims. Pinned so
    # the docstring and the behaviour stay in step.
    a = _full(candidate="CCO")
    assert _full(candidate="OCC").claim_id != a.claim_id
    assert _full(candidate="CCO ").claim_id != a.claim_id


def test_safe_pvalue_documented_coercions():
    from aiscience.federated.records import _safe_pvalue
    assert _safe_pvalue("0.01") == 0.01            # a numeric string is parsed
    assert _safe_pvalue(True) == 1.0               # a bool is 1.0 ('no evidence')
    with _pytest.raises(TypeError):
        _safe_pvalue(None)
    with _pytest.raises(ValueError):
        _safe_pvalue("abc")
    assert _math.isclose(_safe_pvalue(0.5), 0.5)
