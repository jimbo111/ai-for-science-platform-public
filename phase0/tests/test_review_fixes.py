"""Regression tests for defects in the verifier, BH, conformal calibration, the discovery loop,
citation re-attribution, provenance, the campaign, federated persistence and the LLM privacy flag.

Each test pins one defect and checks the behaviour through the real code path.
"""
import math

import numpy as np
import pytest

from aiscience.config import Settings
from aiscience.discovery.conformal import ConformalCalibrator
from aiscience.discovery.governance import benjamini_hochberg
from aiscience.models.verifier import LLMVerifier


class _Judge:
    """Fake meaning-aware judge LLM returning a fixed reply string."""
    name = "openai"

    def __init__(self, reply):
        self._r = reply

    def complete(self, prompt, *, max_tokens=8, temperature=0.0):
        return self._r


def test_verifier_out_of_scale_reply_fails_closed():
    # A valid 0-10 score still works...
    assert abs(LLMVerifier(_Judge("9")).entails("c", "p") - 0.9) < 1e-9
    assert LLMVerifier(_Judge("10")).entails("c", "p") == 1.0
    # ...but an out-of-scale misparse (number > 10) must FAIL CLOSED (0.0), not clamp to 1.0 = full
    # support. (A negative reply such as "-3" makes _first_number return None, which also scores 0.0.)
    assert LLMVerifier(_Judge("100")).entails("c", "p") == 0.0        # percent / count
    assert LLMVerifier(_Judge("supported, from 2019")).entails("c", "p") == 0.0   # a year


def test_bh_accepts_numpy_float32(monkeypatch):
    # np.float32 is NOT a Python-float subclass; the old isinstance check mapped a whole float32
    # p-value array to 1.0 -> the FDR gate promoted nothing, silently.
    p32 = np.array([0.001, 0.002, 0.9], dtype=np.float32)
    p64 = [0.001, 0.002, 0.9]
    assert benjamini_hochberg(p32, 0.05) == benjamini_hochberg(p64, 0.05) == [True, True, False]
    # float32 scalars and a genuine NaN both handled
    assert benjamini_hochberg([np.float32(0.001), np.float32(0.9)], 0.05) == [True, False]
    assert benjamini_hochberg([0.001, float("nan"), 0.002], 0.05)[1] is False


def test_conformal_normalized_abstains_without_std():
    norm = ConformalCalibrator(quantile=2.0, normalized=True, n_calib=10, alpha=0.1)
    assert math.isinf(norm.half_width())              # no std -> abstain, not a fake q*1.0 band
    assert norm.half_width(0.5) == 1.0                # with std -> calibrated q*std
    lo, hi = norm.interval(0.3)                        # no std -> infinite (abstaining) interval
    assert math.isinf(hi - lo)
    # an ABSOLUTE (non-normalized) calibrator is unaffected: constant q̂ band
    absol = ConformalCalibrator(quantile=2.0, normalized=False, n_calib=10, alpha=0.1)
    assert absol.half_width() == 2.0


def test_prereg_hash_binds_simulator_identity_and_early_stop():
    from aiscience.discovery.loop import DiscoveryLoop
    from aiscience.discovery.simulator import StubSimulator

    class _Stub2(StubSimulator):
        name = "stub2"                                    # same behaviour, different measurement device

    cands = ["aa", "bb", "cc", "dd"]
    base = DiscoveryLoop(simulator=StubSimulator()).run(cands, rounds=2, early_stop=True).preregistration
    diff_sim = DiscoveryLoop(simulator=_Stub2()).run(cands, rounds=2, early_stop=True).preregistration
    diff_es = DiscoveryLoop(simulator=StubSimulator()).run(cands, rounds=2, early_stop=False).preregistration
    assert base and base != diff_sim, "swapping the simulator must change the prereg hash"
    assert base != diff_es, "toggling early_stop must change the prereg hash"


def test_run_is_invariant_to_input_candidate_order():
    # The prereg pool_hash is order-invariant, so the RUN must be too — else shuffling the candidate
    # file changes the winner/gate under the SAME hash (the re-run-until-pass hole). Canonicalizing
    # `valid` (sort) makes seeding + noise-seed assignment order-independent.
    from aiscience.discovery.loop import DiscoveryLoop
    from aiscience.discovery.simulator import StubSimulator
    cands = ["m1", "m2", "m3", "m4", "m5", "m6", "m7", "m8"]
    shuffled = ["m5", "m1", "m8", "m3", "m7", "m2", "m6", "m4"]
    d1 = DiscoveryLoop(simulator=StubSimulator()).run(cands, rounds=4, batch=3, seed0=0)
    d2 = DiscoveryLoop(simulator=StubSimulator()).run(shuffled, rounds=4, batch=3, seed0=0)
    assert d1.preregistration == d2.preregistration      # order-invariant hash
    assert d1.best == d2.best                             # the winner is the same on both runs
    assert d1.evaluations == d2.evaluations
    assert [c for c, _, _ in d1.leaderboard] == [c for c, _, _ in d2.leaderboard]


def test_recite_preserves_multichar_terminal_punctuation():
    from aiscience.knowledge.citations import _recite
    assert _recite("The result holds...", 3) == "The result holds [P3]..."   # not "[P3]."
    assert _recite("Really?!", 1) == "Really [P1]?!"
    assert _recite("no terminal punct", 2) == "no terminal punct [P2]."       # default added


def test_provenance_record_canonical_keys_win(tmp_path):
    from aiscience.governance.provenance import RunLog
    log = RunLog(tmp_path)
    # a payload trying to spoof the record's identity must NOT overwrite ts/event
    log.record("ask", {"event": "SPOOF", "ts": -1, "q": "x"}, ts=123.0)
    rec = log.tail(1)[0]
    assert rec["event"] == "ask" and rec["ts"] == 123.0 and rec["q"] == "x"


def test_campaign_rejects_unknown_domain():
    from aiscience.app import Copilot
    cop = Copilot(auto_index=False)
    with pytest.raises(ValueError):
        cop.campaign(["definitely_not_a_domain"])


def _frec(site, cand, p, policy):
    from aiscience.federated.records import FederatedRecord
    return FederatedRecord(site=site, domain="chemistry", objective="qed", candidate=cand,
                           pvalue=p, score=0.9, accepted=True).redacted(policy)


def test_federated_save_redacts_private_contributor_of_revealed_claim(tmp_path):
    import json

    from aiscience.federated.frontier import FederatedFrontier
    from aiscience.federated.records import RedactionPolicy
    fr = FederatedFrontier()
    fr.ingest(_frec("secret_site", "MOL", 0.001, RedactionPolicy.PRIVATE))  # found it privately
    fr.ingest(_frec("sharer", "MOL", 0.002, RedactionPolicy.SHARED))        # a peer published the structure
    cid = next(iter(fr.records))
    assert fr.contributing_sites(cid) == {"sharer"}                          # query-time redaction (existing)
    fr.save(tmp_path / "f.json")
    data = json.loads((tmp_path / "f.json").read_text())
    # THE FIX: the durable file's attribution must not expose the PRIVATE site on the now-public structure
    assert list(data["sites"][cid]) == ["sharer"]
    assert "secret_site" not in json.dumps(data["sites"])


def test_federated_dedup_survives_save_load_no_double_count(tmp_path):
    from aiscience.federated.frontier import FederatedFrontier
    from aiscience.federated.records import RedactionPolicy
    fr = FederatedFrontier()
    fr.ingest(_frec("secret_site", "MOL", 0.001, RedactionPolicy.PRIVATE))
    fr.ingest(_frec("sharer", "MOL", 0.002, RedactionPolicy.SHARED))
    cid = next(iter(fr.records))
    count_before = fr.ledger.claims[cid]["count"]
    fr.save(tmp_path / "f.json")
    fr2 = FederatedFrontier.load(tmp_path / "f.json")
    # re-ingesting the SAME private site after resume must NOT re-count it (redacted from _sites, but the
    # persisted dedup TOKENS catch it); a second count would shrink the Fisher-combined p (Type-I)
    fr2.ingest(_frec("secret_site", "MOL", 0.001, RedactionPolicy.PRIVATE))
    assert fr2.ledger.claims[cid]["count"] == count_before


def test_federated_dedup_tokens_opaque_under_secret(tmp_path, monkeypatch):
    import json
    monkeypatch.setenv("AISCI_FED_SECRET", "consortium-key")
    from aiscience.federated.frontier import FederatedFrontier
    from aiscience.federated.records import RedactionPolicy
    fr = FederatedFrontier()
    fr.ingest(_frec("secret_site", "MOL", 0.001, RedactionPolicy.PRIVATE))
    fr.ingest(_frec("sharer", "MOL", 0.002, RedactionPolicy.SHARED))
    fr.save(tmp_path / "f.json")
    data = json.loads((tmp_path / "f.json").read_text())
    # with a secret set, the persisted dedup tokens are HMAC-opaque -> no plaintext (claim,site) linkage
    assert "secret_site" not in json.dumps(data["counted"])


def test_custom_llm_external_host_flips_the_privacy_flag(monkeypatch):
    monkeypatch.setenv("AISCI_LLM", "custom")
    # a self-hosted preset pointed at a NON-local host egresses -> external must flip True
    monkeypatch.setenv("AISCI_LLM_BASE_URL", "https://api.example.com/v1")
    s = Settings()
    assert s.external is True and "EXTERNAL" in s.summary()
    # localhost stays self-hosted
    monkeypatch.setenv("AISCI_LLM_BASE_URL", "http://localhost:8000/v1")
    s2 = Settings()
    assert s2.external is False and "self-hosted" in s2.summary()


# ---- The ledger records which consortium key it was written under ----

def _fr_with_claim():
    from aiscience.federated.frontier import FederatedFrontier
    from aiscience.federated.records import RedactionPolicy
    fr = FederatedFrontier()
    fr.ingest(_frec("A", "MOL", 0.04, RedactionPolicy.SHARED))
    return fr


def test_federated_load_refuses_a_secret_added_after_save(tmp_path, monkeypatch):
    # before: the file loaded, and re-ingesting the same record counted a second site-measurement
    # (count 2, p 0.04 -> 0.0119), because the dedup token was now keyed by the new secret.
    from aiscience.federated.frontier import FederatedFrontier
    monkeypatch.delenv("AISCI_FED_SECRET", raising=False)
    fr = _fr_with_claim()
    fr.save(tmp_path / "f.json")
    monkeypatch.setenv("AISCI_FED_SECRET", "k1")
    with pytest.raises(ValueError, match="AISCI_FED_SECRET"):
        FederatedFrontier.load(tmp_path / "f.json")


def test_federated_load_refuses_a_rotated_secret(tmp_path, monkeypatch):
    from aiscience.federated.frontier import FederatedFrontier
    monkeypatch.setenv("AISCI_FED_SECRET", "k1")
    _fr_with_claim().save(tmp_path / "f.json")
    monkeypatch.setenv("AISCI_FED_SECRET", "k2")
    with pytest.raises(ValueError, match="AISCI_FED_SECRET"):
        FederatedFrontier.load(tmp_path / "f.json")
    monkeypatch.delenv("AISCI_FED_SECRET")              # removing it is a change too
    with pytest.raises(ValueError, match="AISCI_FED_SECRET"):
        FederatedFrontier.load(tmp_path / "f.json")


def test_federated_same_secret_round_trips_without_double_count(tmp_path, monkeypatch):
    import json

    from aiscience.federated.frontier import FederatedFrontier
    from aiscience.federated.records import RedactionPolicy
    monkeypatch.setenv("AISCI_FED_SECRET", "k1")
    fr = _fr_with_claim()
    fr.save(tmp_path / "f.json")
    assert "k1" not in (tmp_path / "f.json").read_text()                 # the key itself is never stored
    assert len(json.loads((tmp_path / "f.json").read_text())["key_check"]) == 16
    back = FederatedFrontier.load(tmp_path / "f.json")
    back.ingest(_frec("A", "MOL", 0.04, RedactionPolicy.SHARED))
    cid = next(iter(back.records))
    assert back.ledger.claims[cid]["count"] == 1


def test_blank_fed_secret_is_an_error_not_silently_no_secret(monkeypatch):
    for blank in ("", "   "):
        monkeypatch.setenv("AISCI_FED_SECRET", blank)
        with pytest.raises(ValueError, match="AISCI_FED_SECRET"):
            _frec("A", "MOL", 0.04, "shared")


def test_federated_file_without_key_check_still_loads(tmp_path, monkeypatch):
    import json

    from aiscience.federated.frontier import FederatedFrontier
    monkeypatch.delenv("AISCI_FED_SECRET", raising=False)
    _fr_with_claim().save(tmp_path / "f.json")
    data = json.loads((tmp_path / "f.json").read_text())
    data.pop("key_check", None)                           # a file written before the fingerprint existed
    (tmp_path / "f.json").write_text(json.dumps(data))
    assert FederatedFrontier.load(tmp_path / "f.json").stats()["family"] == 1   # same key: loads
    monkeypatch.setenv("AISCI_FED_SECRET", "k1")
    with pytest.raises(ValueError, match="claim_id"):     # no fingerprint, but SHARED records re-hash
        FederatedFrontier.load(tmp_path / "f.json")


def test_secret_fingerprint_is_stable_and_key_dependent():
    from aiscience.federated.records import _secret_fingerprint
    assert _secret_fingerprint(None) == "none"
    a, b = _secret_fingerprint(b"k1"), _secret_fingerprint(b"k2")
    assert a == _secret_fingerprint(b"k1") and a != b and len(a) == 16
