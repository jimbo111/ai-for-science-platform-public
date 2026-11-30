"""Phase 3 — the federated frontier coordinator (merge, FDR-gate, warm-start)."""
from __future__ import annotations

import pytest as _pytest

from aiscience.federated.frontier import FederatedFrontier
from aiscience.federated.records import FederatedRecord, RedactionPolicy


def _rec(site, cand, p, *, dom="chemistry", obj="qed", score=0.9, accepted=True,
         policy=RedactionPolicy.SHARED):     # visible identities by default; privacy tests set PRIVATE
    return FederatedRecord(site=site, domain=dom, objective=obj, candidate=cand,
                           pvalue=p, score=score, accepted=accepted).redacted(policy)


def test_ingest_dedups_corroborating_sites_into_one_claim():
    fr = FederatedFrontier()
    fr.ingest(_rec("A", "mol1", 0.40))
    fr.ingest(_rec("B", "mol1", 0.001))               # same molecule, another site, stronger
    assert fr.ledger.verdict()["n"] == 1               # ONE hypothesis in the family
    cid = next(iter(fr.records))
    assert fr.contributing_sites(cid) == {"A", "B"}
    assert "mol1" in [r.candidate for r in fr.promoted_records()]  # corroborated -> promoted (min p)


def test_promotes_only_cumulative_fdr_survivors():
    fr = FederatedFrontier(q=0.05)
    fr.ingest(_rec("A", "winner", 0.0001))
    for i in range(12):
        fr.ingest(_rec("B", f"weak{i}", 0.5 + 0.02 * i))
    promoted = {r.candidate for r in fr.promoted_records()}
    assert promoted == {"winner"}


def test_unaccepted_records_join_the_family_but_never_promote():
    # The FDR family must be the FULL set of tested winners (accepted or not) so the
    # null p-values stay ~Uniform and BH actually controls — gating the family by `accepted`
    # (== p<alpha) truncates the nulls and makes BH a no-op. `accepted` is a POST-BH filter.
    fr = FederatedFrontier()
    fr.ingest(_rec("A", "x", 0.00001, accepted=False))  # tiny p but failed its own site gate
    assert fr.ledger.verdict()["n"] == 1                # JOINS the family (valid-null requirement)
    assert fr.promoted_records() == []                  # but a non-accepted claim is never promoted
    assert "x" in [r.candidate for r in fr.records.values()]   # recorded for audit


def test_stats_promoted_count_matches_the_accepted_frontier():
    # stats()['promoted'] (the CLI headline + audit-log count) reported the
    # ledger's raw BH-reject count, NOT the accepted-filtered frontier. A BH-rejected-but-
    # withheld (e.g. safety-flagged) finding was then reported as "promoted to the SHARED
    # frontier" while promoted_records() was empty — a self-contradicting governance number.
    fr = FederatedFrontier(q=0.05)
    fr.ingest(_rec("A", "WIN", 1e-9, accepted=False))   # strong p, but NOT accepted locally
    st = fr.stats()
    assert st["promoted"] == len(fr.promoted_records()) == 0   # headline == reality
    assert st["bh_rejected"] == 1                              # the raw FDR-procedure count stays visible


def test_frontier_controls_fdr_through_the_accepted_path():
    # REGRESSION for the critical no-op: an all-null consortium where each site exports
    # accepted=(p<alpha) must NOT leak ~alpha*sites false promotions — BH over the full
    # family controls it near q.
    import random
    q, alpha, trials, sites = 0.05, 0.05, 600, 40
    rng = random.Random(11)
    total_false = 0
    for _ in range(trials):
        fr = FederatedFrontier(q=q)
        for s in range(sites):
            p = rng.random()                            # null winner ~ U(0,1)
            fr.ingest(_rec(f"s{s}", f"c{s}", p, accepted=(p < alpha)))
        total_false += len(fr.promoted_records())
    assert total_false / trials <= 3 * q                # ~q, NOT ~alpha*sites (=2.0, the bug)


def test_private_contributor_not_attributed_to_a_revealed_structure():
    # If a SHARED peer reveals a structure that a PRIVATE site also found, the
    # PRIVATE site's participation must NOT be attributable to the revealed structure.
    fr = FederatedFrontier()
    fr.ingest(_rec("private_site", "mol", 0.0001, policy=RedactionPolicy.PRIVATE))
    fr.ingest(_rec("sharer", "mol", 0.0002, policy=RedactionPolicy.SHARED))
    cid = next(iter(fr.records))
    assert fr.records[cid].candidate == "mol"           # structure is revealed (the sharer published it)
    assert fr.contributing_sites(cid) == {"sharer"}     # but only the SHARER is linked to it


def test_promoted_and_warm_start_ordering_is_deterministic():
    # Set iteration / tie order must not be hash-seed dependent
    fr = FederatedFrontier()
    for i in range(6):
        fr.ingest(_rec(f"s{i}", f"cand{i}", 0.0001, score=0.9))   # identical scores -> ties
    a = [r.candidate for r in fr.promoted_records()]
    b = fr.warm_start("chemistry", "qed", k=3)
    assert a == [r.candidate for r in fr.promoted_records()]      # stable across calls
    assert b == fr.warm_start("chemistry", "qed", k=3)            # deterministic tie-break
    assert len(b) == 3 and len(set(b)) == 3                       # stable top-k under ties


def test_federated_warm_start_requires_shared_structure():
    private = FederatedFrontier()
    private.ingest(_rec("A", "lead", 0.0001, policy=RedactionPolicy.PRIVATE))
    assert private.promoted_records()                          # it IS promoted...
    assert private.warm_start("chemistry", "qed") == []        # ...but no structure to seed (privacy)

    shared = FederatedFrontier()
    shared.ingest(_rec("A", "lead", 0.0001, policy=RedactionPolicy.SHARED))
    assert shared.warm_start("chemistry", "qed") == ["lead"]   # opt-in -> real cross-org warm-start


def test_warm_start_is_domain_and_objective_scoped_and_ranked():
    fr = FederatedFrontier()
    fr.ingest(_rec("A", "good", 0.0001, dom="chemistry", obj="qed", score=0.95,
                   policy=RedactionPolicy.SHARED))
    fr.ingest(_rec("A", "ok", 0.0002, dom="chemistry", obj="qed", score=0.6,
                   policy=RedactionPolicy.SHARED))
    fr.ingest(_rec("B", "elsewhere", 0.0001, dom="biology", obj="helix", score=0.99,
                   policy=RedactionPolicy.SHARED))
    assert fr.warm_start("chemistry", "qed") == ["good", "ok"]  # scoped + ranked by score
    assert fr.warm_start("biology", "helix") == ["elsewhere"]


def test_merge_fills_structure_when_a_shared_record_arrives_later():
    fr = FederatedFrontier()
    fr.ingest(_rec("A", "mol", 0.0001, policy=RedactionPolicy.PRIVATE))   # structure hidden
    fr.ingest(_rec("B", "mol", 0.0002, policy=RedactionPolicy.SHARED))    # later, structure shared
    assert fr.warm_start("chemistry", "qed") == ["mol"]                   # now seedable


def test_frontier_pools_sweeps_into_one_family():
    fr = FederatedFrontier(q=0.05)
    for i in range(10):                              # sweep 1
        fr.ingest(_rec("A", f"a{i}", 0.5))
    for i in range(10):                              # sweep 2, different site
        fr.ingest(_rec("B", f"b{i}", 0.5))
    assert fr.ledger.verdict()["n"] == 20            # ONE cumulative family, not two of 10


def test_persistence_roundtrip(tmp_path):
    fr = FederatedFrontier(q=0.05)
    fr.ingest(_rec("A", "lead", 0.0001, policy=RedactionPolicy.SHARED))
    fr.ingest(_rec("B", "weak", 0.5))
    p = tmp_path / "frontier.json"
    fr.save(p)
    back = FederatedFrontier.load(p)
    assert {r.candidate for r in back.promoted_records()} == {"lead"}
    assert back.warm_start("chemistry", "qed") == ["lead"]
    assert back.ledger.verdict()["n"] == fr.ledger.verdict()["n"]


def test_unknown_dependence_value_is_rejected():
    # The guard only rejected 'arbitrary'+online; a typo like 'arbatrary'/'positive' was
    # silently treated as 'independent' (a weaker guarantee). Whitelist the allowed values.
    import pytest
    for bad in ("positive", "arbatrary", "prds"):
        with pytest.raises(ValueError, match="dependence"):
            FederatedFrontier(q=0.05, dependence=bad)
    assert FederatedFrontier(q=0.05, dependence="independent").dependence == "independent"
    assert FederatedFrontier(q=0.05, dependence="arbitrary").dependence == "arbitrary"


def test_online_arbitrary_dependence_is_rejected_not_silently_dropped():
    # Online=True uses LORD++, which controls FDR only for independent
    # p-values, and no dependence-robust online rule (LOND, e-LOND) is implemented here. A consortium
    # that asked for dependence='arbitrary' (BY robustness) must NOT silently get an independence-only
    # rule. ('not supported with online' is the substring eval/config_matrix.py matches.)
    import pytest
    with pytest.raises(ValueError, match="not supported with online"):
        FederatedFrontier(q=0.05, dependence="arbitrary", online=True)
    # the snapshot path still honours it, and online with independence is fine
    assert FederatedFrontier(q=0.05, dependence="arbitrary").dependence == "arbitrary"
    assert FederatedFrontier(q=0.05, online=True).online is True


def test_online_frontier_promotion_is_irrevocable():
    # Phase 3.5: online=True uses LORD++ — a promoted lead stays promoted as the stream grows
    # (irrevocable), unlike the snapshot BH view which could demote it.
    fr = FederatedFrontier(q=0.10, online=True)
    fr.ingest(_rec("A", "lead", 1e-6))                    # strong evidence -> promoted now
    assert "lead" in [r.candidate for r in fr.promoted_records()]
    for i in range(40):
        fr.ingest(_rec("B", f"weak{i}", 0.9))             # a long tail of nulls afterwards
    assert "lead" in [r.candidate for r in fr.promoted_records()]   # decision never retracts


def test_online_mode_tests_each_claim_once_and_surfaces_corroboration():
    # An earlier design tested every (claim, site) pair as its OWN LORD++ stream and promoted on
    # the UNION ("any per-site test rejects") — but that gives each claim multiple promotion chances
    # while LORD++ only controls FDR over the per-site streams, so CLAIM-level FDR (the unit that is
    # irrevocably announced to a human) blows past alpha (a one-off re-implementation, not kept in
    # this repository, gave 0.14-0.28 depending on the mix).
    # A claim is now tested ONCE, on its first submission; later corroborating evidence is recorded
    # display-only (corroboration(), reporting_sites()) — never a second promotion chance.
    fr = FederatedFrontier(q=0.05, online=True)
    fr.ingest(_rec("A", "mol1", 0.4))                    # weak first site -> not promoted, irrevocably
    assert [r.candidate for r in fr.promoted_records()] == []
    fr.ingest(_rec("B", "mol1", 1e-12))                  # strong corroboration from another site
    assert fr.ledger.t == 1                              # ONE claim-level test — no second chance
    assert [r.candidate for r in fr.promoted_records()] == []      # the online decision stands
    cid = _rec("B", "mol1", 1e-12).claim_id
    assert fr.corroboration(cid) == {"n_sites": 2, "best_p": 1e-12}   # ...but NOT silently dropped
    assert fr.stats()["corroboration"][cid]["n_sites"] == 2


def test_online_claim_level_fdr_no_multiple_chances_across_many_sites():
    # the FDR-inflation mechanism, pinned: k corroborating sites must consume ONE test, not k.
    fr = FederatedFrontier(q=0.10, online=True)
    for s in "ABCDEFGH":
        fr.ingest(_rec(s, "mol1", 0.5))                  # 8 sites report the same (null-ish) claim
    assert fr.ledger.t == 1                              # one hypothesis, one test
    assert fr.corroboration(_rec("A", "mol1", 0.5).claim_id)["n_sites"] == 8


def test_online_corroboration_survives_save_load(tmp_path):
    # a resumed online frontier keeps the promotion AND the display-only corroboration evidence.
    fr = FederatedFrontier(q=0.05, online=True)
    fr.ingest(_rec("A", "mol1", 1e-12))                  # strong first site -> promoted
    fr.ingest(_rec("B", "mol1", 0.02))                   # corroboration (display-only)
    p = tmp_path / "online.json"
    fr.save(p)
    back = FederatedFrontier.load(p)
    assert [r.candidate for r in back.promoted_records()] == ["mol1"]
    cid = _rec("A", "mol1", 1e-12).claim_id
    # best_p is the strongest p across ALL sites reporting the claim (site A's 1e-12), not just the
    # corroborating sites — consistent with n_sites, which counts A too.
    assert back.corroboration(cid) == fr.corroboration(cid) == {"n_sites": 2, "best_p": 1e-12}


def test_online_legacy_stream_keyed_file_still_resolves(tmp_path):
    # Older online files keyed the ledger by per-site stream ids ("cid#site"). A resumed
    # frontier must still resolve those promotions to records — and must treat the claim as already
    # tested (a new site corroborates, it does not re-open the stream).
    import json

    rec = _rec("A", "mol1", 1e-12)
    cid = rec.claim_id
    sid = f"{cid}#A"
    legacy = {"q": 0.05, "dependence": "independent", "online": True,
              "records": {cid: rec.to_dict()},
              "sites": {cid: {"A": "shared"}},
              "counted": [f"{cid}\x1fA"],
              "ledger_claims": {sid: {"t": 1, "pvalue": 1e-12, "alpha_t": 0.02, "promoted": True}},
              "online_state": {"t": 1, "rejections": [1]},
              "stream_claim": {sid: cid}}
    p = tmp_path / "legacy.json"
    p.write_text(json.dumps(legacy), encoding="utf-8")
    back = FederatedFrontier.load(p)
    assert [r.candidate for r in back.promoted_records()] == ["mol1"]
    back.ingest(_rec("B", "mol1", 0.03))                 # new site -> corroboration, not a re-test
    assert back.ledger.t == 1
    # best_p seeds from the legacy claim's tested p (1e-12 via the stream), then mins in B's 0.03
    assert back.corroboration(cid) == {"n_sites": 2, "best_p": 1e-12}


def test_online_persisted_ledger_carries_no_site_linkage(tmp_path):
    # Keying the online ledger by plaintext "cid#site" stream ids with site=... metadata would make
    # the durability file link a PRIVATE site to its claim (and, once a peer revealed the structure,
    # to the structure) in plaintext, defeating the redaction/HMAC layer. Files key by claim_id and
    # carry no site metadata in the ledger.
    import json

    fr = FederatedFrontier(q=0.05, online=True)
    fr.ingest(_rec("secret_pharma", "mol", 1e-6, policy=RedactionPolicy.PRIVATE))
    fr.ingest(_rec("open_uni", "mol", 0.03))             # SHARED peer reveals the structure
    p = tmp_path / "online.json"
    fr.save(p)
    data = json.loads(p.read_text(encoding="utf-8"))
    assert "secret_pharma" not in json.dumps(data["ledger_claims"])
    assert "secret_pharma" not in json.dumps(data.get("stream_claim", {}))
    assert "secret_pharma" not in json.dumps(data["records"])       # merged record names the sharer


def test_revealed_structure_is_attributed_to_the_sharer_not_the_private_site():
    # PRIVATE site reports a claim first; a SHARED site reveals the same structure later.
    # The merged record must carry the SHARER's name — keeping the first (private) site's name
    # stamped it onto the now-revealed structure in promoted_records() AND in the durability file,
    # order-dependently (SHARED-first was safe).
    fr = FederatedFrontier(q=0.05)
    fr.ingest(_rec("private_site", "mol", 0.001, policy=RedactionPolicy.PRIVATE))
    fr.ingest(_rec("sharer", "mol", 0.002))
    rec = fr.records[_rec("sharer", "mol", 0.002).claim_id]
    assert rec.candidate == "mol"                        # structure revealed by the sharer
    assert rec.site == "sharer"                          # ...and attributed to the sharer
    # reverse order unchanged: the sharer arrived first and stays the named site
    fr2 = FederatedFrontier(q=0.05)
    fr2.ingest(_rec("sharer", "mol", 0.002))
    fr2.ingest(_rec("private_site", "mol", 0.001, policy=RedactionPolicy.PRIVATE))
    assert fr2.records[rec.claim_id].site == "sharer"


def test_online_frontier_persistence_resumes_the_clock(tmp_path):
    fr = FederatedFrontier(q=0.10, online=True)
    fr.ingest(_rec("A", "lead", 1e-6))
    for i in range(10):
        fr.ingest(_rec("B", f"n{i}", 0.8))
    p = tmp_path / "online_frontier.json"
    fr.save(p)
    back = FederatedFrontier.load(p)
    assert back.online is True
    assert back.ledger.t == fr.ledger.t                   # online clock resumed
    assert {r.candidate for r in back.promoted_records()} == {"lead"}


def test_same_site_resubmit_is_idempotent_not_false_corroboration():
    # Re-ingesting the SAME (claim, site) — a network retry or a
    # load-then-reingest on resume — must NOT count as independent corroboration: the ledger combines
    # reports with Fisher's method, so a duplicate makes the family p SMALLER (manufactured evidence,
    # Type-I inflation), e.g. three copies of p=0.001 -> about 2.4e-7. Only a DIFFERENT site corroborates.
    fr = FederatedFrontier(q=0.05)
    rec = _rec("A", "MOL", 0.001)
    fr.ingest(rec); fr.ingest(rec); fr.ingest(rec)                   # 3 retries, one measurement
    cid = rec.claim_id
    assert fr.ledger.claims[cid]["count"] == 1                       # ONE, not three
    assert fr.ledger.claims[cid]["pvalue"] == 0.001                  # not ~2.4e-7 (Fisher of 3 copies)
    fr.ingest(_rec("B", "MOL", 0.001))                              # a DIFFERENT site genuinely corroborates
    assert fr.ledger.claims[cid]["count"] == 2


# ---- durability: atomic save and validated load ----

def test_failed_save_leaves_the_previous_file_intact(tmp_path):
    # json.dump streamed a partial file before a serialisation error surfaced, so a failed save
    # destroyed the only copy of the cumulative family. The text is now built before the disk is touched.
    import pytest

    fr = FederatedFrontier(q=0.05)
    fr.ingest(_rec("A", "lead", 0.0001))
    p = tmp_path / "frontier.json"
    fr.save(p)
    fr.ingest(_rec("B", "second", 0.3))
    cid = _rec("B", "second", 0.3).claim_id
    fr.ledger.claims[cid]["x"] = object()               # not JSON-serialisable
    with pytest.raises(TypeError):
        fr.save(p)
    assert FederatedFrontier.load(p).stats()["family"] == 1


def test_save_failure_at_replace_keeps_old_file_and_no_temp(tmp_path, monkeypatch):
    import pytest

    import aiscience.federated._persist as persist

    fr = FederatedFrontier(q=0.05)
    fr.ingest(_rec("A", "lead", 0.0001))
    p = tmp_path / "frontier.json"
    fr.save(p)
    fr.ingest(_rec("B", "second", 0.3))

    def _boom(src, dst):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(persist.os, "replace", _boom)
    with pytest.raises(OSError):
        fr.save(p)
    assert FederatedFrontier.load(p).stats()["family"] == 1
    assert list(tmp_path.glob("*.tmp")) == []


def test_save_keeps_the_existing_file_mode(tmp_path):
    import os
    import stat

    fr = FederatedFrontier(q=0.05)
    fr.ingest(_rec("A", "lead", 0.0001))
    p = tmp_path / "frontier.json"
    fr.save(p)
    os.chmod(p, 0o640)
    fr.save(p)
    assert stat.S_IMODE(os.stat(p).st_mode) == 0o640


def _online_file(tmp_path):
    """A valid online frontier file: 30 null claims at alpha=0.10 (no promotion)."""
    import json

    fr = FederatedFrontier(q=0.10, online=True)
    for i in range(30):
        fr.ingest(_rec("A", f"null{i}", 0.9))
    p = tmp_path / "online.json"
    fr.save(p)
    return p, json.loads(p.read_text(encoding="utf-8"))


def _snapshot_file(tmp_path):
    import json

    fr = FederatedFrontier(q=0.05)
    fr.ingest(_rec("A", "lead", 0.001))
    fr.ingest(_rec("B", "weak", 0.5))
    p = tmp_path / "snap.json"
    fr.save(p)
    return p, json.loads(p.read_text(encoding="utf-8"))


def _first_claim(data):
    return next(iter(data["ledger_claims"].values()))


def _bad_online_t0(d):
    d["online_state"]["t"] = 0


def _bad_online_no_state(d):
    del d["online_state"]


def _bad_online_rejection_after_clock(d):
    d["online_state"]["rejections"] = [31]


def _bad_online_promoted_above_level(d):
    e = _first_claim(d)
    e["promoted"] = True                                 # p=0.9 is far above alpha_t
    d["online_state"]["rejections"] = [e["t"]]


def _bad_snapshot_sum_lnp(d):
    e = _first_claim(d)
    e.update({"min_p": 0.5, "count": 1, "sum_lnp": -50.0, "pvalue": 0.5})


def _bad_snapshot_negative_p(d):
    _first_claim(d)["pvalue"] = -0.5


def _bad_snapshot_string_p(d):
    _first_claim(d)["pvalue"] = "0.01"


def _bad_q_string(d):
    d["q"] = "0.05"


def _bad_missing_q(d):
    del d["q"]


def _bad_records_list(d):
    d["records"] = list(d["records"].values())


def _bad_record_unknown_key(d):
    next(iter(d["records"].values()))["colour"] = "blue"


def _bad_corroboration(d):
    cid = next(iter(d["ledger_claims"]))
    d["corroboration"] = {cid: {"n_sites": 0, "best_p": 0.5}}


def _bad_stream_claim(d):
    d["stream_claim"] = {"claim:nope#A": next(iter(d["records"]))}



@_pytest.mark.parametrize("kind,mutate", [
    ("online", _bad_online_t0),
    ("online", _bad_online_no_state),
    ("online", _bad_online_rejection_after_clock),
    ("online", _bad_online_promoted_above_level),
    ("online", _bad_corroboration),
    ("online", _bad_stream_claim),
    ("snapshot", _bad_snapshot_sum_lnp),
    ("snapshot", _bad_snapshot_negative_p),
    ("snapshot", _bad_snapshot_string_p),
    ("snapshot", _bad_q_string),
    ("snapshot", _bad_missing_q),
    ("snapshot", _bad_records_list),
    ("snapshot", _bad_record_unknown_key),
])
def test_malformed_or_impossible_ledger_file_is_refused(tmp_path, kind, mutate):
    # load() copied whatever the file held: a reset online clock or a forged sum_lnp produced
    # promotions the procedure never makes, and structural damage escaped as KeyError/TypeError.
    import json

    p, data = (_online_file if kind == "online" else _snapshot_file)(tmp_path)
    mutate(data)
    p.write_text(json.dumps(data), encoding="utf-8")
    with _pytest.raises(ValueError) as ei:
        FederatedFrontier.load(p)
    assert str(p) in str(ei.value)                      # the message names the file


def test_top_level_list_file_is_refused(tmp_path):
    p = tmp_path / "fr.json"
    p.write_text("[1, 2]", encoding="utf-8")
    with _pytest.raises(ValueError, match="fr.json"):
        FederatedFrontier.load(p)


def test_truncated_file_error_names_the_path(tmp_path):
    p = tmp_path / "fr.json"
    p.write_text('{"q": 0.05, "records": {"cl', encoding="utf-8")
    with _pytest.raises(ValueError, match="fr.json"):
        FederatedFrontier.load(p)


def test_valid_files_round_trip_unchanged(tmp_path):
    import json

    for maker in (_online_file, _snapshot_file):
        p, data = maker(tmp_path)
        FederatedFrontier.load(p).save(p)
        assert json.loads(p.read_text(encoding="utf-8")) == data


def test_online_save_persists_w0_and_load_restores_it(tmp_path):
    from aiscience.federated.online_fdr import OnlineFDRLedger

    fr = FederatedFrontier(q=0.10, online=True)
    fr.ledger = OnlineFDRLedger(alpha=0.10, w0=0.01)
    fr.ingest(_rec("A", "lead", 1e-6))
    p = tmp_path / "online.json"
    fr.save(p)
    back = FederatedFrontier.load(p)
    assert back.ledger.w0 == 0.01
    assert back.ledger._alpha_t(5) == fr.ledger._alpha_t(5)


def test_online_file_without_w0_uses_the_default(tmp_path):
    import json

    p, data = _online_file(tmp_path)
    del data["online_state"]["w0"]
    p.write_text(json.dumps(data), encoding="utf-8")
    assert FederatedFrontier.load(p).ledger.w0 == 0.05


def test_cli_federated_with_malformed_ledger_exits_cleanly(tmp_path, monkeypatch, capsys):
    import json

    from aiscience import cli

    monkeypatch.setenv("AISCI_DATA_DIR", str(tmp_path / "data"))
    p, data = _snapshot_file(tmp_path)
    del data["q"]
    p.write_text(json.dumps(data), encoding="utf-8")
    rc = cli.main(["federated", "--sites", "2", "--ledger", str(p)])
    assert rc == 2
    assert "snap.json" in capsys.readouterr().err


# ---- trust boundary at the merge ----

def test_private_record_with_existing_claim_id_but_other_domain_is_refused():
    fr = FederatedFrontier()
    victim = _rec("victim", "MOL", 1e-5, policy=RedactionPolicy.PRIVATE)
    fr.ingest(victim)
    cid = victim.claim_id
    before = (dict(fr.records), {c: dict(s) for c, s in fr._sites.items()}, set(fr._counted),
              dict(fr.ledger.claims[cid]))
    forged = FederatedRecord(site="attacker", domain="other", objective="qed", pvalue=1e-5,
                             score=5.0, accepted=True, claim_id=cid, policy=RedactionPolicy.PRIVATE)
    with _pytest.raises(ValueError, match="domain"):
        fr.ingest(forged)
    assert fr.ledger.claims[cid]["domain"] == "chemistry"           # ledger untouched
    assert (dict(fr.records), {c: dict(s) for c, s in fr._sites.items()}, set(fr._counted),
            dict(fr.ledger.claims[cid])) == before


def test_empty_string_structure_is_kept_and_marks_the_claim_shared():
    # `cur.candidate or record.candidate` dropped an empty-string structure in both orders
    fr = FederatedFrontier()
    fr.ingest(_rec("A", "", 0.001, policy=RedactionPolicy.PRIVATE))
    fr.ingest(_rec("B", "", 0.002))
    cid = _rec("B", "", 0.002).claim_id
    assert fr.records[cid].candidate == "" and fr.records[cid].policy == RedactionPolicy.SHARED
    fr2 = FederatedFrontier()
    fr2.ingest(_rec("B", "", 0.002))
    fr2.ingest(_rec("A", "", 0.001, policy=RedactionPolicy.PRIVATE))
    assert fr2.records[cid].candidate == "" and fr2.records[cid].policy == RedactionPolicy.SHARED


# ---- a same-site re-send is a no-op except a structure reveal ----

def test_same_site_resend_cannot_flip_accepted_score_or_policy():
    # before: the re-send was kept out of the ledger but still merged, so a PRIVATE p=0.6
    # accepted=True re-send promoted a claim whose only tested report was accepted=False, and
    # dropped the sharer from contributing_sites.
    fr = FederatedFrontier()
    first = _rec("A", "M", 1e-6, accepted=False)
    fr.ingest(first)
    cid = first.claim_id
    fr.ingest(_rec("A", "M", 0.6, accepted=True, policy=RedactionPolicy.PRIVATE, score=5.0))
    assert fr.promoted_records() == []
    assert fr.records[cid].score == first.score and fr.records[cid].accepted is False
    assert fr.contributing_sites(cid) == {"A"}
    assert fr._sites[cid] == {"A": RedactionPolicy.SHARED}
    assert fr.ledger.claims[cid]["count"] == 1


def test_same_site_resend_may_reveal_its_structure():
    fr = FederatedFrontier()
    fr.ingest(_rec("A", "M", 1e-6, policy=RedactionPolicy.PRIVATE))
    assert fr.warm_start("chemistry", "qed") == []
    fr.ingest(_rec("A", "M", 0.5, accepted=False, score=0.1))      # same site, now SHARED
    cid = _rec("A", "M", 1e-6).claim_id
    assert fr.warm_start("chemistry", "qed") == ["M"]
    assert fr.ledger.claims[cid]["count"] == 1
    assert fr.records[cid].accepted is True and fr.records[cid].score == 0.9   # nothing else moved
    assert fr.records[cid].policy == RedactionPolicy.SHARED
    assert fr.contributing_sites(cid) == {"A"}


def test_same_site_resend_is_a_no_op_after_save_and_load(tmp_path):
    fr = FederatedFrontier()
    fr.ingest(_rec("A", "M", 1e-6, accepted=False))
    p = tmp_path / "f.json"
    fr.save(p)
    back = FederatedFrontier.load(p)
    back.ingest(_rec("A", "M", 0.6, accepted=True, policy=RedactionPolicy.PRIVATE, score=5.0))
    assert back.promoted_records() == []
    assert back.records == fr.records and back._sites == fr._sites


# ---- linear online ingest ----

def test_online_ingest_does_not_rebuild_the_tested_claim_set(monkeypatch):
    def boom(self):
        raise AssertionError("_tested_claims() rebuilt on the ingest path")
    monkeypatch.setattr(FederatedFrontier, "_tested_claims", boom)
    fr = FederatedFrontier(q=0.05, online=True)
    for i in range(50):
        fr.ingest(_rec("A", f"m{i}", 0.5))
    fr.ingest(_rec("B", "m0", 0.01))                     # corroboration, not a re-test
    assert fr.ledger.t == 50
    assert fr.corroboration(_rec("A", "m0", 0.5).claim_id) == {"n_sites": 2, "best_p": 0.01}


# ---- frontier metadata (frontier part) ----

def test_meta_round_trips_and_is_omitted_when_empty(tmp_path):
    import json

    fr = FederatedFrontier()
    fr.ingest(_rec("A", "M", 0.01))
    p = tmp_path / "f.json"
    fr.save(p)
    assert "meta" not in json.loads(p.read_text(encoding="utf-8"))
    assert FederatedFrontier.load(p).meta == {}
    fr.meta.setdefault("partitions", {})['["chemistry", "qed"]'] = {"n_sites": 3, "pool": "ab"}
    fr.save(p)
    back = FederatedFrontier.load(p)
    assert back.meta == fr.meta and back.meta is not fr.meta


def test_non_object_meta_is_refused(tmp_path):
    import json

    fr = FederatedFrontier()
    p = tmp_path / "f.json"
    fr.save(p)
    d = json.loads(p.read_text(encoding="utf-8"))
    d["meta"] = ["partitions"]
    p.write_text(json.dumps(d), encoding="utf-8")
    with _pytest.raises(ValueError, match="meta"):
        FederatedFrontier.load(p)


# ---- how many site reports stand behind a claim (frontier part) ----

def test_reporting_sites_counts_every_distinct_site_report_snapshot():
    fr = FederatedFrontier()
    fr.ingest(_rec("privA", "MOL", 1e-4, policy=RedactionPolicy.PRIVATE))
    fr.ingest(_rec("privB", "MOL", 1e-4, policy=RedactionPolicy.PRIVATE))
    fr.ingest(_rec("sharer", "MOL", 1e-4))
    fr.ingest(_rec("sharer", "MOL", 1e-4))               # a retry adds nothing
    fr.ingest(_rec("A", "LONE", 1e-3))
    cid = _rec("A", "MOL", 1.0).claim_id
    assert fr.reporting_sites(cid) == 3
    assert fr.contributing_sites(cid) == {"sharer"}       # attribution stays redacted
    assert fr.reporting_sites(_rec("A", "LONE", 1.0).claim_id) == 1
    assert fr.reporting_sites("claim:unknown") == 0


def test_reporting_sites_online_includes_display_only_corroboration():
    fr = FederatedFrontier(q=0.05, online=True)
    fr.ingest(_rec("A", "X", 0.4))
    for s in "BCDEFGH":
        fr.ingest(_rec(s, "X", 1e-12))
    fr.ingest(_rec("A", "Y", 1e-9))
    assert fr.reporting_sites(_rec("A", "X", 1.0).claim_id) == 8
    assert fr.reporting_sites(_rec("A", "Y", 1.0).claim_id) == 1
