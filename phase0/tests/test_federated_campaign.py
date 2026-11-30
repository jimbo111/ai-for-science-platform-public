"""Phase 3 — the federated multi-party orchestrator (end-to-end, keyless)."""
from __future__ import annotations

from aiscience.discovery.loop import DiscoveryLoop
from aiscience.discovery.simulator import StubSimulator
from aiscience.federated.campaign import FederatedCampaign, FederatedSite
from aiscience.federated.records import RedactionPolicy
from aiscience.platform.campaign import DiscoveryCampaign
from aiscience.platform.domains import Domain


class _WinSim(StubSimulator):
    """A shared-domain oracle: candidate WIN is genuinely good everywhere it's tested."""
    def true_value(self, c, objective="quality"):
        return 0.95 if c == "WIN" else 0.2


class _FlatSim(StubSimulator):
    def true_value(self, c, objective="quality"):
        return 0.5


def _build_loop(sim):
    return DiscoveryLoop(sim, replicates=4)


def _site(site_id, pool, *, policy=RedactionPolicy.SHARED, sim=None):
    dom = Domain("chem", sim or _WinSim(noise=0.03), pool, ["quality"])
    return FederatedSite(site_id=site_id, domain=dom, objective="quality", policy=policy)


def _consortium(sites, **kw):
    return FederatedCampaign(sites, build_loop=_build_loop, rounds=5, **kw)


def test_runs_each_site_and_builds_a_shared_frontier():
    sites = [_site("pharmaA", ["WIN"] + [f"a{i}" for i in range(9)]),
             FederatedSite(site_id="pharmaB", domain=Domain("chem", _FlatSim(0.3),
                           [f"b{i}" for i in range(10)], ["quality"]), objective="quality")]
    res = _consortium(sites).run()
    assert set(res.site_results) == {"pharmaA", "pharmaB"}
    assert "WIN" in [r.candidate for r in res.promoted]      # the real winner reaches the frontier
    assert res.site_results["pharmaA"].accepted is True


def test_sites_keep_private_knowledge_graphs():
    # data isolation: each site has its OWN knowledge graph; one site's raw winner never
    # appears in another site's graph — only redacted records cross the boundary.
    a = _site("A", ["WIN"] + [f"a{i}" for i in range(9)])
    b = _site("B", [f"b{i}" for i in range(10)], sim=_FlatSim(0.3))
    camp = _consortium([a, b])
    camp.run()
    kg_a, kg_b = camp.site_campaign("A").kg, camp.site_campaign("B").kg
    assert kg_a is not kg_b
    assert "cand:WIN" in kg_a.nodes
    assert "cand:WIN" not in kg_b.nodes                      # A's raw finding never entered B's KG


def test_promotion_is_fdr_controlled_across_the_whole_consortium():
    # A2 end-to-end: a portfolio of NULL sites must not manufacture a false discovery,
    # under ONE cumulative family across all sites.
    sites = [FederatedSite(site_id=f"site{i}",
             domain=Domain("chem", _FlatSim(0.12), [f"s{i}-c{j}" for j in range(10)], ["quality"]),
             objective="quality") for i in range(8)]
    res = _consortium(sites).run()
    assert res.promoted == []                                # zero false promotions across the sweep


def test_federated_warm_start_compounds_across_orgs():
    # THE money test. Site A finds WIN (promoted, opt-in SHARED). Site B works the SAME
    # domain but its private pool lacks WIN, so B finds nothing. The federated warm-start
    # carries A's promoted lead to B WITHOUT any raw data exchange -> B now finds WIN.
    a = _site("pharmaA", ["WIN"] + [f"a{i}" for i in range(9)])
    b_pool = [f"b{i}" for i in range(10)]                    # no WIN here
    b = _site("pharmaB", b_pool)
    res = _consortium([a, b]).run()
    assert "WIN" in [r.candidate for r in res.promoted]
    assert res.site_results["pharmaB"].discovery.best != "WIN"   # B couldn't find it alone

    seeded = res.frontier.warm_start("chem", "quality")      # cross-org compounding lever
    assert seeded == ["WIN"]
    d = DiscoveryLoop(_WinSim(noise=0.0)).run(seeded + b_pool, objective="quality", rounds=3)
    assert d.best == "WIN"                                   # B, warm-started, now finds it


def test_partition_pool_clamps_and_stays_disjoint():
    # Asking for more sites than candidates must NOT alias the whole pool into
    # excess sites — slices stay a disjoint partition, clamped to the pool size.
    from aiscience.federated.campaign import partition_pool
    pool = [f"c{i}" for i in range(6)]
    slices = partition_pool(pool, 9999)
    assert len(slices) == len(pool)                       # clamped to pool size
    flat = [c for s in slices for c in s]
    assert sorted(flat) == sorted(pool)                  # every candidate exactly once
    assert all(len(s) == 1 for s in slices)              # no site got another's candidates
    assert len(partition_pool(pool, 2)) == 2             # normal case unaffected


def test_partition_pool_rejects_a_nonpositive_site_count():
    # n_sites <= 0 silently clamped to 1, collapsing a requested N-party
    # consortium to a single full-pool site. A non-positive site count is a config error: fail.
    import pytest
    from aiscience.federated.campaign import partition_pool
    for bad in (0, -1):
        with pytest.raises(ValueError):
            partition_pool([1, 2, 3], bad)


def test_copilot_federated_facade_runs_end_to_end():
    # the app facade the CLI drives: N private slices of one domain -> shared frontier
    from aiscience.app import Copilot
    res = Copilot(auto_index=False).federated("chemistry", n_sites=3, rounds=3)
    assert len(res.site_results) == 3
    st = res.frontier.stats()
    assert st["family"] >= 1 and st["promoted"] <= st["family"]   # promotions are a subset
    assert len(st["sites"]) >= 1


def test_ledger_persistence_accumulates_the_family_across_runs(tmp_path):
    # The durable ledger must let the cumulative-FDR family ACCUMULATE across sessions.
    # Two runs of DIFFERENT sites into the same ledger path -> the family grows (not reset per run).
    from aiscience.app import Copilot
    path = tmp_path / "ledger.json"
    r1 = Copilot(auto_index=False).federated("chemistry", n_sites=2, rounds=2, frontier_path=path)
    fam1 = r1.frontier.stats()["family"]
    assert path.exists()                                     # persisted after the first run
    r2 = Copilot(auto_index=False).federated("optimization", n_sites=2, rounds=2, frontier_path=path)
    fam2 = r2.frontier.stats()["family"]
    assert fam2 > fam1                                       # the SECOND domain's findings joined the family


def test_private_sites_share_governance_signal_but_no_structure():
    a = _site("pharmaA", ["WIN"] + [f"a{i}" for i in range(9)], policy=RedactionPolicy.PRIVATE)
    res = _consortium([a]).run()
    assert res.promoted                                      # WIN is promoted (governance signal)
    assert all(r.candidate is None for r in res.promoted)    # ...but the structure stays private
    assert res.frontier.warm_start("chem", "quality") == []  # so no structure-level warm-start


def test_federated_campaign_records_an_audit_event():
    # A federated run must be auditable — the consortium decision is logged.
    events = []

    class _Log:
        def record(self, kind, data):
            events.append((kind, data))

    sites = [_site("pharmaA", ["WIN"] + [f"a{i}" for i in range(9)])]
    FederatedCampaign(sites, build_loop=_build_loop, rounds=4, log=_Log()).run()
    frontier_events = [d for k, d in events if k == "federated_frontier"]
    assert len(frontier_events) == 1
    assert frontier_events[0]["family"] >= 1 and "method" in frontier_events[0]


def test_app_federated_exposes_the_benjamini_yekutieli_dependence_flag():
    # The BY safeguard (dependence='arbitrary') was unreachable from the app/CLI —
    # only independent BH. app.federated must thread it through to the frontier's cumulative ledger.
    from aiscience.app import Copilot
    from aiscience.config import Settings
    cop = Copilot(Settings(), auto_index=False)
    res = cop.federated("chemistry", n_sites=2, rounds=2, dependence="arbitrary")
    assert "Yekutieli" in res.frontier.ledger.verdict()["method"]


# ---- In-process sites draw independent noise ---------------------------------------

class _CloseSim(StubSimulator):
    def true_value(self, c, objective="quality"):
        return 0.75 if c == "WIN" else 0.5


def test_in_process_sites_get_distinct_seed_blocks():
    # Every in-process site used seed0=0 and replicate seeds (1, 2, 3): three sites testing one
    # pool drew the SAME noise and reported the SAME p, which Fisher then counted as three
    # independent confirmations (0.1206 three times -> family p 0.048).
    pool = ["WIN"] + [f"a{i}" for i in range(5)]
    sites = [FederatedSite(f"s{i}", Domain("chem", _CloseSim(0.2), pool, ["quality"]),
                           objective="quality", policy=RedactionPolicy.SHARED) for i in range(3)]
    camp = FederatedCampaign(sites, build_loop=lambda sim: DiscoveryLoop(sim, replicates=2), rounds=3)
    res = camp.run()
    ps = [r.discovery.stat_gate.get("p_bonferroni") for r in res.site_results.values()]
    assert len(set(ps)) > 1, ps
    seeds = {(camp.site_campaign(s.site_id).seed0, camp.site_campaign(s.site_id).replicate_seeds)
             for s in sites}
    assert len(seeds) == 3


def test_site_seeds_are_disjoint_blocks_and_deterministic():
    from aiscience.federated.campaign import site_seeds
    from aiscience.platform.campaign import _REPLICATE_SEED_STRIDE as STRIDE
    blocks = []
    for sid in ("site1", "site2", "site3", "pharmaA", ""):
        seed0, reps = site_seeds(sid)
        assert site_seeds(sid) == (seed0, reps)                  # deterministic
        assert seed0 % STRIDE == 0 and len(reps) == 3
        blocks += [seed0 // STRIDE, *reps]
        DiscoveryCampaign(seed0=seed0, replicate_seeds=reps)     # passes the overlap check
    assert len(blocks) == len(set(blocks))                       # no two sites share a block


def test_a_caller_supplied_site_campaign_is_left_alone():
    camp = DiscoveryCampaign(build_loop=_build_loop, rounds=3)
    site = FederatedSite("A", Domain("chem", _WinSim(noise=0.03), ["WIN", "x1", "x2"], ["quality"]),
                         objective="quality", campaign=camp)
    fc = FederatedCampaign([site])
    fc.run()
    assert fc.site_campaign("A") is camp
    assert camp.seed0 == 0 and camp.replicate_seeds == (1, 2, 3)


# ---- Requested FDR settings never silently replaced ----------------------------------

def test_fdr_settings_that_disagree_with_the_passed_frontier_raise():
    import pytest
    from aiscience.federated.frontier import FederatedFrontier
    sites = [_site("A", ["WIN", "a0"])]
    with pytest.raises(ValueError, match="q=0.01"):
        FederatedCampaign(sites, q=0.01, frontier=FederatedFrontier(q=0.4))
    with pytest.raises(ValueError, match="fdr_q"):
        FederatedCampaign(sites, q=0.01, fdr_q=0.4)
    with pytest.raises(ValueError, match="online"):
        FederatedCampaign(sites, online=True, frontier=FederatedFrontier())
    with pytest.raises(ValueError, match="dependence"):
        FederatedCampaign(sites, dependence="arbitrary", frontier=FederatedFrontier())
    fr = FederatedFrontier(q=0.4)
    assert FederatedCampaign(sites, q=0.4, frontier=fr).frontier is fr
    assert FederatedCampaign(sites, fdr_q=0.2).frontier.q == 0.2
    assert FederatedCampaign(sites, q=0.2, fdr_q=0.2).frontier.q == 0.2
    default = FederatedCampaign(sites).frontier
    assert (default.q, default.dependence, default.online) == (0.05, "independent", False)


# ---- Degenerate site lists fail loudly or count nothing ---

def test_an_unknown_site_policy_raises_before_any_site_runs():
    import pytest
    site = FederatedSite("T", Domain("chem", _WinSim(0.03), ["WIN"], ["quality"]), policy="shraed")
    with pytest.raises(ValueError, match="shraed"):
        FederatedCampaign([site])


def test_duplicate_site_ids_raise():
    import pytest
    with pytest.raises(ValueError, match="'X'"):
        FederatedCampaign([_site("X", ["WIN", "a0"]), _site("X", ["b0", "b1"])])


def test_a_site_that_evaluated_nothing_adds_no_claim():
    from aiscience.federated.records import _claim_id, _consortium_secret
    solo = _consortium([_site("A", ["WIN"] + [f"a{i}" for i in range(4)])]).run()
    res = _consortium([_site("A", ["WIN"] + [f"a{i}" for i in range(4)]),
                       _site("E", [])]).run()
    assert "E" in res.site_results and res.site_results["E"].discovery.best == ""
    assert res.stats()["family"] == solo.stats()["family"] == 1
    phantom = _claim_id("chem", "quality", "", secret=_consortium_secret())
    assert phantom not in res.frontier.records and phantom not in res.frontier.ledger.claims
    assert phantom not in res.run_claim_ids


# ---- The durable ledger is written before the audit event ----------------------------

def test_frontier_is_saved_before_the_audit_event(tmp_path, monkeypatch):
    import pytest
    from aiscience.federated.frontier import FederatedFrontier
    events = []

    class _Log:
        def record(self, kind, data):
            events.append(kind)

    def boom(self, path):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(FederatedFrontier, "save", boom)
    camp = FederatedCampaign([_site("A", ["WIN"] + [f"a{i}" for i in range(4)])],
                             build_loop=_build_loop, rounds=3, log=_Log(), online=True,
                             frontier_path=tmp_path / "l.json")
    with pytest.raises(OSError):
        camp.run()
    assert "federated_frontier" not in events                # nothing announced that was not saved


def test_frontier_path_saves_a_loadable_ledger(tmp_path):
    from aiscience.federated.frontier import FederatedFrontier
    path = tmp_path / "l.json"
    res = _consortium([_site("A", ["WIN"] + [f"a{i}" for i in range(4)])],
                      frontier_path=path).run()
    loaded = FederatedFrontier.load(path)
    assert set(loaded.ledger.claims) == set(res.frontier.ledger.claims) == set(res.run_claim_ids)


# ---- The audit record says what this run tested ----------------------

def test_audit_event_lists_this_runs_claims_and_online_corroboration():
    from aiscience.federated.frontier import FederatedFrontier
    from aiscience.federated.records import FederatedRecord
    events = []

    class _Log:
        def record(self, kind, data):
            events.append((kind, data))

    fr = FederatedFrontier(online=True)
    earlier = FederatedRecord(site="old", domain="chem", objective="quality", candidate="OLD",
                              pvalue=0.5)
    fr.ingest(earlier)                                       # a claim from an earlier session
    sites = [_site("A", ["WIN"] + [f"a{i}" for i in range(4)]),
             _site("B", ["WIN"] + [f"b{i}" for i in range(4)])]
    res = FederatedCampaign(sites, build_loop=_build_loop, rounds=3, log=_Log(),
                            frontier=fr).run()
    (payload,) = [d for k, d in events if k == "federated_frontier"]
    assert earlier.claim_id not in res.run_claim_ids
    assert payload["run_claims"] == res.run_claim_ids and len(res.run_claim_ids) >= 1
    assert payload["family"] == len(fr.ledger.claims) > len(res.run_claim_ids)
    assert payload["corroboration"] == fr.stats().get("corroboration", {})
    assert all(r.discovery.best == "WIN" for r in res.site_results.values())
    (win_cid,) = res.run_claim_ids                           # both sites report the one claim WIN
    assert payload["corroboration"][win_cid]["n_sites"] == 2   # display-only, never FDR-tested


def test_snapshot_audit_event_has_no_corroboration_key():
    events = []

    class _Log:
        def record(self, kind, data):
            events.append((kind, data))

    FederatedCampaign([_site("A", ["WIN", "a0", "a1"])], build_loop=_build_loop, rounds=3,
                      log=_Log()).run()
    (payload,) = [d for k, d in events if k == "federated_frontier"]
    assert "corroboration" not in payload and "run_claims" in payload


# ---- Copilot.federated with a durable ledger ----------

def _cop(tmp_path, monkeypatch):
    from aiscience.app import Copilot
    monkeypatch.setenv("AISCI_DATA_DIR", str(tmp_path / "data"))
    return Copilot(auto_index=False)


def test_federated_creates_the_ledger_directory_before_running(tmp_path, monkeypatch):
    # A missing parent directory is created up front, so the save does not fail after the whole run
    path = tmp_path / "a" / "b" / "fr.json"
    _cop(tmp_path, monkeypatch).federated("chemistry", n_sites=2, rounds=1, frontier_path=path)
    assert path.exists()


def test_federated_refuses_a_ledger_another_run_holds(tmp_path, monkeypatch):
    import pytest
    fcntl = pytest.importorskip("fcntl")
    path = tmp_path / "l.json"
    cop = _cop(tmp_path, monkeypatch)
    with open(str(path) + ".lock", "a+") as fd:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(ValueError, match="in use"):
            cop.federated("chemistry", n_sites=2, rounds=2, frontier_path=path)
        assert not path.exists()                           # refused before any work
        fcntl.flock(fd, fcntl.LOCK_UN)
    cop.federated("chemistry", n_sites=2, rounds=2, frontier_path=path)
    assert path.exists() and (tmp_path / "l.json.lock").exists()


def test_federated_refuses_to_resume_with_a_different_partition(tmp_path, monkeypatch):
    import json

    import pytest
    path = tmp_path / "l.json"
    cop = _cop(tmp_path, monkeypatch)
    cop.federated("chemistry", n_sites=3, rounds=2, frontier_path=path)
    before = path.read_text()
    with pytest.raises(ValueError, match="partition"):
        cop.federated("chemistry", n_sites=4, rounds=2, frontier_path=path)
    assert path.read_text() == before                      # nothing re-measured under new labels
    meta = json.loads(before)["meta"]["partitions"]
    assert meta == {json.dumps(["chemistry", "quality"]): {"n_sites": 3, "pool": meta[
        json.dumps(["chemistry", "quality"])]["pool"]}}


def test_federated_same_partition_twice_never_double_counts(tmp_path, monkeypatch):
    from aiscience.federated.frontier import FederatedFrontier
    path = tmp_path / "l.json"
    cop = _cop(tmp_path, monkeypatch)
    cop.federated("chemistry", n_sites=3, rounds=2, frontier_path=path)
    cop.federated("chemistry", n_sites=3, rounds=2, frontier_path=path)
    claims = FederatedFrontier.load(path).ledger.claims
    assert claims and all(c["count"] == 1 for c in claims.values())


def test_federated_accepts_an_old_ledger_without_a_partition_stamp(tmp_path, monkeypatch):
    import json
    path = tmp_path / "l.json"
    cop = _cop(tmp_path, monkeypatch)
    cop.federated("chemistry", n_sites=3, rounds=2, frontier_path=path)
    data = json.loads(path.read_text())
    del data["meta"]                                       # a file written before the stamp existed
    path.write_text(json.dumps(data))
    cop.federated("chemistry", n_sites=4, rounds=2, frontier_path=path)
    assert json.loads(path.read_text())["meta"]["partitions"][
        json.dumps(["chemistry", "quality"])]["n_sites"] == 4


def test_facade_save_failure_writes_no_audit_event(tmp_path, monkeypatch):
    # Through the facade: the campaign saves before the audit event; the facade no longer
    # saves after it
    import json

    import pytest
    from aiscience.federated.frontier import FederatedFrontier

    def boom(self, path):
        raise OSError(28, "No space left on device")

    cop = _cop(tmp_path, monkeypatch)
    monkeypatch.setattr(FederatedFrontier, "save", boom)
    with pytest.raises(OSError):
        cop.federated("chemistry", n_sites=2, rounds=2, online=True, frontier_path=tmp_path / "l.json")
    lines = (tmp_path / "data" / "runlog.jsonl").read_text().splitlines()
    assert not any(json.loads(ln).get("event") == "federated_frontier" for ln in lines)


# ---- CLI federated output ---------------------------------------------------

def test_cli_federated_states_the_export_policy(tmp_path, monkeypatch, capsys):
    from aiscience import cli
    monkeypatch.setenv("AISCI_DATA_DIR", str(tmp_path / "d"))
    assert cli.main(["federated", "--rounds", "1"]) == 0
    cap = capsys.readouterr()
    assert "export policy: SHARED" in cap.err and "export policy: SHARED" in cap.out
    assert cli.main(["federated", "--rounds", "1", "--private"]) == 0
    cap = capsys.readouterr()
    assert "export policy: PRIVATE" in cap.err and "export policy: PRIVATE" in cap.out


def test_cli_federated_notes_fewer_sites_than_requested(tmp_path, monkeypatch, capsys):
    from aiscience import cli
    monkeypatch.setenv("AISCI_DATA_DIR", str(tmp_path / "d"))
    assert cli.main(["federated", "--sites", "50", "--rounds", "1"]) == 0
    err = capsys.readouterr().err
    assert "note: only 16 site(s) were formed" in err and "50 sites requested" in err
