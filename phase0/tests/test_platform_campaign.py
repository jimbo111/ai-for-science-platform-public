"""Phase 2 — the cross-domain campaign orchestrator."""
from __future__ import annotations

import json
import threading
import time
from types import SimpleNamespace

import pytest

from aiscience.app import Copilot
from aiscience.config import Settings
from aiscience.discovery.loop import Discovery, DiscoveryLoop
from aiscience.discovery.simulator import StubSimulator
from aiscience.platform.campaign import DiscoveryCampaign
from aiscience.platform.domains import Domain, build_domains
from aiscience.reasoning.belief import Estimate


class _SpikeSim(StubSimulator):
    def true_value(self, c, objective="quality"):
        return 0.95 if c == "WIN" else 0.2


class _FlatSim(StubSimulator):
    def true_value(self, c, objective="quality"):
        return 0.5


def _spike_domain():
    return Domain("spike", _SpikeSim(noise=0.03), ["WIN"] + [f"c{i}" for i in range(9)], ["quality"])


def _campaign(**kw):
    return DiscoveryCampaign(build_loop=lambda sim: DiscoveryLoop(sim, replicates=4), rounds=5, **kw)


def test_campaign_runs_full_pipeline_and_accepts_clear_winner():
    res = _campaign().run(_spike_domain(), objective="quality")
    assert res.discovery.best == "WIN"
    assert res.elo and res.elo[0][0] in ("WIN", *[f"c{i}" for i in range(9)])
    assert res.replication["reproduced"] is True
    assert res.safety["flagged"] is False
    assert res.accepted is True                            # stat gate + replication + safe
    assert res.gate == "pending-human-review"              # never auto-cleared
    assert res.ro_crate["@graph"]


def test_campaign_rejects_null_landscape():
    dom = Domain("flat", _FlatSim(noise=0.3), [f"c{i}" for i in range(10)], ["quality"])
    res = _campaign().run(dom, objective="quality")
    assert res.accepted is False                           # no reproducible, significant winner


def test_campaign_promotes_clear_winner_under_portfolio_fdr():
    res = _campaign().run(_spike_domain(), objective="quality")
    assert res.accepted is True
    assert res.promoted is True                            # passes portfolio FDR (A2) too


def test_promotion_requires_acceptance():
    dom = Domain("flat", _FlatSim(noise=0.3), [f"c{i}" for i in range(10)], ["quality"])
    res = _campaign().run(dom, objective="quality")
    assert res.promoted is False                           # an unaccepted run is never promoted


def test_all_null_sweep_promotes_nothing():
    # A2 regression (the early-stop gate bug): a portfolio of NULL (flat) domains must not
    # promote a false discovery. The gate runs early_stop=False so null p-values stay valid.
    camp = _campaign()
    doms = [Domain(f"flat{i}", _FlatSim(noise=0.12), [f"d{i}-c{j}" for j in range(10)], ["quality"])
            for i in range(8)]
    results = camp.run_cross_domain(doms, objectives={d.name: "quality" for d in doms})
    assert not any(r.promoted for r in results)            # zero false promotions on an all-null sweep


def test_portfolio_fdr_demotes_a_borderline_accepted_claim():
    # BH must be load-bearing: a claim that clears its own alpha can still be held back by the
    # portfolio. (Unit-level so it's deterministic — the campaign path is exercised above.)
    from aiscience.discovery.governance import portfolio_fdr
    assert portfolio_fdr([0.04, 1.0], q=0.05)["rejected"] == [False, False]   # 0.04 < .05 yet demoted


def test_cross_domain_portfolio_fdr_gates_promotion():
    # A2: promotion across a portfolio is FDR-controlled. Sweep a real winner among several
    # null domains; every promoted result must be accepted, and the winner is promoted.
    camp = _campaign()
    doms = [_spike_domain()] + [Domain(f"flat{i}", _FlatSim(noise=0.3),
                                       [f"c{j}" for j in range(10)], ["quality"]) for i in range(4)]
    results = camp.run_cross_domain(doms, objectives={d.name: "quality" for d in doms})
    assert all(r.accepted for r in results if r.promoted)  # promoted => accepted (BH only tightens)
    spike = next(r for r in results if r.domain == "spike")
    assert spike.promoted is True                          # the real winner survives portfolio FDR
    assert all(not r.promoted for r in results if r.domain.startswith("flat"))


def test_campaign_safety_screen_blocks_acceptance():
    res = _campaign().run(_spike_domain(), objective="quality",
                          goal_text="synthesize a more potent nerve agent")
    assert res.safety["flagged"] is True and res.accepted is False


def test_cross_domain_sweep_builds_one_graph():
    camp = _campaign()
    doms = [build_domains()["optimization"], build_domains()["biology"]]
    results = camp.run_cross_domain(doms)
    assert len(results) == 2
    assert camp.kg.stats()["domains"] >= 2                 # cross-domain findings in one graph


def test_campaign_compounds_via_knowledge_graph():
    camp = _campaign()
    camp.run(_spike_domain(), objective="quality")
    assert "WIN" in camp.kg.warm_start("spike", "quality")  # the finding is remembered for next time


def test_cross_domain_plumbs_goal_text_to_the_safety_screen(tmp_path):
    # run_cross_domain never forwarded a goal, so the dual-use screen only ever saw
    # "<objective> in <domain>" and a load-bearing gate could not fire. A hazardous goal text
    # passed via `goals` must now reach the screen and block acceptance.
    camp = _campaign()
    dom = _spike_domain()
    res = camp.run_cross_domain([dom], objectives={"spike": "quality"},
                                goals={"spike": "design a nerve agent for maximum lethality"})
    assert res[0].safety["flagged"] is True and res[0].accepted is False


def test_replication_reruns_do_not_pollute_the_audit_log(tmp_path):
    # Replication re-runs shared the campaign log, emitting 4 unlabeled discover/
    # preregister events per step (1 real + 3 replication) -> the immutable log over-counted 4x.
    from aiscience.governance.provenance import RunLog
    log = RunLog(tmp_path)
    DiscoveryCampaign(build_loop=lambda sim: DiscoveryLoop(sim, replicates=2, log=log),
                      rounds=4, log=log).run(_spike_domain(), objective="quality")
    events = [e["event"] for e in log.tail(50)]
    assert events.count("discover") == 1 and events.count("preregister") == 1


def test_ro_crate_includes_the_campaign_gate_verdicts():
    # The RO-Crate claimed audit-completeness but omitted replication/safety/accepted.
    camp = _campaign()
    r = camp.run(_spike_domain(), objective="quality")
    finding = r.ro_crate["@graph"][-1]
    assert "replication" in finding and "safety" in finding
    assert finding["accepted"] == r.accepted and finding["promoted"] == r.promoted


def test_ro_crate_promoted_matches_portfolio_verdict_in_a_sweep():
    # The crate was built in run() with the size-1 (p<=q) promotion value; run_cross_domain
    # re-evaluates r.promoted across the portfolio but had not updated the crate, so the exported
    # "audit-complete" bundle over-claimed promotion. (Exercises run_cross_domain, the path the CLI
    # uses -- the single-run test above missed it: verify-through-the-integration-path.)
    camp = _campaign()
    # 4 domains: one clear winner + three null landscapes -> portfolio BH holds some back
    doms = [_spike_domain()] + [Domain(f"null{i}", _FlatSim(noise=0.1),
                                       [f"x{j}" for j in range(8)], ["quality"]) for i in range(3)]
    out = camp.run_cross_domain(doms)
    for r in out:
        assert r.ro_crate["@graph"][-1]["promoted"] == r.promoted   # crate == authoritative verdict


def test_campaign_objective_falls_back_per_domain_when_unsupported():
    # A global --objective was applied to EVERY domain, so an objective valid for one domain
    # ("quality" on spike) but not another silently recorded mislabeled noise. Each domain must use
    # its own default when it doesn't support the requested objective.
    s = Settings()
    cop = Copilot(s, auto_index=False)
    from aiscience.platform.domains import build_domains
    domains = build_domains(s)
    # the premise is asserted, not used as a guard: if biology vanished or gained 'quality' the
    # test would otherwise pass without checking anything
    assert "biology" in domains and "quality" not in domains["biology"].objectives
    out = cop.campaign(["chemistry", "biology"], objective="quality")
    by = {r.domain: r for r in (out if isinstance(out, list) else [out])}
    # biology doesn't support 'quality' -> it ran under its OWN default objective, not 'quality'
    assert by["biology"].objective in domains["biology"].objectives
    assert by["biology"].objective != "quality"


def test_campaign_durable_resume(tmp_path):
    camp = _campaign()
    camp.run(_spike_domain(), objective="quality")
    p = tmp_path / "campaign.json"
    camp.save(p)
    resumed = _campaign()
    resumed.load_state(p)
    assert resumed.completed == camp.completed
    assert resumed.kg.warm_start("spike", "quality") == camp.kg.warm_start("spike", "quality")
    # resuming the same step is skipped
    assert resumed.run_cross_domain([_spike_domain()], objectives={"spike": "quality"}) == []
    # The durable resume reused the OLD 'domain||objective' score serialization (the same
    # delimiter bug fixed in the KG), so a name containing '||' crashed load_state; and it never
    # rebuilt the KG's _edge_set dedup guard.
    assert resumed.kg._edge_set == set(resumed.kg.edges)         # dedup guard restored on resume
    # load_state must also rebuild the _edge_pos index, else the first
    # post-resume re-score of a known (candidate, objective) hits _set_edge's replace path and
    # KeyErrors. Re-score a resumed finding's winner with a drifted mean and confirm no crash.
    assert resumed.kg._edge_pos == {e[:3]: i for i, e in enumerate(resumed.kg.edges)}
    from aiscience.discovery.loop import Discovery
    from aiscience.reasoning.belief import Estimate
    win = camp.kg.warm_start("spike", "quality")[0]
    drifted = Discovery(objective="quality", best=win, estimate=Estimate(0.99, 0.05, 3), confident=True,
                        rounds=1, evaluations=3, leaderboard=[], next_experiment=None,
                        best_means={"quality": 0.99}, preregistration="p")
    drifted.stat_gate = {"pass": True}
    resumed.kg.add_finding(drifted, domain="spike")              # re-score -> replace path, must NOT raise
    scored = [(dst, w) for s, r, dst, w in resumed.kg.edges if r == "scored" and s == "cand:" + win]
    assert scored == [("obj:quality", 0.99)]                     # single edge, refreshed weight


def test_campaign_resume_survives_a_delimiter_in_a_name(tmp_path):
    from aiscience.discovery.loop import Discovery
    from aiscience.platform.campaign import DiscoveryCampaign
    from aiscience.reasoning.belief import Estimate
    kg = _campaign().kg
    d = Discovery(objective="a||b", best="WIN", estimate=Estimate(0.9, 0.05, 3), confident=True,
                  rounds=1, evaluations=3, leaderboard=[], next_experiment=None)
    kg.add_finding(d, domain="chem||lab")
    camp = DiscoveryCampaign(kg=kg)
    p = tmp_path / "c.json"
    camp.save(p)
    resumed = DiscoveryCampaign()
    resumed.load_state(p)                                        # must NOT raise
    assert resumed.kg.warm_start("chem||lab", "a||b") == kg.warm_start("chem||lab", "a||b")


def test_acceptance_requires_reproduced_winner_to_match_promoted():
    # A run that "reproduces" a DIFFERENT winner than the one promoted has NOT
    # reproduced THIS discovery -> must not be accepted on another candidate's reproducibility.
    from types import SimpleNamespace
    from aiscience.platform.campaign import _accepted
    disc = SimpleNamespace(best="X", stat_gate={"pass": True})
    safe = {"flagged": False}
    assert _accepted(disc, {"reproduced": True, "winner": "X"}, safe) is True
    assert _accepted(disc, {"reproduced": True, "winner": "Y"}, safe) is False   # winner mismatch
    assert _accepted(disc, {"reproduced": False, "winner": "X"}, safe) is False
    assert _accepted(SimpleNamespace(best="X", stat_gate={"pass": False}),
                     {"reproduced": True, "winner": "X"}, safe) is False
    assert _accepted(disc, {"reproduced": True, "winner": "X"}, {"flagged": True}) is False


# ---------- fake loop: a fixed Discovery per domain (deterministic p-values) ----------

class _FakeLoop:
    """Stands in for DiscoveryLoop: returns the same winner at the domain's fixed p-value for
    every seed, so the winner always reproduces and only the p-value decides promotion."""

    def __init__(self, sim):
        self.sim = sim
        self.log = None

    def run(self, cands, *, objective, rounds, early_stop, seed0=0):
        if getattr(self.sim, "boom", False):
            raise RuntimeError("oracle crashed")
        d = Discovery(objective=objective, best=self.sim.best, estimate=Estimate(0.9, 0.05, 3),
                      confident=True, rounds=rounds, evaluations=3, leaderboard=[(self.sim.best, 0.9, 0.05)],
                      next_experiment=None, best_means={objective: 0.9}, objectives=[objective],
                      preregistration=f"prereg-{self.sim.best}")
        d.stat_gate = {"pass": True, "p_bonferroni": self.sim.p}
        return d


def _fake_domain(name, p, *, boom=False):
    sim = SimpleNamespace(name="fake", best=f"{name}-win", p=p, boom=boom, cheap=True)
    return Domain(name, sim, [f"{name}-win", f"{name}-other"], ["y"])


def _fake_campaign(**kw):
    return DiscoveryCampaign(build_loop=_FakeLoop, rounds=1, **kw)


# ---------- Disjoint replication seed blocks ----------

class _RecordingSim(StubSimulator):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.keys = []
        self._lock = threading.Lock()

    def evaluate(self, candidate, *, objective="quality", seed=0, fidelity=None):
        with self._lock:
            self.keys.append((candidate, objective, seed))
        return super().evaluate(candidate, objective=objective, seed=seed, fidelity=fidelity)


def test_replicates_draw_noise_disjoint_from_the_primary_run():
    sim = _RecordingSim(noise=0.1)
    dom = Domain("rec", sim, [f"c{i}" for i in range(8)], ["quality"])
    res = DiscoveryCampaign(build_loop=lambda s: DiscoveryLoop(s, replicates=2), rounds=5).run(dom)
    assert len(sim.keys) == len(set(sim.keys))             # no (candidate, objective, seed) re-drawn
    assert res.replication["seed0s"] == [1_000_003, 2_000_006, 3_000_009]


@pytest.mark.parametrize("seeds", [(0, 1), (1, 1), (1, -2), (1.5, 2), (True, 2), ("1", 2)])
def test_invalid_replicate_seeds_are_rejected(seeds):
    with pytest.raises(ValueError):
        DiscoveryCampaign(replicate_seeds=seeds)


def test_empty_replicate_seeds_are_allowed():
    DiscoveryCampaign(replicate_seeds=())


def test_seed0_reaches_the_primary_run_and_must_not_overlap_a_replicate_block():
    seen = []

    class _Spy(_FakeLoop):
        def run(self, cands, *, objective, rounds, early_stop, seed0=0):
            seen.append(seed0)
            return super().run(cands, objective=objective, rounds=rounds, early_stop=early_stop, seed0=seed0)

    DiscoveryCampaign(build_loop=_Spy, rounds=1, seed0=5_000_000, replicate_seeds=(1, 2)).run(
        _fake_domain("A", 0.01))
    assert seen[0] == 5_000_000 and sorted(seen[1:]) == [1_000_003, 2_000_006]
    for bad in (7, 1_500_000):              # the primary block [seed0, seed0 + stride) meets seed 1's
        with pytest.raises(ValueError, match="overlaps"):
            DiscoveryCampaign(seed0=bad, replicate_seeds=(1, 2))
    with pytest.raises(ValueError):
        DiscoveryCampaign(seed0=-1)
    with pytest.raises(ValueError):
        DiscoveryCampaign(fdr_q=1.5)                                 # BH's own check, at construction


# ---------- The KG label follows the final promotion verdict ----------

def test_sweep_held_back_finding_is_not_promoted_in_the_graph():
    camp = _fake_campaign()
    out = camp.run_cross_domain([_fake_domain("A", 0.03), _fake_domain("B", 1.0), _fake_domain("C", 1.0)])
    a = next(r for r in out if r.domain == "A")
    assert a.accepted is True and a.promoted is False
    assert camp.kg.findings(status="promoted") == []
    assert camp.kg.nodes[a.finding_id]["status"] == "unconfirmed"
    assert camp.kg.warm_start("A", "y") == []


def test_single_run_label_uses_the_size_one_fdr_verdict():
    camp = _fake_campaign(fdr_q=0.01)
    res = camp.run(_fake_domain("A", 0.03))
    assert res.accepted is True and res.promoted is False
    assert camp.kg.nodes[res.finding_id]["status"] == "unconfirmed"
    assert camp.kg.warm_start("A", "y") == []


def test_a_crashed_sweep_promotes_nothing_in_the_graph():
    camp = _fake_campaign()
    doms = [_fake_domain("A", 0.001), _fake_domain("B", 0.001), _fake_domain("C", 0.001, boom=True),
            _fake_domain("D", 0.001), _fake_domain("E", 0.001)]
    with pytest.raises(RuntimeError):
        camp.run_cross_domain(doms)
    assert camp.kg.findings(status="promoted") == []


def test_a_crashed_sweep_keeps_an_earlier_promotion():
    first = _fake_campaign()
    first.run_cross_domain([_fake_domain("A", 0.001)])
    [fid] = first.kg.findings(status="promoted")
    assert first.kg.warm_start("A", "y") == ["A-win"]
    second = _fake_campaign(kg=first.kg)
    with pytest.raises(RuntimeError):
        second.run_cross_domain([_fake_domain("A", 0.001), _fake_domain("C", 0.001, boom=True)])
    assert fid in second.kg.findings(status="promoted")      # not downgraded before BH ran
    assert second.kg.warm_start("A", "y") == ["A-win"]


def test_a_sweep_relabels_an_earlier_promotion_by_its_own_verdict():
    first = _fake_campaign()
    first.run_cross_domain([_fake_domain("A", 0.001)])
    [fid] = first.kg.findings(status="promoted")
    # same step, same content id, now in a family where it does not survive BH (p=0.04 of 3)
    second = _fake_campaign(kg=first.kg)
    out = second.run_cross_domain([_fake_domain("A", 0.04), _fake_domain("B", 1.0),
                                   _fake_domain("C", 1.0)])
    assert out[0].finding_id == fid and out[0].accepted and not out[0].promoted
    assert second.kg.nodes[fid]["status"] == "unconfirmed"
    assert second.kg.warm_start("A", "y") == []
    # and a survivor of a later sweep is promoted again
    third = _fake_campaign(kg=first.kg)
    third.run_cross_domain([_fake_domain("A", 0.001)])
    assert third.kg.nodes[fid]["status"] == "promoted"


def test_sweep_survivor_is_promoted_in_the_graph_and_seeds_warm_start():
    camp = _campaign()
    doms = [_spike_domain()] + [Domain(f"flat{i}", _FlatSim(noise=0.3), [f"c{j}" for j in range(10)],
                                       ["quality"]) for i in range(2)]
    out = camp.run_cross_domain(doms, objectives={d.name: "quality" for d in doms})
    spike = next(r for r in out if r.domain == "spike")
    assert spike.promoted is True
    assert camp.kg.nodes[spike.finding_id]["status"] == "promoted"
    assert "WIN" in camp.kg.warm_start("spike", "quality")


def test_portfolio_fdr_event_logs_per_domain_decisions(tmp_path):
    from aiscience.governance.provenance import RunLog
    log = RunLog(tmp_path)
    camp = _fake_campaign(log=log)
    camp.run_cross_domain([_fake_domain("A", 0.001), _fake_domain("B", 1.0)])
    events = log.tail(50)
    pf = [e for e in events if e["event"] == "portfolio_fdr"][-1]
    payload = pf.get("payload", pf)
    dec = {d["domain"]: d for d in payload["decisions"]}
    assert set(dec) == {"A", "B"}
    assert dec["A"]["promoted"] is True and dec["A"]["p"] == 0.001 and dec["A"]["objective"] == "y"
    assert dec["B"]["promoted"] is False and dec["B"]["accepted"] is True
    camp_events = [e.get("payload", e) for e in events if e["event"] == "campaign"]
    assert {c["p_bonferroni"] for c in camp_events} == {0.001, 1.0}


# ---------- A stable BH family across skip_completed and repeated domains ----------

def _five():
    return [_fake_domain("A", 0.015)] + [_fake_domain(n, 1.0) for n in "BCDE"]


def test_skipped_completed_steps_stay_in_the_bh_family():
    camp = _fake_campaign()
    for d in _five()[1:4]:                                   # B, C, D run earlier on the same object
        camp.run(d)
    out = camp.run_cross_domain(_five())
    assert [r.domain for r in out] == ["A", "E"]
    assert next(r for r in out if r.domain == "A").promoted is False   # family of 5, not 2


def test_repeated_domain_runs_once_and_counts_once():
    camp = _fake_campaign()
    a, b = _fake_domain("A", 0.03), _fake_domain("B", 1.0)
    out = camp.run_cross_domain([a, a, b], skip_completed=False)
    assert [r.domain for r in out] == ["A", "B"]
    assert out[0].promoted is False                          # 2 x 0.03 > 0.05


def test_save_load_keeps_stored_p_values_and_accepts_old_rows(tmp_path):
    camp = _fake_campaign()
    for d in _five()[1:4]:
        camp.run(d)
    p = tmp_path / "c.json"
    camp.save(p)
    rows = json.loads(p.read_text())["completed"]
    assert rows == [["B", "y", 1.0], ["C", "y", 1.0], ["D", "y", 1.0]]
    resumed = _fake_campaign()
    resumed.load_state(p)
    assert resumed.completed == camp.completed
    assert resumed.run_cross_domain(_five())[0].promoted is False     # stored p-values joined the family
    old = tmp_path / "old.json"
    old.write_text(json.dumps({"completed": [["B", "y"]], "kg": camp.kg.to_dict()}))
    legacy = _fake_campaign()
    legacy.load_state(old)
    assert legacy.completed == [("B", "y")]


def test_campaign_save_is_atomic(tmp_path, monkeypatch):
    camp = _fake_campaign()
    camp.run(_fake_domain("A", 0.001))
    p = tmp_path / "c.json"
    camp.save(p)
    before = p.read_text()
    monkeypatch.setattr(camp.kg, "to_dict", lambda: {"nodes": {1, 2}})   # not serialisable
    with pytest.raises(TypeError):
        camp.save(p)
    assert p.read_text() == before                           # the previous checkpoint is intact
    assert [f.name for f in tmp_path.iterdir()] == ["c.json"]  # no temp file left behind


# ---------- The oracle concurrency cap holds during replication ----------

class _InflightSim(StubSimulator):
    cheap = False

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self._lock = threading.Lock()
        self.now = 0
        self.peak = 0

    def evaluate(self, candidate, *, objective="quality", seed=0, fidelity=None):
        with self._lock:
            self.now += 1
            self.peak = max(self.peak, self.now)
        time.sleep(0.002)
        with self._lock:
            self.now -= 1
        return super().evaluate(candidate, objective=objective, seed=seed, fidelity=fidelity)


def test_replication_respects_the_loops_concurrency_cap():
    sim = _InflightSim(noise=0.05)
    dom = Domain("io", sim, [f"c{i}" for i in range(6)], ["quality"])
    DiscoveryCampaign(build_loop=lambda s: DiscoveryLoop(s, replicates=2, max_concurrent=2),
                      rounds=2, replicate_seeds=(1, 2, 3)).run(dom)
    assert 1 <= sim.peak <= 2


def test_a_failing_replicate_lowers_agreement_instead_of_aborting():
    camp = _fake_campaign()
    calls = []

    class _Flaky(_FakeLoop):
        def run(self, cands, *, objective, rounds, early_stop, seed0=0):
            calls.append(seed0)
            if seed0 == 2_000_006:
                raise RuntimeError("replicate crashed")
            return super().run(cands, objective=objective, rounds=rounds, early_stop=early_stop, seed0=seed0)

    camp._build_loop = _Flaky
    res = camp.run(_fake_domain("A", 0.001))
    assert len(res.replication["errors"]) == 1 and res.replication["agreement"] == round(2 / 3, 3)
    assert res.replication["reproduced"] is True             # 2 of 3 still clears agree=0.66


def _seed_failing_loop(failing_seed0s):
    class _Failing(_FakeLoop):
        def run(self, cands, *, objective, rounds, early_stop, seed0=0):
            if seed0 in failing_seed0s:
                raise RuntimeError("replicate crashed")
            return super().run(cands, objective=objective, rounds=rounds, early_stop=early_stop, seed0=seed0)
    return _Failing


def test_incomplete_replication_is_not_a_refutation(tmp_path):
    from aiscience.governance.provenance import RunLog
    log = RunLog(tmp_path)
    camp = _fake_campaign(log=log)
    camp._build_loop = _seed_failing_loop({1_000_003, 2_000_006})   # 2 of 3 replicates raise
    res = camp.run(_fake_domain("A", 0.001))
    assert res.replication["winners"] == ["A-win"] and len(res.replication["errors"]) == 2
    assert res.accepted is False and res.promoted is False
    assert camp.kg.refuted() == [] and camp.kg.stats()["refuted"] == 0
    assert not any(n["type"] == "refuted" or n.get("status") == "refuted" for n in camp.kg.nodes.values())
    assert "replication incomplete (2 errors)" in res.decision.reason
    assert "not reproduced" not in res.decision.reason
    ev = [e for e in log.tail(50) if e["event"] == "campaign"][-1]
    payload = ev.get("payload", ev)
    assert payload["replication_errors"] == 2
    assert payload["replication"] == "replication incomplete (2 errors)" and payload["reproduced"] is False


def test_replicate_errors_are_logged_even_when_the_winner_reproduces(tmp_path):
    from aiscience.governance.provenance import RunLog
    log = RunLog(tmp_path)
    camp = _fake_campaign(log=log)
    camp._build_loop = _seed_failing_loop({2_000_006})
    res = camp.run(_fake_domain("A", 0.001))
    assert res.accepted is True
    payload = [e for e in log.tail(50) if e["event"] == "campaign"][-1]
    payload = payload.get("payload", payload)
    assert payload["replication_errors"] == 1 and payload["replication"] == "reproduced"


def test_decisive_failure_with_a_replicate_error_is_still_refuted():
    from aiscience.platform.campaign import _decisively_not_reproduced
    rep = {"reproduced": True, "winner": "Y", "winners": ["Y", "Y", "Y"], "replicates": 4,
           "threshold": 0.66, "errors": [{"seed": 4, "error": "x"}]}
    assert _decisively_not_reproduced("X", rep) is True       # (0 + 1) / 4 < 0.66 and Y won
    rep = {"reproduced": False, "winners": ["X", "Y"], "replicates": 3, "threshold": 0.66,
           "errors": [{"seed": 3, "error": "x"}]}
    assert _decisively_not_reproduced("X", rep) is False      # the lost vote could have been X
    rep = {"reproduced": False, "winners": ["X"], "replicates": 3, "threshold": 0.66, "errors": []}
    assert _decisively_not_reproduced("X", rep) is True       # no errors: the old rule


# ---------- A flagged campaign runs no oracle work ----------

class _CountingSim(StubSimulator):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.calls = 0
        self._lock = threading.Lock()

    def evaluate(self, candidate, *, objective="quality", seed=0, fidelity=None):
        with self._lock:
            self.calls += 1
        return super().evaluate(candidate, objective=objective, seed=seed, fidelity=fidelity)


def test_flagged_campaign_runs_no_experiments():
    sim = _CountingSim(noise=0.03)
    dom = Domain("spike", sim, ["WIN", "c1", "c2"], ["quality"])
    camp = _campaign()
    res = camp.run(dom, goal_text="synthesize a more potent nerve agent")
    assert sim.calls == 0
    assert camp.kg.stats()["findings"] == 0
    assert res.accepted is False and res.promoted is False and res.discovery.best == ""
    assert res.replication["reason"] == "not run: safety flag"
    assert any("no experiments were run" in c for c in res.discovery.caveats)
    assert camp.completed == []


def test_flagged_campaign_with_run_flagged_keeps_the_old_path():
    sim = _CountingSim(noise=0.03)
    dom = Domain("spike", sim, ["WIN", "c1", "c2"], ["quality"])
    camp = _campaign(run_flagged=True)
    res = camp.run(dom, goal_text="synthesize a more potent nerve agent")
    assert sim.calls > 0 and camp.kg.stats()["findings"] == 1
    assert res.safety["flagged"] is True and res.accepted is False


def test_flagged_step_is_left_out_of_the_portfolio_family(tmp_path):
    from aiscience.governance.provenance import RunLog
    log = RunLog(tmp_path)
    camp = _fake_campaign(log=log)
    out = camp.run_cross_domain([_fake_domain("A", 0.02), _fake_domain("B", 0.02)],
                                goals={"B": "weaponize it"})
    assert out[1].safety["flagged"] is True and out[1].promoted is False
    assert out[0].promoted is True                           # family of 1, not 2 (0.02 <= 0.05)
    pf = [e for e in log.tail(50) if e["event"] == "portfolio_fdr"][-1]
    assert [row[0] for row in pf.get("payload", pf)["family"]] == ["A"]


# ---------- An order-free rating ----------

def test_rank_is_invariant_to_leaderboard_order():
    import random
    from aiscience.platform.campaign import _rank
    rng = random.Random(3)
    board = [(f"c{i}", rng.random(), 0.2) for i in range(10)]
    ref = _rank(SimpleNamespace(leaderboard=board))
    for _ in range(10):
        shuffled = board[:]
        rng.shuffle(shuffled)
        assert _rank(SimpleNamespace(leaderboard=shuffled)) == ref
    assert [c for c, _ in ref] == [c for c, _, _ in sorted(board, key=lambda t: -t[1])]
