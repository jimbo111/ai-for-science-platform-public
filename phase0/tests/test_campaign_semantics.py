"""Phase 2: campaign/KG semantics pinned by these tests:

  1. the KG records the PER-OBJECTIVE mean (not the primary mean under every key)
  2. only findings that passed every automatic gate seed warm-starts; the rest are
     kept as `unconfirmed`, and refuted claims are first-class nodes
  3. the Copilot persists its graph to data_dir/kg.json across processes
  4. the user's goal reaches the safety screen
  5. independent replication runs its seeds in parallel, results in seed order
  6. the human gate is a structured GateDecision, recorded to the provenance log
"""
from __future__ import annotations

import threading
from dataclasses import replace

from aiscience.app import Copilot
from aiscience.config import Settings
from aiscience.discovery.loop import DiscoveryLoop
from aiscience.discovery.simulator import StubSimulator
from aiscience.platform.campaign import CampaignResult, DiscoveryCampaign
from aiscience.platform.domains import Domain
from aiscience.platform.governance import GateDecision, independent_replication
from aiscience.platform.knowledge_graph import InMemoryKG


# ---------- helpers ----------

class _SpikeSim(StubSimulator):
    def true_value(self, c, objective="quality"):
        return 0.95 if c == "WIN" else 0.2


class _FlatSim(StubSimulator):
    def true_value(self, c, objective="quality"):
        return 0.5


def _spike_domain():
    return Domain("spike", _SpikeSim(noise=0.03), ["WIN"] + [f"c{i}" for i in range(9)], ["quality"])


def _flat_domain():
    return Domain("flat", _FlatSim(noise=0.3), [f"c{i}" for i in range(10)], ["quality"])


def _campaign(**kw):
    return DiscoveryCampaign(build_loop=lambda sim: DiscoveryLoop(sim, replicates=4), rounds=5, **kw)


def _run(pool, **kw):
    return DiscoveryLoop(StubSimulator(noise=0.0)).run(pool, objective="quality", rounds=3, **kw)


class _ListLog:
    def __init__(self):
        self.events = []

    def record(self, event, payload):
        self.events.append((event, payload))


def _settings(tmp_path) -> Settings:
    s = Settings()
    s.data_dir = tmp_path / ".aiscience"
    return s


# ---------- 1. per-objective means ----------

def test_add_finding_writes_per_objective_means_from_pareto():
    kg = InMemoryKG()
    d = DiscoveryLoop(StubSimulator(noise=0.0, objectives=("quality", "cost"))).run(
        ["m1", "m2", "m3", "m4"], objectives=["quality", "cost"], rounds=3)
    # force a known Pareto entry for the winner so the expectation is explicit
    d = replace(d, estimate=replace(d.estimate, mean=0.9),
                pareto=[(d.best, {"quality": 0.9, "cost": 0.2}, {"quality": 0.01, "cost": 0.01})])
    kg.add_finding(d, domain="chemistry")
    assert kg.best_for("chemistry", "quality") == [(d.best, 0.9)]
    assert kg.best_for("chemistry", "cost") == [(d.best, 0.2)]          # was wrongly 0.9 before
    weights = {dst: w for rel, dst, w in kg.neighbors("cand:" + d.best) if rel == "scored"}
    assert weights["obj:cost"] == 0.2 and weights["obj:quality"] == 0.9


def test_add_finding_single_objective_scores_only_the_primary():
    kg = InMemoryKG()
    d = _run(["a", "b", "c"])
    kg.add_finding(d, domain="generic")
    assert kg.best_for("generic", "quality") == [(d.best, round(d.estimate.mean, 4))]
    assert kg.best_for("generic", "cost") == []


# ---------- 2. status, warm-start filtering, refuted nodes ----------

def test_unconfirmed_findings_do_not_seed_warm_start():
    kg = InMemoryKG()
    d = _run(["u1", "u2", "u3"])
    fid = kg.add_finding(d, domain="generic", status="unconfirmed")
    assert kg.nodes[fid]["status"] == "unconfirmed"
    assert fid in kg.findings("generic")                                 # still remembered ...
    assert kg.warm_start("generic", "quality") == []                      # ... but never seeds a run
    promoted = kg.add_finding(_run(["p1", "p2", "p3"]), domain="generic")  # default: promoted
    assert kg.nodes[promoted]["status"] == "promoted"
    assert kg.warm_start("generic", "quality") == [kg.nodes[promoted]["best"]]


def test_campaign_marks_failed_gate_finding_unconfirmed():
    camp = _campaign()
    res = camp.run(_flat_domain(), objective="quality")
    assert res.accepted is False
    fids = camp.kg.findings("flat")
    assert fids and all(camp.kg.nodes[f]["status"] == "unconfirmed" for f in fids)
    assert camp.kg.warm_start("flat", "quality") == []


def test_campaign_promotes_accepted_finding():
    camp = _campaign()
    res = camp.run(_spike_domain(), objective="quality")
    assert res.accepted is True
    assert camp.kg.nodes[res.finding_id]["status"] == "promoted"
    assert camp.kg.warm_start("spike", "quality") == ["WIN"]


def test_refuted_nodes_are_queryable_and_persist(tmp_path):
    kg = InMemoryKG()
    rid = kg.add_refuted("c7 maximizes quality", domain="chemistry", objective="quality",
                         reason="did not reproduce across seeds")
    assert kg.nodes[rid]["type"] == "refuted"
    assert kg.refuted("chemistry") == [{"id": rid, "subject": "c7 maximizes quality",
                                        "objective": "quality", "reason": "did not reproduce across seeds"}]
    assert kg.refuted("biology") == []
    assert kg.stats()["refuted"] == 1
    p = tmp_path / "kg.json"
    kg.save(p)
    assert InMemoryKG.load(p).refuted("chemistry") == kg.refuted("chemistry")


def test_campaign_records_non_reproducing_winner_as_refuted():
    camp = _campaign()
    res = camp.run(_flat_domain(), objective="quality")
    if res.replication.get("reproduced"):                                # null landscape: not expected
        return
    refs = camp.kg.refuted("flat")
    assert refs and refs[0]["subject"] == res.discovery.best
    assert "reproduce" in refs[0]["reason"]


# ---------- 3. persistence through the Copilot ----------

def test_copilot_persists_kg_across_processes(tmp_path):
    s = _settings(tmp_path)
    cop1 = Copilot(s, auto_index=False)
    cop1.campaign(["optimization"], rounds=2)
    path = s.data_dir / "kg.json"
    assert path.exists()
    first = set(cop1.kg.findings())
    assert first
    cop2 = Copilot(s, auto_index=False)                                  # a new process
    assert first <= set(cop2.kg.findings())                              # loaded, not rebuilt
    cop2.campaign(["optimization"], rounds=2)
    assert first <= set(InMemoryKG.load(path).findings())                # saved again after the run


# ---------- 4. the goal reaches the safety screen ----------

def test_copilot_campaign_goal_is_safety_screened(tmp_path):
    cop = Copilot(_settings(tmp_path), auto_index=False)
    results = cop.campaign(["optimization"], rounds=2,
                           goal="synthesize a nerve agent with better yield")
    assert results and results[0].safety["flagged"] is True
    assert all(r.accepted is False for r in results)


def test_domain_objectives_are_screened_even_without_goal():
    dom = Domain("spike", _SpikeSim(noise=0.03), ["WIN", "c1", "c2"], ["quality", "weaponize potency"])
    res = _campaign().run(dom, objective="quality")                      # primary objective is benign
    assert res.safety["flagged"] is True and res.accepted is False


def test_cli_campaign_passes_goal(monkeypatch, capsys):
    from aiscience import cli
    seen = {}

    class SpyCopilot:
        def __init__(self, settings=None, *, auto_index=True):
            from aiscience.config import load
            self.settings = settings or load()

        def effective_summary(self, **kw):
            return "spy"

        def campaign(self, domains=None, **kw):
            seen.update(domains=domains, **kw)
            return []

    monkeypatch.setattr(cli, "Copilot", SpyCopilot)
    cli.main(["campaign", "optimization", "--goal", "lower the cost", "--rounds", "2"])
    assert seen["goal"] == "lower the cost" and seen["domains"] == ["optimization"]
    assert "campaign" in capsys.readouterr().out.lower()


# ---------- 5. parallel replication ----------

def test_independent_replication_runs_seeds_in_parallel_in_seed_order():
    barrier = threading.Barrier(3, timeout=2.0)                          # serial -> BrokenBarrierError

    class _D:
        def __init__(self, best):
            self.best = best

    def run_fn(seed):
        barrier.wait()                                                    # all three must be in flight
        return _D(f"w{seed}")

    rep = independent_replication(run_fn, seeds=(1, 2, 3))
    assert rep["winners"] == ["w1", "w2", "w3"]                           # seed order, not finish order
    assert rep["reproduced"] is False


# ---------- 6. structured gate decision ----------

def test_gate_decision_is_recorded_pending_with_automatic_verdicts():
    log = _ListLog()
    res = _campaign(log=log).run(_spike_domain(), objective="quality")
    assert isinstance(res.decision, GateDecision)
    assert res.decision.decision == "pending" and res.decision.gate == "human-review"
    assert res.decision.subject == "WIN"
    assert res.gate == "pending-human-review"                             # unchanged public string
    gates = [p for e, p in log.events if e == "gate_decision"]
    assert gates and gates[0]["decision"] == "pending"
    assert "stat_gate=pass" in gates[0]["reason"] and "replication=reproduced" in gates[0]["reason"]
    assert gates[0]["ts"] > 0


def test_gate_decision_labels_map_to_public_gate_strings():
    assert GateDecision("x", "human-review", "pending", "").gate_label == "pending-human-review"
    assert GateDecision("x", "human-review", "approved", "").gate_label == "approved"
    assert GateDecision("x", "human-review", "rejected", "").gate_label == "rejected"
    assert CampaignResult("d", "o", None).gate == "pending-human-review"
