"""Phase 2 — knowledge graph + compounding feedback."""
from __future__ import annotations

from aiscience.discovery.loop import DiscoveryLoop
from aiscience.discovery.simulator import StubSimulator
from aiscience.platform.knowledge_graph import InMemoryKG


def _run(pool, **kw):
    return DiscoveryLoop(StubSimulator(noise=0.0)).run(pool, objective="quality", rounds=3, **kw)


def test_unvalidated_finding_records_node_but_not_warm_start():
    # An unvalidated (gate-failed) finding is remembered as a node, but must NOT
    # seed warm-start — the compounding loop only builds on accepted survivors.
    kg = InMemoryKG()
    d = _run([f"c{i}" for i in range(6)])
    kg.add_finding(d, domain="chemistry", validated=False)
    assert kg.stats()["findings"] == 1                     # node recorded (audit/memory)
    assert kg.warm_start("chemistry", "quality") == []     # but does NOT seed future runs
    kg.add_finding(d, domain="chemistry", validated=True)
    assert d.best in kg.warm_start("chemistry", "quality")  # an accepted finding does


def test_multi_objective_finding_stores_per_objective_scores():
    # A multi-objective finding must store EACH objective's mean, not the primary
    # objective's mean under every objective key.
    kg = InMemoryKG()
    d = DiscoveryLoop(StubSimulator(noise=0.0, objectives=("o1", "o2"))).run(
        [f"c{i}" for i in range(8)], objectives=["o1", "o2"], rounds=3, early_stop=False)
    kg.add_finding(d, domain="chemistry")
    s1 = dict(kg.best_for("chemistry", "o1"))
    s2 = dict(kg.best_for("chemistry", "o2"))
    # the stored scores must match the discovery's per-objective belief means for `best`
    assert s1.get(d.best) == d.best_means["o1"]
    assert s2.get(d.best) == d.best_means["o2"]
    if d.best_means["o1"] != d.best_means["o2"]:           # when the objectives genuinely differ...
        assert s1.get(d.best) != s2.get(d.best)            # ...the stored scores differ too (not duplicated)


def test_add_finding_builds_graph():
    kg = InMemoryKG()
    d = _run([f"c{i}" for i in range(6)])
    fid = kg.add_finding(d, domain="chemistry", papers=["2606.22376"])
    assert fid.startswith("finding:")
    s = kg.stats()
    assert s["findings"] == 1 and s["candidates"] >= 1 and s["nodes"] > 3
    rels = {r for r, _, _ in kg.neighbors(fid)}
    assert {"in_domain", "winner", "optimizes", "grounded_in"} <= rels


def test_compounding_warm_start_carries_knowledge_forward():
    sim = StubSimulator(noise=0.0)
    kg = InMemoryKG()
    pool1 = [f"a{i}" for i in range(10)]
    d1 = DiscoveryLoop(sim).run(pool1, objective="quality", rounds=3)
    kg.add_finding(d1, domain="generic")
    assert d1.best in kg.warm_start("generic", "quality")          # the winner is remembered
    # second campaign: a fresh pool, warm-started from the KG's best-known
    seeded = kg.warm_start("generic", "quality") + [f"b{i}" for i in range(8)]
    d2 = DiscoveryLoop(sim).run(seeded, objective="quality", rounds=3)
    # knowledge compounds: the new run is at least as good as the prior best
    assert sim.true_value(d2.best, "quality") >= sim.true_value(d1.best, "quality") - 1e-9


def test_cross_domain_query():
    kg = InMemoryKG()
    kg.add_finding(_run(["x1", "x2", "x3"]), domain="chemistry")
    kg.add_finding(_run(["y1", "y2", "y3"]), domain="biology")
    cross = kg.cross_domain_candidates("quality")
    assert set(cross) == {"chemistry", "biology"}                  # same objective, two domains
    assert kg.stats()["domains"] == 2


def test_kg_save_load_roundtrip(tmp_path):
    kg = InMemoryKG()
    kg.add_finding(_run(["m1", "m2", "m3", "m4"]), domain="optimization")
    p = tmp_path / "kg.json"
    kg.save(p)
    kg2 = InMemoryKG.load(p)
    assert kg2.stats() == kg.stats()
    assert kg2.warm_start("optimization", "quality") == kg.warm_start("optimization", "quality")


def test_add_claim_scores_warm_start_by_arm_mean_not_effect():
    from aiscience.platform.knowledge_graph import InMemoryKG
    kg = InMemoryKG()
    kg.add_claim(statement="A > B on q in d", domain="d", objective="q", arms=["A"], effect=0.06, p=1e-4,
                 status="promoted", arm_mean=0.82)
    kg.add_claim(statement="C > D on q in d", domain="d", objective="q", arms=["C"], effect=0.50, p=1e-4,
                 status="promoted")                            # no mean -> linked, not scored
    kg.add_claim(statement="E > F on q in d", domain="d", objective="q", arms=["E"], effect=0.9, p=0.5,
                 status="refuted", arm_mean=0.99)              # refuted never seeds
    assert kg.best_for("d", "q") == [("A", 0.82)]
    assert kg.warm_start("d", "q") == ["A"]
    assert any(r["subject"] == "E > F on q in d" for r in kg.refuted("d"))


def test_kg_roundtrips_a_domain_or_objective_containing_the_delimiter(tmp_path):
    # Scores were persisted under a 'domain||objective' string key and
    # split on '||', so a name containing '||' made load() raise (the durable graph was already
    # written -> a permanent round-trip failure). Keys must survive an odd name.
    kg = InMemoryKG()
    d = DiscoveryLoop(StubSimulator(noise=0.0, objectives=("a||b",))).run(
        ["m1", "m2", "m3"], objective="a||b", rounds=2, early_stop=False)
    kg.add_finding(d, domain="chem||lab")
    p = tmp_path / "kg.json"
    kg.save(p)
    kg2 = InMemoryKG.load(p)                                    # must not raise
    assert kg2.warm_start("chem||lab", "a||b") == kg.warm_start("chem||lab", "a||b")


def _disc(best, mean=0.9, prereg="preg:abc"):
    from aiscience.discovery.loop import Discovery
    from aiscience.reasoning.belief import Estimate
    return Discovery(objective="quality", best=best, estimate=Estimate(mean, 0.05, 3), confident=True,
                     rounds=1, evaluations=3, leaderboard=[], next_experiment=None,
                     best_means={"quality": mean}, preregistration=prereg)


def test_fid_hash_is_delimiter_safe():
    # fid flattened fields with a literal '|', so domain='a|b'/best='c' and
    # domain='a'/best='b|c' both hashed 'a|b|c|...' -> distinct findings collapsed onto ONE node.
    kg = InMemoryKG()
    kg.add_finding(_disc("c"), domain="a|b")
    kg.add_finding(_disc("b|c"), domain="a")
    assert kg.stats()["findings"] == 2                        # two distinct findings, two nodes


def test_scored_edge_is_single_valued_on_reingest():
    # Re-ingesting the SAME finding (same prereg) with a refreshed mean left a stale+fresh
    # scored edge pair (0.5 and 0.8), diverging the edge log from _scores. It must be single-valued.
    kg = InMemoryKG()
    kg.add_finding(_disc("c1", mean=0.5, prereg="preg:x"), domain="chem")
    kg.add_finding(_disc("c1", mean=0.8, prereg="preg:x"), domain="chem")   # same fid, new mean
    scored = [(s, dst, w) for s, r, dst, w in kg.edges if r == "scored"]
    assert len(scored) == 1 and scored[0][2] == 0.8           # one edge, refreshed weight


def test_scored_edge_o1_replace_keeps_all_indexes_consistent(tmp_path):
    # The weight-replace path is an O(1) in-place swap via _edge_pos, not a rebuild of the edges
    # list and _edge_set (O(E) per refreshed mean, O(F^2) over a run under a stochastic oracle). Lock in that the swap keeps every index
    # structure byte-consistent with a from-scratch rebuild across many drifting-mean refreshes, and
    # survives a save/load round-trip.
    kg = InMemoryKG()
    for i in range(50):
        kg.add_finding(_disc("WIN", mean=round(0.30 + 0.01 * i, 4), prereg="preg:x"), domain="chem")
    scored = [(s, dst, w) for s, r, dst, w in kg.edges if r == "scored"]
    assert len(scored) == 1 and scored[0][2] == 0.79            # single edge, last refreshed weight
    # the incrementally-maintained indexes match a full rebuild (the invariant the old code guaranteed
    # by literally rebuilding them)
    assert kg._edge_set == set(kg.edges)
    assert kg._triples == {e[:3]: e[3] for e in kg.edges}
    assert all(kg.edges[kg._edge_pos[e[:3]]][:3] == e[:3] for e in kg.edges)
    assert kg._scores[("chem", "quality")]["WIN"] == 0.79
    p = tmp_path / "kg.json"
    kg.save(p)
    kg2 = InMemoryKG.load(p)
    assert kg2._edge_pos == {e[:3]: i for i, e in enumerate(kg2.edges)}
    kg2.add_finding(_disc("WIN", mean=0.95, prereg="preg:x"), domain="chem")   # replace after resume
    assert [(s, dst, w) for s, r, dst, w in kg2.edges if r == "scored"] == [("cand:WIN", "obj:quality", 0.95)]


def test_kg_re_adding_an_identical_finding_does_not_duplicate_edges():
    # Node ids are content-addressed (setdefault) but _edge appended
    # unconditionally, so re-ingesting an identical finding doubled every edge, polluting
    # neighbors()/stats()['edges']/cross_domain_candidates on any replay.
    kg = InMemoryKG()
    d = _run([f"c{i}" for i in range(5)])
    kg.add_finding(d, domain="chemistry")
    e1 = kg.stats()["edges"]
    kg.add_finding(d, domain="chemistry")                       # identical re-add
    assert kg.stats()["edges"] == e1                            # no duplicated edges
    fid = kg.findings("chemistry")[0]
    rels = kg.neighbors(fid)
    assert len(rels) == len(set(rels))                          # each edge present once


# ---------- Warm-start scores derived from the current promoted sources ----------

def test_relabelled_unconfirmed_finding_stops_seeding_warm_start():
    # A promoted finding re-ingested as 'unconfirmed' must lose its warm-start score.
    kg = InMemoryKG()
    kg.add_finding(_disc("A", mean=0.7), domain="chem")
    assert kg.warm_start("chem", "quality") == ["A"]
    kg.add_finding(_disc("A", mean=0.7), domain="chem", status="unconfirmed")   # same finding id
    kg.add_refuted("A", domain="chem", objective="quality", reason="did not reproduce")
    assert kg.findings(status="promoted") == []
    assert kg.warm_start("chem", "quality") == []
    assert kg.best_for("chem", "quality") == []


def test_claim_promoted_then_refuted_is_no_longer_scored():
    kg = InMemoryKG()
    kw = dict(statement="A > B on q in d", domain="d", objective="q", arms=["A"], effect=0.1, p=1e-4)
    kg.add_claim(status="promoted", arm_mean=0.8, **kw)
    assert kg.best_for("d", "q") == [("A", 0.8)]
    kg.add_claim(status="refuted", arm_mean=0.8, **kw)
    assert kg.best_for("d", "q") == []
    assert kg.warm_start("d", "q") == []


def test_add_claim_rejects_unknown_status():
    import pytest
    kg = InMemoryKG()
    for bad in ("Promoted", "bogus", "unconfirmed"):
        with pytest.raises(ValueError):
            kg.add_claim(statement="s", domain="d", objective="q", arms=["A"], effect=0.1, p=0.01,
                         status=bad, arm_mean=0.5)
    assert kg.stats()["claims"] == 0


def test_nan_arm_mean_does_not_pin_the_cell_or_leak_into_json():
    import json
    kg = InMemoryKG()
    kg.add_claim(statement="s1", domain="d", objective="q", arms=["B"], effect=float("nan"), p=0.01,
                 status="promoted", arm_mean=float("nan"))
    kg.add_claim(statement="s2", domain="d", objective="q", arms=["B"], effect=0.1, p=0.01,
                 status="promoted", arm_mean=0.9)
    assert kg.best_for("d", "q") == [("B", 0.9)]
    assert "NaN" not in json.dumps(kg.to_dict())


def test_warm_start_score_is_the_mean_of_promoted_sources_not_the_max():
    # K3: keeping the maximum of noisy means ranked candidates by their luckiest draw.
    kg = InMemoryKG()
    kg.add_finding(_disc("A", mean=0.4, prereg="preg:1"), domain="chem")
    kg.add_finding(_disc("A", mean=0.8, prereg="preg:2"), domain="chem")
    assert kg.best_for("chem", "quality") == [("A", 0.6)]


def test_scores_survive_save_load_and_are_recomputed_from_nodes(tmp_path):
    kg = InMemoryKG()
    kg.add_finding(_disc("A", mean=0.4, prereg="preg:1"), domain="chem")
    kg.add_finding(_disc("A", mean=0.8, prereg="preg:2"), domain="chem")
    kg.add_finding(_disc("B", mean=0.5, prereg="preg:3"), domain="chem")
    kg.add_claim(statement="C > A", domain="chem", objective="quality", arms=["C"], effect=0.2, p=1e-3,
                 status="promoted", arm_mean=0.55)
    p = tmp_path / "kg.json"
    kg.save(p)
    kg2 = InMemoryKG.load(p)
    assert kg2._scores == kg._scores
    assert kg2.best_for("chem", "quality") == kg.best_for("chem", "quality")
    # a source retracted after the reload still updates the rebuilt cell
    kg2.add_finding(_disc("A", mean=0.8, prereg="preg:2"), domain="chem", status="unconfirmed")
    assert dict(kg2.best_for("chem", "quality"))["A"] == 0.4


def test_load_recomputes_stale_cells_but_keeps_orphan_legacy_scores():
    kg = InMemoryKG()
    fid = kg.add_finding(_disc("A", mean=0.7), domain="chem", status="unconfirmed")
    data = kg.to_dict()
    # an old file written by the max-keeping code: a stale cell for an unconfirmed finding, and an
    # orphan cell no node explains (kept as a legacy source rather than silently lost)
    data["scores"] = [["chem", "quality", {"A": 0.7, "Z": 0.3}]]
    kg2 = InMemoryKG().load_dict(data)
    assert kg2.best_for("chem", "quality") == [("Z", 0.3)]
    assert kg2.nodes[fid]["status"] == "unconfirmed"


def test_load_keeps_stored_cells_of_a_node_without_a_status():
    # a node with no (or an unknown) status reproduces nothing, so its stored cells are kept
    # under the legacy source; a node labelled "unconfirmed" still has its stale cell dropped
    data = {"nodes": {"finding:old": {"type": "finding", "domain": "chem", "best": "X",
                                      "objectives": ["qed", "cost"], "mean": 0.8}},
            "edges": [],
            "scores": [["chem", "qed", {"X": 0.8}], ["chem", "cost", {"X": 0.8}]]}
    kg = InMemoryKG().load_dict(data)
    assert kg.best_for("chem", "qed") == [("X", 0.8)]
    assert kg.best_for("chem", "cost") == [("X", 0.8)]
    data["nodes"]["finding:old"]["status"] = "bogus"
    assert InMemoryKG().load_dict(data).best_for("chem", "qed") == [("X", 0.8)]
    data["nodes"]["finding:old"]["status"] = "unconfirmed"
    kg = InMemoryKG().load_dict(data)
    assert kg.best_for("chem", "qed") == []
    assert kg.best_for("chem", "cost") == [("X", 0.8)]   # means-less node mentions only objectives[0]


def test_load_keeps_stored_cells_of_a_claim_without_a_status():
    data = {"nodes": {"claim:old": {"type": "claim", "domain": "d", "objective": "q", "arms": ["A"],
                                    "arm_mean": 0.9}},
            "edges": [], "scores": [["d", "q", {"A": 0.5}]]}
    assert InMemoryKG().load_dict(data).best_for("d", "q") == [("A", 0.5)]
    data["nodes"]["claim:old"]["status"] = "promoted"
    assert InMemoryKG().load_dict(data).best_for("d", "q") == [("A", 0.9)]


def test_add_claim_scores_each_arm_from_arm_means():
    kg = InMemoryKG()
    cid = kg.add_claim(statement="A,B > C", domain="d", objective="q", arms=["A", "B"], effect=0.2,
                       p=1e-3, status="promoted", arm_mean=0.9, arm_means={"A": 0.8, "B": 0.3},
                       holdout_p=2e-3)
    assert dict(kg.best_for("d", "q")) == {"A": 0.8, "B": 0.3}
    node = kg.nodes[cid]
    assert node["arm_means"] == {"A": 0.8, "B": 0.3} and node["holdout_p"] == 2e-3
    assert node["arm_mean"] == 0.9 and node["p"] == 1e-3          # existing keys kept
    # an arm missing from arm_means falls back to arm_mean
    kg.add_claim(statement="E,F > G", domain="d", objective="q", arms=["E", "F"], effect=0.2, p=1e-3,
                 status="promoted", arm_mean=0.6, arm_means={"E": 0.7})
    assert dict(kg.best_for("d", "q", k=10))["F"] == 0.6


# ---------- Atomic save, clear load errors, thread safety ----------

def test_failed_save_leaves_the_previous_file_loadable(tmp_path):
    import pytest
    kg = InMemoryKG()
    kg.add_finding(_disc("A", mean=0.7), domain="chem")
    p = tmp_path / "kg.json"
    kg.save(p)
    kg.to_dict = lambda: {"nodes": {1, 2}}                         # not JSON-serialisable
    with pytest.raises(TypeError):
        kg.save(p)
    assert InMemoryKG.load(p).warm_start("chem", "quality") == ["A"]
    assert sorted(x.name for x in tmp_path.iterdir()) == ["kg.json"]   # no temp file left behind


def test_save_failing_mid_write_keeps_old_file_and_no_temp(tmp_path, monkeypatch):
    import os
    import pytest
    kg = InMemoryKG()
    kg.add_finding(_disc("A", mean=0.7), domain="chem")
    p = tmp_path / "kg.json"
    kg.save(p)
    kg.add_finding(_disc("B", mean=0.9), domain="chem")

    def boom(fd):
        raise OSError("disk full")
    monkeypatch.setattr(os, "fsync", boom)
    with pytest.raises(OSError):
        kg.save(p)
    assert InMemoryKG.load(p).warm_start("chem", "quality") == ["A"]
    assert sorted(x.name for x in tmp_path.iterdir()) == ["kg.json"]


def test_save_keeps_the_existing_file_mode(tmp_path):
    import os
    import stat
    kg = InMemoryKG()
    kg.add_finding(_disc("A", mean=0.7), domain="chem")
    p = tmp_path / "kg.json"
    p.write_text("{}")
    os.chmod(p, 0o644)
    kg.save(p)
    assert stat.S_IMODE(os.stat(p).st_mode) == 0o644
    os.chmod(p, 0o640)
    kg.save(p)
    assert stat.S_IMODE(os.stat(p).st_mode) == 0o640


def test_fresh_save_uses_the_umask_not_0600(tmp_path):
    import os
    import stat
    kg = InMemoryKG()
    kg.add_finding(_disc("A", mean=0.7), domain="chem")
    old = os.umask(0o022)
    try:
        kg.save(tmp_path / "kg.json")
        assert os.umask(0o022) == 0o022                    # save left the umask as it was
    finally:
        os.umask(old)
    assert stat.S_IMODE(os.stat(tmp_path / "kg.json").st_mode) == 0o644


def test_load_of_a_truncated_file_raises_value_error_naming_the_path(tmp_path):
    import pytest
    kg = InMemoryKG()
    kg.add_finding(_disc("A", mean=0.7), domain="chem")
    p = tmp_path / "kg.json"
    kg.save(p)
    p.write_text(p.read_text()[:100])
    with pytest.raises(ValueError, match="kg.json"):
        InMemoryKG.load(p)


def test_load_dict_names_the_first_bad_record():
    import pytest
    with pytest.raises(ValueError, match="edge 0"):
        InMemoryKG().load_dict({"nodes": {}, "edges": [["a", "rel", "b"]]})
    with pytest.raises(ValueError, match="node 'x'"):
        InMemoryKG().load_dict({"nodes": {"x": {"domain": "d"}}, "edges": []})
    with pytest.raises(ValueError, match="score row 0"):
        InMemoryKG().load_dict({"nodes": {}, "edges": [], "scores": [["d", "o"]]})


def test_saves_succeed_while_another_thread_adds_findings(tmp_path):
    # json.dump over live dicts raised 'dictionary changed size during iteration' and left a
    # truncated file; save() must snapshot first.
    import threading
    kg = InMemoryKG()
    p = tmp_path / "kg.json"
    stop = threading.Event()

    def writer():
        i = 0
        while not stop.is_set():
            kg.add_finding(_disc(f"c{i}", mean=0.5, prereg=f"preg:{i}"), domain="chem")
            i += 1
    t = threading.Thread(target=writer)
    t.start()
    try:
        for _ in range(5):
            kg.save(p)
    finally:
        stop.set()
        t.join()
    saved = InMemoryKG.load(p).stats()["findings"]
    assert 1 <= saved <= kg.stats()["findings"]


# ---------- A node is published with all its attributes ----------

def test_new_nodes_are_inserted_complete():
    seen = []

    class Recorder(dict):
        def __setitem__(self, k, v):
            seen.append((k, dict(v)))
            super().__setitem__(k, v)

        def setdefault(self, k, v=None):
            seen.append((k, dict(v)))
            return super().setdefault(k, v)

    kg = InMemoryKG()
    kg.nodes = Recorder()
    kg.add_refuted("c7", domain="chem", objective="quality", reason="did not reproduce")
    refuted = [v for _, v in seen if v.get("type") == "refuted"]
    assert refuted
    for v in refuted:
        assert {"subject", "objective", "reason", "domain"} <= set(v)


# ---------- Snapshot for the /kg route ----------

def test_snapshot_of_an_empty_graph():
    s = InMemoryKG().snapshot()
    assert s["findings"] == [] and s["refuted"] == []
    assert s["stats"]["claims"] == 0 and s["stats"]["nodes"] == 0


def test_snapshot_rows():
    kg = InMemoryKG()
    for i, m in enumerate([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]):
        kg.add_finding(_disc(f"c{i}", mean=m, prereg=f"preg:{i}"), domain="chem")
    kg.add_claim(statement="X > Y", domain="bio", objective="q", arms=["X"], effect=0.1, p=1e-3,
                 status="refuted", arm_mean=0.4)
    s = kg.snapshot()
    assert s["stats"]["claims"] == 1 and s["stats"]["findings"] == 6
    assert s["findings"][0] == {"domain": "chem", "objective": "quality",
                                "best": [["c5", 0.6], ["c4", 0.5], ["c3", 0.4], ["c2", 0.3], ["c1", 0.2]]}
    assert [r["domain"] for r in s["findings"]] == ["chem"]
    assert s["refuted"] == [{"domain": "bio", "subject": "X > Y", "objective": "q",
                             "reason": "failed held-out replication"}]
    assert len(kg.snapshot(k=2)["findings"][0]["best"]) == 2


def test_claim_rewrite_without_arm_means_scores_the_same_after_reload():
    kg = InMemoryKG()
    kw = dict(statement="A > B", domain="d", objective="q", arms=["A"], effect=0.1, p=1e-3, status="promoted")
    kg.add_claim(arm_mean=0.5, arm_means={"A": 0.8}, **kw)
    kg.add_claim(arm_mean=0.5, **kw)                                # re-written without per-arm means
    assert kg.best_for("d", "q") == [("A", 0.5)]
    assert InMemoryKG().load_dict(kg.to_dict()).best_for("d", "q") == [("A", 0.5)]


def test_load_dict_rejects_bad_payload_without_touching_the_graph():
    import pytest
    kg = InMemoryKG()
    kg.add_finding(_disc("A", mean=0.7), domain="chem")
    before = kg.to_dict()
    with pytest.raises(ValueError):
        kg.load_dict({"nodes": {"x": {"type": "domain"}}, "edges": [["a", "b"]]})
    assert kg.to_dict() == before


def test_load_dict_with_an_unindexable_node_restores_the_graph():
    import pytest
    kg = InMemoryKG()
    kg.add_finding(_disc("A", mean=0.7), domain="chem")
    before = kg.to_dict()
    bad = {"nodes": {"f": {"type": "finding", "domain": "d", "best": ["x"], "status": "promoted",
                           "means": {"q": 0.5}}}, "edges": []}
    with pytest.raises(ValueError):
        kg.load_dict(bad)
    assert kg.to_dict() == before and kg.warm_start("chem", "quality") == ["A"]


def test_reload_keeps_tie_order():
    kg = InMemoryKG()
    for c in ["Z", "A", "M"]:
        kg.add_finding(_disc(c, mean=0.5, prereg="preg:" + c), domain="chem")
    assert InMemoryKG().load_dict(kg.to_dict()).warm_start("chem", "quality") == kg.warm_start("chem", "quality")
