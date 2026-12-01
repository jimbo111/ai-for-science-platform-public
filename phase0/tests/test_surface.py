"""aiscience.surface (shared API/CLI wording) and the simulator vocabulary it reads:
oracle `kind`, objective labels, the placeholder chemistry description, and chemistry
`canonical` spellings."""
from __future__ import annotations

import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

from aiscience import surface
from aiscience.discovery.simulator import StubSimulator
from aiscience.models.gateway import StubLLM
from aiscience.platform.domains import (OBJECTIVE_INFO, BenchmarkSimulator, Domain,
                                        PeptideSimulator, build_domains)


# ---------------- module hygiene ----------------
def test_surface_imports_no_heavy_modules():
    code = ("import sys; import aiscience.surface; "
            "bad = [m for m in ('fastapi', 'numpy', 'aiscience.knowledge.retrieval', 'httpx') "
            "if m in sys.modules]; print(','.join(bad))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == ""


# ---------------- writer_label ----------------
def test_writer_label_stub_and_none_are_extractive():
    assert surface.writer_label(StubLLM()) == "extractive-stub"
    assert surface.writer_label(None) == "extractive-stub"


def test_writer_label_names_the_model():
    pytest.importorskip("httpx")
    from aiscience.models.gateway import OpenAICompatLLM
    llm = OpenAICompatLLM("http://localhost:11434/v1", "qwen2.5:3b-instruct")
    assert surface.writer_label(llm) == "qwen2.5:3b-instruct"
    assert surface.writer_label(SimpleNamespace(name="openai", model="m1")) == "m1"
    assert surface.writer_label(SimpleNamespace(name="custom")) == "custom"


# ---------------- oracle_info ----------------
def test_oracle_kinds_on_keyless_simulators():
    assert surface.oracle_info(StubSimulator()) == {
        "name": "stub", "kind": "placeholder", "label": surface.ORACLE_LABELS["placeholder"]}
    assert "pseudo-random" in surface.oracle_info(StubSimulator())["label"]
    assert surface.oracle_info(BenchmarkSimulator())["kind"] == "benchmark"
    assert surface.oracle_info(BenchmarkSimulator())["label"] == "closed-form benchmark function"
    assert surface.oracle_info(PeptideSimulator())["kind"] == "heuristic"
    assert surface.oracle_info(PeptideSimulator())["label"] == "sequence heuristic"


def test_oracle_kinds_on_chemistry_simulators():
    pytest.importorskip("rdkit")
    from aiscience.discovery.oracles import ShapeScreenSimulator, VinaSimulator
    from aiscience.discovery.simulator import RDKitSimulator
    assert surface.oracle_info(RDKitSimulator()) == {
        "name": "rdkit", "kind": "cheminformatics", "label": "computed descriptors"}
    assert surface.oracle_info(ShapeScreenSimulator(conformers=1))["kind"] == "physics"
    assert surface.oracle_info(VinaSimulator())["label"] == "structure-based score"


def test_oracle_info_unknown_kind():
    assert surface.oracle_info(SimpleNamespace(name="x"))["kind"] == "unknown"
    assert surface.oracle_info(SimpleNamespace(name="x", kind="made-up"))["kind"] == "unknown"
    assert surface.oracle_info(object()) == {"name": "", "kind": "unknown",
                                             "label": surface.ORACLE_LABELS["unknown"]}


def test_placeholder_chemistry_description():
    doms = build_domains(None)
    assert doms["chemistry"].description == "placeholder chemistry: random scores from a hash of each SMILES"
    assert doms["optimization"].description == "continuous BO benchmark functions"


def test_real_chemistry_keeps_property_description():
    pytest.importorskip("rdkit")
    doms = build_domains(SimpleNamespace(sim="rdkit", sim_logp_target=2.5))
    assert doms["chemistry"].description == "molecular property optimization"


# ---------------- relevance ----------------
def test_relevance_method_and_weak_threshold():
    assert surface.relevance_method(StubLLM()) == "word-overlap"
    assert surface.relevance_method(SimpleNamespace(name="openai")) == "model"
    assert surface.weak_relevance(5.0, "word-overlap") is True
    assert surface.weak_relevance(6.99, "word-overlap") is True
    assert surface.weak_relevance(7.0, "word-overlap") is False
    assert surface.weak_relevance(10.0, "word-overlap") is False
    assert surface.weak_relevance(None, "word-overlap") is False
    assert surface.weak_relevance(2.0, "model") is False


def test_weak_relevance_matches_stub_score():
    # half of the question's content words in the passage -> stub score 5.0 -> weak
    llm = StubLLM()
    top = llm.score_relevance("protein folding pancakes syrup", "protein folding kinetics study")
    assert top == 5.0 and surface.weak_relevance(top, surface.relevance_method(llm))


# ---------------- run-log summaries ----------------
def test_summarise_known_events():
    assert surface.summarise_event({"event": "index", "ts": 1.0, "papers": 12, "chunks": 40,
                                    "config": {"llm": "stub"}}) == "papers=12, chunks=40"
    q = "why " * 40
    s = surface.summarise_event({"event": "ask", "question": q, "confidence": 1.0,
                                 "citations": ["a", "b"]})
    assert s.endswith("(grounding 1.00)") and len(s) < 120 and "…" in s
    s = surface.summarise_event({"event": "program", "goal": "find binders", "tested": 9,
                                 "promoted": 2, "stopped": "budget",
                                 "promoted_statements": ["x" * 500]})
    assert s == '"find binders": tested=9, promoted=2, stopped=budget'


def test_summarise_fallback_first_three_scalars():
    ev = {"ts": 5.0, "event": "gate_decision", "hid": "h1", "nested": {"a": 1}, "decision": "approve",
          "reviewer": "ann", "note": "fourth scalar"}
    assert surface.summarise_event(ev) == "hid=h1, decision=approve, reviewer=ann"
    # a review the summariser cannot read (no entry id, an unknown decision) falls back too
    ev["event"] = "review"
    assert surface.summarise_event(ev) == "hid=h1, decision=approve, reviewer=ann"


def test_summarise_review_design_and_round():
    review = {"ts": 1.0, "event": "review", "entry_id": "h:646b5ae0c115", "decision": "approved",
              "reviewer": "R. Tester", "note": "checked the controls"}
    assert surface.summarise_event(review) == "Approved h:646b5ae0c115 by R. Tester"
    review.update(decision="rejected", reviewer="")
    assert surface.summarise_event(review) == "Rejected h:646b5ae0c115"
    review.update(decision="maybe")
    assert surface.summarise_event(review).startswith("entry_id=h:646b5ae0c115")
    for kind in ("design", "preregister"):
        ev = {"event": kind, "hash": "preg:cf4ede28d87e8999", "plan": {"arms": [1]}, "seed0": 42}
        assert surface.summarise_event(ev) == "Pre-registered design preg:cf4ede28d87e8999"
    goal = "find a kinase inhibitor " * 10
    s = surface.summarise_event({"event": "program_round", "goal": goal, "round": 1, "proposed": 0,
                                 "tested": 3, "total": 5, "evaluations": 40})
    assert s.startswith('Round 2: 0 proposed, "find a kinase inhibitor') and s.endswith('…"')
    assert len(s) < 110
    assert surface.summarise_event({"event": "program_round", "round": 0, "proposed": 4}) == "Round 1: 4 proposed"
    assert surface.summarise_event({"event": "hypothesize", "goal": "g", "n": 1}) == '"g" (1 hypothesis)'


def test_summaries_of_real_runlog_have_no_payload_reprs(tmp_path):
    from aiscience.governance.provenance import RunLog
    log = RunLog(tmp_path)
    log.record("index", {"papers": 3, "chunks": 9, "config": {"x": 1}})
    log.record("ask", {"question": "what is QED?", "confidence": 0.5, "citations": ["k1"]})
    log.record("gate_decision", {"domain": "chemistry", "objective": "quality",
                                 "subject": "s", "extra": [1, 2]})
    for e in log.tail(10):
        s = surface.summarise_event(e)
        assert s and "{" not in s and "[" not in s and "\n" not in s
        assert surface.event_time(e)[:4].isdigit()
    json.dumps([surface.summarise_event(e) for e in log.tail(10)])


def test_summarise_tolerates_malformed():
    assert surface.summarise_event({"event": "ask", "confidence": "high"}) == '""'
    assert surface.summarise_event({"event": "index"}) == ""
    assert surface.event_time({"ts": "nope"}) == ""
    # an unhashable 'event' value must not raise (it cannot key the summariser table)
    s = surface.summarise_event({"event": ["x"], "hid": "h1"})
    assert isinstance(s, str) and s == "hid=h1"
    s = surface.summarise_event({"event": {"a": 1}, "n": 2})
    assert isinstance(s, str) and s == "n=2"
    # a missing field is left out, never printed as 'None'
    s = surface.summarise_event({"event": "hypothesize", "goal": "g"})
    assert "None" not in s and s == '"g"'
    s = surface.summarise_event({"event": "ask", "question": None, "confidence": 0.5})
    assert "None" not in s and s == '"" (grounding 0.50)'
    assert surface.summarise_event({"event": "hypothesize", "goal": "g",
                                    "hypotheses": [1, 2]}) == '"g" (2 hypotheses)'


# ---------------- objective labels ----------------
def test_every_builtin_objective_has_a_label():
    for d in build_domains(None).values():
        for o in d.objectives:
            info = d.objective_info(o)
            assert info["label"] != o and info["higher_is_better"] is True and info["scale"] == "0-1"


def test_objective_labels_match_formulas():
    doms = build_domains(None)
    opt = doms["optimization"]
    info = opt.objective_info("ackley")
    assert "1/(1+f)" in info["label"] and info["higher_is_better"] is True
    # the minimum of each benchmark function (origin) scores 1.0: higher = closer to the minimum
    for o in ("ackley", "rastrigin", "sphere"):
        assert opt.simulator.true_value("0,0,0,0", o) == pytest.approx(1.0)
        assert opt.simulator.true_value("1,1,1,1", o) < 1.0
    pep = doms["biology"].simulator
    assert pep.true_value("KKAAAAAAAA", "charge") == pytest.approx(1.0)      # net +2
    assert pep.true_value("KAAAAAAAAA", "charge") == pytest.approx(0.5)      # 1/(1+|1-2|)
    assert pep.true_value("IIIIIVIIII", "hydrophobicity") > 0.95              # KD max 4.5 -> ~1
    assert "+2" in doms["biology"].objective_info("charge")["label"]
    assert "hash" in doms["chemistry"].objective_info("quality")["label"]


def test_objective_info_unknown_name():
    d = Domain("x", StubSimulator())
    assert d.objective_info("toxicity") == {"label": "toxicity", "higher_is_better": True,
                                            "scale": "0-1"}
    d2 = Domain("y", SimpleNamespace())
    assert d2.objective_info("toxicity")["scale"] is None
    info = d.objective_info("ackley")
    info["label"] = "changed"
    assert OBJECTIVE_INFO["ackley"]["label"] != "changed"


# ---------------- chemistry canonical spellings (carry-over) ----------------
ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
ASPIRIN_2 = "OC(=O)c1ccccc1OC(C)=O"


def test_rdkit_canonical_merges_spellings_in_the_loop():
    pytest.importorskip("rdkit")
    from aiscience.discovery.loop import DiscoveryLoop
    from aiscience.discovery.simulator import RDKitSimulator
    sim = RDKitSimulator()
    assert sim.canonical(ASPIRIN) == sim.canonical(ASPIRIN_2)
    assert sim.canonical("not a smiles((") == "not a smiles(("
    assert sim.canonical("") == ""
    assert sim.evaluate(ASPIRIN, objective="qed", seed=3) == sim.evaluate(ASPIRIN_2, objective="qed", seed=3)
    r = DiscoveryLoop(sim).run([ASPIRIN, ASPIRIN_2, "CCO", "c1ccccc1"], objective="qed", rounds=3)
    assert r.pool_size == 3
    names = [row[0] for row in r.leaderboard]
    assert len({sim.canonical(n) for n in names}) == len(names)      # never its own runner-up
    assert any("spelling variants" in c for c in r.caveats)


def test_shape_and_vina_canonical():
    pytest.importorskip("rdkit")
    from aiscience.discovery.oracles import ShapeScreenSimulator, VinaSimulator
    shape = ShapeScreenSimulator(conformers=1)
    assert shape.canonical(ASPIRIN) == shape.canonical(ASPIRIN_2)
    assert shape.evaluate(ASPIRIN, seed=2) == shape.evaluate(ASPIRIN_2, seed=2)
    assert VinaSimulator().canonical(ASPIRIN_2) == shape.canonical(ASPIRIN)


def test_vina_docks_and_draws_noise_on_the_canonical_spelling(monkeypatch):
    pytest.importorskip("rdkit")
    from aiscience.discovery.oracles import VinaSimulator
    sim = VinaSimulator(receptor="r.pdbqt", center=(1.0, 2.0, 3.0), noise=0.05)
    seen = []

    def fake_affinity(smiles, seed=1):
        seen.append(smiles)
        return -7.0

    monkeypatch.setattr(sim, "_affinity", fake_affinity)      # no vina binary needed
    a = sim.evaluate(ASPIRIN, seed=4)
    b = sim.evaluate(ASPIRIN_2, seed=4)
    assert seen[0] == seen[1] == sim.canonical(ASPIRIN)
    assert a == b                                              # same dock AND same noise draw
    assert sim.true_value(ASPIRIN) == sim.true_value(ASPIRIN_2)
    assert seen[2] == seen[3] == sim.canonical(ASPIRIN)
