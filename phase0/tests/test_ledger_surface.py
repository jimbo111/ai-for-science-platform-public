"""What the ledger and the research program tell a reader: the oracle that ran each test, the
FDR family behind the p-values, lessons worded for readers vs proposers, and caveats without
internal document references."""
import json

import pytest

from aiscience.discovery.claims import DomainHypothesisGenerator
from aiscience.discovery.loop import DiscoveryLoop
from aiscience.discovery.simulator import StubSimulator
from aiscience.platform.domains import Domain
from aiscience.platform.program import Budget, LiteratureProposer, ResearchProgram
from aiscience.reasoning.ledger import HypothesisLedger, LedgerError
from aiscience.types import Hypothesis


def _domain(noise=0.05, n=8):
    sim = StubSimulator(noise=noise, landscape="structured")
    return Domain("chemistry", sim, [f"C{i}" for i in range(n)], list(sim.objectives()), "stub")


def _run(tmp_path, generators=None, rounds=1):
    dom = _domain()
    prog = ResearchProgram({"chemistry": dom}, generators=generators or [DomainHypothesisGenerator(dom)],
                           q=0.1, replicates=4, k_per_round=6, budget=Budget(evaluations=2000),
                           data_dir=tmp_path)
    return prog, prog.run("find the best stub candidate on quality", rounds=rounds)


# ---- The oracle name per entry --------------------------------------------------------

def test_record_test_stores_the_oracle_and_it_round_trips(tmp_path):
    led = HypothesisLedger()
    h = led.add("h")
    assert h.oracle == ""
    led.record_test(h.id, p=0.01, effect=0.2, n=4, design_hash="preg:x", oracle="stub")
    assert h.oracle == "stub"
    path = tmp_path / "ledger.json"
    led.save(path)
    assert json.loads(path.read_text())["entries"][0]["oracle"] == "stub"
    assert HypothesisLedger.load(path).get(h.id).oracle == "stub"


def test_record_test_rejects_a_non_string_oracle_and_leaves_the_entry():
    led = HypothesisLedger()
    h = led.add("h")
    with pytest.raises(ValueError):
        led.record_test(h.id, p=0.01, effect=0.2, n=4, design_hash="preg:x", oracle=3)
    assert h.p is None and h.status == "proposed"


def test_old_ledger_loads_and_resaves_with_only_the_oracle_key_added(tmp_path):
    led = HypothesisLedger()
    a = led.add("A > B on qed", claim={"kind": "superiority", "domain": "chemistry", "objective": "qed",
                                        "arms": ["A"], "controls": ["B"]})
    led.add("free text")
    led.record_test(a.id, p=0.02, effect=0.1, n=4, design_hash="preg:a")
    old = tmp_path / "old.json"
    led.save(old)
    data = json.loads(old.read_text())
    for d in data["entries"]:
        del d["oracle"]                                  # a file written before the field existed
    old.write_text(json.dumps(data))
    loaded = HypothesisLedger.load(old)
    assert all(e.oracle == "" for e in loaded.entries.values())
    new = tmp_path / "new.json"
    loaded.save(new)
    resaved = json.loads(new.read_text())
    assert [d["id"] for d in resaved["entries"]] == [d["id"] for d in data["entries"]]
    for before, after in zip(data["entries"], resaved["entries"]):
        assert set(after) - set(before) == {"oracle"} and after["oracle"] == ""
        assert {k: v for k, v in after.items() if k != "oracle"} == before


def test_non_string_oracle_in_a_file_is_a_ledger_error(tmp_path):
    led = HypothesisLedger()
    led.add("h")
    path = tmp_path / "l.json"
    led.save(path)
    data = json.loads(path.read_text())
    data["entries"][0]["oracle"] = 5
    path.write_text(json.dumps(data))
    with pytest.raises(LedgerError):
        HypothesisLedger.load(path)


def test_program_records_the_simulator_name_outside_the_claim(tmp_path):
    prog, res = _run(tmp_path)
    tested = [e for e in prog.ledger.entries.values() if e.p is not None]
    assert tested and all(e.oracle == "stub" for e in tested)
    assert all("oracle" not in (e.claim or {}) for e in prog.ledger.entries.values())
    stored = json.loads((tmp_path / "ledger.json").read_text())["entries"]
    assert {d["oracle"] for d in stored if d["p"] is not None} == {"stub"}


# ---- The FDR family -------------------------------------------------------------------

def test_fdr_info_without_a_binding():
    led = HypothesisLedger()
    info = led.fdr_info()
    assert info == {"method": "Benjamini-Hochberg", "q": None, "family_size": 0, "holdout_alpha": None}


def test_fdr_info_after_a_run_counts_every_tested_entry(tmp_path):
    prog, _ = _run(tmp_path)
    info = prog.ledger.fdr_info()
    assert info["method"] == "Benjamini-Hochberg" and info["q"] == 0.1 and info["holdout_alpha"] == 0.05
    assert info["family_size"] == sum(1 for e in prog.ledger.entries.values() if e.p is not None) > 0


def test_fdr_info_reads_a_bare_q_binding():
    led = HypothesisLedger()
    led.meta["fdr"] = 0.2
    assert led.fdr_info()["q"] == 0.2 and led.fdr_info()["holdout_alpha"] is None


# ---- Lessons for readers and for proposers -------------------------------------------

def _mixed_ledger():
    led = HypothesisLedger()
    good = [led.add(f"good {i}") for i in range(3)]
    bad = led.add("bad")
    flat = led.add("flat")
    for e in good:
        led.record_test(e.id, p=1e-6, effect=0.5, n=6, design_hash="preg:g")
    led.record_test(bad.id, p=1e-6, effect=0.5, n=6, design_hash="preg:b")
    led.record_test(flat.id, p=0.9, effect=0.0, n=6, design_hash="preg:f")
    led.apply_fdr(q=0.1)
    led.record_holdout(bad.id, p=0.8)                  # failed the held-out replication
    led.apply_fdr(q=0.1)
    return led


def test_reader_lessons_name_what_each_status_means():
    text = _mixed_ledger().lessons()
    assert "did not reproduce" in text and "not significant yet" in text
    assert "Avoid" not in text and "do not re-propose" not in text and "Build on" not in text
    assert "Promoted or supported so far: good 0" in text


def test_proposer_lessons_keep_the_imperative_wording():
    text = _mixed_ledger().lessons(for_proposer=True)
    assert "Build on (supported): good 0" in text
    assert "Avoid (refuted): bad" in text and "Not supported so far (do not re-propose): flat" in text


class _BareSpy:
    """A HypothesisGenerator-shaped proposer that records the context it was given."""

    def __init__(self):
        self.contexts = []

    def generate(self, goal, n=3, context=None):
        self.contexts.append(context)
        return []


def test_bare_proposer_gets_the_proposer_form_and_the_result_the_reader_form(tmp_path):
    led = _mixed_ledger()
    spy = _BareSpy()
    dom = _domain()
    prog = ResearchProgram({"chemistry": dom}, generators=[spy], ledger=led, budget=Budget(evaluations=100))
    res = prog.run("goal", rounds=1)
    assert spy.contexts and "do not re-propose" in spy.contexts[0]
    assert "do not re-propose" not in res.lessons and "did not reproduce" in res.lessons


def test_literature_proposer_asks_the_ledger_for_the_proposer_form():
    led = _mixed_ledger()
    spy = _BareSpy()
    prop = LiteratureProposer(spy, "goal", lessons=led.lessons)
    prop.generate(k=2, round=0, supported=[], refuted=[], seen=set())
    assert "do not re-propose" in spy.contexts[0]
    plain = LiteratureProposer(spy, "goal", lessons=lambda: "custom lessons")
    plain.generate(k=2, round=0, supported=[], refuted=[], seen=set())
    assert spy.contexts[1] == "custom lessons"


# ---- Caveats carry no internal document references -----------------------------------

def test_program_caveats_have_no_document_references(tmp_path):
    _, res = _run(tmp_path)
    assert res.caveats and not any("§" in c or "(11 " in c for c in res.caveats)
    assert any("in-silico estimates" in c for c in res.caveats)


class _NoRangeStub(StubSimulator):
    def value_range(self, objective="quality"):
        return None


def _loop(sim, **kw):
    return DiscoveryLoop(sim, replicates=2, **kw).run([f"c{i}" for i in range(20)], objective="quality",
                                                      rounds=2, batch=20, early_stop=False)


def _repeatability(d):
    return next(c for c in d.caveats if c.startswith("Measurement repeatability"))


def test_discovery_caveats_have_no_document_references():
    d = _loop(StubSimulator(noise=0.05))
    assert not any("§" in c or "(A2)" in c or "architecture" in c for c in d.caveats)
    joined = " ".join(d.caveats).lower()
    assert "in-silico" in joined and "false-discovery" in joined


def test_repeatability_caveat_mentions_pooled_fidelities_only_when_set():
    plain = _repeatability(_loop(_NoRangeStub(noise=0.05)))
    assert "pooled" not in plain and "of its estimate" in plain and "its mean" not in plain
    assert "clipped" not in plain
    fid = _repeatability(_loop(_NoRangeStub(noise=0.05), fidelity="low"))
    assert "fidelities are pooled" in fid


def test_repeatability_caveat_says_when_the_band_is_clipped():
    d = _loop(StubSimulator(noise=0.05))                 # the winner's estimate sits at the top of [0, 1]
    cal = d.calibrated
    assert cal["interval"][1] == 1.0 and cal["point"] + cal["half_width"] > 1.0
    assert "clipped to the objective's range [0.0, 1.0]" in _repeatability(d)
