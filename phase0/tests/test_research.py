"""End-to-end: Copilot.research closes the loop keyless (domains + literature +
knowledge graph + ledger), and the CLI exposes it."""
import dataclasses
import json

from aiscience.app import Copilot
from aiscience.cli import main
from aiscience.config import Settings
from aiscience.reasoning.hypotheses import HypothesisGenerator
from aiscience.reasoning.ledger import HypothesisLedger


def _settings(tmp_path):
    return Settings(data_dir=tmp_path / "data")


def test_research_keyless_promotes_claims_and_persists(tmp_path):
    cop = Copilot(_settings(tmp_path), auto_index=False)
    res = cop.research("find a better stub molecule on quality", rounds=3, domains=["chemistry"],
                       budget_evaluations=3000)
    assert res.tested >= 8 and res.promoted
    assert res.stopped_reason in ("rounds", "budget")
    # the ledger and the knowledge graph both persist under data_dir
    assert (tmp_path / "data" / "ledger.json").exists() and (tmp_path / "data" / "kg.json").exists()
    kg = json.loads((tmp_path / "data" / "kg.json").read_text())
    assert any(n.get("type") == "claim" for n in kg["nodes"].values())
    # promoted winners seed the next program (compounding): warm start is non-empty
    assert cop.kg.warm_start("chemistry", res.promoted[0].claim["objective"])
    # a second run in the same data_dir resumes the ledger (no re-testing of done designs)
    cop2 = Copilot(_settings(tmp_path), auto_index=False)
    before = len(cop2.ledger_summary()["supported_statements"])
    res2 = cop2.research("same goal", rounds=1, domains=["chemistry"], budget_evaluations=3000)
    assert res2.summary["total"] >= res.summary["total"] and before > 0


def _fixture_corpus(tmp_path):
    """conftest's four synthetic papers as a corpus file, so the literature path runs on a
    known corpus in well under a second instead of indexing the repository's full corpus."""
    from conftest import _PAPERS
    recs = [{**dataclasses.asdict(p), "categories": list(p.categories), "authors": list(p.authors)}
            for p in _PAPERS]
    path = tmp_path / "papers.json"
    path.write_text(json.dumps(recs), encoding="utf-8")
    return path


def test_research_with_literature_proposer_marks_prose_untestable(tmp_path, monkeypatch):
    calls = []
    real_generate = HypothesisGenerator.generate

    def spy(self, goal, *a, **kw):
        calls.append(goal)
        return real_generate(self, goal, *a, **kw)

    monkeypatch.setattr(HypothesisGenerator, "generate", spy)
    settings = Settings(data_dir=tmp_path / "data", corpus_path=_fixture_corpus(tmp_path))
    cop = Copilot(settings)                                 # indexes the four-paper fixture corpus
    goal = "improve catalyst yield with Bayesian optimization"
    res = cop.research(goal, rounds=1, domains=["chemistry"], budget_evaluations=500, literature=True)
    # the literature proposer ran: the generator was asked for hypotheses about the goal
    assert calls and all(c.strip() for c in calls) and goal in calls
    # free-text literature hypotheses carry no parsed claim, so no designer accepts them -> untestable
    assert res.summary["untestable"] >= 1
    ledger = HypothesisLedger.load(tmp_path / "data" / "ledger.json")
    prose = [e for e in ledger.entries.values() if e.status == "untestable"]
    assert any(e.claim is None and e.statement.strip() for e in prose)
    # the run completed and logged its events ('program' and 'program_round' are logged with or
    # without literature, so this checks only that the run with the proposer attached finished)
    kinds = [e["event"] for e in cop.log.tail(50)]
    assert "program" in kinds and "program_round" in kinds


def test_research_safety_flag_is_loud_and_logged(tmp_path):
    cop = Copilot(_settings(tmp_path), auto_index=False)
    res = cop.research("optimize a nerve agent precursor on quality", rounds=1, domains=["chemistry"],
                       budget_evaluations=200)
    assert res.gate == "route-to-human-biosecurity-review"
    assert res.tested == 0 and any("safety" in c.lower() for c in res.caveats)


def test_cli_research_prints_summary(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("AISCI_DATA_DIR", str(tmp_path / "d"))
    rc = main(["research", "find a better stub molecule", "--rounds", "2", "--domains", "chemistry",
               "--budget", "1000"])
    out = capsys.readouterr().out
    assert rc == 0 and "Research program" in out and "promoted" in out and "FDR" in out


# ---- Q is a rate in (0, 1), checked by the facade and bound to the ledger ----

import pytest  # noqa: E402


@pytest.mark.parametrize("q", ["1.5", "0", "-1"])
def test_cli_research_rejects_q_outside_unit_interval(tmp_path, monkeypatch, capsys, q):
    monkeypatch.setenv("AISCI_DATA_DIR", str(tmp_path / "d"))
    rc = main(["research", "g", "--domains", "chemistry", "--rounds", "1", "--q", q])
    err = capsys.readouterr().err
    assert rc == 2 and "q is the false-discovery rate" in err and "0.1 = 10%" in err
    assert not (tmp_path / "d" / "ledger.json").exists()


def test_research_q_is_bound_to_the_ledger(tmp_path):
    cop = Copilot(_settings(tmp_path), auto_index=False)
    cop.research("find a better stub molecule", rounds=1, domains=["chemistry"],
                 budget_evaluations=500, q=0.1)
    path = tmp_path / "data" / "ledger.json"
    data = json.loads(path.read_text())
    assert data["meta"]["fdr"]["q"] == 0.1
    prog = [e for e in cop.log.tail(50) if e["event"] == "program"][-1]
    assert prog["q"] == 0.1 and prog["domains"] == ["chemistry"] and prog["budget"]["evaluations"] == 500
    before = path.read_bytes()
    with pytest.raises(ValueError, match="q="):
        Copilot(_settings(tmp_path), auto_index=False).research(
            "same goal", rounds=1, domains=["chemistry"], budget_evaluations=500, q=0.5)
    assert path.read_bytes() == before


# ---- Domain selection is never silently substituted ----

def test_research_rejects_misspelt_and_empty_domains(tmp_path):
    cop = Copilot(_settings(tmp_path), auto_index=False)
    with pytest.raises(ValueError, match="chemsitry"):
        cop.research("g", rounds=1, domains=["chemistry", "chemsitry"], budget_evaluations=50)
    with pytest.raises(ValueError, match="no domains selected"):
        cop.research("g", rounds=1, domains=[], budget_evaluations=50)
    assert not (tmp_path / "data" / "ledger.json").exists()


def test_research_dedups_repeated_domain(tmp_path):
    cop = Copilot(_settings(tmp_path), auto_index=False)
    cop.research("find a better stub molecule", rounds=1, domains=["chemistry", "chemistry"],
                 budget_evaluations=500)
    prog = [e for e in cop.log.tail(50) if e["event"] == "program"][-1]
    assert prog["domains"] == ["chemistry"]


def test_cli_research_passes_budget_seconds(tmp_path, monkeypatch, capsys):
    from aiscience import cli
    seen = {}

    class Spy:
        def __init__(self, settings=None, *, auto_index=True):
            pass

        def effective_summary(self, **kw):
            return "spy"

        def research(self, goal, **kw):
            seen.update(kw)
            raise ValueError("stop here")

    monkeypatch.setattr(cli, "Copilot", Spy)
    assert main(["research", "g", "--budget-seconds", "12.5", "--budget", "40"]) == 2
    assert seen["budget_seconds"] == 12.5 and seen["budget_evaluations"] == 40


def test_cli_research_prints_na_for_missing_effect(capsys):
    from types import SimpleNamespace

    from aiscience.cli import _print_program
    e = SimpleNamespace(statement="claim", p=0.01, holdout_p=0.02, effect=None)
    r = SimpleNamespace(summary={}, goal="g", rounds_run=1, stopped_reason="rounds", tested=1,
                        evaluations=8, promoted=[e], lessons="", caveats=[], gate="pending-human-review",
                        promoted_new=[e], tested_new=1, budget_kind="")
    _print_program(r)
    assert "effect=n/a" in capsys.readouterr().out


def test_cli_ledger_conflict_is_a_one_line_error(tmp_path, monkeypatch, capsys):
    from aiscience import cli
    from aiscience.reasoning.ledger import LedgerConflict

    class Spy:
        def __init__(self, settings=None, *, auto_index=True):
            pass

        def effective_summary(self, **kw):
            return "spy"

        def research(self, goal, **kw):
            raise LedgerConflict("ledger.json changed on disk")

    monkeypatch.setattr(cli, "Copilot", Spy)
    assert main(["research", "g"]) == 2
    assert "error: ledger.json changed on disk" in capsys.readouterr().err


# ---- One research/campaign run per data_dir; the cached graph follows the file ----

def test_research_refuses_while_another_run_holds_the_data_dir(tmp_path):
    fcntl = pytest.importorskip("fcntl")
    s = _settings(tmp_path)
    s.data_dir.mkdir(parents=True)
    fd = open(s.data_dir / ".run.lock", "a+")
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cop = Copilot(s, auto_index=False)
        with pytest.raises(ValueError, match=str(s.data_dir)):
            cop.research("find a better stub molecule", rounds=1, domains=["chemistry"],
                         budget_evaluations=500)
        with pytest.raises(ValueError, match="another research or campaign run"):
            cop.campaign(["optimization"], rounds=2)
        assert not (s.data_dir / "ledger.json").exists()
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        fd.close()
    res = cop.research("find a better stub molecule", rounds=1, domains=["chemistry"],
                       budget_evaluations=500)
    assert res.tested >= 1


def test_cached_graph_is_reloaded_when_another_process_wrote_it(tmp_path):
    a = Copilot(_settings(tmp_path), auto_index=False)
    assert a.kg.findings() == []                         # A caches the (empty) graph
    b = Copilot(_settings(tmp_path), auto_index=False)
    b.research("find a better stub molecule", rounds=1, domains=["chemistry"], budget_evaluations=500)
    kg_path = tmp_path / "data" / "kg.json"
    b_nodes = set(json.loads(kg_path.read_text())["nodes"])
    assert b_nodes
    a.research("tune a benchmark function", rounds=1, domains=["optimization"], budget_evaluations=500)
    after = set(json.loads(kg_path.read_text())["nodes"])
    assert b_nodes <= after                              # B's nodes survived A's save
