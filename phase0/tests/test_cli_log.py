"""What the CLI prints: the readable audit log, 'Saved:' lines, `info`
lines, plain-language printer wording, the research glossary and exit-code epilog, the
hypothesis support list and legend, effect units and the FDR line, 'entries in
total', library names and truncated-list notes, and the `review` command.
Printers are called directly with hand-built results; whole commands go through cli.main."""
from __future__ import annotations

import io
import json
import os
import re
from types import SimpleNamespace

import pytest

from aiscience import cli, config, reviews
from aiscience.federated.campaign import FederatedResult
from aiscience.federated.frontier import FederatedFrontier
from aiscience.federated.records import FederatedRecord, RedactionPolicy
from aiscience.governance.provenance import RunLog
from aiscience.platform.campaign import CampaignResult
from aiscience.reasoning.belief import Estimate
from aiscience.reasoning.ledger import HypothesisLedger, LedgerEntry
from aiscience.types import Answer, Chunk, Hit, Hypothesis, Paper

NAPROXEN = "COc1ccc2cc(C(C)C(=O)O)ccc2c1"
PARACETAMOL = "CC(=O)Nc1ccc(O)cc1"
TOLUENE = "Cc1ccccc1"
GLOSSARY = ("promoted = significant across all hypotheses tested so far and reproduced on new "
            "seeds; unsupported = not significant on the budget spent (not disproved); refuted = "
            "failed the held-out replication.")


@pytest.fixture(autouse=True)
def _empty_env_file(tmp_path, monkeypatch):
    """cli.main() reads a .env: point it at an empty file so a developer's .env never leaks in."""
    empty = tmp_path / "empty.env"
    empty.write_text("", encoding="utf-8")
    monkeypatch.setenv("AISCI_ENV_FILE", str(empty))
    monkeypatch.setattr(config, "ENV_FILE", None)


def _data_dir() -> str:
    return os.path.abspath(config.load().data_dir)


# ---- `log` ---------------------------------------------------------------------------

def _write_events():
    log = RunLog(_data_dir())
    log.record("ask", {"question": "what slows dendrites?", "confidence": 0.8,
                       "claims": [{"text": "x"}]}, ts=1.7e9)
    log.record("discover", {"best": "Cc1ccccc1", "evaluations": 40, "stat_gate_pass": False,
                            "calibrated": {"half_width": 0.1}}, ts=1.7e9 + 60)
    log.record("review", {"entry_id": "h1", "decision": "approved", "reviewer": "", "note": ""},
               ts=1.7e9 + 120)


def test_log_prints_one_readable_line_per_event(capsys):
    _write_events()
    assert cli.main(["log", "-n", "5"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 3
    for ln in lines:
        assert re.match(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}", ln), ln
        assert "{'" not in ln and "{\"" not in ln
    assert "  ask  " in lines[0] and '"what slows dendrites?" (grounding 0.80)' in lines[0]
    assert "  discover  " in lines[1] and "best=Cc1ccccc1" in lines[1]
    assert "  review  " in lines[2] and lines[2].endswith("  review  Approved h1")


def test_log_json_prints_one_parseable_event_per_line(capsys):
    _write_events()
    assert cli.main(["log", "--json", "-n", "2"]) == 0
    lines = capsys.readouterr().out.splitlines()
    events = [json.loads(ln) for ln in lines]
    assert [e["event"] for e in events] == ["discover", "review"]
    assert events[0]["calibrated"] == {"half_width": 0.1} and events[0]["ts"] == 1.7e9 + 60


def test_log_json_is_ascii_escaped_and_round_trips_non_ascii(capsys):
    RunLog(_data_dir()).record("ask", {"question": "Δ-learning for ±5 Å? naïve", "confidence": 0.5},
                               ts=1.7e9)
    assert cli.main(["log", "--json"]) == 0
    line = capsys.readouterr().out.strip()
    assert line.isascii()                       # survives an ASCII console with errors='replace'
    assert json.loads(line)["question"] == "Δ-learning for ±5 Å? naïve"


def test_empty_log_names_where_it_looked_and_creates_nothing(capsys):
    data_dir = _data_dir()
    assert not os.path.exists(data_dir)
    assert cli.main(["log"]) == 0
    out = capsys.readouterr().out
    assert out.strip() == f"No events yet in {os.path.join(data_dir, 'runlog.jsonl')}"
    assert not os.path.exists(data_dir)


# ---- 'Saved:' lines, info, epilog, glossary ------------------------------------------

def test_discover_says_where_it_saved_with_an_absolute_path(capsys):
    assert cli.main(["discover", "--rounds", "1", "--batch", "4"]) == 0
    out = capsys.readouterr().out
    saved = [ln for ln in out.splitlines() if ln.startswith("Saved: ")]
    assert saved == [f"Saved: audit log {os.path.join(_data_dir(), 'runlog.jsonl')}"]
    assert os.path.isabs(saved[0].split("audit log ", 1)[1])
    assert "§" not in out


def test_saved_line_names_only_files_that_exist(tmp_path, capsys):
    (tmp_path / "runlog.jsonl").write_text("", encoding="utf-8")
    cli._print_saved("research", data_dir=str(tmp_path))
    assert capsys.readouterr().out.strip() == f"Saved: audit log {tmp_path / 'runlog.jsonl'}"
    (tmp_path / "ledger.json").write_text("{}", encoding="utf-8")
    (tmp_path / "kg.json").write_text("{}", encoding="utf-8")
    cli._print_saved("research", data_dir=str(tmp_path))
    out = capsys.readouterr().out.strip()
    assert out == (f"Saved: audit log {tmp_path / 'runlog.jsonl'}; research ledger "
                   f"{tmp_path / 'ledger.json'}; knowledge graph {tmp_path / 'kg.json'}")
    cli._print_saved("discover", data_dir=str(tmp_path / "nothing-here"))
    assert capsys.readouterr().out == ""


def test_info_prints_the_data_dir_and_the_corpus_files(tmp_path, monkeypatch, capsys):
    corpus = tmp_path / "corpus" / "papers.json"
    corpus.parent.mkdir()
    rows = [{"id": f"p{i}", "title": f"Paper {i}", "abstract": "a"} for i in range(3)]
    for n, chunk in ((1, rows[:2]), (2, rows[2:])):
        (corpus.parent / f"papers-{n:04d}.json").write_text(json.dumps(chunk), encoding="utf-8")
    monkeypatch.setenv("AISCI_CORPUS", str(corpus))
    assert cli.main(["info"]) == 0
    out = capsys.readouterr().out
    assert f"data dir: {_data_dir()}" in out
    first = corpus.parent / "papers-0001.json"
    assert f"corpus: 3 papers in 2 files ({first} …)" in out


def test_epilog_documents_the_exit_codes():
    text = cli._parser().format_help()
    assert "Exit codes: 0 the command ran; 2 a usage, configuration or runtime error" in text
    assert "130 interrupted" in text


def _program(promoted_new, *, fdr=None, domains=None):
    return SimpleNamespace(
        goal="g", rounds_run=1, stopped_reason="rounds", budget_kind="", tested=len(promoted_new),
        tested_new=len(promoted_new), evaluations=30, promoted=list(promoted_new),
        promoted_new=list(promoted_new), lessons="", caveats=[], gate="pending-human-review",
        domains=domains or {}, fdr=fdr if fdr is not None else {},
        summary={"total": 24, "tested": 20, "supported": 0, "duplicate": 0, "untestable": 0,
                 "unsupported_statements": [], "refuted_statements": []})


def _entry(stmt="A > B on quality in chemistry", claim=None, effect=0.162):
    return SimpleNamespace(statement=stmt, p=0.01, holdout_p=0.02, effect=effect, claim=claim)


def test_research_output_ends_with_the_glossary_and_says_entries_in_total(capsys):
    cli._print_program(_program([_entry()]))
    out = capsys.readouterr().out
    assert out.rstrip("\n").splitlines()[-1] == GLOSSARY
    assert "24 entries in total" in out and "proposed" not in out


def test_research_command_ends_with_the_glossary_after_the_saved_line(capsys):
    assert cli.main(["research", "find a stable molecule", "--domains", "chemistry",
                     "--rounds", "1", "--budget", "200"]) == 0
    lines = capsys.readouterr().out.rstrip("\n").splitlines()
    assert lines[-1] == GLOSSARY
    assert lines[-2].startswith("Saved: audit log ") and "research ledger " in lines[-2]
    assert "knowledge graph " in lines[-2]


# ---- Printer wording -----------------------------------------------------------------

def _discovery(confident, rows=10, stat_gate=None):
    return SimpleNamespace(
        best="a", objective="quality", estimate=Estimate(0.9, 0.016, 15), confident=confident,
        calibrated={}, rounds=2, evaluations=40, objectives=["quality"], pareto=[],
        leaderboard=[(f"c{i}", 0.9 - i / 100, 0.02) for i in range(rows)], next_experiment="",
        stat_gate=stat_gate or {}, preregistration="", caveats=["c"], gate="pending-human-review")


def test_discovery_prints_score_over_evaluations_and_separation_in_words(capsys):
    cli._print_discovery(_discovery(False))
    out = capsys.readouterr().out
    assert "score 0.900 (±0.016 over 15 evaluations)" in out
    assert "leader clearly separated: no" in out
    assert "confident=" not in out and "belief" not in out and "(n=15)" not in out
    assert "… and" not in out             # no tested count: the 10 rows carried are all shown
    cli._print_discovery(_discovery(True))
    assert "leader clearly separated: yes" in capsys.readouterr().out


def test_leaderboard_remainder_counts_every_tested_candidate(capsys):
    # loop.py keeps only the top 10 rows; 16 were tested, so 6 are not shown (never 'and 2 more')
    cli._print_discovery(_discovery(False, rows=10, stat_gate={"n_compared": 16, "pass": False}))
    out = capsys.readouterr().out
    rows = [ln for ln in out.splitlines() if re.match(r"^  0\.\d{3} ± 0\.020  ", ln)]
    assert len(rows) == 10
    assert "  … and 6 more tested candidates (top 10 of 16 shown)" in out
    assert "and 2 more" not in out
    cli._print_discovery(_discovery(False, rows=10, stat_gate={"n_compared": 10}))
    assert "… and" not in capsys.readouterr().out


def _rec(site, cand, p, *, policy=RedactionPolicy.SHARED, accepted=True, score=0.9):
    return FederatedRecord(site=site, domain="chemistry", objective="qed", candidate=cand, pvalue=p,
                           score=score, accepted=accepted).redacted(policy)


def _fed_result(fr, best=TOLUENE):
    disc = SimpleNamespace(best=best, estimate=Estimate(0.5, 0.1, 2))
    runs = {"s1": SimpleNamespace(discovery=disc, accepted=True, objective="qed"),
            "s2": SimpleNamespace(discovery=disc, accepted=False, objective="qed")}
    return FederatedResult(site_results=runs, frontier=fr, promoted=fr.promoted_records(),
                           run_claim_ids=sorted(fr.records))


def test_federated_wording_is_plain(capsys):
    fr = FederatedFrontier()
    fr.ingest(_rec("s1", TOLUENE, 1e-6))
    fr.ingest(_rec("s2", TOLUENE, 1e-6))
    cli._print_federated(_fed_result(fr), persisted=True, policy="SHARED", domain="chemistry")
    out = capsys.readouterr().out
    assert "combined p=" in out and "family-p" not in out
    assert "claimed by its own site" in out and "not claimed by its own site" in out
    assert "locally asserted" not in out and "accepted (asserted)" not in out
    assert "best=toluene (Cc1ccccc1)  score 0.500 (±0.100 over 2 evaluations)" in out
    assert "  toluene (Cc1ccccc1)  score=" in out


def test_snapshot_single_report_is_not_called_combined(capsys):
    fr = FederatedFrontier()
    fr.ingest(_rec("s1", TOLUENE, 1e-6))
    cli._print_federated(_fed_result(fr), persisted=True, policy="SHARED", domain="chemistry")
    out = capsys.readouterr().out
    assert re.search(r"score=0\.900  p=1\.00e-06 reported by 1 site$", out, re.M), out
    assert "combined p=" not in out
    assert "(1 site lead(s), each claimed by its own site)" in out


def test_private_frontier_ids_say_the_structure_is_not_shared(capsys):
    fr = FederatedFrontier()
    fr.ingest(_rec("s1", TOLUENE, 1e-9, policy=RedactionPolicy.PRIVATE))
    cli._print_federated(_fed_result(fr), policy="PRIVATE", domain="chemistry")
    out = capsys.readouterr().out
    line = next(ln for ln in out.splitlines() if "structure not in the shared frontier" in ln)
    assert re.search(r"^  claim:[0-9a-f]{16} \(structure not in the shared frontier: --private\)"
                     r"  score=", line), line
    assert "withheld" not in out              # each site's own line still names its local best
    assert "claim:claim:" not in out


def _hit(i, **paper):
    p = Paper(id=paper.pop("id", f"p{i}"), title=f"Title {i}", abstract="a", year=2024, **paper)
    return Hit(chunk=Chunk(id=f"c{i}", paper_id=p.id, text="t"), paper=p, score=1.0)


def test_ask_sources_are_labelled_arxiv_or_doi(capsys):
    hits = [_hit(1, arxiv_id="2401.00001"), _hit(2, doi="10.1/xyz"), _hit(3, id="pmid:42")]
    cli._print_answer(Answer(question="q", text="An answer [P1][P2][P3].", hits=hits))
    out = capsys.readouterr().out
    assert "[P1]  Title 1, 2024 [arXiv:2401.00001]" in out
    assert "[P2]  Title 2, 2024 [doi:10.1/xyz]" in out
    assert "[P3]  Title 3, 2024 [pmid:42]" in out


class _Tty(io.StringIO):
    def isatty(self):
        return True


def test_answer_is_wrapped_to_at_most_100_columns_on_a_terminal(monkeypatch):
    text = ("word " * 60).strip() + " [P1]."
    hits = [_hit(1, arxiv_id="2401.00001")]
    tty = _Tty()
    monkeypatch.setattr(cli.sys, "stdout", tty)
    monkeypatch.setattr(cli.shutil, "get_terminal_size", lambda *a, **k: os.terminal_size((200, 50)))
    cli._print_answer(Answer(question="q", text=text, hits=hits))
    body = tty.getvalue().split("\nQ: q\n\n", 1)[1].split("\n\n", 1)[0].splitlines()
    assert len(body) > 1 and max(len(ln) for ln in body) <= 100
    assert body[-1].endswith("[P1].")
    plain = io.StringIO()                                   # not a terminal: left as written
    monkeypatch.setattr(cli.sys, "stdout", plain)
    cli._print_answer(Answer(question="q", text=text, hits=hits))
    assert text in plain.getvalue()


# ---- Hypothesis support and legend ---------------------------------------------------

def test_hypotheses_print_their_support_and_a_legend(capsys):
    hyps = [Hypothesis(statement="S1", rationale="r", supporting=["2401.00001", "10.1/xyz"],
                       novelty=0.5, feasibility=0.6),
            Hypothesis(statement="S2", rationale="r", supporting=[], novelty=0.5, feasibility=0.4)]
    cli._print_hyps(hyps)
    out = capsys.readouterr().out
    assert "   support: [2401.00001, 10.1/xyz]" in out and "   support: none" in out
    legend = [ln for ln in out.splitlines() if ln.startswith("numbers: ")]
    assert len(legend) == 1
    assert "score = 0.6 x novelty + 0.4 x feasibility" in legend[0]
    assert "not model judgements" in legend[0]


# ---- Effect units and the FDR line ---------------------------------------------------

def test_promoted_claims_show_effect_units_and_the_fdr_family(capsys):
    from aiscience.platform.domains import build_domains
    doms = build_domains(config.load())
    claim = {"domain": "chemistry", "objective": "quality", "arms": [NAPROXEN],
             "controls": [PARACETAMOL]}
    fdr = {"method": "Benjamini-Hochberg", "q": 0.1, "family_size": 24, "holdout_alpha": 0.05}
    cli._print_program(_program([_entry(claim=claim)], fdr=fdr, domains=doms))
    out = capsys.readouterr().out
    assert "effect=+0.162 on a 0-1 score (higher is better)" in out
    assert ("FDR: Benjamini-Hochberg at q=0.1 over 24 tests; held-out alpha=0.05; p-values shown "
            "are unadjusted") in out


def test_missing_effect_and_fdr_are_reported_as_such(capsys):
    cli._print_program(_program([_entry(effect=None)],
                                fdr={"method": "Benjamini-Hochberg", "q": None, "family_size": 3,
                                     "holdout_alpha": None}))
    out = capsys.readouterr().out
    assert "effect=n/a" in out
    assert "FDR: Benjamini-Hochberg at q not recorded over 3 tests; held-out alpha not recorded" in out


# ---- Names and truncated lists -------------------------------------------------------

def test_research_statements_use_library_names(capsys):
    claim = {"domain": "chemistry", "objective": "quality", "arms": [NAPROXEN],
             "controls": [PARACETAMOL]}
    stmt = f"{NAPROXEN} > {PARACETAMOL} on quality in chemistry"
    cli._print_program(_program([_entry(stmt, claim=claim)]))
    out = capsys.readouterr().out
    assert "  - naproxen > paracetamol on quality (chemistry)  (p=" in out
    assert NAPROXEN not in out


def test_unnamed_and_non_chemistry_statements_are_unchanged(capsys):
    bio = {"domain": "biology", "objective": "helix", "arms": ["AAAA"], "controls": ["GGGG"]}
    odd = {"domain": "chemistry", "objective": "quality", "arms": ["CCCCCCCCCC"],
           "controls": ["CCCCCCCCCN"]}
    cli._print_program(_program([_entry("AAAA > GGGG on helix in biology", claim=bio),
                                 _entry("CCCCCCCCCC > CCCCCCCCCN on quality in chemistry", claim=odd)]))
    out = capsys.readouterr().out
    assert "  - AAAA > GGGG on helix in biology  (p=" in out
    assert "  - CCCCCCCCCC > CCCCCCCCCN on quality in chemistry  (p=" in out


def test_a_truncated_promoted_list_says_how_many_more_and_where(capsys):
    entries = [_entry(f"claim {i}") for i in range(12)]
    cli._print_program(_program(entries), ledger_path="/data/ledger.json")
    out = capsys.readouterr().out
    assert "claim 9" in out and "claim 10" not in out
    assert "  … and 2 more (full list: aiscience log --json, or /data/ledger.json)" in out


def test_campaign_names_the_best_molecule_and_its_ratings(capsys):
    d = SimpleNamespace(best=TOLUENE, estimate=Estimate(0.9, 0.02, 4), stat_gate={"pass": False})
    r = CampaignResult(domain="chemistry", objective="quality", discovery=d,
                       elo=[(TOLUENE, 1635.4), (NAPROXEN, 1590.0)], safety={"flagged": False},
                       replication={"reproduced": False})
    cli._print_campaign([r])
    out = capsys.readouterr().out
    assert "best: toluene (Cc1ccccc1)  score 0.900 (±0.020 over 4 evaluations)" in out
    assert "Elo top-3: toluene 1635; naproxen 1590" in out


def test_campaign_does_not_look_up_names_outside_chemistry(capsys, monkeypatch):
    def boom(_):
        raise AssertionError("name_of called for a non-chemistry candidate")
    monkeypatch.setattr("aiscience.discovery.library.name_of", boom)
    d = SimpleNamespace(best="VLVL", estimate=Estimate(0.9, 0.02, 4), stat_gate={"pass": False})
    r = CampaignResult(domain="biology", objective="helix", discovery=d, elo=[("VLVL", 1700.0)],
                       safety={"flagged": False}, replication={"reproduced": False})
    cli._print_campaign([r])
    out = capsys.readouterr().out
    assert "best: VLVL  score" in out and "Elo top-3: VLVL 1700" in out


# ---- The review command --------------------------------------------------------------

def _ledger():
    led = HypothesisLedger()
    claim = {"domain": "chemistry", "objective": "quality", "arms": [NAPROXEN],
             "controls": [PARACETAMOL]}
    led.entries["h1"] = LedgerEntry(id="h1", statement=f"{NAPROXEN} > {PARACETAMOL} on quality in "
                                    "chemistry", status="promoted", p=0.01, holdout_p=0.02,
                                    effect=0.3, round=1, claim=claim)
    led.entries["h2"] = LedgerEntry(id="h2", statement="Z beats W", status="promoted", p=0.02,
                                    holdout_p=0.03, effect=0.2, round=1)
    led.entries["h3"] = LedgerEntry(id="h3", statement="Q is better", status="unsupported", p=0.4)
    os.makedirs(_data_dir(), exist_ok=True)
    path = os.path.join(_data_dir(), "ledger.json")
    led.save(path)
    return path


def test_review_list_then_approve(capsys):
    path = _ledger()
    before = open(path, "rb").read()
    assert cli.main(["review", "--list"]) == 0
    out = capsys.readouterr().out
    assert "2 promoted claim(s) awaiting human review" in out
    assert "  h1  naproxen > paracetamol on quality (chemistry)" in out and "  h2  Z beats W" in out
    assert "h3" not in out
    assert cli.main(["review", "h1", "--approve", "--note", "checked", "--reviewer", "Ada"]) == 0
    out = capsys.readouterr().out
    assert "Recorded: approved by Ada for h1" in out
    assert "It does not change the statistics." in out
    assert f"review record {os.path.join(_data_dir(), 'reviews.jsonl')}" in out
    rec = reviews.latest(_data_dir())["h1"]
    assert (rec["decision"], rec["note"], rec["reviewer"]) == ("approved", "checked", "Ada")
    assert open(path, "rb").read() == before                # the statistical record is untouched
    events = RunLog(_data_dir()).tail(5)
    assert events[-1]["event"] == "review" and events[-1]["entry_id"] == "h1"
    assert cli.main(["review", "--list"]) == 0
    out = capsys.readouterr().out
    assert "1 promoted claim(s) awaiting" in out and "  h1 " not in out


def test_second_review_wins_and_both_lines_stay(capsys):
    _ledger()
    assert cli.main(["review", "h2", "--approve"]) == 0
    assert cli.main(["review", "h2", "--reject", "--note", "assay was wrong"]) == 0
    assert reviews.latest(_data_dir())["h2"]["decision"] == "rejected"
    assert len(reviews.records(_data_dir())) == 2


@pytest.mark.parametrize("argv, needle", [
    (["review", "nope", "--approve"], "no ledger entry 'nope'"),
    (["review", "h3", "--reject"], "only promoted entries are reviewed"),
    (["review", "h1"], "needs --approve or --reject"),
    (["review", "--approve"], "needs an entry id"),
    (["review", "h1", "--list"], "review --list takes no entry id"),
    (["review", "--list", "--note", "x"], "--note or --reviewer"),
    (["review", "--list", "--reviewer", "Ada"], "--note or --reviewer"),
    (["review", "h1", "--approve", "--reviewer", "x" * 81], "reviewer is 81 characters"),
])
def test_review_errors_are_one_line_and_record_nothing(argv, needle, capsys, monkeypatch):
    monkeypatch.delenv("AISCI_DEBUG", raising=False)
    _ledger()
    assert cli.main(argv) == 2
    err = capsys.readouterr().err
    assert "error: " in err and needle in err and "Traceback" not in err
    assert reviews.records(_data_dir()) == []


def test_review_flags_are_exclusive(capsys):
    assert cli.main(["review", "h1", "--approve", "--reject"]) == 2
    assert "not allowed with argument" in capsys.readouterr().err


def test_review_list_without_a_ledger(capsys):
    assert cli.main(["review", "--list"]) == 0
    assert "No promoted claims are awaiting review" in capsys.readouterr().out
