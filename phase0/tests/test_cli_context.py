"""What the CLI puts on stdout: a 'Run context:' first line, a verdict line before any number,
the warnings next to the result (not on stderr), the oracle of every domain, the research
coverage lines, and output that survives a console that cannot encode '±' or '⚠'."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from aiscience import cli, config
from aiscience.platform.campaign import CampaignResult
from aiscience.reasoning.belief import Estimate
from aiscience.types import Answer, Chunk, Claim, Hit, Paper

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    """An empty .env and a fresh data dir, so a developer's phase0/.env or ./.aiscience never
    reach these tests."""
    empty = tmp_path / "empty.env"
    empty.write_text("", encoding="utf-8")
    monkeypatch.setenv("AISCI_ENV_FILE", str(empty))
    monkeypatch.setenv("AISCI_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(config, "ENV_FILE", None)
    for k in [k for k in os.environ if k.startswith("AISCI_") and k not in
              ("AISCI_ENV_FILE", "AISCI_DATA_DIR")]:
        monkeypatch.delenv(k)


def _subprocess(tmp_path, args, **env):
    empty = tmp_path / "sub.env"
    empty.write_text("", encoding="utf-8")
    base = {k: v for k, v in os.environ.items() if not k.startswith("AISCI_")}
    base.update(PYTHONPATH=".", AISCI_ENV_FILE=str(empty), AISCI_DATA_DIR=str(tmp_path / "sub"), **env)
    return subprocess.run([sys.executable, "-m", "aiscience.cli", *args], cwd=ROOT, env=base,
                          capture_output=True, timeout=300)


# ---- encoding-safe output --------------------------------------------------------------------

@pytest.mark.parametrize("encoding", ["ascii", "cp1252"])
def test_discover_survives_a_narrow_console_encoding(tmp_path, encoding):
    r = _subprocess(tmp_path, ["discover", "--rounds", "2"], PYTHONIOENCODING=encoding)
    assert r.returncode == 0, r.stderr.decode(encoding, "replace")
    out = r.stdout.decode(encoding)
    assert "CAVEATS (human review required):" in out
    assert "Next step: human review before any claim is made" in out
    if encoding == "ascii":
        assert "+/-" in out                     # '±' has an ASCII stand-in, not '?'


def test_unencodable_characters_get_ascii_stand_ins():
    assert "0.9 ± 0.1 · x — y ⚠️".encode("ascii", errors=cli._ERRORS) == b"0.9 +/- 0.1 - x - y WARNING"
    assert "naïve".encode("ascii", errors=cli._ERRORS) == b"na?ve"


def test_no_warning_symbol_is_printed():
    assert "⚠" not in Path(cli.__file__).read_text(encoding="utf-8").split("_ASCII_STANDINS", 2)[2]


# ---- the run-context line and the verdict come first -----------------------------------------

def test_discover_stdout_opens_with_run_context_and_verdict(tmp_path):
    r = _subprocess(tmp_path, ["discover", "--rounds", "2"])
    lines = r.stdout.decode("utf-8").splitlines()
    assert r.returncode == 0
    assert lines[0].startswith("Run context:") and "oracle=stub (placeholder oracle" in lines[0]
    assert "data dir=" + str(tmp_path / "sub") in lines[0]
    assert lines[1].startswith("RESULT:")
    assert "oracle: stub (placeholder oracle" in r.stdout.decode("utf-8")


def test_research_stdout_says_none_is_a_discovery_and_flags_the_placeholder(capsys):
    assert cli.main(["research", "find peptides with high helix propensity", "--rounds", "1"]) == 0
    out = capsys.readouterr().out
    lines = out.splitlines()
    assert lines[0].startswith("Run context:") and "oracles=chemistry: stub (placeholder)" in lines[0]
    assert "FDR=Benjamini-Hochberg over the ledger stream, q=0.1" in lines[0]
    assert any("None is a discovery" in ln for ln in lines[:3]), lines[:3]
    assert "PLACEHOLDER oracle" in out
    assert out.index("PLACEHOLDER oracle") < out.index("  - ")      # before the promoted list
    assert "Note: the goal is a label" in out
    assert "chemistry / quality:" in out and "biology / " in out and "optimization / " in out
    assert "Next step: human review before any claim is made" in out


def test_research_with_literature_prints_no_goal_note(capsys):
    r = SimpleNamespace(goal="g", rounds_run=1, stopped_reason="rounds", budget_kind="", tested=0,
                        tested_new=0, evaluations=0, promoted=[], promoted_new=[], lessons="",
                        caveats=[], gate="pending-human-review", summary={})
    cli._print_program(r, literature=True)
    out = capsys.readouterr().out
    assert "Note: the goal" not in out and out.startswith("RESULT: no claim passed")


def test_research_goal_help_says_what_the_goal_does():
    text = cli._parser().commands["research"].format_help()
    assert "does not choose what is tested" in " ".join(text.split())


def test_federated_context_names_the_fdr_method_and_oracle(capsys):
    assert cli.main(["federated", "--rounds", "1", "--dependence", "arbitrary"]) == 0
    out = capsys.readouterr().out
    first = out.splitlines()[0]
    assert first.startswith("Run context:") and "FDR=Benjamini-Yekutieli, q=0.05" in first
    assert out.splitlines()[1].startswith("RESULT:")
    assert "oracle: stub (placeholder oracle" in out


def test_campaign_prints_context_verdict_and_oracle_per_domain(capsys):
    assert cli.main(["campaign", "chemistry", "biology", "--rounds", "1"]) == 0
    out = capsys.readouterr().out
    lines = out.splitlines()
    assert lines[0].startswith("Run context:") and lines[1].startswith("RESULT:")
    assert "oracle: stub (placeholder oracle" in out and "oracle: peptide (sequence heuristic)" in out


# ---- ask: context and warnings on stdout -----------------------------------------------------

def _hit(i):
    p = Paper(id=f"x.{i}", title=f"Paper {i}", abstract="a", arxiv_id=f"x.{i}", year=2020)
    return Hit(chunk=Chunk(id=f"c{i}", paper_id=p.id, text="t"), paper=p, score=1.0)


def _answer(**kw):
    base = dict(question="q", text="An answer [P1].", hits=[_hit(1)],
                claims=[Claim(text="An answer [P1].", passage_id="c1", supported=True)])
    base.update(kw)
    return Answer(**base)


def test_ask_stdout_names_the_extractive_writer_and_the_claim_check(monkeypatch, capsys):
    class Spy:
        def __init__(self, settings=None, *, auto_index=True):
            self.llm = SimpleNamespace(name="stub")
            self.settings = config.Settings()

        def effective_summary(self, **kw):
            return "spy"

        def index(self):
            return 0

        def ask(self, q, k=6):
            return _answer(verifier="stub", top_relevance=5.0, degraded=True,
                           degraded_reason="verifier: ConnectError: refused")
    monkeypatch.setattr(cli, "Copilot", Spy)
    assert cli.main(["ask", "x"]) == 0
    cap = capsys.readouterr()
    first = cap.out.splitlines()[0]
    assert first.startswith("Run context: answers=extractive (stub LLM) | claim check=stub")
    assert "claim check: lexical stub" in cap.out
    assert "WARNING: possibly off-topic" in cap.out and "word overlap under the stub" in cap.out
    assert "degraded" in cap.out and "degraded" not in cap.err
    assert "stub LLM" not in cap.err


def test_unreachable_endpoint_is_named(capsys):
    cli._print_answer(_answer(degraded=True, degraded_reason="ConnectError: [Errno 111] refused"),
                      llm=SimpleNamespace(name="custom", model="m"),
                      endpoint="http://localhost:11434/v1")
    out = capsys.readouterr().out
    assert ("degraded: the model endpoint was unreachable after retries "
            "(http://localhost:11434/v1)") in out


def test_a_rejected_request_is_not_called_unreachable(capsys):
    cli._print_answer(_answer(degraded=True, degraded_reason="HTTPStatusError: HTTP 404 from u: x"),
                      endpoint="http://h/v1")
    out = capsys.readouterr().out
    assert "rejected the request" in out and "unreachable" not in out


def test_model_scored_relevance_is_not_flagged_as_word_overlap(capsys):
    cli._print_answer(_answer(top_relevance=5.0), llm=SimpleNamespace(name="custom", model="m"))
    out = capsys.readouterr().out
    assert "model-scored" in out and "word overlap" not in out and "possibly off-topic" not in out


def test_well_covered_question_is_not_flagged(capsys):
    cli._print_answer(_answer(top_relevance=8.0))
    assert "possibly off-topic" not in capsys.readouterr().out


# ---- discover and campaign verdicts ----------------------------------------------------------

def _discovery(gate):
    return SimpleNamespace(
        best="a", objective="quality", estimate=Estimate(0.9, 0.02, 4), confident=True,
        calibrated={}, rounds=2, evaluations=40, objectives=["quality"], pareto=[],
        leaderboard=[("a", 0.9, 0.02)], next_experiment="", stat_gate=gate,
        preregistration="p", caveats=["c"], gate="pending-human-review")


def test_discover_verdict_when_the_gate_fails(capsys):
    cli._print_discovery(_discovery({"pass": False, "z": 0.2, "p_bonferroni": 1.0, "n_compared": 16}))
    out = capsys.readouterr().out
    assert out.startswith("RESULT: no discovery. a scored highest (0.900, higher is better) but its "
                          "lead is not statistically significant after correcting for 16 candidates "
                          "(p=1). Treat this as a screening ranking.")
    assert "Next step: human review before any claim is made" in out and "Gate:" not in out


def test_discover_verdict_when_the_gate_passes(capsys):
    cli._print_discovery(_discovery({"pass": True, "z": 4.0, "p_bonferroni": 0.0012, "n_compared": 8}))
    assert capsys.readouterr().out.startswith(
        "RESULT: candidate lead. a is significantly ahead of the runner-up (corrected p=0.0012). "
        "In silico only; needs human review.")


def test_discover_verdict_when_no_test_ran(capsys):
    cli._print_discovery(_discovery({"pass": False, "reason": "need >= 2 tested candidates"}))
    out = capsys.readouterr().out
    assert out.startswith("RESULT: no discovery.") and "need >= 2 tested candidates" in out


def _step(domain, *, stat, promoted=False, accepted=False):
    d = SimpleNamespace(best="a", estimate=Estimate(0.9, 0.02, 4), stat_gate={"pass": stat})
    return CampaignResult(domain=domain, objective="quality", discovery=d, safety={"flagged": False},
                          replication={"reproduced": True, "winner": "a"}, accepted=accepted,
                          promoted=promoted, gate="human-review:pending")


def test_campaign_domain_verdicts(capsys):
    cli._print_campaign([_step("chemistry", stat=True, promoted=True, accepted=True),
                         _step("biology", stat=False)],
                        oracles={"chemistry": {"name": "stub", "kind": "placeholder", "label": "L"}})
    out = capsys.readouterr().out
    assert out.startswith("RESULT: 1 of 2 domain step(s) that ran promoted for human review")
    assert "=> promoted for human review" in out
    assert "=> not promoted: not significant (unsupported, not refuted)" in out
    assert "[gate:" not in out
    assert "  oracle: stub (L)" in out
