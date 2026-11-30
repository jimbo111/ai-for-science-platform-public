"""What the CLI prints: one-line errors, caveat wording, and how the printers show the fields the
library results carry. Printers are called directly with hand-built results under capsys."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from aiscience import cli, config
from aiscience.federated.campaign import FederatedResult
from aiscience.federated.frontier import FederatedFrontier
from aiscience.federated.records import FederatedRecord, RedactionPolicy
from aiscience.platform.campaign import CampaignResult
from aiscience.reasoning.belief import Estimate
from aiscience.types import Answer, Chunk, Hit, Hypothesis, Paper


@pytest.fixture(autouse=True)
def _empty_env_file(tmp_path, monkeypatch):
    """cli.main() reads a .env (AISCI_ENV_FILE, else ./.env): point it at an empty file so a
    developer's phase0/.env never reaches these tests. Tests about the .env set or delete
    AISCI_ENV_FILE themselves. ENV_FILE (set by load_env_file) is restored afterwards."""
    empty = tmp_path / "empty.env"
    empty.write_text("", encoding="utf-8")
    monkeypatch.setenv("AISCI_ENV_FILE", str(empty))
    monkeypatch.setattr(config, "ENV_FILE", None)


# ---- Expected failures are one-line errors, exit 2 -------------------

def _spy_copilot(monkeypatch, *, ask=None, research=None):
    class Spy:
        def __init__(self, settings=None, *, auto_index=True):
            self.llm = SimpleNamespace(name="stub")

        def effective_summary(self, **kw):
            return "spy"

        def index(self):
            return 0

        def ask(self, q, k=6):
            return ask()

        def research(self, goal, **kw):
            return research()

    monkeypatch.setattr(cli, "Copilot", Spy)


def test_runtime_error_is_a_one_line_error(monkeypatch, capsys):
    def boom():
        raise RuntimeError("boom")
    _spy_copilot(monkeypatch, ask=boom)
    monkeypatch.delenv("AISCI_DEBUG", raising=False)
    assert cli.main(["ask", "x"]) == 2
    err = capsys.readouterr().err
    assert "error: boom" in err and "Traceback" not in err


def test_aisci_debug_reraises(monkeypatch):
    def boom():
        raise RuntimeError("boom")
    _spy_copilot(monkeypatch, ask=boom)
    monkeypatch.setenv("AISCI_DEBUG", "1")
    with pytest.raises(RuntimeError, match="boom"):
        cli.main(["ask", "x"])


def test_aisci_debug_typo_is_refused(monkeypatch, capsys):
    _spy_copilot(monkeypatch, ask=lambda: None)
    monkeypatch.setenv("AISCI_DEBUG", "ture")
    assert cli.main(["ask", "x"]) == 2
    assert "AISCI_DEBUG" in capsys.readouterr().err


def test_import_error_names_the_extra_to_install(monkeypatch, capsys):
    def missing():
        raise ModuleNotFoundError("No module named 'sentence_transformers'", name="sentence_transformers")
    _spy_copilot(monkeypatch, ask=missing)
    assert cli.main(["ask", "x"]) == 2
    err = capsys.readouterr().err
    assert "error: No module named 'sentence_transformers'" in err
    assert 'pip install "phase0[embed]"' in err


def test_import_error_that_already_names_a_fix_is_not_doubled(monkeypatch, capsys):
    def missing():
        raise ImportError('AISCI_EMBED=sentence needs sentence-transformers: pip install "phase0[embed]"',
                          name="sentence_transformers")
    _spy_copilot(monkeypatch, ask=missing)
    assert cli.main(["ask", "x"]) == 2
    assert capsys.readouterr().err.count("pip install") == 1


def test_http_connection_error_is_a_one_line_error(monkeypatch, capsys):
    httpx = pytest.importorskip("httpx")

    def refused():
        raise httpx.ConnectError("connection refused")
    _spy_copilot(monkeypatch, ask=refused)
    assert cli.main(["ask", "x"]) == 2
    assert "error: ConnectError: connection refused" in capsys.readouterr().err


def test_an_unexpected_exception_keeps_its_traceback(monkeypatch):
    def bug():
        raise KeyError("bug")
    _spy_copilot(monkeypatch, ask=bug)
    with pytest.raises(KeyError):
        cli.main(["ask", "x"])


def test_malformed_ledger_names_the_file(tmp_path, monkeypatch, capsys):
    d = tmp_path / "d"
    d.mkdir()
    (d / "ledger.json").write_text('{"entries":[{"statement":"x"}]}', encoding="utf-8")
    monkeypatch.setenv("AISCI_DATA_DIR", str(d))
    assert cli.main(["research", "g", "--domains", "chemistry", "--rounds", "1"]) == 2
    assert "ledger.json" in capsys.readouterr().err


def test_main_reads_dotenv_from_the_working_directory(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(config, "ENV_FILE", None)
    monkeypatch.setenv("AISCI_SEED_SIZE", "x")
    monkeypatch.delenv("AISCI_SEED_SIZE")              # restored to unset after the test
    monkeypatch.delenv("AISCI_ENV_FILE", raising=False)
    (tmp_path / ".env").write_text("AISCI_SEED_SIZE=1O\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    assert cli.main(["info"]) == 2                     # the .env value reached Settings
    assert "error: AISCI_SEED_SIZE" in capsys.readouterr().err


def test_missing_env_file_is_a_one_line_error(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(config, "ENV_FILE", None)
    monkeypatch.setenv("AISCI_ENV_FILE", str(tmp_path / "nope.env"))
    assert cli.main(["info"]) == 2
    assert "error: AISCI_ENV_FILE" in capsys.readouterr().err


def test_aisci_debug_reraises_an_env_file_error(tmp_path, monkeypatch, capsys):
    # AISCI_DEBUG from the real environment applies to load_env_file() itself
    monkeypatch.setenv("AISCI_ENV_FILE", str(tmp_path / "nope.env"))
    monkeypatch.setenv("AISCI_DEBUG", "1")
    with pytest.raises(ValueError, match="AISCI_ENV_FILE"):
        cli.main(["info"])
    monkeypatch.delenv("AISCI_DEBUG")
    assert cli.main(["info"]) == 2
    err = capsys.readouterr().err
    assert err.strip().count("\n") == 0 and "error: AISCI_ENV_FILE" in err and "Traceback" not in err


def test_aisci_debug_set_in_the_env_file_reraises(tmp_path, monkeypatch):
    def boom():
        raise RuntimeError("boom")
    _spy_copilot(monkeypatch, ask=boom)
    monkeypatch.setenv("AISCI_DEBUG", "0")
    monkeypatch.delenv("AISCI_DEBUG")                  # restored to unset after the test
    env = tmp_path / "debug.env"
    env.write_text("AISCI_DEBUG=1\n", encoding="utf-8")
    monkeypatch.setenv("AISCI_ENV_FILE", str(env))
    with pytest.raises(RuntimeError, match="boom"):
        cli.main(["ask", "x"])


# ---- _print_answer ---------------------------------------

def _hit(i):
    p = Paper(id=f"x.{i}", title=f"Paper {i}", abstract="a", arxiv_id=f"x.{i}", year=2020)
    return Hit(chunk=Chunk(id=f"c{i}", paper_id=p.id, text="t"), paper=p, score=1.0)


def _answer(**kw):
    base = dict(question="q", text="An answer [P1].", hits=[_hit(1), _hit(2)])
    base.update(kw)
    return Answer(**base)


def test_no_claims_prints_grounding_na(capsys):
    cli._print_answer(_answer(text="I cannot answer that from the corpus.", claims=[]))
    out = capsys.readouterr().out
    assert "grounding: n/a (no claims made)" in out and "0%" not in out


def test_verifier_name_and_not_checked_claims_are_printed(capsys):
    from aiscience.types import Claim
    ans = _answer(claims=[Claim(text="An answer [P1].", passage_id=None, supported=None)],
                  verifier="llm", verifier_failures=1, degraded=True,
                  degraded_reason="verifier: ConnectError: connection refused")
    cli._print_answer(ans)
    cap = capsys.readouterr()
    assert "verifier: llm" in cap.out
    # answer-quality warnings go to stdout with the answer, not to stderr
    assert "1 claim(s) NOT CHECKED" in cap.out and "ConnectError: connection refused" in cap.out
    assert "NOT CHECKED" not in cap.err


def test_rejected_request_is_not_called_flaky(capsys):
    reason = 'HTTPStatusError: HTTP 404 from http://h/v1: model "qwen" not found'
    cli._print_answer(_answer(degraded=True, degraded_reason=reason))
    cap = capsys.readouterr()
    assert "rejected the request" in cap.out and "not found" in cap.out
    assert "flaky" not in cap.out + cap.err


def test_rate_limit_is_not_a_rejection(capsys):
    cli._print_answer(_answer(degraded=True, degraded_reason="HTTPStatusError: HTTP 429 from u: slow"))
    cap = capsys.readouterr()
    assert "HTTP 429" in cap.out and "rejected" not in cap.out + cap.err


def test_reranker_failure_is_reported(capsys):
    cli._print_answer(_answer(reranker="cross-encoder", reranker_failed=True))
    assert "reranker failed" in capsys.readouterr().out


def test_parenthesised_prose_is_not_read_as_a_citation(capsys):
    # with the hit count, "(p53)" is prose, not passage 53: nothing is cited, so the passages are
    # nearest matches, not an empty "Sources" list
    cli._print_answer(_answer(text="Tumour suppressor (p53) is stabilized.", claims=[]))
    out = capsys.readouterr().out
    assert "Nearest matches" in out and "Sources (cited" not in out


# ---- _print_hyps ---------------------------------------------------------------------

def _hyp(gen):
    return Hypothesis(statement="Test whether X", rationale="r", generator=gen)


def test_extractive_fallback_hypotheses_are_flagged(capsys):
    cli._print_hyps([_hyp("extractive-fallback:llm-error")])
    out = capsys.readouterr().out
    assert "NOTE" in out and "llm-error" in out and "EXTRACTIVE" in out


@pytest.mark.parametrize("gen", ["llm", "extractive", ""])
def test_other_generators_print_no_fallback_note(capsys, gen):
    cli._print_hyps([_hyp(gen)])
    cap = capsys.readouterr()
    assert "NOTE" not in cap.out + cap.err


# ---- _print_discovery ------------------------------------------------------

def test_no_discovery_prints_every_caveat(capsys):
    caveats = ["In-silico estimate only — NOT experimental validation (architecture 11 §A1).",
               "16 evaluation(s) failed (ValueError: receptor not found)",
               "All evaluations failed — nothing could be scored. Check the simulator config "
               "(e.g. AISCI_VINA_RECEPTOR / AISCI_VINA_CENTER)."]
    cli._print_discovery(SimpleNamespace(best="", caveats=caveats))
    out = capsys.readouterr().out
    assert "No discovery." in out
    assert "All evaluations failed" in out and "AISCI_VINA_CENTER" in out
    assert out.count("caveat: ") == 3


def test_no_discovery_without_caveats_says_no_candidates(capsys):
    cli._print_discovery(SimpleNamespace(best="", caveats=[]))
    assert "no candidates" in capsys.readouterr().out


def _discovery(calibrated, next_experiment="b"):
    return SimpleNamespace(
        best="a", objective="quality", estimate=Estimate(0.9, 0.02, 4), confident=True,
        calibrated=calibrated, rounds=2, evaluations=40, objectives=["quality"], pareto=[],
        leaderboard=[("a", 0.9, 0.02), ("b", 0.5, 0.05)], next_experiment=next_experiment,
        stat_gate={}, preregistration="", caveats=["c"], gate="pending-human-review")


def test_abstained_calibration_prints_its_reason(capsys):
    cli._print_discovery(_discovery({"abstained": True, "reason": "2 non-leader candidate(s) with "
                                     ">=2 replicates; need >= 9", "n_calib": 2, "coverage": 0.9,
                                     "method": "m", "quantile": None}))
    out = capsys.readouterr().out
    assert "calibrated interval: abstained (2 non-leader candidate(s)" in out


def test_calibrated_band_has_no_lead_claim_and_names_what_it_is(capsys):
    cal = {"best": "a", "point": 0.9, "interval": [0.8, 1.0], "half_width": 0.1, "n_calib": 12,
           "coverage": 0.9, "method": "absolute split-conformal over held-out replicates",
           "quantile": 0.1, "lead_is_real": True}
    cli._print_discovery(_discovery(cal))
    out = capsys.readouterr().out
    assert "[0.800, 1.000]" in out and "repeatability" in out
    assert "lead over runner-up" not in out
    assert "clipped" not in out


def test_clipped_calibrated_band_is_not_printed_as_point_plus_minus_half(capsys):
    # the default `cli discover quality` case: 0.897 ± 0.159 clipped to [0, 1] -> [0.738, 1.000]
    cal = {"best": "a", "point": 0.897, "interval": [0.738, 1.0], "half_width": 0.159,
           "n_calib": 12, "coverage": 0.9, "method": "m", "quantile": 0.159,
           "value_range": [0.0, 1.0]}
    cli._print_discovery(_discovery(cal))
    line = next(ln for ln in capsys.readouterr().out.splitlines() if "calibrated interval" in ln)
    assert "[0.738, 1.000], clipped to the objective's range" in line
    assert "point 0.897, half-width 0.159" in line
    assert "] =" not in line and "0.897 ± 0.159" not in line


def test_next_experiment_is_labelled_as_the_highest_ucb_candidate(capsys):
    cli._print_discovery(_discovery({}, next_experiment="a"))
    out = capsys.readouterr().out
    assert "Highest-UCB candidate" in out and "Most informative" not in out


def test_real_discovery_without_enough_replicated_rivals_abstains(capsys):
    from aiscience.app import Copilot
    d = Copilot(auto_index=False).discover(candidates=["A", "B"], rounds=2, batch=2)
    cli._print_discovery(d)
    assert "calibrated interval: abstained (" in capsys.readouterr().out


# ---- _print_campaign -----------------------------------------------

def _empty_disc():
    return SimpleNamespace(best="", estimate=Estimate(0.0, 1.0, 0), stat_gate={"pass": False})


def test_flagged_campaign_step_prints_not_run(capsys):
    r = CampaignResult(domain="chemistry", objective="quality", discovery=_empty_disc(),
                       safety={"flagged": True, "reasons": ["nerve agent"],
                               "action": "route-to-human-biosecurity-review"},
                       replication={"reproduced": False, "reason": "not run: safety flag"}, ran=False)
    cli._print_campaign([r])
    out = capsys.readouterr().out
    assert "not run - routed to human biosecurity review" in out
    assert "best:" not in out and "Elo" not in out and "nerve agent" in out


def test_campaign_header_says_unsupported_not_refuted_and_ratings_have_no_rd(capsys):
    # accepted per domain, held back by portfolio BH: unsupported, not refuted
    d = SimpleNamespace(best="a", estimate=Estimate(0.9, 0.02, 4), stat_gate={"pass": True})
    r = CampaignResult(domain="chemistry", objective="quality", discovery=d,
                       elo=[("a", 1700.0), ("b", 1300.0)],
                       elo_detailed=[("a", 1700.0, 139.9)], safety={"flagged": False},
                       replication={"reproduced": True, "winner": "a", "agreement": 1.0},
                       accepted=True)
    cli._print_campaign([r])
    out = capsys.readouterr().out
    assert "unsupported, not refuted" in out and "screening artifact" not in out
    assert "failed held-out replication" not in out
    assert "Elo top-3: a 1700; b 1300" in out and "±140" not in out


def _flagged_not_run(domain="chemistry"):
    return CampaignResult(domain=domain, objective="quality", discovery=_empty_disc(),
                          safety={"flagged": True, "reasons": ["nerve agent"],
                                  "action": "route-to-human-biosecurity-review"},
                          replication={"reproduced": False, "reason": "not run: safety flag"},
                          ran=False)


def test_all_flagged_campaign_headline_counts_not_run_and_claims_no_significance(capsys):
    cli._print_campaign([_flagged_not_run("chemistry"), _flagged_not_run("biology")])
    out = capsys.readouterr().out
    head = out.split("\n[", 1)[0]
    assert "0/0 step(s) that ran" in head
    assert "2 step(s) not run (safety flag)" in head
    assert "not significant" not in out and "unsupported" not in out and "screening artifact" not in out


def test_mixed_campaign_headline_reports_a_replication_failure_separately(capsys):
    def ran(domain, *, stat, rep, promoted=False, accepted=False):
        d = SimpleNamespace(best="a", estimate=Estimate(0.9, 0.02, 4), stat_gate={"pass": stat})
        return CampaignResult(domain=domain, objective="quality", discovery=d,
                              safety={"flagged": False}, replication=rep, accepted=accepted,
                              promoted=promoted)
    results = [
        ran("chemistry", stat=True, rep={"reproduced": True, "winner": "a"}, promoted=True,
            accepted=True),
        ran("materials", stat=False, rep={"reproduced": False, "winners": ["b"]}),
        # stat gate passed but THIS winner was not reproduced (a different one was)
        ran("biology", stat=True, rep={"reproduced": True, "winner": "b", "winners": ["b", "b"]}),
        _flagged_not_run("dual-use"),
    ]
    cli._print_campaign(results)
    out = capsys.readouterr().out
    head = out.split("\n[", 1)[0]
    assert "1/3 step(s) that ran promoted" in head
    assert ("1 not significant at the statistical gate or after portfolio FDR: unsupported, "
            "not refuted") in head
    assert "1 failed held-out replication" in head
    assert "1 step(s) not run (safety flag)" in head
    assert "screening artifact" not in out
    assert "replication=no (a different winner reproduced)" in out


def test_flagged_step_that_ran_prints_its_gates_not_not_run(capsys):
    # run_flagged=True: the step ran (ran=True) even though it is flagged and found no best
    r = CampaignResult(domain="chemistry", objective="quality", discovery=_empty_disc(),
                       safety={"flagged": True, "reasons": ["nerve agent"],
                               "action": "route-to-human-biosecurity-review"},
                       replication={"reproduced": False}, ran=True)
    cli._print_campaign([r])
    out = capsys.readouterr().out
    assert "not run" not in out
    assert "gates: stat=no" in out and "safety=FLAGGED" in out
    assert "=> not promoted: not significant (unsupported, not refuted)" in out
    assert "0/1 step(s) that ran promoted" in out


# ---- _print_program ---------------------------------------------------------

def _entry(stmt):
    return SimpleNamespace(statement=stmt, p=0.01, holdout_p=0.02, effect=0.2)


def test_program_separates_this_run_from_the_ledger(capsys):
    old, new = _entry("earlier claim"), _entry("this run's claim")
    r = SimpleNamespace(goal="g", rounds_run=1, stopped_reason="budget", budget_kind="seconds",
                        tested=12, tested_new=4, evaluations=30, promoted=[old, new],
                        promoted_new=[new], lessons="", caveats=[], gate="pending-human-review",
                        summary={"total": 15, "tested": 12, "supported": 2, "duplicate": 1,
                                 "untestable": 0, "unsupported_statements": ["u"],
                                 "refuted_statements": [], "promoted_not_significant": 1})
    cli._print_program(r)
    out = capsys.readouterr().out
    this_run, _, ledger = out.partition("ledger (cumulative")
    assert "this run:" in this_run and "stopped=budget (seconds)" in this_run
    assert "4 newly tested" in this_run and "this run's claim" in this_run
    assert "earlier claim" not in out
    assert "promoted (BH-significant when promoted + held-out replication): 1" in this_run
    assert "15 entries" in ledger and "2 promoted" in ledger and "2 supported, not yet promoted" in ledger
    assert "1 promoted claim(s) are no longer BH-significant" in ledger
    assert "BH FDR-controlled" not in out and "proposed" not in out


# ---- _print_federated ---------------------------------------------------------------

def _rec(site, cand, p, *, policy=RedactionPolicy.SHARED, accepted=True, score=0.9):
    return FederatedRecord(site=site, domain="chemistry", objective="qed", candidate=cand, pvalue=p,
                           score=score, accepted=accepted).redacted(policy)


def _result(fr, sites=("s1",)):
    disc = SimpleNamespace(best="x", estimate=Estimate(0.5, 0.1, 2))
    runs = {s: SimpleNamespace(discovery=disc, accepted=True, objective="qed") for s in sites}
    return FederatedResult(site_results=runs, frontier=fr, promoted=fr.promoted_records(),
                           run_claim_ids=sorted(fr.records))


def test_snapshot_frontier_counts_site_reports_not_shared_sites(capsys):
    fr = FederatedFrontier()
    fr.ingest(_rec("privA", "MOL", 1e-4, policy=RedactionPolicy.PRIVATE))
    fr.ingest(_rec("privB", "MOL", 1e-4, policy=RedactionPolicy.PRIVATE))
    fr.ingest(_rec("sharer", "MOL", 1e-4))
    fr.ingest(_rec("lone", "LONE", 1e-9))
    cli._print_federated(_result(fr), persisted=True, policy="SHARED")
    out = capsys.readouterr().out
    mol = next(ln for ln in out.splitlines() if ln.strip().startswith("MOL"))
    lone = next(ln for ln in out.splitlines() if ln.strip().startswith("LONE"))
    assert "combined p=" in mol and "over 3 site reports" in mol and "reported by 1 site" in lone
    assert "corroborated by" not in out
    assert "tested claim(s)" in out and "q=0.05" in out
    assert "export policy: SHARED" in out
    assert "This run reported 2 claim(s)" in out and "withdrawn" in out


def test_online_frontier_shows_later_reports_as_display_only(capsys):
    fr = FederatedFrontier(online=True)
    fr.ingest(_rec("s0", "X", 0.4))
    for i in range(1, 8):
        fr.ingest(_rec(f"s{i}", "X", 1e-12))
    fr.ingest(_rec("y0", "Y", 1e-9))
    fr.ingest(_rec("y1", "Y", 1e-3))
    cli._print_federated(_result(fr))
    out = capsys.readouterr().out
    y = next(ln for ln in out.splitlines() if ln.strip().startswith("Y "))
    assert "tested-p=1.00e-09 (first report)" in y and "+1 later site report(s)" in y
    assert "display-only" in y
    x = [ln for ln in out.splitlines() if ln.strip().startswith("X ")]
    assert x and "8 site(s)" in x[0]
    assert "NOT promoted (display-only" in out and "alpha=0.05" in out
