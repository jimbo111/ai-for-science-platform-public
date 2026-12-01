"""Claims and research results under the node harness (js/claims.js, js/results.js and the
Research form's labels in js/research.js).

The result in reading order (goal, this run's summary strip, the notice, by domain, promoted with
the next step under it, ledger totals). The ledger totals in pipeline order, one word per tile
with the status vocabulary ('designed (awaiting test)', 'refuted (did not replicate)') in the
tile's title and in the caption, which also says it is the whole ledger; a glyph after its
number. The
oracle column (or one caption when every row shares the oracle), the stacked promoted table and
the PLACEHOLDER band. The goal line says what the goal is used for, one table row per coverage
row with the 'a later run tests them' remark once, the untestable-literature line, the domain
column whenever the run selected several domains, and the Goal / Rounds help texts. The
objective arrow, column headers that name the test and the effect's units, a signed effect, the
FDR caption and the 'opposite direction observed' chip.
Chemistry candidates show their library name with the SMILES after it. The
time-budget label, the 'A run can take minutes' head line and the stop copy for a cancelled run.
The real-payload case also needs fastapi (the `real_api` fixture)."""
from __future__ import annotations

import time

import pytest

from webui import EL, find, find_all, requires_node, run_case, text_of

pytestmark = requires_node

NAPROXEN = "COc1ccc2cc(C(C)C(=O)O)ccc2c1"
PARACETAMOL = "CC(=O)Nc1ccc(O)cc1"
PLACEHOLDER = {"name": "stub", "kind": "placeholder", "label": "placeholder oracle: pseudo-random score", "assumed": False}
HEURISTIC = {"name": "peptide", "kind": "heuristic", "label": "sequence heuristic", "assumed": False}
FDR = {"method": "Benjamini-Hochberg", "q": 0.1, "family_size": 24, "holdout_alpha": 0.05}


def claim(domain="chemistry", arms=(NAPROXEN,), controls=(PARACETAMOL,), objective="quality", **extra):
    return {"arms": list(arms), "controls": list(controls), "objective": objective, "domain": domain,
            "replicates": None, "arm_labels": None, "control_labels": None, **extra}


def row(domain="chemistry", oracle=PLACEHOLDER, p=0.004, effect=0.162, **extra):
    return {"statement": "s", "p": p, "holdout_p": 0.01, "effect": effect, "round": 1, "domain": domain,
            "claim": claim(domain), "oracle": oracle, **extra}


def result(promoted, **extra):
    r = {"goal": "find peptides with high helix propensity", "stopped_reason": "rounds", "budget_kind": "",
         "gate": "pending-human-review", "rounds_run": 1, "tested": 8, "evaluations": 64, "caveats": [],
         "promoted": promoted, "ledger": {"counts": {"total": 24, "designed": 16, "tested": 8, "promoted": 6,
                                                     "refuted": 1, "unsupported": 1}},
         "coverage": None, "literature": None, "fdr": FDR}
    r.update(extra)
    return r


def headers(tree):
    return [text_of(th) for th in find_all(tree, "th")]


# ---------------------------------------------------------------- The claim cell
def test_named_molecules_show_the_name_with_the_smiles_after_it():
    c = claim(arm_labels=["naproxen"], control_labels=["paracetamol"])
    r = run_case("js/claims.js", "claimCell", ["s", c])
    names = [text_of(n) for n in find_all(r["tree"], cls="mol-name")]
    assert names == ["naproxen", "paracetamol"]
    codes = find_all(r["tree"], "code")
    assert [text_of(x) for x in codes] == [NAPROXEN, PARACETAMOL]
    assert all("muted" in x["attrs"]["class"] for x in codes)
    assert r["text"].startswith("naproxen " + NAPROXEN)
    # the side wrapper must not reuse the navigation sidebar's class ('.side' in styles.css)
    assert find_all(r["tree"], cls="side") == []
    assert len(find_all(r["tree"], cls="claim-side")) == 2


def test_an_unnamed_candidate_renders_as_before_and_a_partial_name_list_names_only_some():
    r = run_case("js/claims.js", "claimCell", ["s", claim(arm_labels=[None], control_labels=[None])])
    assert find_all(r["tree"], cls="mol-name") == []
    assert [text_of(x) for x in find_all(r["tree"], "code")] == [NAPROXEN, PARACETAMOL]
    two = claim(arms=("CCO", "CCN"), arm_labels=["ethanol", None])
    r = run_case("js/claims.js", "claimCell", ["s", two])
    assert [text_of(n) for n in find_all(r["tree"], cls="mol-name")] == ["ethanol"]
    assert "ethanol CCO + CCN" in r["text"]
    # optimization vectors carry no labels: one code element per side, joined as before
    vec = claim("optimization", arms=("1,2",), controls=("3,4",), objective="ackley")
    r = run_case("js/claims.js", "claimCell", ["s", vec])
    assert [text_of(x) for x in find_all(r["tree"], "code")] == ["1,2", "3,4"]


def test_the_objective_tag_carries_an_up_arrow_spelled_out_for_screen_readers():
    r = run_case("js/claims.js", "claimCell", ["s", claim(objective="quality")])
    tag = find(r["tree"], cls="objective")
    assert "tag" in tag["attrs"]["class"] and "title" not in tag["attrs"]
    arrow = find(tag, "span", aria_hidden="true")
    assert text_of(arrow) == "↑"
    assert text_of(find(tag, "span", cls="sr-only")) == " (higher is better)"
    assert text_of(tag) == "quality ↑ (higher is better)"
    # the '>' token leads the controls, so a wrapped claim keeps it with them
    rhs = find(r["tree"], "span", cls="claim-rhs")
    assert text_of(find(rhs, "span", cls="gt")) == ">" and find(rhs, cls="claim-side")


def test_claim_names_and_claim_text_follow_the_cell():
    c = claim(arm_labels=["naproxen"], control_labels=[None])
    assert run_case("js/claims.js", "claimNames", [c])["value"] == [NAPROXEN, "naproxen", PARACETAMOL]
    assert run_case("js/claims.js", "claimText", ["s", c])["value"].startswith(f"naproxen > {PARACETAMOL}")
    assert run_case("js/claims.js", "claimNames", [None])["value"] == []
    assert run_case("js/claims.js", "claimText", ["free text", None])["value"] == "free text"


@pytest.mark.parametrize("x, shown", [(0.162, "+0.16"), (-0.8, "-0.80"), (0, "0.00"), (-0.001, "0.00"),
                                     (0.001, "0.00"), (-0.004, "0.00"), (-0.005, "-0.01"), (None, "—")])
def test_signed_effect(x, shown):
    assert run_case("js/claims.js", "signedEffect", [x])["value"] == shown


# ---------------------------------------------------------------- The promoted table
def test_column_headers_say_what_the_statistics_mean():
    r = run_case("js/results.js", "promotedTable", [[row(oracle=HEURISTIC), row(oracle=HEURISTIC)]])
    hs = headers(r["tree"])
    assert hs == ["Claim", "p", "Held-out p", "Effect (Δ score, 0-1)", "Run round"]
    assert "+0.16" in r["text"]
    # stacked into labelled rows on a phone
    wrap = find(r["tree"], cls="table-wrap")
    assert "table-stack" in wrap["attrs"]["class"] and "promoted-table" in wrap["attrs"]["class"]
    tds = find_all(find_all(wrap, "tr")[1], "td")
    assert [td["attrs"]["data-label"] for td in tds] == hs
    # stacked: p, held-out p and the effect on one row, the round on the small meta line
    kinds = [("stat-cell" in td["attrs"]["class"].split(), "meta-cell" in td["attrs"]["class"].split()) for td in tds]
    assert kinds == [(False, False), (True, False), (True, False), (True, False), (False, True)]


def test_opposite_direction_chip_on_a_negative_effect_with_p_near_one():
    r = run_case("js/results.js", "promotedTable", [[row(effect=-0.8, p=1.0), row()]])
    chips = [text_of(c) for c in find_all(r["tree"], cls="chip")]
    assert chips.count("opposite direction observed") == 1
    assert "-0.80" in r["text"]


def test_one_oracle_is_named_once_and_mixed_oracles_get_a_column():
    r = run_case("js/results.js", "promotedTable", [[row(), row()]])
    assert "Oracle" not in headers(r["tree"])
    cap = find(r["tree"], cls="oracle-caption")
    assert text_of(cap) == "Every row was scored by the same oracle: placeholder oracle"
    assert "chip-warn" in find(cap, cls="chip")["attrs"]["class"]
    r = run_case("js/results.js", "promotedTable", [[row(oracle=HEURISTIC)]])          # one row: a caption too
    assert "Oracle" not in headers(r["tree"]) and "sequence heuristic" in text_of(find(r["tree"], cls="oracle-caption"))
    r = run_case("js/results.js", "promotedTable", [[row(oracle=HEURISTIC), row("optimization",
                                                    oracle={"name": "benchmark", "kind": "benchmark"})]])
    assert "Oracle" in headers(r["tree"]) and find_all(r["tree"], cls="oracle-caption") == []


def test_the_domain_column_follows_the_runs_selection():
    rows = [row(oracle=HEURISTIC), row(oracle=HEURISTIC)]
    r = run_case("js/results.js", "promotedTable", [rows, {"multiDomain": True}])
    assert "Domain" in headers(r["tree"])
    r = run_case("js/results.js", "promotedTable", [rows])
    assert "Domain" not in headers(r["tree"])


# ---------------------------------------------------------------- the result
def test_the_placeholder_band_switches_on_a_placeholder_row_only():
    r = run_case("js/results.js", "researchResult", [result([row(), row()])])
    t = r["text"]
    assert "2 claims passed the statistical gate on a PLACEHOLDER oracle (random scores)." in t
    band = find(r["tree"], cls="band")
    assert "warn" in band["attrs"]["class"].split()
    # only the lead clause is bold; the variable sits on a help line of its own, in code
    assert text_of(find(band, "b")) == "2 claims passed the statistical gate on a PLACEHOLDER oracle (random scores)."
    hint = find(band, "p", cls="help")
    assert text_of(hint) == "Set AISCI_SIM=rdkit for computed chemistry scores." and text_of(find(hint, "code")) == "AISCI_SIM=rdkit"
    assert "None is a discovery until a human reviews it." in t
    r = run_case("js/results.js", "researchResult", [result([row(oracle=HEURISTIC)])])
    t = r["text"]
    assert "PLACEHOLDER" not in t
    assert "1 new claim passed the statistical gate this run (6 promoted in the ledger so far)" in t
    assert find(r["tree"], cls="band")["attrs"]["class"] == "band"          # a neutral notice
    t = run_case("js/results.js", "researchResult", [result([row(), row(oracle=HEURISTIC)])])["text"]
    assert "1 claim passed the statistical gate on a PLACEHOLDER oracle" in t and "1 other new claim passed on another oracle." in t


def test_the_goal_line_says_what_the_goal_is_used_for():
    t = run_case("js/results.js", "researchResult", [result([])])["text"]
    assert "Goal (used for the safety screen and for literature proposals): find peptides with high helix propensity" in t


def test_the_result_reads_goal_summary_notice_domains_promoted_totals():
    params = {"rounds": 3, "q": 0.1, "domains": None, "literature": True, "budget_evaluations": 2000}
    cov = [{"domain": "chemistry", "objective": "quality", "tested": 8, "promoted": 6, "waiting": 0}]
    r = run_case("js/results.js", "researchResult", [result([row()], coverage=cov), {"params": params}])
    top = [c["attrs"].get("class", "") for c in r["tree"]["children"]]
    assert top[:6] == ["result-goal", "stats run-summary", "band warn placeholder", "coverage", "promoted-block", "ledger-totals"]
    goal = find(r["tree"], cls="result-goal")
    assert text_of(find(goal, cls="goal-text")) == "find peptides with high helix propensity"
    assert text_of(find(goal, cls="run-meta")) == "Stopped after 1 round · q 0.1 · all domains · literature"
    cells = [[text_of(find(s, cls="n")), text_of(find(s, cls="l"))] for s in find_all(find(r["tree"], cls="run-summary"), cls="stat")]
    assert cells == [["8", "tested this run"], ["1", "promoted this run"], ["1 of 3", "rounds run"],
                     ["64 of 2,000", "oracle evaluations"]]


def test_coverage_lines_literature_line_and_domain_column_for_a_multi_domain_job():
    cov = [{"domain": "chemistry", "objective": "quality", "oracle_kind": "placeholder", "tested": 8, "promoted": 6, "waiting": 0},
           {"domain": "biology", "objective": "hydrophobicity", "oracle_kind": "heuristic", "tested": 0, "promoted": 0, "waiting": 8}]
    res = result([row(), row()], coverage=cov, literature={"proposed": 3, "untestable": 2})
    r = run_case("js/results.js", "researchResult", [res])
    covered = find(r["tree"], cls="coverage")
    assert headers(covered) == ["Domain", "Tested", "Promoted", "Still designed"]
    lines = [[text_of(td) for td in find_all(tr, "td")] for tr in find_all(covered, "tr")[1:]]
    assert lines == [["chemistryquality", "8", "6", "0"], ["biologyhydrophobicity", "0", "0", "8"]]
    assert text_of(find(find(covered, "td"), cls="tag")) == "quality"
    # the 'a later run tests them' remark is said once, under the table
    assert text_of(covered).count("a later run tests them") == 1
    assert "2 literature proposals could not be turned into an oracle test and stay untestable." in r["text"]
    assert "Domain" in headers(find(r["tree"], cls="promoted-table"))   # both promoted rows are chemistry
    one = result([row(), row()], coverage=cov[:1], literature={"proposed": 0, "untestable": 0})
    r = run_case("js/results.js", "researchResult", [one])
    assert "Domain" not in headers(find(r["tree"], cls="promoted-table")) and "could not be turned" not in r["text"]
    assert "a later run tests them" not in r["text"]



def test_coverage_text_matches_the_cli_wording_for_large_counts():
    from aiscience.surface import coverage_text
    big = {"domain": "chemistry", "objective": "quality", "tested": 1000, "promoted": 1200, "waiting": 3000}
    shown = run_case("js/results.js", "coverageText", [big])["value"]
    assert shown == coverage_text(big) == "chemistry / quality: 1000 tested, 1200 promoted, 3000 designed, not tested yet (a later run tests them)"

def test_the_fdr_caption_names_q_the_family_and_alpha():
    r = run_case("js/results.js", "researchResult", [result([row()])])
    cap = text_of(find(r["tree"], cls="fdr-caption"))
    assert cap == ("p is from a one-sided Welch t-test, unadjusted. Promoted when the unadjusted p passes Benjamini-Hochberg at q = 0.1 over all 24 tests in this "
                   "data directory and the held-out p is at most 0.05. The largest promoted p can be as high as q.")
    assert find_all(run_case("js/results.js", "researchResult", [result([row()], fdr=None)])["tree"], cls="fdr-caption") == []


def test_counts_strip_uses_the_status_vocabulary_and_says_it_is_the_whole_ledger():
    r = run_case("js/results.js", "countsStrip", [result([])])
    shown = lambda x: "".join(c if isinstance(c, str) else "" for c in x["children"])   # without the hidden rest
    labels = [shown(x) for x in find_all(r["tree"], cls="l")]
    # pipeline order; proposed, duplicate and untestable only while above zero; one word each on
    # screen, the whole status label for assistive technology
    assert labels == ["total", "designed", "tested", "unsupported", "supported", "refuted", "promoted"]
    assert [text_of(x) for x in find_all(r["tree"], cls="l")] == [
        "total", "designed (awaiting test)", "tested", "unsupported", "supported (awaiting replication)",
        "refuted (did not replicate)", "promoted"]
    titles = [s["attrs"].get("title") for s in find_all(r["tree"], cls="stat")]
    assert titles == [None, "designed (awaiting test)", None, None, "supported (awaiting replication)",
                      "refuted (did not replicate)", None]
    assert "Whole ledger, all runs in this data directory" in r["text"]
    assert "designed = awaiting test; supported = awaiting replication; refuted = did not replicate" in r["text"]
    # the number first, the glyph after it, so every number starts at the same x
    refuted = [s for s in find_all(r["tree"], cls="stat") if shown(find(s, cls="l")) == "refuted"][0]
    assert "v" in find(refuted, cls="n")["children"][0]["attrs"]["class"].split()
    link = find(r["tree"], "a")
    assert text_of(link) == "See the whole ledger in Knowledge" and link["attrs"]["href"] == "#knowledge"
    res = result([])
    res["ledger"]["counts"].update(proposed=2, duplicate=1, untestable=0)
    labels = [shown(x) for x in find_all(run_case("js/results.js", "countsStrip", [res])["tree"], cls="l")]
    assert labels[:3] == ["total", "proposed", "designed"] and labels[-1] == "duplicate"
    assert "untestable" not in labels


def test_the_next_step_under_the_promoted_table():
    r = run_case("js/results.js", "researchResult", [result([row(), row()])])
    block = find(r["tree"], cls="promoted-block")
    link = find(find(block, cls="next-step"), "a")
    assert "btn" in link["attrs"]["class"].split()
    assert text_of(link) == "Review these 2 claims" and link["attrs"]["href"] == "#knowledge/promoted"
    one = find(find(run_case("js/results.js", "researchResult", [result([row()])])["tree"], cls="next-step"), "a")
    assert text_of(one) == "Review this claim"
    r = run_case("js/results.js", "researchResult", [result([])])
    block = find(r["tree"], cls="promoted-block")
    assert text_of(find(block, cls="empty")) == ("Nothing was promoted this run. Unsupported means not significant on this "
                                                 "budget; refuted means it failed held-out replication. Re-run with more "
                                                 "rounds, or see what was tested in the ledger.")
    link = find(find(block, cls="next-step"), "a")
    assert text_of(link) == "See what was tested" and link["attrs"]["href"] == "#knowledge/all"
    assert run_case("js/results.js", "ledgerHref", [result([])])["value"] == "#knowledge/all"


def test_a_cancelled_run_says_it_was_stopped_by_you():
    res = result([], stopped_reason="cancelled", rounds_run=2)
    assert run_case("js/results.js", "stopCopy", [res])["value"] == "Stopped by you after 2 rounds; tested claims were saved."
    assert "Stopped by you after 2 rounds" in run_case("js/results.js", "researchResult", [res])["text"]


# ---------------------------------------------------------------- the Research form
def test_research_form_labels_and_help():
    fetch = {"/domains": {"body": []}, "/jobs": {"body": []}, "/ledger": {"body": {"counts": {"total": 0}, "entries": []}}}
    r = run_case("js/research.js", "renderResearch", [EL], fetch=fetch)
    mount = r["args"][0]
    text = text_of(mount)
    assert "Time budget (seconds; checked between oracle batches)" in text
    assert "A run can take minutes with a real oracle." in text_of(find(mount, cls="screen-head"))
    goal_help = find(mount, "p", id="research-goal-help")
    assert text_of(goal_help) == ("Used for the safety screen and to pick papers for literature proposals. "
                                  "It does not choose what is tested; the ticked domains do.")
    assert "research-goal-help" in find(mount, "textarea", name="goal")["attrs"]["aria-describedby"].split()
    assert text_of(find(mount, "p", id="research-domains-help")) == \
        "The oracle tests each ticked domain's candidates on its fixed objective."
    assert "Rounds (1 to 20)" in text and "False discovery rate q (0.001 to 0.5)" in text
    assert text_of(find(mount, "p", id="research-rounds-help")) == "Each round tests up to 8 hypotheses across all ticked domains."
    assert find(mount, "input", name="rounds")["attrs"]["aria-describedby"] == "research-rounds-help"


# ---------------------------------------------------------------- a real payload
def _real_job(client, timeout=120.0, **body):
    jid = client.post("/research", json=body).json()["job_id"]
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = client.get(f"/jobs/{jid}").json()
        if job["status"] in ("done", "error"):
            assert job["status"] == "done", job
            return job
        time.sleep(0.05)
    raise AssertionError("research job did not finish")


def test_a_real_default_chemistry_run_renders_the_placeholder_band_and_names(real_api):
    job = _real_job(real_api, goal="improve catalyst yield", rounds=1, domains=["chemistry", "biology"],
                    budget_evaluations=600)
    res = job["result"]
    r = run_case("js/results.js", "researchResult", [res])
    ph = [p for p in res["promoted"] if p["oracle"] and p["oracle"]["kind"] == "placeholder"]
    assert ("PLACEHOLDER oracle" in r["text"]) == bool(ph)
    lines = [[text_of(td) for td in find_all(tr, "td")] for tr in find_all(find(r["tree"], cls="coverage"), "tr")[1:]]
    assert len(lines) == len(res["coverage"]) and lines[0][0].startswith("chemistry")
    named = [p for p in res["promoted"] if p["claim"] and any(p["claim"]["arm_labels"] or [])]
    if named:
        assert named[0]["claim"]["arm_labels"][0] in r["text"]
    if res["promoted"]:
        assert "Domain" in headers(find(r["tree"], cls="promoted-table"))
        assert f"over all {res['fdr']['family_size']} tests" in r["text"]
