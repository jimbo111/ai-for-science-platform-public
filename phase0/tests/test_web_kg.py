"""The Knowledge screen frame and the knowledge-graph summary (web/js/knowledge.js): the graph
section comes first with an 'Updated hh:mm:ss · Refresh' line, the stat labels read the /kg keys
(scored_objectives, campaign_findings), each card names its oracle and flags a placeholder one, and
the refuted table drops columns that carry no information.

Every case runs a module in the node DOM harness (tests/webui.py) and skips without node."""
from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import quote

import pytest

from webui import EL, find, find_all, requires_node, run_case, text_of

pytestmark = requires_node

WEB = Path(__file__).resolve().parents[1] / "aiscience" / "web"

PLACEHOLDER = {"name": "stub", "kind": "placeholder", "assumed": True,
               "label": "placeholder oracle: pseudo-random score per candidate "
                        "(tests the pipeline, says nothing about the candidates)"}
HEURISTIC = {"name": "peptide", "kind": "heuristic", "label": "sequence heuristic", "assumed": True}

STATS = {"nodes": 12, "edges": 20, "campaign_findings": 0, "claims": 2, "candidates": 4,
         "domains": 2, "refuted": 1, "scored_objectives": 2}
KG = {
    "stats": STATS,
    "findings": [
        {"domain": "chemistry", "objective": "quality", "best": [["CCO", 0.91], ["CCN", 0.5]], "oracle": PLACEHOLDER},
        {"domain": "peptides", "objective": "helix", "best": [["AAKA", 0.7]], "oracle": HEURISTIC},
    ],
    "refuted": [
        {"domain": "chemistry", "subject": "CCO > CCN on quality in chemistry", "objective": "quality",
         "reason": "failed held-out replication"},
        {"domain": "chemistry", "subject": "CCC > CCN on quality in chemistry", "objective": "quality",
         "reason": "failed held-out replication"},
    ],
}
LEDGER = {"entries": [], "counts": {}}


def kg_view(kg):
    return run_case("js/knowledge.js", "kgView", [kg])


_SCREEN = """
import { renderKnowledge } from '%s';
export async function screen(arg) {
  const m = document.createElement('div');
  document.body.append(m);
  const s = renderKnowledge(m);
  s.open(arg);
  await s.refresh();
  return m;
}
"""


def screen(fetch, actions=(), arg=""):
    mod = "data:text/javascript," + quote(_SCREEN % (WEB / "js" / "knowledge.js").as_uri())
    return run_case(mod, "screen", [arg], fetch=fetch, actions=list(actions))


def stat_pairs(tree):
    meta = find(tree, "div", cls="meta")
    return [(text_of(s)[: -len(text_of(s["children"][-1]))].strip(), text_of(s["children"][-1]))
            for s in meta["children"] if isinstance(s, dict)]


# ---------------------------------------------------------------- screen frame
def test_graph_section_comes_first_with_an_updated_line():
    r = screen({"/kg": {"body": KG}, "/ledger": {"body": LEDGER}})
    h2 = [text_of(h) for h in find_all(r["tree"], "h2")]
    assert h2 == ["Knowledge graph", "Hypothesis ledger"]
    line = find(r["tree"], "p", cls="kg-updated")
    assert re.fullmatch(r"Updated \d\d:\d\d:\d\d · Refresh", text_of(line))
    assert find(line, "button")["attrs"]["type"] == "button"


def test_refresh_button_fetches_both_sections_again():
    r = screen({"/kg": {"body": KG}, "/ledger": {"body": LEDGER}},
               actions=[{"do": "click", "target": "p.kg-updated button"}])
    paths = [f["path"] for f in r["fetches"]]
    assert paths.count("/kg") == 2 and paths.count("/ledger") == 2


def test_updated_line_waits_for_a_successful_graph_load():
    r = screen({"/kg": {"status": 500, "body": {"detail": "kg.json is unreadable"}}, "/ledger": {"body": LEDGER}})
    # the time line says the refresh failed (never an 'Updated' time next to an error box)
    assert re.fullmatch(r"Refresh failed \d\d:\d\d:\d\d · Refresh", text_of(find(r["tree"], "p", cls="kg-updated")))
    assert "kg.json is unreadable" in text_of(find(r["tree"], "div", cls="error"))


def test_route_argument_still_renders_the_ledger():
    r = screen({"/kg": {"body": KG}, "/ledger": {"body": LEDGER}}, arg="refuted")
    assert find_all(r["tree"], cls="error") == [] and find_all(r["tree"], cls="pending") == []
    assert "ledger is empty" in r["text"]


def test_route_argument_reaches_the_ledger_as_its_filter():
    entries = [{"id": f"h:{i:012x}", "statement": f"a{i} > b{i} on quality in chemistry", "status": st,
                "p": 0.5, "holdout_p": None, "effect": 0.1, "round": 0, "op": "domain", "domain": "chemistry",
                "claim": None, "oracle": None, "n": 6, "design_hash": "d", "parent": None, "notes": [],
                "supporting": [], "created": 1767268800.0, "bh_significant": None}
               for i, st in enumerate(["unsupported", "refuted", "unsupported"])]
    led = {"entries": entries, "counts": {"unsupported": 2, "refuted": 1, "total": 3}}
    pressed = lambda t: [b["attrs"]["data-status"] for b in find_all(t, "button", aria_pressed="true")]
    r = screen({"/kg": {"body": KG}, "/ledger": {"body": led}}, arg="refuted")
    assert pressed(r["tree"]) == ["refuted"]
    r = screen({"/kg": {"body": KG}, "/ledger": {"body": led}}, arg="")
    assert pressed(r["tree"]) == ["all"]

# ---------------------------------------------------------------- stat labels
def test_stat_labels_read_the_kg_keys():
    pairs = stat_pairs(kg_view(KG)["tree"])
    assert pairs == [("nodes", "12"), ("edges", "20"), ("claims", "2"), ("scored objectives", "2"),
                     ("candidates", "4"), ("domains", "2"), ("refuted", "1")]


def test_campaign_findings_shown_only_when_there_are_some():
    pairs = dict(stat_pairs(kg_view({**KG, "stats": {**STATS, "campaign_findings": 3}})["tree"]))
    assert pairs["campaign findings"] == "3"
    assert "findings" not in pairs


def test_unlisted_stat_keys_still_show_with_spaces():
    pairs = dict(stat_pairs(kg_view({**KG, "stats": {"nodes": 1, "new_kind": 5}})["tree"]))
    assert pairs == {"nodes": "1", "new kind": "5"}


# ---------------------------------------------------------------- cards
def test_cards_name_the_oracle_and_flag_a_placeholder():
    tree = kg_view(KG)["tree"]
    cards = find_all(tree, "article", cls="card")
    assert len(cards) == 2
    chem, pep = cards
    h3 = find(chem, "h3")
    assert text_of(h3) == "chemistry · quality placeholder oracle"
    assert "chip-warn" in find(h3, "span", cls="chip")["attrs"]["class"]
    assert text_of(find(chem, "p", cls="warn")) == PLACEHOLDER["label"]
    assert text_of(find(pep, "h3")) == "peptides · helix (sequence heuristic)"
    assert find_all(pep, "span", cls="chip-warn") == []


def test_card_subtitle_and_contents_line():
    r = kg_view(KG)
    assert "Best mean oracle scores among candidates in promoted claims (0 to 1, higher is better)" in r["text"]
    assert "The graph holds only results the oracle has tested" in r["text"]
    assert "Proposals that were never tested are not in it." in r["text"]
    assert "the graph does not record which oracle produced a score" in r["text"]
    assert "Best candidates by oracle mean" not in r["text"]


def test_card_without_an_oracle_keeps_the_plain_title():
    card = {"domain": "chemistry", "objective": "quality", "best": [["CCO", 0.9]]}
    r = kg_view({"stats": {}, "findings": [card], "refuted": []})
    assert text_of(find(r["tree"], "h3")) == "chemistry · quality"
    assert "does not record which oracle" not in r["text"]


def test_empty_graph_says_so():
    r = kg_view({"stats": {"nodes": 0}, "findings": [], "refuted": []})
    assert "No scored objectives in the knowledge graph yet." in r["text"]


# ---------------------------------------------------------------- refuted table
def headers(tree):
    return [text_of(th) for th in find_all(tree, "th")]


def test_refuted_table_drops_constant_and_repeated_columns():
    tree = kg_view(KG)["tree"]
    assert headers(tree) == ["subject"]
    shared = [text_of(m) for m in find_all(tree, "div", cls="meta")][1]
    assert "domain chemistry" in shared and "reason failed held-out replication" in shared
    assert "objective" not in shared                 # every subject already names it


def test_refuted_table_keeps_columns_that_vary():
    refuted = [
        {"domain": "chemistry", "subject": "CCO", "objective": "quality", "reason": "did not reproduce across 3 seeds"},
        {"domain": "peptides", "subject": "AAKA > GGG on helix in peptides", "objective": "helix",
         "reason": "failed held-out replication"},
    ]
    tree = kg_view({"stats": {}, "findings": [], "refuted": refuted})["tree"]
    assert headers(tree) == ["domain", "subject", "objective", "reason"]


def test_constant_objective_not_named_by_the_subject_moves_above_the_table():
    refuted = [
        {"domain": "chemistry", "subject": "CCO", "objective": "quality", "reason": "r1"},
        {"domain": "peptides", "subject": "CCN", "objective": "quality", "reason": "r2"},
    ]
    tree = kg_view({"stats": {}, "findings": [], "refuted": refuted})["tree"]
    assert headers(tree) == ["domain", "subject", "reason"]
    assert "objective quality" in text_of(find_all(tree, "div", cls="meta")[-1])


@pytest.mark.parametrize("kg", [{}, {"stats": None, "findings": None, "refuted": None}])
def test_missing_fields_render_without_error(kg):
    r = kg_view(kg)
    assert r["ok"]
    assert "No scored objectives" in r["text"]
