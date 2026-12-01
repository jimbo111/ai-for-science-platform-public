"""The Knowledge screen frame and the knowledge-graph summary (web/js/knowledge.js): the graph
section comes first with an 'Updated hh:mm:ss' line and a Refresh button, five stat tiles read the
/kg keys (nodes, edges and campaign findings are counted in the sentence under them), each card
carries its oracle label and flags a placeholder one, the refuted table drops columns that carry
no information, and while nothing has been tested the screen shows one empty state instead of
both sections.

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


LEDGER_ROWS = {"entries": [{"id": "h:000000000001", "statement": "a > b on quality in chemistry", "status": "unsupported",
                            "p": 0.5, "holdout_p": None, "effect": 0.1, "round": 0, "op": "domain",
                            "domain": "chemistry", "claim": None, "oracle": None, "n": 6, "design_hash": "d",
                            "parent": None, "notes": [], "supporting": [], "created": 1767268800.0,
                            "bh_significant": None}],
               "counts": {"unsupported": 1, "total": 1}}
EMPTY_KG = {"stats": {"nodes": 0, "edges": 0, "claims": 0, "candidates": 0, "domains": 0, "refuted": 0,
                      "campaign_findings": 0, "scored_objectives": 0}, "findings": [], "refuted": []}


def screen(fetch, actions=(), arg=""):
    mod = "data:text/javascript," + quote(_SCREEN % (WEB / "js" / "knowledge.js").as_uri())
    return run_case(mod, "screen", [arg], fetch=fetch, actions=list(actions))


def stat_pairs(tree):
    strip = find(tree, "div", cls="stats")
    return [(text_of(find(s, "span", cls="l")), text_of(find(s, "span", cls="n")))
            for s in find_all(strip, "div", cls="stat")]


# ---------------------------------------------------------------- screen frame
def test_graph_section_comes_first_with_an_updated_line():
    r = screen({"/kg": {"body": KG}, "/ledger": {"body": LEDGER}})
    h2 = [text_of(h) for h in find_all(r["tree"], "h2")]
    assert h2 == ["Knowledge graph", "Hypothesis ledger"]
    line = find(r["tree"], "p", cls="kg-updated")
    # a flex row with a gap: no separator character between the time and the button
    assert re.fullmatch(r"Updated \d\d:\d\d:\d\d", text_of(line["children"][0]))
    assert "·" not in text_of(line)
    assert find(line, "button")["attrs"]["type"] == "button" and text_of(find(line, "button")) == "Refresh"


def test_refresh_button_fetches_both_sections_again():
    r = screen({"/kg": {"body": KG}, "/ledger": {"body": LEDGER}},
               actions=[{"do": "click", "target": "p.kg-updated button"}])
    paths = [f["path"] for f in r["fetches"]]
    assert paths.count("/kg") == 2 and paths.count("/ledger") == 2


def test_updated_line_waits_for_a_successful_graph_load():
    r = screen({"/kg": {"status": 500, "body": {"detail": "kg.json is unreadable"}}, "/ledger": {"body": LEDGER}})
    # the time line says the refresh failed (never an 'Updated' time next to an error box)
    assert re.fullmatch(r"Refresh failed \d\d:\d\d:\d\d", text_of(find(r["tree"], "p", cls="kg-updated")["children"][0]))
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

# ---------------------------------------------------------------- stat tiles
def test_five_stat_tiles_read_the_kg_keys():
    tree = kg_view(KG)["tree"]
    # 'objectives' is the visible label; the rest of 'scored objectives' is visually hidden text
    assert stat_pairs(tree) == [("claims", "2"), ("refuted", "1"), ("scored objectives", "2"),
                                ("candidates", "4"), ("domains", "2")]
    tile = find_all(find(tree, "div", cls="stats"), "div", cls="stat")[2]
    assert tile["attrs"]["title"] == "scored objectives"
    assert text_of(find(tile, "span", cls="sr-only")) == "scored "


def test_nodes_and_edges_are_counted_in_the_sentence():
    r = kg_view(KG)
    note = text_of(find(r["tree"], "p", cls="kg-contents"))
    assert note == ("The graph holds 12 nodes and 20 edges: only results the oracle has tested (promoted claims, "
                    "refuted claims and campaign findings). Proposals that were never tested are not in it.")
    one = text_of(find(kg_view({**KG, "stats": {**STATS, "nodes": 1, "edges": 1}})["tree"], "p", cls="kg-contents"))
    assert one.startswith("The graph holds 1 node and 1 edge: ")


def test_campaign_findings_are_named_in_the_sentence_only_when_there_are_some():
    tree = kg_view({**KG, "stats": {**STATS, "campaign_findings": 3}})["tree"]
    assert "campaign findings" not in dict(stat_pairs(tree))
    assert text_of(find(tree, "p", cls="kg-contents")).endswith(" 3 of the nodes are campaign findings.")
    assert "of the nodes" not in text_of(find(kg_view(KG)["tree"], "p", cls="kg-contents"))


def test_unlisted_stat_keys_still_show_with_spaces():
    tree = kg_view({**KG, "stats": {"nodes": 1, "new_kind": 5}})["tree"]
    assert dict(stat_pairs(tree)) == {"new kind": "5"}
    assert text_of(find(tree, "p", cls="kg-contents")).startswith("The graph holds 1 node: only results")


def test_sentence_without_counts_keeps_the_plain_wording():
    r = kg_view({**KG, "stats": None})
    assert find_all(r["tree"], "div", cls="stats") == []
    assert text_of(find(r["tree"], "p", cls="kg-contents")) == (
        "The graph holds only results the oracle has tested: promoted claims, refuted claims and campaign findings. "
        "Proposals that were never tested are not in it.")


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
    # every kind gets the same oracle label (dom.js oracleChip), not a parenthetical
    h3 = find(pep, "h3")
    assert text_of(h3).startswith("peptides · helix ") and "(" not in text_of(h3)
    assert find(h3, "span", cls="chip")["attrs"]["title"] == HEURISTIC["label"]
    assert find_all(pep, "span", cls="chip-warn") == [] and find_all(pep, "p", cls="warn") == []


def test_card_subtitle_and_contents_line():
    r = kg_view(KG)
    assert "Best mean oracle scores among candidates in promoted claims (0 to 1, higher is better)" in r["text"]
    assert "only results the oracle has tested" in r["text"]
    assert "Proposals that were never tested are not in it." in r["text"]
    assert "the graph does not record which oracle produced a score" in r["text"]
    assert "Best candidates by oracle mean" not in r["text"]


def test_card_without_an_oracle_keeps_the_plain_title():
    card = {"domain": "chemistry", "objective": "quality", "best": [["CCO", 0.9]]}
    r = kg_view({"stats": {}, "findings": [card], "refuted": []})
    assert text_of(find(r["tree"], "h3")) == "chemistry · quality"
    assert "does not record which oracle" not in r["text"]


def test_empty_graph_says_so_without_a_mark():
    r = kg_view({"stats": {"nodes": 0}, "findings": [], "refuted": []})
    empty = find(r["tree"], "div", cls="empty")
    assert text_of(empty) == "No promoted claims in the graph yet. A run that promotes a claim adds one."
    assert find_all(empty, "span", cls="lx") == []


def test_the_counts_are_a_stats_strip_and_the_refuted_table_stacks():
    tree = kg_view(KG)["tree"]
    assert "kg-stats" in find(tree, "div", cls="stats")["attrs"]["class"]
    assert find_all(tree, "div", cls="meta") and all("nodes" not in text_of(m) for m in find_all(tree, "div", cls="meta"))
    assert "table-stack" in find(tree, "div", cls="table-wrap")["attrs"]["class"]


# ---------------------------------------------------------------- refuted table
def headers(tree):
    return [text_of(th) for th in find_all(tree, "th")]


def test_refuted_cells_carry_their_column_class():
    refuted = [
        {"domain": "chemistry", "subject": "CCO", "objective": "quality", "reason": "r1"},
        {"domain": "peptides", "subject": "AAKA", "objective": "helix", "reason": "r2"},
    ]
    tree = kg_view({"stats": {}, "findings": [], "refuted": refuted})["tree"]
    row = find_all(find(tree, "tbody"), "tr")[0]
    assert [td["attrs"]["class"] for td in find_all(row, "td")] == ["kg-c-domain", "kg-c-subject", "kg-c-objective", "kg-c-reason"]


def test_refuted_table_drops_constant_and_repeated_columns():
    tree = kg_view(KG)["tree"]
    assert headers(tree) == ["Subject"]
    shared = [text_of(m) for m in find_all(tree, "div", cls="meta")][0]
    assert "domain chemistry" in shared and "reason failed held-out replication" in shared
    assert "objective" not in shared                 # every subject already names it


def test_refuted_table_keeps_columns_that_vary():
    refuted = [
        {"domain": "chemistry", "subject": "CCO", "objective": "quality", "reason": "did not reproduce across 3 seeds"},
        {"domain": "peptides", "subject": "AAKA > GGG on helix in peptides", "objective": "helix",
         "reason": "failed held-out replication"},
    ]
    tree = kg_view({"stats": {}, "findings": [], "refuted": refuted})["tree"]
    assert headers(tree) == ["Domain", "Subject", "Objective", "Reason"]


def test_constant_objective_not_named_by_the_subject_moves_above_the_table():
    refuted = [
        {"domain": "chemistry", "subject": "CCO", "objective": "quality", "reason": "r1"},
        {"domain": "peptides", "subject": "CCN", "objective": "quality", "reason": "r2"},
    ]
    tree = kg_view({"stats": {}, "findings": [], "refuted": refuted})["tree"]
    assert headers(tree) == ["Domain", "Subject", "Reason"]
    assert "objective quality" in text_of(find_all(tree, "div", cls="meta")[-1])


@pytest.mark.parametrize("kg", [{}, {"stats": None, "findings": None, "refuted": None}])
def test_missing_fields_render_without_error(kg):
    r = kg_view(kg)
    assert r["ok"]
    assert "No promoted claims in the graph yet." in r["text"]


# ---------------------------------------------------------------- empty states
def sections(tree):
    return {text_of(find(s, "h2")): s for s in find_all(tree, "section")}


def test_nothing_tested_shows_one_empty_state_for_the_screen():
    r = screen({"/kg": {"body": EMPTY_KG}, "/ledger": {"body": LEDGER}})
    secs = sections(r["tree"])
    assert all("hidden" in s["attrs"] for s in secs.values())
    visible = [e for e in find_all(r["tree"], cls="empty")
               if not any(e in find_all(s) for s in secs.values())]
    assert len(find_all(r["tree"], cls="empty")) == 1 and len(visible) == 1
    box = visible[0]
    assert text_of(box) == ("Nothing has been tested yet. Start a research run; its results appear here as a ledger "
                            "and a knowledge graph.")
    assert find(box, "a")["attrs"]["href"] == "#research"
    assert find_all(box, "span", cls="lx")                          # the empty-ledger mark
    assert find_all(r["tree"], "div", cls="stats") == []
    assert "hidden" not in find(r["tree"], "div", cls="kg-nothing")["attrs"]


def test_ledger_entries_with_an_empty_graph_keep_the_graph_box():
    r = screen({"/kg": {"body": EMPTY_KG}, "/ledger": {"body": LEDGER_ROWS}})
    secs = sections(r["tree"])
    assert not any("hidden" in s["attrs"] for s in secs.values())
    assert "hidden" in find(r["tree"], "div", cls="kg-nothing")["attrs"]
    box = find(secs["Knowledge graph"], "div", cls="empty")
    assert text_of(box) == "No promoted claims in the graph yet. A run that promotes a claim adds one."
    assert find_all(secs["Hypothesis ledger"], "tr", data_id="h:000000000001")


def test_errors_stay_in_their_own_section():
    r = screen({"/kg": {"status": 500, "body": {"detail": "kg.json is unreadable"}}, "/ledger": {"body": LEDGER}})
    secs = sections(r["tree"])
    assert not any("hidden" in s["attrs"] for s in secs.values())
    assert "kg.json is unreadable" in text_of(find(secs["Knowledge graph"], "div", cls="error"))
    assert "ledger is empty" in text_of(secs["Hypothesis ledger"])
    r = screen({"/kg": {"body": EMPTY_KG}, "/ledger": {"status": 500, "body": {"detail": "ledger.json is unreadable"}}})
    secs = sections(r["tree"])
    assert "ledger.json is unreadable" in text_of(find(secs["Hypothesis ledger"], "div", cls="error"))
    assert find_all(secs["Knowledge graph"], "div", cls="error") == []


def test_a_refresh_leaves_the_empty_state_once_something_is_tested():
    r = screen({"/kg": [{"body": EMPTY_KG}, {"body": KG}], "/ledger": [{"body": LEDGER}, {"body": LEDGER_ROWS}]},
               actions=[{"do": "click", "target": "p.kg-updated button"}])
    secs = sections(r["tree"])
    assert not any("hidden" in s["attrs"] for s in secs.values())
    assert "hidden" in find(r["tree"], "div", cls="kg-nothing")["attrs"]
    assert find_all(r["tree"], cls="empty") == []
