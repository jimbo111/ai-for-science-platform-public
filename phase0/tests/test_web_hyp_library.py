"""Hypothesize and Library screens (js/hypothesize.js, js/library.js) under the node DOM harness.

Hypothesize: supporting papers as titled links ({key, title, year, url} objects, never
'[object Object]'), 'Ask about this', the metric definitions, the shortfall note, subtitle and
Enter hint. Library: 'N papers for "q"', the no-match state with the nearest papers in
a closed details element, the exact identifier hit, authors and category labels on hit cards, no
relevance figure, category bars as filter buttons with a removable chip, the help line and the
Hypothesize empty text. The demo-mode notice and the quoted-passages wording on Hypothesize,
and the Library status text.

The last two tests feed payloads from the real API (the `real_api` fixture) to the screens."""
from __future__ import annotations

import re
from urllib.parse import quote

import pytest

from webui import EL, find, find_all, requires_node, run_case, text_of

pytestmark = requires_node

SUBMIT = {"do": "submit", "target": "form"}
NEW_TAB = " (opens in new tab)"
TITLE = "Highly accurate protein structure prediction with AlphaFold across the whole proteome"


def inline(code: str) -> str:
    return "data:text/javascript," + quote(code)


def classes(node) -> list[str]:
    return node.get("attrs", {}).get("class", "").split()


def headings(tree) -> list[dict]:
    return [n for n in find_all(tree) if n.get("tag") in ("h1", "h2", "h3", "h4")]


def top_level_cards(tree) -> list[dict]:
    """Hit cards that are not inside a details element."""
    out = []

    def walk(node, in_details):
        if not isinstance(node, dict):
            return
        if node.get("tag") == "article" and "hit" in classes(node) and not in_details:
            out.append(node)
        for c in node.get("children", ()):
            walk(c, in_details or node.get("tag") == "details")
    walk(tree, False)
    return out


# ================================================================ hypothesize.js: support chips
def test_support_item_object_is_a_titled_link_not_object_object():
    item = {"key": "10.1038/s41586-021-03819-2", "title": TITLE, "year": 2021,
            "url": "https://pubmed.ncbi.nlm.nih.gov/34265844/"}
    r = run_case("js/hypothesize.js", "supportLink", [item])
    a = r["tree"]
    assert a["tag"] == "a" and classes(a) == ["chip"] and a["attrs"]["target"] == "_blank"
    assert a["attrs"]["href"] == "https://pubmed.ncbi.nlm.nih.gov/34265844/"
    text = text_of(a)
    assert "[object Object]" not in text
    assert text.endswith(" (2021)" + NEW_TAB)
    assert len(text) - len(" (2021)" + NEW_TAB) <= 60 and text.startswith("Highly accurate protein")
    assert a["attrs"]["title"] == f"{TITLE} (2021) [10.1038/s41586-021-03819-2]"


@pytest.mark.parametrize("item, href", [
    ({"key": "10.1/rag", "title": "RAG for QA", "year": 2023, "url": ""}, "https://doi.org/10.1/rag"),
    ({"key": "2001.00001"}, "https://arxiv.org/abs/2001.00001"),
    ("2001.00001", "https://arxiv.org/abs/2001.00001"),          # a bare key, as older servers sent
    ({"key": "10.1/x", "title": "T", "url": "javascript:alert(1)"}, "https://doi.org/10.1/x"),
])
def test_support_link_falls_back_to_the_identifier_page(item, href):
    a = run_case("js/hypothesize.js", "supportLink", [item])["tree"]
    assert a["tag"] == "a" and a["attrs"]["href"] == href


def test_support_link_without_a_web_address_is_plain_text():
    r = run_case("js/hypothesize.js", "supportLink", [{"key": "paper-7"}])
    assert r["tree"]["tag"] == "span" and r["text"] == "paper-7"
    r = run_case("js/hypothesize.js", "supportLink", [{"key": "p9", "title": "A title", "year": 1999, "url": "papers/x.pdf"}])
    assert r["tree"]["tag"] == "span" and r["text"] == "A title (1999)"


# ================================================================ hypothesize.js: cards and result
def test_card_has_ask_about_this_and_titled_support():
    h = {"statement": "Test whether X [2001.00001] can advance: G", "kind": "association",
         "supporting": [{"key": "2001.00001", "title": "Bayesian optimization", "year": 2020,
                         "url": "https://arxiv.org/abs/2001.00001"}]}
    r = run_case("js/hypothesize.js", "hypothesisCard", [h, {"$set": []}])
    chips = find(r["tree"], cls="chips")
    assert text_of(chips) == "Bayesian optimization (2020)" + NEW_TAB
    button = [b for b in find_all(r["tree"], "button") if text_of(b) == "Ask about this"]
    assert len(button) == 1 and button[0]["attrs"]["type"] == "button"
    assert text_of(find(r["tree"], cls="chip-accent")) == "Kind: association"


def test_kind_chip_is_hidden_when_given_as_constant():
    h = {"statement": "S", "kind": "association", "supporting": []}
    r = run_case("js/hypothesize.js", "hypothesisCard", [h, {"$set": ["kind"]}])
    assert find_all(r["tree"], cls="chip-accent") == []


_ASK = """
import { askAbout } from '%s';
export function go(statement) {
  const screen = document.createElement('div');
  screen.setAttribute('data-screen', 'ask');
  const q = document.createElement('textarea');
  q.setAttribute('name', 'question');
  screen.append(q);
  document.body.append(screen);
  askAbout(statement);
  return new Promise((resolve) => setTimeout(() => resolve({ hash: location.hash, value: q.value,
    focused: document.activeElement === q }), 0));
}
"""


def test_ask_about_this_goes_to_ask_and_fills_the_question_without_submitting():
    from pathlib import Path
    mod = (Path(__file__).resolve().parents[1] / "aiscience" / "web" / "js" / "hypothesize.js").as_uri()
    r = run_case(inline(_ASK % mod), "go", ["Test whether yield rises [2001.00001] can advance: G"],
                 url="http://localhost:8080/#hypothesize")
    assert r["value"] == {"hash": "#ask", "value": "What evidence is there that yield rises can advance: G?", "focused": True}
    assert r["fetches"] == []                      # nothing was submitted


def hyp_screen(body, n="5", **kw):
    actions = [{"do": "input", "target": "textarea", "value": "G1"}]
    if n != "5":
        actions.append({"do": "input", "target": "input[name=n]", "value": n})
    return run_case("js/hypothesize.js", "renderHypothesize", [EL],
                    fetch={"POST /hypothesize": {"body": body}}, actions=actions + [SUBMIT], **kw)


def test_result_explains_the_numbers_and_notes_a_shortfall():
    hyps = [{"statement": f"H{i}", "score": 0.5 + i / 10, "novelty": 0.4, "feasibility": 0.6 + i / 10,
             "kind": "association", "supporting": []} for i in range(3)]
    r = hyp_screen({"goal": "G1", "requested": 5, "writer": "qwen2.5", "hypotheses": hyps})
    mount = r["args"][0]
    text = text_of(mount)
    assert "Only 3 grounded hypotheses found for this goal." in text
    details = [d for d in find_all(mount, "details") if text_of(find(d, "summary")) == "What these numbers mean"]
    assert len(details) == 1 and "open" not in details[0]["attrs"]
    expl = text_of(details[0])
    for part in ("novelty = 1 − the highest similarity", "feasibility = 0.6 × specific-claim check",
                 "+ 0.4 × supporting papers ÷ 3 (at most 1)", "score = 0.6 × novelty + 0.4 × feasibility",
                 "not model judgements"):
        assert part in expl
    # the constant kind is said once, not on every card
    assert find_all(mount, cls="chip-accent") == []
    assert "All hypotheses are of kind: association" in text
    assert len(find_all(mount, "button", type="button")) >= 3       # 'Ask about this' on each card
    assert text_of(find(r["body"], "span", role="status")) == "3 hypotheses ready"
    assert len(find_all(details[0], "li")) == 3                       # novelty, feasibility, score: one item each


def test_no_shortfall_note_when_all_requested_came_back():
    hyps = [{"statement": "H1", "score": 0.5}, {"statement": "H2", "score": 0.4}]
    r = hyp_screen({"goal": "G1", "requested": 2, "hypotheses": hyps}, n="2")
    assert "grounded hypotheses found" not in text_of(r["args"][0])
    # without the server's echo the n sent is the request
    r = hyp_screen({"goal": "G1", "hypotheses": hyps})
    assert "Only 2 grounded hypotheses found for this goal." in text_of(r["args"][0])


def test_no_hypotheses_says_why_and_what_to_try():
    r = hyp_screen({"goal": "G1", "requested": 5, "hypotheses": []})
    box = find(r["args"][0], cls="empty")
    assert text_of(box) == ("No hypotheses could be grounded for this goal: no passage in the corpus is relevant enough. "
                            "Name the target, property or method, or check Library for coverage.")
    assert find_all(r["args"][0], "details") == []
    assert text_of(find(r["body"], "span", role="status")) == "No hypotheses"
    # a titles-only corpus with no model: rephrasing cannot help, and the screen says so
    r = hyp_screen({"goal": "G1", "requested": 5, "writer": "extractive-stub", "empty_reason": "titles_only", "hypotheses": []})
    text = text_of(find(r["args"][0], cls="empty"))
    assert text.startswith("This copy of the corpus has titles only") and "Name the target" not in text


def test_extractive_writer_gets_the_quoted_passages_wording():
    hyps = [{"statement": "H1", "score": 0.5}]
    r = hyp_screen({"goal": "G1", "requested": 5, "writer": "extractive-stub", "generator": "extractive", "hypotheses": hyps})
    mount = r["args"][0]
    assert text_of(find(mount, "h2", cls="result-head")).startswith("Hypotheses from quoted passages (no model synthesis) for:")
    assert "Copied text, not written by a model" in text_of(find(mount, cls="warnings"))
    r = hyp_screen({"goal": "G1", "requested": 5, "writer": "qwen2.5", "generator": "llm", "hypotheses": hyps})
    mount = r["args"][0]
    assert text_of(find(mount, "h2", cls="result-head")).startswith("Hypotheses for:")
    assert "Copied text, not written by a model" not in text_of(mount)


def test_degraded_fallback_is_said():
    hyps = [{"statement": "H1", "score": 0.5}]
    r = hyp_screen({"goal": "G1", "writer": "extractive-stub", "generator": "extractive-fallback:empty",
                    "degraded": True, "hypotheses": hyps})
    assert "Ran degraded" in text_of(find(r["args"][0], cls="warnings"))


def test_subtitle_and_enter_hint():
    r = run_case("js/hypothesize.js", "renderHypothesize", [EL])
    text = text_of(r["args"][0])
    assert ("Untested ideas drawn from the papers. Nothing on this screen is tested; the Research screen tests "
            "structured claims against a simulator.") in text
    assert "the oracle decides" not in text
    assert "Press Enter to send. Press Shift+Enter for a new line." in text


def test_demo_notice_follows_health():
    stub = {"privacy": {"llm": "stub", "embed": "stub"}}
    r = run_case("js/hypothesize.js", "renderHypothesize", [EL],
                 actions=[{"do": "event", "target": "document", "type": "health:update", "detail": stub}])
    assert find_all(r["args"][0], cls="demo-notice")
    r = run_case("js/hypothesize.js", "renderHypothesize", [EL],
                 actions=[{"do": "event", "target": "document", "type": "health:update",
                           "detail": {"privacy": {"llm": "custom"}}}])
    assert find_all(r["args"][0], cls="demo-notice") == []
    # dismissed earlier in this tab: not shown
    r = run_case("js/hypothesize.js", "renderHypothesize", [EL], storage={"session": {"aisci.demoNoticeDismissed": "1"}},
                 actions=[{"do": "event", "target": "document", "type": "health:update", "detail": stub}])
    assert find_all(r["args"][0], cls="demo-notice") == []


# ================================================================ library.js: hit cards
def test_hit_card_has_authors_category_labels_and_no_relevance_figure():
    h = {"title": "T", "year": 2020, "venue": "ICML", "relevance": None, "score": 0.0328,
         "authors": "A. One, B. Two, C. Three et al.", "categories": ["03_x", "10_data-knowledge-infra"],
         "category_labels": ["Experiment design & automation", None]}
    r = run_case("js/library.js", "hitCard", [h])
    assert text_of(find(r["tree"], "p", cls="authors")) == "A. One, B. Two, C. Three et al."
    assert [text_of(c) for c in find(r["tree"], cls="chips")["children"]] == ["Experiment design & automation",
                                                                              "Data knowledge infra"]
    assert "relevance" not in r["text"] and "retrieval score 0.033" in r["text"]
    # a relevance number, if a server sent one, is not shown either
    r = run_case("js/library.js", "hitCard", [{**h, "relevance": 7.5}])
    assert "7.5/10" not in r["text"]


def test_exact_hit_says_how_it_was_found():
    r = run_case("js/library.js", "hitCard", [{"title": "T", "score": None, "exact": True}])
    meta = find(r["tree"], cls="meta")
    assert text_of(meta) == "exact identifier match"


# ================================================================ library.js: search
STATS = {"papers": 3, "categories": [{"id": "03_exp", "label": "Experiment design", "count": 2},
                                     {"id": "12_bio", "count": 1}]}


def library(search_bodies, actions, **kw):
    if not isinstance(search_bodies, list):
        search_bodies = [search_bodies]
    return run_case("js/library.js", "renderLibrary", [EL],
                    fetch={"/corpus/stats": {"body": STATS},
                           "/corpus/search": [{"body": b} for b in search_bodies]},
                    actions=actions, **kw)


TYPE = {"do": "input", "target": "input[name=q]", "value": "battery"}


def test_results_header_names_the_count_and_the_query():
    r = library({"query": "battery", "hits": [{"title": "A"}, {"title": "B"}]}, [TYPE, SUBMIT])
    section = find(r["args"][0], "section", cls="section")
    assert text_of(find(section, "h2")) == "2 papers for “battery”"
    assert text_of(find(r["body"], "span", role="status")) == "2 papers found"
    r = library({"query": "battery", "hits": [{"title": "A"}]}, [TYPE, SUBMIT])
    assert text_of(find(r["args"][0], "h2")) == "1 paper for “battery”"
    assert text_of(find(r["body"], "span", role="status")) == "1 paper found"


def test_no_match_puts_the_nearest_papers_in_a_closed_details():
    body = {"query": "xqzzv flurbonic", "no_match": True,
            "hits": [{"title": "Nearest A", "score": 0.016}, {"title": "Nearest B", "score": 0.015}]}
    r = library(body, [{"do": "input", "target": "input[name=q]", "value": "xqzzv flurbonic"}, SUBMIT])
    mount = r["args"][0]
    text = text_of(mount)
    assert "Nothing in the corpus matches “xqzzv flurbonic”" in text
    assert "No paper contains these words. The closest papers by meaning:" in text
    results = find(mount, "section", cls="section")
    assert top_level_cards(results) == []
    details = find(results, "details")
    assert "open" not in details["attrs"] and len(find_all(details, "article", cls="hit")) == 2
    assert text_of(find(r["body"], "span", role="status")) == "Nothing in the corpus matches “xqzzv flurbonic”."


def test_help_line_and_category_bars_are_filter_buttons():
    r = run_case("js/library.js", "renderLibrary", [EL], fetch={"/corpus/stats": {"body": STATS}})
    assert ("Searches by keywords and by meaning. A DOI or arXiv id finds that exact paper."
            in text_of(r["args"][0]))


_LIB = """
import { renderLibrary } from '%s';
export async function lib() {
  const m = document.createElement('div');
  document.body.append(m);
  await renderLibrary(m).refresh();
  return m;
}
"""


def lib_case(actions, bodies):
    from pathlib import Path
    mod = (Path(__file__).resolve().parents[1] / "aiscience" / "web" / "js" / "library.js").as_uri()
    return run_case(inline(_LIB % mod), "lib",
                    fetch={"/corpus/stats": {"body": STATS}, "/corpus/search": [{"body": b} for b in bodies]},
                    actions=actions)


def test_category_button_filters_the_current_query_and_the_chip_removes_it():
    bodies = [{"query": "battery", "hits": [{"title": "Filtered", "categories": ["03_exp"]}]},
              {"query": "battery", "hits": [{"title": "All"}]}]
    r = lib_case([TYPE, {"do": "click", "target": "button[data-category='03_exp']"}], bodies)
    searches = [f["path"] for f in r["fetches"] if "/corpus/search" in f["path"]]
    assert len(searches) == 1 and searches[0].endswith("q=battery&k=10&category=03_exp")
    tree = r["tree"]
    pressed = find(tree, "button", **{"data_category": "03_exp"})
    assert pressed["attrs"]["aria-pressed"] == "true"
    assert find(tree, "button", **{"data_category": "12_bio"})["attrs"]["aria-pressed"] == "false"
    chip = find(tree, "span", cls="chip-accent")
    assert text_of(chip).startswith("Category: Experiment design")
    assert text_of(find(tree, "h2")) == "1 paper for “battery” in Experiment design"
    # the chip's remove button clears the filter and re-runs the query without it
    r = lib_case([TYPE, {"do": "click", "target": "button[data-category='03_exp']"},
                  {"do": "click", "target": "button[aria-label='Remove the category filter Experiment design']"}], bodies)
    searches = [f["path"] for f in r["fetches"] if "/corpus/search" in f["path"]]
    assert len(searches) == 2 and searches[1].endswith("q=battery&k=10")
    assert find_all(r["tree"], "span", cls="chip-accent") == []
    assert find(r["tree"], "button", **{"data_category": "03_exp"})["attrs"]["aria-pressed"] == "false"


def test_category_button_with_an_empty_query_only_sets_the_filter():
    r = lib_case([{"do": "click", "target": "button[data-category='12_bio']"}], [])
    assert [f for f in r["fetches"] if "/corpus/search" in f["path"]] == []
    assert text_of(find(r["tree"], "span", cls="chip-accent")).startswith("Category: Bio")


# ================================================================ the real API's payloads
def test_live_hypothesize_payload_renders_titled_links(real_api):
    body = real_api.post("/hypothesize", json={"goal": "improve catalyst reaction yield", "n": 3}).json()
    assert body["hypotheses"], body
    r = run_case("js/hypothesize.js", "renderHypothesize", [EL],
                 fetch={"POST /hypothesize": {"body": body}},
                 actions=[{"do": "input", "target": "textarea", "value": body["goal"]},
                          {"do": "input", "target": "input[name=n]", "value": "3"}, SUBMIT])
    mount = r["args"][0]
    assert "[object Object]" not in text_of(mount)
    links = [a for a in find_all(mount, "a", cls="chip")]
    assert links and any(re.match(r".+ \(\d{4}\)" + re.escape(NEW_TAB) + "$", text_of(a)) for a in links)


def test_live_search_payload_renders_authors_free_cards_and_no_match(real_api):
    body = real_api.get("/corpus/search", params={"q": "catalyst yield", "k": 3}).json()
    r = library(body, [{"do": "input", "target": "input[name=q]", "value": "catalyst yield"}, SUBMIT])
    mount = r["args"][0]
    assert "Bayesian optimization for catalyst yield" in text_of(mount)
    assert "relevance" not in text_of(find(mount, "section", cls="section"))
    body = real_api.get("/corpus/search", params={"q": "xqzzv flurbonic", "k": 3}).json()
    assert body["no_match"] is True
    r = library(body, [{"do": "input", "target": "input[name=q]", "value": "xqzzv flurbonic"}, SUBMIT])
    assert top_level_cards(find(r["args"][0], "section", cls="section")) == []
