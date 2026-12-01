"""Hypothesize and Library screens (js/hypothesize.js, js/library.js) under the node DOM harness.

Hypothesize: one ranked column of cards (rank, kind as plain text, 'n of N', the finding as the
heading), supporting papers as a reference list of titled links ({key, title, year, url} objects,
never '[object Object]') with the rest behind 'N more', 'Ask about this', the metric definitions,
the weak-match and tie notes, the example goals, the titles-only panel, subtitle and Enter hint.
Library: 'Top N papers for "q"', 'Show 10 more' up to the cap, the no-match state with three
nearest papers and the rest in a closed details element, the exact identifier hit, the divided hit
list (rank, meta line, identifier with Copy for a DOI or arXiv id only, clamped passage, category
toggles), hits without a query word marked and counted, no relevance figure, the category select,
bars and removable chip kept in step, a category browse with an empty query (newest first, paged
by offset), the folded 'Corpus overview', the help line and the Hypothesize empty text. The demo-mode notice and the quoted-passages wording on Hypothesize,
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


def top_level_hits(tree) -> list[dict]:
    """Hit rows that are not inside a details element."""
    out = []

    def walk(node, in_details):
        if not isinstance(node, dict):
            return
        if node.get("tag") == "li" and "hit" in classes(node) and not in_details:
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
    assert a["tag"] == "a" and classes(a) == ["ref"] and a["attrs"]["target"] == "_blank"
    assert a["attrs"]["href"] == "https://pubmed.ncbi.nlm.nih.gov/34265844/"
    text = text_of(a)
    assert "[object Object]" not in text
    assert text == TITLE + NEW_TAB                       # the full title; .refs li clamps it to two lines
    assert a["attrs"]["title"] == f"{TITLE} (2021) [10.1038/s41586-021-03819-2]"
    li = run_case("js/hypothesize.js", "refItem", [item])["tree"]
    assert li["tag"] == "li" and text_of(find(li, "span", cls="ref-year")) == " 2021"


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
    assert r["tree"]["tag"] == "span" and r["text"] == "A title"


# ================================================================ hypothesize.js: cards and result
def test_card_has_ask_about_this_and_titled_support():
    h = {"statement": "Test whether X [2001.00001] can advance: G", "kind": "association",
         "supporting": [{"key": "2001.00001", "title": "Bayesian optimization", "year": 2020,
                         "url": "https://arxiv.org/abs/2001.00001"}]}
    r = run_case("js/hypothesize.js", "hypothesisCard", [h, {"$set": []}, {"rank": 2, "total": 5}])
    support = find(r["tree"], cls="support")
    assert text_of(find(support, "p", cls="refs-head")) == "Supporting papers (1)"
    assert text_of(find(support, "ul", cls="refs")) == "Bayesian optimization" + NEW_TAB + " 2020"
    button = [b for b in find_all(r["tree"], "button") if text_of(b) == "Ask about this"]
    assert len(button) == 1 and button[0]["attrs"]["type"] == "button"
    # the eyebrow row: rank, kind as plain muted text (never an accent chip); the position is
    # visually hidden text at the start of the heading, not a visible 'n of N'
    eyebrow = find(r["tree"], cls="hyp-eyebrow")
    assert text_of(find(eyebrow, cls="rank")) == "2" and text_of(find(eyebrow, cls="hyp-kind")) == "association"
    assert find_all(r["tree"], cls="hyp-pos") == []
    assert text_of(find(find(r["tree"], "h3"), "span", cls="sr-only")) == "Hypothesis 2 of 5: "
    assert find_all(r["tree"], cls="chip") == [] and find_all(r["tree"], cls="chip-accent") == []
    # order inside the card: eyebrow, title, metrics, rationale and Ask about this, supporting papers
    kids = [c["attrs"].get("class") or c["tag"] for c in r["tree"]["children"]]
    assert kids == ["hyp-eyebrow", "h3", "metrics", "hyp-actions", "support"]


def test_kind_is_hidden_when_given_as_constant():
    h = {"statement": "S", "kind": "association", "supporting": []}
    r = run_case("js/hypothesize.js", "hypothesisCard", [h, {"$set": ["kind"]}])
    assert find_all(r["tree"], cls="hyp-kind") == []


def test_an_extractive_statement_shows_the_finding_to_test():
    stmt = 'Test whether the finding "Pocket features raise accuracy…" [10.1/x] can advance: Improve affinity'
    h = {"statement": stmt, "kind": "association", "novelty": 0.5, "score": 0.6, "feasibility": 0.7,
         "rationale": "Pairs the goal with a passage.", "supporting": [{"key": "10.1/x", "title": "P", "year": 2021}]}
    r = run_case("js/hypothesize.js", "hypothesisCard", [h, {"$set": []}, {"rank": 1, "total": 1}])
    tree = r["tree"]
    assert text_of(find(tree, cls="hyp-label")) == "Finding to test"
    h3 = find(tree, "h3")
    assert text_of(h3) == "Hypothesis 1 of 1: Pocket features raise accuracy…" and "clamp-5" in classes(h3)
    assert "can advance" not in text_of(h3) and "[10.1/x]" not in text_of(h3)
    rationale = find(tree, "details", cls="rationale")
    assert text_of(find(rationale, "p", cls="statement")) == stmt
    assert text_of(find(rationale, "p", cls="prose")) == "Pairs the goal with a passage."
    # three labelled numbers with a neutral bar each
    cells = find_all(find(tree, cls="metrics"), cls="metric")
    assert [text_of(find(c, cls="metric-l")) for c in cells] == ["score", "novelty", "feasibility"]
    # novelty 0.5 with one supporting paper: built from a single passage, so novelty was not
    # assessed: words in place of the number, an empty bar, and the line saying 0.5 was used
    assert [text_of(find(c, cls="metric-v")) for c in cells] == ["0.60", "not assessed", "0.70"]
    assert "metric-na" in classes(find(cells[1], cls="metric-v"))
    assert find(find(cells[1], cls="bar"), "span")["attrs"]["style"].replace(" ", "") == "width:0%;"
    assert all(find(c, cls="bar-neutral") for c in cells)
    assert text_of(find(tree, "p", cls="single-passage")) == (
        "Based on a single passage; novelty not assessed (0.5 used in the score).")
    # two supporting papers: novelty was assessed and shows as a number
    r = run_case("js/hypothesize.js", "hypothesisCard", [dict(h, supporting=h["supporting"] * 2), {"$set": []}])
    cells = find_all(find(r["tree"], cls="metrics"), cls="metric")
    assert text_of(find(cells[1], cls="metric-v")) == "0.50" and find_all(r["tree"], cls="single-passage") == []


def test_an_off_topic_goal_gets_one_notice_with_the_shortfall_in_it():
    hyp = {"statement": "H", "score": 0.5, "novelty": 0.4, "feasibility": 0.6, "kind": "association", "supporting": []}
    r = hyp_screen({"goal": "Bake a cake", "requested": 5, "writer": "extractive-stub", "hypotheses": [hyp],
                    "top_relevance": 5.0, "relevance_method": "word-overlap", "relevance_weak": True})
    mount = r["args"][0]
    notes = find_all(mount, cls="warn")
    assert len(notes) == 1 and "off-topic" in classes(notes[0]) and find_all(mount, cls="weak-match") == []
    assert text_of(notes[0]) == ("Possibly off-topicThe best passage contains fewer than 70% of the content words in "
                                 "your goal. These findings may be about something else. Only 1 of 5 requested could "
                                 "be tied to a passage. Check Library for coverage.")
    assert find(notes[0], "a")["attrs"]["href"] == "#library"
    assert text_of(find(r["body"], "span", role="status")) == "1 hypothesis ready, 1 warning"
    # every one asked for came back: the notice has no shortfall sentence
    r = hyp_screen({"goal": "Bake a cake", "requested": 1, "writer": "extractive-stub", "hypotheses": [hyp],
                    "relevance_weak": True}, n="1")
    note = find(r["args"][0], cls="off-topic")
    assert "requested" not in text_of(note) and text_of(note).endswith("Check Library for coverage.")
    # on topic and the full count: no notice, no warning
    r = hyp_screen({"goal": "G", "requested": 1, "writer": "extractive-stub", "hypotheses": [hyp],
                    "relevance_weak": False}, n="1")
    assert find_all(r["args"][0], cls="warn") == [] and text_of(find(r["body"], "span", role="status")) == "1 hypothesis ready"


def test_only_three_supporting_papers_before_n_more():
    support = [{"key": f"200{i}.0000{i}", "title": f"Paper {i}", "year": 2020 + i} for i in range(1, 6)]
    r = run_case("js/hypothesize.js", "hypothesisCard", [{"statement": "S", "supporting": support}, {"$set": []}])
    box = find(r["tree"], cls="support")
    shown = [c for c in box["children"] if c.get("tag") == "ul"]
    assert len(shown) == 1 and len(find_all(shown[0], "li")) == 3
    more = find(box, "details", cls="refs-more")
    assert "open" not in more["attrs"] and text_of(find(more, "summary")) == "2 more"
    assert len(find_all(more, "li")) == 2
    assert text_of(find(box, "p", cls="refs-head")) == "Supporting papers (5)"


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
    weak = find(mount, cls="weak-match")
    assert "warn" in classes(weak) and text_of(find(weak, "b")) == "Weak match"
    assert text_of(weak) == ("Weak matchOnly 3 of 5 requested could be tied to a passage. The corpus may not cover "
                             "this goal; check Library for coverage.")
    assert find(weak, "a")["attrs"]["href"] == "#library"
    details = [d for d in find_all(mount, "details") if text_of(find(d, "summary")) == "What these numbers mean"]
    assert len(details) == 1 and "open" not in details[0]["attrs"]
    expl = text_of(details[0])
    for part in ("novelty = 1 − the highest similarity", "feasibility = 0.6 × specific-claim check",
                 "+ 0.4 × supporting papers ÷ 3 (at most 1)", "score = 0.6 × novelty + 0.4 × feasibility",
                 "not model judgements",
                 "kind = how the hypothesis was formed; association means a goal paired with a finding, with no causal claim."):
        assert part in expl
    # the kind is plain text on each card, never a line above the list or an accent chip
    assert find_all(mount, cls="chip-accent") == [] and "All hypotheses are of kind" not in text
    assert [text_of(k) for k in find_all(mount, cls="hyp-kind")] == ["association"] * 3
    assert len(find_all(mount, "button", type="button")) >= 3       # 'Ask about this' on each card
    assert text_of(find(r["body"], "span", role="status")) == "3 hypotheses ready, 1 warning"
    assert len(find_all(details[0], "li")) == 4                       # novelty, feasibility, score, kind
    # one ranked column, the definitions directly above it
    result = find(mount, cls="hyp-result")
    kids = [c["attrs"].get("class") or c["tag"] for c in result["children"]]
    assert kids[-2:] == ["metrics-help", "hyp-list"]
    assert [text_of(find(find(li, "h3"), cls="sr-only")) for li in find(result, "ol", cls="hyp-list")["children"]] == [
        "Hypothesis 1 of 3: ", "Hypothesis 2 of 3: ", "Hypothesis 3 of 3: "]
    assert "Scores are nearly tied" not in text


def test_tied_scores_are_said_to_carry_no_order():
    hyps = [{"statement": f"H{i}", "score": 0.671 - i / 1000, "supporting": []} for i in range(3)]
    r = hyp_screen({"goal": "G1", "requested": 3, "hypotheses": hyps}, n="3")
    assert text_of(find(r["args"][0], "p", cls="tied")) == "Scores are nearly tied; the order is not meaningful."


def test_no_shortfall_note_when_all_requested_came_back():
    hyps = [{"statement": "H1", "score": 0.5}, {"statement": "H2", "score": 0.4}]
    r = hyp_screen({"goal": "G1", "requested": 2, "hypotheses": hyps}, n="2")
    assert find_all(r["args"][0], cls="weak-match") == []
    # without the server's echo the n sent is the request
    r = hyp_screen({"goal": "G1", "hypotheses": hyps})
    assert "Only 2 of 5 requested could be tied to a passage." in text_of(find(r["args"][0], cls="weak-match"))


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
    assert text == ('This copy of the corpus has titles only, so hypotheses need a language model '
                    '(see "Connect a local model (Ollama)" in phase0/README.md).')


def test_extractive_writer_gets_the_quoted_passages_wording():
    hyps = [{"statement": "H1", "score": 0.5}]
    r = hyp_screen({"goal": "G1", "requested": 5, "writer": "extractive-stub", "generator": "extractive", "hypotheses": hyps})
    mount = r["args"][0]
    head = find(mount, "h2", cls="result-head")
    assert text_of(find(head, cls="eyebrow")) == "Hypotheses from quoted passages" and text_of(find(head, cls="echo")) == "“G1”"
    assert "no model synthesis" not in text_of(head)
    note = [w for w in find_all(find(mount, cls="warnings"), cls="warning") if "Copied text" in text_of(w)]
    assert len(note) == 1 and "note" in classes(note[0])          # a standing note, not amber
    r = hyp_screen({"goal": "G1", "requested": 5, "writer": "qwen2.5", "generator": "llm", "hypotheses": hyps})
    mount = r["args"][0]
    assert text_of(find(find(mount, "h2", cls="result-head"), cls="eyebrow")) == "Hypotheses"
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


GOAL_EXAMPLES = ["Improve protein-ligand binding affinity prediction",
                 "Predict blood-brain barrier permeability of small molecules",
                 "Speed up Bayesian optimization for materials discovery"]


def test_example_goals_fill_the_goal_without_sending():
    r = run_case("js/hypothesize.js", "renderHypothesize", [EL])
    mount = r["args"][0]
    assert text_of(find(mount, "p", cls="examples-lead")) == "Name a target, property or method. For example:"
    group = find(mount, cls="examples")
    assert group["attrs"]["aria-label"] == "Example goals"
    assert [text_of(b) for b in find_all(group, "button")] == GOAL_EXAMPLES
    assert run_case("js/hypothesize.js", "GOAL_EXAMPLES")["value"] == GOAL_EXAMPLES
    r = run_case("js/hypothesize.js", "renderHypothesize", [EL], actions=[{"do": "click", "target": ".examples button"}])
    assert find(r["args"][0], "textarea", name="goal")["value"] == GOAL_EXAMPLES[0]
    assert text_of(find(r["args"][0], role="status")) == "Filled in. Press Generate to send."
    assert r["fetches"] == []


def test_form_row_order_and_inline_errors():
    r = run_case("js/hypothesize.js", "renderHypothesize", [EL], fetch={}, actions=[SUBMIT])
    form = find(r["args"][0], "form")
    assert "novalidate" in form["attrs"] and find(form, "textarea")["attrs"]["enterkeyhint"] == "send"
    kids = find(form, cls="ask-actions")["children"]
    assert text_of(kids[0]) == "Generate" and text_of(find(kids[1], "span")) == "Hypotheses" and find(kids[2], role="status")
    assert find(form, "input", name="n")["attrs"]["inputmode"] == "numeric"
    assert r["fetches"] == []
    assert text_of(find(r["body"], "p", cls="field-error")) == "Enter a research goal."
    assert find_all(r["body"], "div", cls="error") == []


TITLES_ONLY = {"privacy": {"llm": "stub", "embed": "stub"}, "corpus": {"titles_only": True}}


def test_titles_only_copy_shows_a_panel_and_generate_sends_nothing():
    health = {"do": "event", "target": "document", "type": "health:update", "detail": TITLES_ONLY}
    r = run_case("js/hypothesize.js", "renderHypothesize", [EL], fetch={},
                 actions=[health, {"do": "input", "target": "textarea", "value": "G1"}, SUBMIT])
    mount = r["args"][0]
    panel = find(mount, cls="unavailable")
    assert panel["attrs"]["id"] == "hyp-unavailable" and panel["attrs"]["tabindex"] == "-1"
    assert text_of(find(panel, "h2")) == "Not available on this copy"
    assert ("Hypotheses are built from abstract sentences or by a language model. This copy has titles only."
            in text_of(panel))
    link = find(panel, "a")
    assert link["attrs"]["href"] == "#ask" and text_of(link) == "Search titles for this goal in Ask"
    assert "button" in classes(link)
    how = find(panel, "p", cls="unavailable-how")             # body size: no muted class
    assert text_of(how) == ('To generate hypotheses, connect a model (see "Connect a local model (Ollama)" in '
                            'phase0/README.md) or use a corpus with abstracts (AISCI_CORPUS).')
    assert "muted" not in classes(how)
    assert "hidden" in find(mount, "span", cls="kbd-hint")["attrs"]   # no keyboard hint under a disabled form
    button = find(mount, "button", type="submit")
    assert button["attrs"]["aria-disabled"] == "true" and button["attrs"]["aria-describedby"] == "hyp-unavailable"
    assert find(mount, "textarea", name="goal")                    # the field stays
    assert "hidden" in find(mount, cls="hyp-examples")["attrs"]
    assert r["fetches"] == [] and r["active"]["id"] == "hyp-unavailable"
    assert text_of(find(mount, role="status")) == "Needs abstracts or a language model."
    assert find_all(mount, cls="demo-notice") == []
    # a /health with a model (or abstracts) brings the form back
    back = {"do": "event", "target": "document", "type": "health:update",
            "detail": {"privacy": {"llm": "custom"}, "corpus": {"titles_only": True}}}
    r = run_case("js/hypothesize.js", "renderHypothesize", [EL], fetch={"POST /hypothesize": {"body": {"hypotheses": []}}},
                 actions=[health, back, {"do": "input", "target": "textarea", "value": "G1"}, SUBMIT])
    mount = r["args"][0]
    assert find_all(mount, cls="unavailable") == [] and "aria-disabled" not in find(mount, "button", type="submit")["attrs"]
    assert len(r["fetches"]) == 1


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


# ================================================================ library.js: hits
def test_hit_card_has_authors_category_labels_and_no_relevance_figure():
    h = {"title": "T", "year": 2020, "venue": "ICML", "relevance": None, "score": 0.0328,
         "authors": "A. One, B. Two, C. Three et al.", "categories": ["03_x", "10_data-knowledge-infra"],
         "category_labels": ["Experiment design & automation", None]}
    r = run_case("js/library.js", "hitCard", [h, {"rank": 4}])
    t = r["tree"]
    assert t["tag"] == "li" and classes(t) == ["hit"]
    assert text_of(find(t, "p", cls="hit-meta")) == "A. One, B. Two, C. Three et al. · 2020 · ICML"
    assert [text_of(c) for c in find(t, cls="hit-tags")["children"]] == ["Experiment design & automation",
                                                                         "Data knowledge infra"]
    # the rank sits in the gutter, muted; the raw score is its title and visually hidden text
    rank = find(t, "span", cls="hit-rank")
    assert text_of(rank) == "4" and rank["attrs"]["title"] == "Retrieval score 0.033"
    assert text_of(find(t, "span", cls="sr-only")).strip() == "Retrieval score 0.033."
    assert "relevance" not in r["text"].replace("relevance judgement", "")
    # a relevance number, if a server sent one, is not shown either
    r = run_case("js/library.js", "hitCard", [{**h, "relevance": 7.5}])
    assert "7.5/10" not in r["text"]


def test_exact_hit_says_how_it_was_found():
    r = run_case("js/library.js", "hitCard", [{"title": "T", "score": None, "exact": True}, {"rank": 1}])
    meta = find(r["tree"], cls="meta")
    assert text_of(meta) == "exact identifier match"
    assert text_of(find(r["tree"], "span", cls="hit-rank")) == ""     # no rank and no score


def test_hit_shows_the_identifier_with_a_copy_button_and_a_clamped_snippet():
    h = {"title": "T", "key": "10.1234/abc", "snippet": "A passage cut in the middle of"}
    r = run_case("js/library.js", "hitCard", [h])
    key = find(r["tree"], "p", cls="hit-key")
    assert text_of(find(key, "code")) == "10.1234/abc"
    button = find(key, "button")
    assert text_of(button) == "Copy" and button["attrs"]["aria-label"] == "Copy the identifier 10.1234/abc"
    snip = find(r["tree"], "p", cls="snippet")
    assert "clamp-3" in classes(snip) and text_of(snip) == "A passage cut in the middle of…"
    r = run_case("js/library.js", "hitCard", [{**h, "snippet": "A whole sentence."}])
    assert text_of(find(r["tree"], "p", cls="snippet")) == "A whole sentence."


@pytest.mark.parametrize("key, shown", [("2402.03300", True), ("2402.03300v2", True), ("quant-ph/0204101", True),
                                        ("10.1038/s41586-021-03819-2", True),
                                        ("ttl:0123456789abcdef", False), ("my-cite-key", False)])
def test_the_identifier_line_is_only_for_a_doi_or_an_arxiv_id(key, shown):
    r = run_case("js/library.js", "hitCard", [{"title": "T", "key": key}])
    assert bool(find_all(r["tree"], "p", cls="hit-key")) is shown


def test_a_hit_without_a_query_word_is_marked_quietly():
    r = run_case("js/library.js", "hitCard", [{"title": "T", "matched": False, "year": 2020}, {"rank": 2}])
    t = r["tree"]
    assert classes(t) == ["hit", "hit-unmatched"]
    tag = find(find(t, "p", cls="hit-meta"), "span", cls="tag-unmatched")
    assert text_of(tag) == "no query words" and "embedding similarity only" in tag["attrs"]["title"]
    assert "tag" in classes(tag) and "chip-warn" not in classes(tag)
    for h in ({"title": "T", "matched": True}, {"title": "T"}, {"title": "T", "matched": False, "exact": True}):
        t = run_case("js/library.js", "hitCard", [h])["tree"]
        assert "hit-unmatched" not in classes(t) and find_all(t, cls="tag-unmatched") == []


def test_the_help_line_counts_the_hits_that_hold_a_query_word():
    hits = [{"title": "A", "matched": True}, {"title": "B", "matched": False}, {"title": "C", "matched": True}]
    r = run_case("js/library.js", "searchResults", [{"query": "q", "hits": hits}, "q", None])
    assert "2 of 3 contain your query words. The rest are nearest by embedding only." in r["text"]
    order = [text_of(find(li, "h3")) for li in find_all(find(r["tree"], "ol", cls="hit-list"), "li", cls="hit")]
    assert order == ["A", "B", "C"]                                # not reordered
    r = run_case("js/library.js", "searchResults", [{"query": "q", "hits": hits[:1]}, "q", None])
    assert "Ordered by keyword and embedding match." in r["text"] and "contain your" not in r["text"]


_COPY = """
import { hitCard } from '%s';
export async function go() {
  const said = [];
  Object.defineProperty(globalThis, 'navigator', { configurable: true,
    value: { clipboard: { writeText: async (t) => { said.push('wrote ' + t); } } } });
  const li = hitCard({ title: 'T', key: '2401.00001' }, { announce: (t) => said.push(t) });
  document.body.append(li);
  li.querySelector('button').click();
  await new Promise((r) => setTimeout(r, 0));
  return { said, label: li.querySelector('button').textContent };
}
"""


def test_copy_writes_the_identifier_and_announces_it():
    r = run_case(inline(_COPY % lib_url()), "go")
    assert r["value"] == {"said": ["wrote 2401.00001", "Copied"], "label": "Copied"}


# ================================================================ library.js: search
STATS = {"papers": 3, "categories": [{"id": "03_exp", "label": "Experiment design", "count": 2},
                                     {"id": "12_bio", "count": 1}]}


def lib_url() -> str:
    from pathlib import Path
    return (Path(__file__).resolve().parents[1] / "aiscience" / "web" / "js" / "library.js").as_uri()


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
    assert "Ordered by keyword and embedding match." in text_of(section)
    st = find(r["body"], "span", role="status")
    assert text_of(st) == "Showing the 2 closest papers" and "sr-only" in classes(st)
    r = library({"query": "battery", "hits": [{"title": "A"}]}, [TYPE, SUBMIT])
    assert text_of(find(r["args"][0], "h2")) == "1 paper for “battery”"
    assert text_of(find(r["body"], "span", role="status")) == "Showing the closest paper"
    # a full page reads as the top N
    ten = [{"title": f"P{i}"} for i in range(10)]
    r = library({"query": "battery", "hits": ten}, [TYPE, SUBMIT])
    assert text_of(find(r["args"][0], "h2")) == "Top 10 papers for “battery”"
    assert text_of(find(r["body"], "span", role="status")) == "Showing the 10 closest papers"
    hits = find(r["args"][0], "ol", cls="hit-list")
    assert [text_of(find(li, "span", cls="hit-rank")) for li in hits["children"]] == [str(i) for i in range(1, 11)]


def test_show_10_more_asks_for_10_more_up_to_the_cap():
    page = lambda n: {"query": "battery", "hits": [{"title": f"P{i}"} for i in range(n)]}  # noqa: E731
    more = {"do": "click", "target": "button.more-hits"}
    r = library([page(10), page(20), page(30)], [TYPE, SUBMIT, more, more])
    searches = [f["path"] for f in r["fetches"] if "/corpus/search" in f["path"]]
    assert [p.split("k=")[1] for p in searches] == ["10", "20", "30"]
    mount = r["args"][0]
    assert len(find_all(mount, "li", cls="hit")) == 30
    assert find_all(mount, "button", cls="more-hits") == []
    assert ("Showing the 30 closest papers. Narrow the query or pick a category to see others."
            in text_of(mount))
    # focus moves to the first new hit (the 21st after the second click); P20 has no link, so the row
    assert r["active"] and r["active"]["tag"] == "li" and "P20" in r["active"]["text"]
    # fewer than asked: nothing more to show
    r = library([page(10), page(14)], [TYPE, SUBMIT, more])
    assert find_all(r["args"][0], "button", cls="more-hits") == []
    assert "Narrow the query" not in text_of(r["args"][0])


def test_no_match_lists_three_nearest_papers_and_the_rest_in_a_closed_details():
    near = [{"title": f"Nearest {i}", "score": 0.016, "matched": False} for i in range(10)]
    body = {"query": "xqzzv flurbonic", "no_match": True, "hits": near}
    r = library(body, [{"do": "input", "target": "input[name=q]", "value": "xqzzv flurbonic"}, SUBMIT])
    mount = r["args"][0]
    text = text_of(mount)
    assert "Nothing in the corpus matches “xqzzv flurbonic”" in text
    assert "Check the spelling or try fewer words. Closest papers by meaning:" in text
    results = find(mount, "section", cls="section")
    assert [text_of(find(h, "h3")) for h in top_level_hits(results)] == ["Nearest 0", "Nearest 1", "Nearest 2"]
    details = find(results, "details")
    assert "open" not in details["attrs"] and len(find_all(details, "li", cls="hit")) == 7
    assert text_of(find(details, "summary")) == "Show 7 more"
    assert text_of(find(r["body"], "span", role="status")) == "Nothing in the corpus matches “xqzzv flurbonic”."
    # the heading already says none matches: no hit repeats it with the 'no query words' tag
    assert find_all(results, "li", cls="hit-unmatched") == [] and find_all(results, cls="tag-unmatched") == []


def test_titles_only_results_say_once_that_there_are_no_passages():
    r = run_case("js/library.js", "searchResults", [{"query": "q", "hits": [{"title": "A"}]}, "q", None, {"titlesOnly": True}])
    assert r["text"].count("This copy has titles only, so results show no passages.") == 1
    r = run_case("js/library.js", "searchResults", [{"query": "q", "hits": [{"title": "A"}]}, "q", None])
    assert "titles only" not in r["text"]


def test_help_line_and_category_bars_are_filter_buttons():
    r = run_case("js/library.js", "renderLibrary", [EL], fetch={"/corpus/stats": {"body": STATS}})
    assert ("Searches by keywords and by meaning. A DOI or arXiv id finds that exact paper."
            in text_of(r["args"][0]))
    form = find(r["args"][0], "form")
    assert "novalidate" in form["attrs"] and find_all(form, "input", name="k") == []
    assert find(form, "input", name="q")["attrs"]["enterkeyhint"] == "search"


_LIB = """
import { renderLibrary } from '%s';
export async function lib() {
  const m = document.createElement('div');
  document.body.append(m);
  await renderLibrary(m).refresh();
  return m;
}
"""


def lib_case(actions, bodies, stats=STATS):
    return run_case(inline(_LIB % lib_url()), "lib",
                    fetch={"/corpus/stats": {"body": stats}, "/corpus/search": [{"body": b} for b in bodies]},
                    actions=actions)


def test_the_category_select_lists_every_category_with_its_count():
    r = lib_case([], [])
    sel = find(r["tree"], "select", name="category")
    assert [text_of(o) for o in find_all(sel, "option")] == ["All categories", "Experiment design (2)", "Bio (1)"]
    assert [o["attrs"]["value"] for o in find_all(sel, "option")] == ["", "03_exp", "12_bio"]


def test_category_button_filters_the_current_query_and_the_chip_removes_it():
    bodies = [{"query": "battery", "hits": [{"title": "Filtered", "categories": ["03_exp"]}]},
              {"query": "battery", "hits": [{"title": "All"}]}]
    r = lib_case([TYPE, {"do": "click", "target": "button[data-category='03_exp']"}], bodies)
    searches = [f["path"] for f in r["fetches"] if "/corpus/search" in f["path"]]
    assert len(searches) == 1 and searches[0].endswith("q=battery&k=10&category=03_exp")
    tree = r["tree"]
    pressed = find(find(tree, "ul", cls="bars"), "button", **{"data_category": "03_exp"})
    assert pressed["attrs"]["aria-pressed"] == "true"
    assert find(tree, "button", **{"data_category": "12_bio"})["attrs"]["aria-pressed"] == "false"
    assert find_all(tree, "li", cls="pressed") and find(tree, "select", name="category").get("value") == "03_exp"
    chip = find(tree, "span", cls="chip-accent")
    assert text_of(chip).startswith("Category: Experiment design")
    assert text_of(find(tree, "h2")) == "1 paper for “battery” in Experiment design"
    # the active category is not repeated on the hit
    assert find_all(find(tree, "li", cls="hit"), "button", cls="tag") == []
    # the chip's remove button clears the filter and re-runs the query without it
    r = lib_case([TYPE, {"do": "click", "target": "button[data-category='03_exp']"},
                  {"do": "click", "target": "button[aria-label='Remove the category filter Experiment design']"}], bodies)
    searches = [f["path"] for f in r["fetches"] if "/corpus/search" in f["path"]]
    assert len(searches) == 2 and searches[1].endswith("q=battery&k=10")
    assert find_all(r["tree"], "span", cls="chip-accent") == []
    assert find(r["tree"], "button", **{"data_category": "03_exp"})["attrs"]["aria-pressed"] == "false"
    assert find(r["tree"], "select", name="category").get("value", "") == ""


def test_the_select_the_bars_and_the_chip_stay_in_step():
    bodies = [{"query": "battery", "hits": [{"title": "Filtered", "categories": ["12_bio"]}]}]
    r = lib_case([TYPE, {"do": "input", "target": "select[name=category]", "value": "12_bio"}], bodies)
    searches = [f["path"] for f in r["fetches"] if "/corpus/search" in f["path"]]
    assert len(searches) == 1 and searches[0].endswith("category=12_bio")
    assert find(r["tree"], "button", **{"data_category": "12_bio"})["attrs"]["aria-pressed"] == "true"
    assert text_of(find(r["tree"], "span", cls="chip-accent")).startswith("Category: Bio")
    assert text_of(find(r["tree"], "h2")) == "1 paper for “battery” in Bio"


def test_a_category_on_a_hit_is_a_toggle_that_sets_the_filter():
    bodies = [{"query": "battery", "hits": [{"title": "A", "categories": ["12_bio"], "category_labels": ["Bio"]}]},
              {"query": "battery", "hits": [{"title": "A", "categories": ["12_bio"]}]}]
    r = lib_case([TYPE, SUBMIT, {"do": "click", "target": "li.hit button.tag"}], bodies)
    searches = [f["path"] for f in r["fetches"] if "/corpus/search" in f["path"]]
    assert len(searches) == 2 and searches[1].endswith("category=12_bio")
    assert find(r["tree"], "select", name="category").get("value") == "12_bio"
    assert r["active"]["tag"] == "h2"                        # focus moves to the new results


def _browse_body(n, total, start=0):
    return {"query": "", "browse": True, "total": total, "no_match": False, "filter_exhausted": False,
            "hits": [{"title": f"P{start + i}", "key": f"2401.{10000 + start + i}", "matched": True, "score": None,
                      "categories": ["12_bio"]} for i in range(n)]}


def test_category_button_with_an_empty_query_lists_the_category_newest_first():
    r = lib_case([{"do": "click", "target": "button[data-category='12_bio']"}], [_browse_body(10, 3135)])
    searches = [f["path"] for f in r["fetches"] if "/corpus/search" in f["path"]]
    assert searches == ["/corpus/search?k=10&category=12_bio"]
    tree = r["tree"]
    assert text_of(find(tree, "span", cls="chip-accent")).startswith("Category: Bio")
    assert find_all(tree, "span", cls="filter-hint") == []
    assert text_of(find(tree, "h2")) == "Newest 10 of 3,135 papers in Bio"
    assert "Newest first. Type a query to rank these by match." in text_of(tree)
    hits = find_all(find(tree, "ol", cls="hit-list"), "li", cls="hit")
    assert len(hits) == 10 and all("no-rank" in classes(li) for li in hits)
    assert find_all(find(tree, "ol", cls="hit-list"), "span", cls="hit-rank") == []
    assert text_of(find(tree, "button", cls="more-hits")) == "Show 10 more"
    assert r["active"]["tag"] == "h2"                       # focus on the results, not the query field
    assert text_of(find(r["body"], "span", role="status")) == "Showing the newest 10 of 3,135 papers in Bio"


def test_browse_pages_by_offset_to_the_end():
    more = {"do": "click", "target": "button.more-hits"}
    bodies = [_browse_body(10, 25), _browse_body(10, 25, 10), _browse_body(5, 25, 20)]
    r = lib_case([{"do": "input", "target": "select[name=category]", "value": "12_bio"}, more, more], bodies)
    searches = [f["path"] for f in r["fetches"] if "/corpus/search" in f["path"]]
    assert searches == ["/corpus/search?k=10&category=12_bio", "/corpus/search?k=10&category=12_bio&offset=10",
                        "/corpus/search?k=10&category=12_bio&offset=20"]
    tree = r["tree"]
    assert [text_of(find(li, "h3")) for li in find_all(tree, "li", cls="hit")] == [f"P{i}" for i in range(25)]
    assert text_of(find(tree, "h2")) == "All 25 papers in Bio"
    assert find_all(tree, "button", cls="more-hits") == []
    assert r["active"] and "P20" in r["active"]["text"]       # the first new hit


def test_search_with_an_empty_query_browses_the_chosen_category_or_asks_for_a_query():
    r = lib_case([{"do": "input", "target": "select[name=category]", "value": "12_bio"}, SUBMIT],
                 [_browse_body(3, 3), _browse_body(3, 3)])
    searches = [f["path"] for f in r["fetches"] if "/corpus/search" in f["path"]]
    assert searches and all("q=" not in p for p in searches)
    assert text_of(find(r["tree"], "h2")) == "All 3 papers in Bio"
    r = lib_case([SUBMIT], [])
    assert [f for f in r["fetches"] if "/corpus/search" in f["path"]] == []
    assert "Enter a search query." in text_of(r["tree"])


def test_removing_the_category_of_a_browse_clears_it():
    r = lib_case([{"do": "click", "target": "button[data-category='12_bio']"},
                  {"do": "click", "target": "button[aria-label='Remove the category filter Bio']"}],
                 [_browse_body(2, 2)])
    assert find_all(r["tree"], "li", cls="hit") == []
    assert find_all(r["tree"], "details", cls="library-browse") == []
    assert find(r["tree"], "div", cls="library-overview")


def test_only_the_first_12_categories_show_until_asked():
    cats = [{"id": f"{i:02d}_c", "label": f"Cat {i}", "count": 100 - i} for i in range(20)]
    r = lib_case([], [], stats={"papers": 3, "categories": cats})
    rows = find(r["tree"], "ul", cls="bars")["children"]
    assert ["hidden" in li["attrs"] for li in rows] == [False] * 12 + [True] * 8
    toggle = find(r["tree"], "button", cls="cat-toggle")
    assert text_of(toggle) == "Show all 20 categories" and toggle["attrs"]["aria-expanded"] == "false"
    # a filter beyond the first 12 (from the select) opens the list
    r = lib_case([{"do": "input", "target": "select[name=category]", "value": "15_c"}], [], stats={"papers": 3, "categories": cats})
    rows = find(r["tree"], "ul", cls="bars")["children"]
    assert not any("hidden" in li["attrs"] for li in rows)
    assert find(r["tree"], "button", cls="cat-toggle")["attrs"]["aria-expanded"] == "true"


def test_results_fold_the_overview_into_a_closed_disclosure():
    r = library({"query": "battery", "hits": [{"title": "A"}]}, [TYPE, SUBMIT])
    browse = find(r["args"][0], "details", cls="library-browse")
    assert text_of(find(browse, "summary")) == "Corpus overview" and "open" not in browse["attrs"]
    assert "details-box" in classes(browse)
    assert find(browse, "div", cls="library-overview")
    r = library({"query": "battery", "hits": []}, [TYPE, SUBMIT])
    assert find_all(r["args"][0], "details", cls="library-browse") == []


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
    items = find_all(mount, "li")
    refs = [li for li in items if find_all(li, "a", cls="ref")]
    assert refs and any(re.match(r".+" + re.escape(NEW_TAB) + r" \d{4}$", text_of(li)) for li in refs)


def test_live_search_payload_renders_authors_free_cards_and_no_match(real_api):
    body = real_api.get("/corpus/search", params={"q": "catalyst yield", "k": 3}).json()
    r = library(body, [{"do": "input", "target": "input[name=q]", "value": "catalyst yield"}, SUBMIT])
    mount = r["args"][0]
    assert "Bayesian optimization for catalyst yield" in text_of(mount)
    shown = text_of(find(mount, "section", cls="section"))
    assert "relevance" not in shown
    body = real_api.get("/corpus/search", params={"q": "xqzzv flurbonic", "k": 3}).json()
    assert body["no_match"] is True
    r = library(body, [{"do": "input", "target": "input[name=q]", "value": "xqzzv flurbonic"}, SUBMIT])
    sec = find(r["args"][0], "section", cls="section")
    assert len(top_level_hits(sec)) == min(3, len(body["hits"]))        # the three nearest, said to be by meaning
    assert "Closest papers by meaning" in text_of(sec)
