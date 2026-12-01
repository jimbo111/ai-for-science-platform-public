"""The Ask screen (js/ask.js) under the node harness.

The 'Start here' line and three example questions under a 'Try:' lead that fill the question box
without sending anything (the status says so), folded into a closed 'Example questions'
disclosure after the first answer. The action row (Ask, the inline 'Passages' number, the
status), inline field errors without an error box, and a failed request's 'Request failed' box.
The demo-mode notice while /health reports no language model. An answer written by the
extractive stub is headed by the eyebrow 'Quoted passages', its sentences grouped per source,
with a trust panel led by the best match (grounding is automatic for copied text and said on one
meta line) and a one-line trust summary under the heading. Each source has its passage in a
details element that a marker opens, with the quoted sentences marked, a 'Back to sentence'
button and a relevance number whose measure is named on the list's heading row. A refusal
(claims 0) is one block with next steps and no quoted-text notes, and the demo notice's document
listener removes itself once the screen has left the page."""
from __future__ import annotations

import json
from pathlib import Path

from webui import EL, find, find_all, requires_node, run_case, text_of

pytestmark = requires_node

WEB_JS = Path(__file__).resolve().parents[1] / "aiscience" / "web" / "js"
HEALTH_JS = (WEB_JS / "health.js").as_uri()

EXAMPLES = ["What limits protein-ligand binding affinity prediction?",
            "Which models predict blood-brain barrier permeability?",
            "How is Bayesian optimization used for materials discovery?"]
DEMO = "Demo mode: no language model is connected."
STUB_PRIVACY = {"llm": "stub", "embed": "stub", "verify": "stub"}
MODEL_PRIVACY = {"llm": "custom", "embed": "api", "verify": "llm"}

SOURCES = [
    {"marker": "P1", "citation": "Doe 2024", "relevance": 5.0, "url": "https://arxiv.org/abs/2001.00001",
     "cited": True, "title": "A", "year": 2024, "passage": "The first passage text."},
    {"marker": "P2", "citation": "Roe 2023", "relevance": 4.0, "url": "", "cited": False,
     "title": "B", "year": 2023, "passage": "The second passage text."},
]


def answer(**over):
    a = {"question": "How do surrogates fail?", "answer": "Surrogates drift [P1].", "writer": "extractive-stub",
         "grounding": 1.0, "confidence": 1.0, "claims": 1, "unverified": [], "verifier": "stub",
         "degraded": False, "relevance_unverified": False, "relevance_marginal": False, "top_relevance": 5.0,
         "relevance_method": "word-overlap", "relevance_weak": True, "sources": SOURCES}
    a.update(over)
    return a


TYPE = {"do": "input", "target": "textarea", "value": "How do surrogates fail?"}
SUBMIT = {"do": "submit", "target": "form"}


def ask(a, actions=(), **kw):
    return run_case("js/ask.js", "renderAsk", [EL], fetch={"POST /ask": {"body": a}},
                    actions=[TYPE, SUBMIT, *actions], **kw)


def health_event(privacy):
    return {"do": "event", "target": "document", "type": "health:update", "detail": {"privacy": privacy}}


# ---------------------------------------------------------------- First screen
def test_start_here_line_and_three_examples():
    r = run_case("js/ask.js", "renderAsk", [EL])
    mount = r["args"][0]
    assert "Start here: ask a question about the papers. Every sentence in the answer cites a paper." in text_of(mount)
    assert text_of(find(mount, "p", cls="examples-lead")) == "Try:"
    group = find(mount, cls="examples")
    assert group["attrs"]["role"] == "group" and group["attrs"]["aria-label"] == "Example questions"
    buttons = find_all(group, "button")
    assert [text_of(b) for b in buttons] == EXAMPLES
    assert all(b["attrs"]["type"] == "button" for b in buttons)      # never a submit button
    assert find_all(find(mount, "form"), cls="examples") == []      # above the form, not in it
    assert ("A cited answer from the papers on this server. Each sentence is checked against the passage it cites."
            in text_of(find(mount, cls="screen-head")))


def test_an_example_fills_and_focuses_the_question_without_sending():
    r = run_case("js/ask.js", "renderAsk", [EL], actions=[{"do": "click", "target": ".examples button"}])
    box = find(r["args"][0], "textarea", name="question")
    assert box["value"] == EXAMPLES[0]
    assert r["active"]["tag"] == "textarea"
    assert r["fetches"] == []
    assert text_of(find(r["args"][0], role="status")) == "Filled in. Press Ask to send."
    # On a touch screen the field is filled but not focused (focus would open the keyboard).
    r = run_case("js/ask.js", "renderAsk", [EL], media={"(pointer: coarse)": True},
                 actions=[{"do": "click", "target": ".examples button"}])
    assert find(r["args"][0], "textarea", name="question")["value"] == EXAMPLES[0]
    assert not r["active"] or r["active"]["tag"] != "textarea"


def test_after_the_first_answer_the_examples_fold_into_a_closed_disclosure():
    r = ask(answer())
    mount = r["args"][0]
    assert "Start here" not in text_of(mount)
    more = find(mount, "details", cls="examples-more")
    assert "open" not in more["attrs"] and text_of(find(more, "summary")) == "Example questions"
    assert [text_of(b) for b in find_all(more, "button")] == EXAMPLES
    # the follow-up sentence sits under the result heading; the Enter hint stays under the form
    assert text_of(find(mount, "p", cls="follow-up")) == ("Earlier questions are not remembered, so a follow-up "
                                                          "question must repeat any context it needs.")
    assert text_of(find(mount, "span", id="ask-help")) == "Press Enter to send. Press Shift+Enter for a new line."
    assert "kbd-hint" in find(mount, "span", id="ask-help")["attrs"]["class"]     # hidden on touch screens


def test_form_row_order_and_field_attributes():
    r = run_case("js/ask.js", "renderAsk", [EL])
    form = find(r["args"][0], "form")
    assert "novalidate" in form["attrs"]
    row = find(form, cls="ask-actions")
    kids = row["children"]
    assert kids[0]["tag"] == "button" and kids[0]["attrs"]["type"] == "submit" and text_of(kids[0]) == "Ask"
    assert text_of(find(kids[1], "span")) == "Passages" and find(kids[1], "input", name="k")
    assert find(kids[2], role="status")
    k = find(form, "input", name="k")
    assert k["attrs"]["inputmode"] == "numeric" and k["attrs"]["min"] == "1" and k["attrs"]["max"] == "50"
    help_id = k["attrs"]["aria-describedby"]
    assert text_of(find(form, id=help_id)) == "How many passages are retrieved; more gives broader but looser answers."
    assert find(form, "textarea")["attrs"]["enterkeyhint"] == "send"


def test_an_empty_question_gets_an_inline_message_and_no_error_box():
    r = run_case("js/ask.js", "renderAsk", [EL], fetch={}, actions=[SUBMIT])
    assert r["fetches"] == []
    assert text_of(find(r["body"], "p", cls="field-error")) == "Enter a question."
    assert find_all(r["body"], "div", cls="error") == []
    r = run_case("js/ask.js", "renderAsk", [EL], fetch={},
                 actions=[TYPE, {"do": "input", "target": "input[name=k]", "value": "0"}, SUBMIT])
    k = find(r["body"], "input", name="k")
    assert k["attrs"]["aria-invalid"] == "true"
    assert text_of(find(r["body"], "p", cls="field-error")) == "Passages: enter a whole number from 1 to 50."
    assert find_all(r["body"], "div", cls="error") == []


def test_a_failed_request_says_request_failed_and_what_the_server_said():
    detail = "RuntimeError: internal error; see the server log"
    r = run_case("js/ask.js", "renderAsk", [EL], fetch={"POST /ask": {"status": 500, "body": {"detail": detail}}},
                 actions=[TYPE, SUBMIT])
    box = find(r["body"], "div", cls="error")
    assert text_of(find(box, "b")) == "Request failed"
    assert text_of(find(box, "p", cls="server-said")) == f"Server said: {detail}"
    assert "The server could not answer this request." in text_of(box)
    # the next edit of the question clears the box
    r = run_case("js/ask.js", "renderAsk", [EL], fetch={"POST /ask": {"status": 500, "body": {"detail": detail}}},
                 actions=[TYPE, SUBMIT, {"do": "input", "target": "textarea", "value": "How do surrogates fail? Again"}])
    assert find_all(r["body"], "div", cls="error") == []


# ---------------------------------------------------------------- Demo mode and the extractive stub
def test_demo_notice_follows_health_updates():
    r = run_case("js/ask.js", "renderAsk", [EL], actions=[health_event(STUB_PRIVACY)])
    mount = r["args"][0]
    assert DEMO in text_of(mount)
    kids = mount["children"]
    assert kids[0]["attrs"]["class"] == "screen-head" and DEMO in text_of(kids[1])   # at the top
    r = run_case("js/ask.js", "renderAsk", [EL], actions=[health_event(STUB_PRIVACY), health_event(MODEL_PRIVACY)])
    assert DEMO not in text_of(r["args"][0])
    # A failed /health (detail null) leaves the notice as it is.
    r = run_case("js/ask.js", "renderAsk", [EL], actions=[
        health_event(STUB_PRIVACY), {"do": "event", "target": "document", "type": "health:update", "detail": None}])
    assert text_of(r["args"][0]).count(DEMO) == 1


def test_demo_notice_from_health_loaded_before_the_screen():
    load = f"import {{ loadHealth }} from {json.dumps(HEALTH_JS)};\nawait loadHealth();\n"
    imports = ["data:text/javascript," + load]
    page = [["span", {"id": "status-chip"}], ["span", {"id": "corpus-size"}]]
    ok = {"ok": True, "chunks": 1, "privacy": STUB_PRIVACY}
    r = run_case("js/ask.js", "renderAsk", [EL], fetch={"/health": {"body": ok}}, imports=imports, page=page)
    assert DEMO in text_of(r["args"][0])
    r = run_case("js/ask.js", "renderAsk", [EL], fetch={"/health": {"body": {**ok, "privacy": MODEL_PRIVACY}}},
                 imports=imports, page=page)
    assert DEMO not in text_of(r["args"][0])


def test_dismissed_demo_notice_stays_dismissed():
    r = run_case("js/ask.js", "renderAsk", [EL], actions=[health_event(STUB_PRIVACY)],
                 storage={"session": {"aisci.demoNoticeDismissed": "1"}})
    assert DEMO not in text_of(r["args"][0])
    r = run_case("js/ask.js", "renderAsk", [EL], actions=[
        health_event(STUB_PRIVACY), {"do": "click", "target": ".demo-notice button"}, health_event(STUB_PRIVACY)])
    assert DEMO not in text_of(r["args"][0])


def test_extractive_answer_is_headed_as_quoted_passages():
    r = ask(answer())
    head = find(r["args"][0], "h2", cls="result-head")
    assert text_of(find(head, cls="eyebrow")) == "Quoted passages"
    assert text_of(find(head, cls="echo")) == "“How do surrogates fail?”" and head["attrs"]["tabindex"] == "-1"
    assert "no model synthesis" not in text_of(head)
    # The best match leads: grounding is automatic for copied text, so it is one meta line.
    trust = find(r["args"][0], "aside", aria_label="Trust panel")
    assert trust["attrs"]["id"] == "trust-panel" and trust["attrs"]["tabindex"] == "-1"
    assert text_of(find(trust, cls="big")) == "5.0/10"
    assert text_of(find(trust, cls="big-label")) == "Best match: share of question words found"
    assert "Grounding: 100% (automatic for copied text)" in text_of(trust)
    assert "Verifier: word matching (stub)" in text_of(trust)
    # warnings come right after the figure and its bar; the standing notes are in one closed disclosure
    kids = [c for c in trust["children"] if isinstance(c, dict)]
    assert [c["attrs"].get("class") for c in kids[:4]] == ["big-label", "big", "bar bar-neutral", "warnings"]
    assert [text_of(find(w, "b")) for w in find_all(find(trust, cls="warnings"), cls="warning")] == ["Possibly off-topic"]
    how = find(trust, "details", cls="how-checked")
    assert "open" not in how["attrs"] and text_of(find(how, "summary")) == "How this was checked"
    assert ("These sentences are copied from the retrieved passages. No model read or combined them, "
            "so 100% grounding is automatic here.") in text_of(how)
    assert "Checked by word matching only" in text_of(how)
    assert run_case("js/ask.js", "askSummary", [answer()])["value"] == "Answer ready: 2 sources, best match 5.0/10, 1 warning"


def test_extractive_sentences_are_grouped_per_source():
    a = answer(answer="Abstract The first passage text [P1]. A second line [P2]. More of the first [P1].",
               sources=[dict(SOURCES[0], passage="The first passage text. More of the first."), dict(SOURCES[1], cited=True)])
    r = ask(a)
    groups = find_all(r["args"][0], "section", cls="quote-group")
    assert len(groups) == 2
    head = find(groups[0], cls="quote-head")
    assert text_of(find(head, "button", cls="marker")) == "P1" and text_of(find(head, cls="qh-title")) == "A"
    assert text_of(find(head, cls="qh-year")) == "2024"
    assert text_of(find(groups[0], "blockquote")) == "The first passage text. More of the first."     # 'Abstract' dropped
    assert text_of(find(groups[1], "blockquote")) == "A second line."
    # the quoted sentences are marked in the source's passage
    marks = find_all(find(r["args"][0], "li", id="src-P1"), "mark")
    assert [text_of(m) for m in marks] == ["The first passage text.", "More of the first."]
    # a marker in a group header still leads to its source and back
    r = ask(a, [{"do": "click", "target": "section.quote-group button.marker"}, {"do": "click", "target": "#src-P1 button.back"}])
    assert r["active"]["class"] == "marker" and r["active"]["text"] == "P1"


def test_the_trust_line_leads_to_the_panel():
    r = ask(answer())
    line = find(r["args"][0], "p", cls="trust-line")
    button = find(line, "button")
    assert text_of(button) == "Best match 5.0/10 · word matching · 1 warning"
    assert text_of(find(button, "span", cls="warn-count")) == "1 warning"
    r = ask(answer(), [{"do": "click", "target": "p.trust-line button"}])
    assert r["active"]["id"] == "trust-panel"
    # the answer comes before the panel in the page
    split = find(r["args"][0], cls="ask-split")
    assert [c["attrs"].get("class") for c in split["children"]][-1] == "card trust"


def test_model_written_answer_keeps_the_answer_heading():
    r = ask(answer(writer="qwen2.5", verifier="llm", relevance_method="model", relevance_weak=False))
    out = text_of(r["args"][0])
    assert text_of(find(find(r["args"][0], "h2", cls="result-head"), cls="eyebrow")) == "Answer"
    assert "Quoted passages" not in out and "Copied text, not a written answer" not in out
    assert "automatic for copied text" not in out
    assert text_of(find(r["args"][0], cls="big")) == "100%"                       # grounding leads
    assert text_of(find(r["args"][0], cls="big-label")) == "Grounding"
    assert find_all(r["args"][0], "section", cls="quote-group") == []           # paragraphs, not quote groups


def test_extractive_stub_block_not_on_a_refusal_or_partial_grounding():
    t = run_case("js/ask.js", "trustPanel", [answer(claims=0, grounding=0.0)])["text"]
    assert "Copied text, not a written answer" not in t and "n/a" not in t and "No answer from these papers" in t
    r = run_case("js/ask.js", "trustPanel", [answer(grounding=0.5)])
    assert text_of(find(r["tree"], cls="big")) == "50%" and "Copied text, not a written answer" in r["text"]


def test_extractive_refusal_keeps_the_answer_heading_and_no_quoted_text_blocks():
    """A refusal quotes nothing: no 'Quoted passages' heading, no 'Copied text' block, and no
    'Possibly off-topic' block (its text speaks of cited passages and a stitched answer). The
    'Top relevance' row stays."""
    refusal = answer(claims=0, grounding=0.0, confidence=0.0, relevance_weak=True, top_relevance=2.0,
                     answer="The corpus does not answer this question.", sources=[dict(x, cited=False) for x in SOURCES])
    r = ask(refusal)
    head = text_of(find(r["args"][0], "h2", cls="result-head"))
    assert "Quoted passages" not in head and head.startswith("Answer") and "How do surrogates fail?" in head
    titles = [w[1] for w in run_case("js/ask.js", "trustWarnings", [refusal])["value"]]
    assert "Possibly off-topic" not in titles and "Copied text, not a written answer" not in titles
    # one full-width block instead of the answer and the panel
    assert find_all(r["args"][0], "aside") == [] and find_all(r["args"][0], cls="split") == []
    block = find(r["args"][0], cls="refusal")
    assert text_of(find(block, "h3")) == "No answer from these papers"
    assert "The corpus does not answer this question." in text_of(block)
    assert text_of(find(block, "p", cls="refusal-best")) == "Best match shares 2.0/10 of your question's words."
    steps = find(block, "ul", cls="next-steps")
    assert find(steps, "a")["attrs"]["href"] == "#library"
    assert text_of(steps) == "Search the Library for a keywordTry naming a method, target or property"
    assert "Verifier: word matching (stub)" in text_of(find(block, "p", cls="meta"))
    assert "Possibly off-topic" not in text_of(block) and "n/a" not in text_of(r["args"][0])
    # the near matches stay, under their own heading; the summary counts the ones listed
    assert "Nearest matches, not used as evidence" in text_of(r["args"][0])
    s = run_case("js/ask.js", "askSummary", [refusal])["value"]
    assert s == "Declined to answer: 2 near matches shown"
    # the near matches are ranked 1..n in plain labels, not in the cited marker style
    near = find(r["args"][0], "ol", cls="sources")
    assert [text_of(find(li, cls="marker-plain")) for li in find_all(near, "li")] == ["1", "2"]
    assert find_all(near, "code", cls="pnum") == []
    assert [li["attrs"]["id"] for li in find_all(near, "li")] == ["src-P1", "src-P2"]


# A module imported before ask.js: it keeps the number of document 'health:update' listeners in
# body[data-health-listeners], and a 'test:leave' event empties the body (the screen leaves the page).
COUNT_LISTENERS = "data:text/javascript," + """
const add = document.addEventListener.bind(document), rm = document.removeEventListener.bind(document);
const live = new Set();
const show = () => document.body.setAttribute('data-health-listeners', String(live.size));
document.addEventListener = (t, fn, o) => { if (t === 'health:update') { live.add(fn); show(); } return add(t, fn, o); };
document.removeEventListener = (t, fn, o) => { if (t === 'health:update') { live.delete(fn); show(); } return rm(t, fn, o); };
add('test:leave', () => document.body.replaceChildren());
"""


def test_demo_listener_removes_itself_once_the_screen_has_left_the_page():
    leave = {"do": "event", "target": "document", "type": "test:leave"}
    r = run_case("js/ask.js", "renderAsk", [EL], imports=[COUNT_LISTENERS],
                 actions=[health_event(STUB_PRIVACY), health_event(STUB_PRIVACY)])
    assert r["body"]["attrs"]["data-health-listeners"] == "1"         # in the page: it stays
    assert DEMO in text_of(r["args"][0])
    r = run_case("js/ask.js", "renderAsk", [EL], imports=[COUNT_LISTENERS],
                 actions=[leave, health_event(STUB_PRIVACY)])
    assert r["body"]["attrs"]["data-health-listeners"] == "0"         # left the page: removed
    # As the router does: rendered into a detached node that is appended afterwards. The first
    # /health still fills the notice, and leaving before any /health still removes the listener.
    route = "data:text/javascript," + (f"import {{ renderAsk }} from {json.dumps((WEB_JS / 'ask.js').as_uri())};\n"
                                       "export function go() { const n = document.createElement('div'); "
                                       "renderAsk(n); document.body.append(n); return n; }")
    r = run_case(route, "go", [], imports=[COUNT_LISTENERS], actions=[health_event(STUB_PRIVACY)])
    assert DEMO in text_of(r["body"]) and r["body"]["attrs"]["data-health-listeners"] == "1"
    r = run_case(route, "go", [], imports=[COUNT_LISTENERS], actions=[leave, health_event(STUB_PRIVACY)])
    assert r["body"]["attrs"]["data-health-listeners"] == "0"


# ---------------------------------------------------------------- Relevance and the cited passage
def test_top_relevance_is_always_shown_and_labelled():
    # copied text: the best match is the big figure, and what word overlap measures is said
    t = run_case("js/ask.js", "trustPanel", [answer(relevance_weak=False, top_relevance=8.0)])["text"]
    assert "Best match: share of question words found8.0/10" in t
    assert "Share of your question's content words found in the best passage, not topical relevance." in t
    assert "Possibly off-topic" not in t
    # a model's answer: grounding leads and the top relevance is a meta row
    t = run_case("js/ask.js", "trustPanel", [answer(writer="m", verifier="llm", relevance_method="model",
                                                     relevance_weak=False, top_relevance=8.0)])["text"]
    assert "Top relevance: 8.0/10" in t and "content words" not in t and "word overlap" not in t
    t = run_case("js/ask.js", "trustPanel", [answer(writer="m", relevance_weak=False, top_relevance=8.0)])["text"]
    assert "Top relevance: word overlap 8.0/10" in t
    t = run_case("js/ask.js", "trustPanel", [answer(claims=0, grounding=0.0, relevance_weak=False, top_relevance=2.0)])["text"]
    assert "Best match shares 2.0/10 of your question's words." in t           # also on a refusal


def test_possibly_off_topic_block_only_when_relevance_is_weak():
    r = run_case("js/ask.js", "trustPanel", [answer(relevance_weak=True)])
    block = [w for w in find_all(r["tree"], cls="warning") if text_of(find(w, "b")) == "Possibly off-topic"]
    assert len(block) == 1 and "warn" in block[0]["attrs"]["class"]
    assert ("The best passage contains fewer than 70% of the content words in your question. "
            "The passages may be about something else.") in text_of(block[0])
    t = run_case("js/ask.js", "trustPanel", [answer(relevance_weak=False)])["text"]
    assert "Possibly off-topic" not in t
    s = run_case("js/ask.js", "askSummary", [answer(relevance_weak=True)])["value"]
    assert s.endswith("1 warning")        # possibly off-topic; the two no-model notes are not warnings


def test_marginal_warning_names_what_the_number_measures():
    t = run_case("js/ask.js", "trustPanel", [answer(relevance_marginal=True, top_relevance=3.4)])["text"]
    assert "Best passage word overlap 3.4/10" in t


def test_each_source_has_its_passage_and_a_labelled_relevance():
    r = run_case("js/ask.js", "sourcesList", [SOURCES, "word-overlap"])
    items = find_all(r["tree"], "li")
    assert [li["attrs"]["id"] for li in items] == ["src-P1", "src-P2"]
    for li, s in zip(items, SOURCES):
        details = find(li, "details", cls="passage")
        assert "open" not in details["attrs"]
        assert text_of(find(details, "blockquote")) == s["passage"]
        back = find(details, "button", cls="back")
        assert text_of(back) == "Back to sentence" and "hidden" in back["attrs"]
    assert text_of(find(items[0], "summary")) == "Show cited passage"
    assert text_of(find(items[1], "summary")) == "Show retrieved passage"   # P2 is not cited
    # the number alone is shown; the measure is named once on the heading row (and read before
    # each number by a screen reader)
    rel = find(items[0], "span", cls="rel")
    assert text_of(rel) == "word overlap 5.0/10" and text_of(find(rel, cls="sr-only")) == "word overlap "
    assert "title" not in rel["attrs"]
    assert [text_of(c) for c in find_all(r["tree"], "span", cls="caption")] == ["word overlap", "word overlap"]
    assert text_of(find(items[0], cls="src-title")) == "A (opens in new tab)" and text_of(find(items[0], cls="src-meta")) == "2024"
    r = run_case("js/ask.js", "sourcesList", [SOURCES])
    assert text_of(find(r["tree"], "span", cls="rel")) == "relevance 5.0/10"
    # An older server sends no passage: no empty details element.
    bare = [{k: v for k, v in s.items() if k != "passage"} for s in SOURCES]
    assert find_all(run_case("js/ask.js", "sourcesList", [bare])["tree"], "details") == []


def test_a_cut_passage_is_marked_as_cut_and_the_summary_follows_the_toggle():
    src = [dict(SOURCES[0], passage="Abstract: A passage cut at the window and")]
    r = run_case("js/ask.js", "sourcesList", [src, "word-overlap"],
                 actions=[{"do": "click", "target": "details.passage summary"},
                          {"do": "event", "target": "details.passage", "type": "toggle"}])
    details = find(r["tree"], "details", cls="passage")
    assert text_of(find(details, "blockquote")) == "A passage cut at the window and …"
    assert text_of(find(details, "p", cls="cut-note")) == ("Passage cut at the retrieval window. "
                                                          "Open the paper for the full abstract.")
    assert text_of(find(details, "summary")) == "Hide cited passage"
    whole = run_case("js/ask.js", "sourcesList", [SOURCES, "word-overlap"])["tree"]
    assert find_all(whole, "p", cls="cut-note") == []


def test_a_marker_opens_the_passage_and_back_returns_to_the_sentence():
    r = ask(answer(), [{"do": "click", "target": "button.marker"}])
    li = find(r["args"][0], "li", id="src-P1")
    assert "open" in find(li, "details")["attrs"]
    assert "hidden" not in find(li, "button", cls="back")["attrs"]
    assert r["active"]["id"] == "src-P1"
    other = find(r["args"][0], "li", id="src-P2")                  # not reached: stays closed
    assert "open" not in find(other, "details")["attrs"]
    r = ask(answer(), [{"do": "click", "target": "button.marker"}, {"do": "click", "target": "#src-P1 button.back"}])
    assert r["active"]["tag"] == "button" and r["active"]["class"] == "marker" and r["active"]["text"] == "P1"


def test_ask_screen_on_the_stub_fixture(real_api):
    a = real_api.post("/ask", json={"question": "Bayesian optimization catalyst yield", "k": 3}).json()
    assert a["writer"] == "extractive-stub" and a["relevance_method"] == "word-overlap"
    r = run_case("js/ask.js", "renderAsk", [EL], fetch={"POST /ask": {"body": a}},
                 actions=[{"do": "input", "target": "textarea", "value": "Bayesian optimization catalyst yield"}, SUBMIT])
    mount = r["args"][0]
    assert text_of(find(find(mount, "h2", cls="result-head"), cls="eyebrow")) == "Quoted passages"
    assert "Best match: share of question words found" in text_of(mount)
    assert find_all(mount, "section", cls="quote-group")
    assert len(find_all(mount, "details", cls="passage")) == len(a["sources"])
    assert ("Possibly off-topic" in text_of(mount)) == a["relevance_weak"]
