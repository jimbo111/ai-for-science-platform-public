"""The Ask screen (js/ask.js) under the node harness.

The 'Start here' line and three example questions that fill the question box without sending
anything. The demo-mode notice while /health reports no language model, and an answer written by
the extractive stub is headed 'Quoted passages (no model synthesis)' with a trust-panel block
saying that 100% grounding is automatic for copied text. Each source has
its passage in a details element that a marker opens, a 'Back to sentence' button, a relevance
number labelled with what it measures, an always-present 'Top relevance' row and a 'Possibly
off-topic' block when the server flags weak word overlap. A refusal (claims 0) gets neither the
quoted-passages heading nor the extractive-stub or off-topic block, and the demo notice's document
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
    group = find(mount, cls="examples")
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
    out = text_of(r["args"][0])
    head = text_of(find(r["args"][0], "h2", cls="result-head"))
    assert head.startswith("Quoted passages (no model synthesis)") and "How do surrogates fail?" in head
    assert "Answer to:" not in out
    trust = find(r["args"][0], "aside", aria_label="Trust panel")
    assert text_of(find(trust, cls="big")) == "100%"
    assert text_of(find(trust, cls="big-note")) == "automatic for copied text"
    titles = [text_of(find(w, "b")) for w in find_all(trust, cls="warning")]
    assert titles[:2] == ["Copied text, not a written answer", "Checked by word matching only"]
    assert "Verifier: word matching (stub)" in text_of(trust)
    assert ("These sentences are copied from the retrieved passages. No model read or combined them, "
            "so 100% grounding is automatic here.") in text_of(trust)


def test_model_written_answer_keeps_the_answer_heading():
    r = ask(answer(writer="qwen2.5", verifier="llm", relevance_method="model", relevance_weak=False))
    out = text_of(r["args"][0])
    assert text_of(find(r["args"][0], "h2", cls="result-head")).startswith("Answer to:")
    assert "Quoted passages" not in out and "Copied text, not a written answer" not in out
    assert "automatic for copied text" not in out
    assert text_of(find(r["args"][0], cls="big")) == "100%"


def test_extractive_stub_block_not_on_a_refusal_or_partial_grounding():
    t = run_case("js/ask.js", "trustPanel", [answer(claims=0, grounding=0.0)])["text"]
    assert "Copied text, not a written answer" not in t and "n/a" in t
    r = run_case("js/ask.js", "trustPanel", [answer(grounding=0.5)])
    assert text_of(find(r["tree"], cls="big")) == "50%" and "Copied text, not a written answer" in r["text"]


def test_extractive_refusal_keeps_the_answer_heading_and_no_quoted_text_blocks():
    """A refusal quotes nothing: no 'Quoted passages' heading, no 'Copied text' block, and no
    'Possibly off-topic' block (its text speaks of cited passages and a stitched answer). The
    'Top relevance' row stays."""
    refusal = answer(claims=0, grounding=0.0, confidence=0.0, relevance_weak=True, top_relevance=2.0,
                     answer="The corpus does not answer this question.")
    r = ask(refusal)
    head = text_of(find(r["args"][0], "h2", cls="result-head"))
    assert "Quoted passages" not in head and head.startswith("Answer to:") and "How do surrogates fail?" in head
    titles = [w[1] for w in run_case("js/ask.js", "trustWarnings", [refusal])["value"]]
    assert "Possibly off-topic" not in titles and "Copied text, not a written answer" not in titles
    trust = text_of(find(r["args"][0], "aside", aria_label="Trust panel"))
    assert "Top relevance: word overlap 2.0/10" in trust and "Possibly off-topic" not in trust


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
def test_top_relevance_row_is_always_shown_and_labelled():
    t = run_case("js/ask.js", "trustPanel", [answer(relevance_weak=False, top_relevance=8.0)])["text"]
    assert "Top relevance: word overlap 8.0/10" in t
    assert "Share of your question's content words found in the best passage, not topical relevance." in t
    assert "Possibly off-topic" not in t
    t = run_case("js/ask.js", "trustPanel", [answer(writer="m", verifier="llm", relevance_method="model",
                                                     relevance_weak=False, top_relevance=8.0)])["text"]
    assert "Top relevance: 8.0/10" in t and "content words" not in t and "word overlap" not in t
    t = run_case("js/ask.js", "trustPanel", [answer(claims=0, grounding=0.0, relevance_weak=False, top_relevance=2.0)])["text"]
    assert "Top relevance: word overlap 2.0/10" in t                 # also on a refusal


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
    rel = find(items[0], "span", cls="rel")
    assert text_of(rel) == "word overlap 5.0/10" and "title" not in rel["attrs"]
    r = run_case("js/ask.js", "sourcesList", [SOURCES])
    assert text_of(find(r["tree"], "span", cls="rel")) == "relevance 5.0/10"
    # An older server sends no passage: no empty details element.
    bare = [{k: v for k, v in s.items() if k != "passage"} for s in SOURCES]
    assert find_all(run_case("js/ask.js", "sourcesList", [bare])["tree"], "details") == []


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
    assert text_of(find(mount, "h2", cls="result-head")).startswith("Quoted passages (no model synthesis)")
    assert "Top relevance: word overlap" in text_of(mount)
    assert len(find_all(mount, "details", cls="passage")) == len(a["sources"])
    assert ("Possibly off-topic" in text_of(mount)) == a["relevance_weak"]
