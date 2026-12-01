"""The screens on the titles-only public copy of the corpus, and the wording and keyboard fixes
around them, under the node DOM harness.

Ask: a quoted answer whose passages are only titles is one list of the matching papers, without
'Show cited passage'; a marker keeps the full stop after it; a refusal drops passages that share no
word with the question; the demo notice says the copy has titles only. Hypothesize: the screen says
it is not available on this copy; 'Ask about this' asks a question and offers Undo for a replaced
draft. Library: an exact identifier hit stands alone, a
title is not printed twice, a titles-only corpus is explained instead of '0 with an abstract',
the status names the category, source ids read as names, and removing the category filter keeps
focus on the form. Research: a goal of spaces is not sent; a run the safety screen stopped is
'blocked'; promoted rows show the round of this run. Knowledge: an unknown filter in the address is
reported, an empty ledger shows no filters, REVIEW_NOTE is printed once, row buttons are named
after their claim. dom.js: plainTitle."""
from __future__ import annotations

from pathlib import Path
from urllib.parse import quote

from webui import EL, find, find_all, requires_node, run_case, text_of

pytestmark = requires_node

SUBMIT = {"do": "submit", "target": "form"}
WEB = Path(__file__).resolve().parents[1] / "aiscience" / "web"
T1 = "Leakage-controlled benchmarking of deep learning for protein-ligand binding affinity prediction"
T2 = "Structure-aware graph neural networks for protein-ligand binding affinity"


def inline(code: str) -> str:
    return "data:text/javascript," + quote(code)


def titles_answer(**extra):
    body = {"question": "Q", "answer": f"{T1} [P1]. {T2} [P2].", "writer": "extractive-stub", "grounding": 1.0,
            "claims": 2, "verifier": "stub", "relevance_method": "word-overlap", "top_relevance": 10.0,
            "relevance_weak": False,
            "sources": [{"marker": "P1", "citation": T1, "title": T1, "passage": T1, "relevance": 10.0, "cited": True, "url": ""},
                        {"marker": "P2", "citation": T2, "title": T2, "passage": T2, "relevance": 8.0, "cited": True, "url": ""}]}
    body.update(extra)
    return body


def ask(body, value="Q"):
    return run_case("js/ask.js", "renderAsk", [EL], fetch={"POST /ask": {"body": body}},
                    actions=[{"do": "input", "target": "textarea", "value": value}, SUBMIT])


# ---------------------------------------------------------------- Ask
def test_a_titles_only_answer_is_a_list_of_titles_without_cited_passages():
    # One ordered list whose items are the sources: P-number, the title, a muted meta line; no
    # trailing full stop after the marker and no separate 'Cited in the answer' list.
    r = ask(titles_answer())
    mount = r["args"][0]
    answer = find(mount, cls="answer-titles")
    assert text_of(find(answer, "h3")) == "Papers whose titles match"
    items = find_all(find(answer, "ol", cls="title-matches"), "li")
    assert [li["attrs"]["id"] for li in items] == ["src-P1", "src-P2"]
    assert all(li["attrs"]["tabindex"] == "-1" for li in items)
    assert [text_of(find(li, "code", cls="pnum")) for li in items] == ["P1", "P2"]
    assert [text_of(find(li, cls="src-title")) for li in items] == [T1, T2]
    assert [text_of(find(li, cls="tm-meta")) for li in items] == ["word overlap 10.0/10", "word overlap 8.0/10"]
    assert find_all(mount, "button", cls="marker") == [] and "P1." not in text_of(mount)
    assert find_all(mount, "ol", cls="sources") == [] and "Cited in the answer" not in text_of(mount)
    head = find(mount, "h2", cls="result-head")
    assert text_of(find(head, cls="eyebrow")) == "Matching titles" and text_of(find(head, cls="echo")) == "“Q”"
    assert "no model synthesis" not in text_of(head)
    assert "Show cited passage" not in text_of(mount)
    # a source retrieved but not cited is still listed, under its own heading
    extra = {"marker": "P3", "citation": "Other, 2020 [2001.00003]", "title": "Other", "passage": "Other",
             "relevance": 2.0, "cited": False, "url": "", "year": 2020}
    r = ask(titles_answer(sources=titles_answer()["sources"] + [extra]))
    groups = [text_of(find(g, "h3")) for g in find_all(r["args"][0], cls="source-group")]
    assert groups == ["Also retrieved (not cited)"]
    assert text_of(find(find(r["args"][0], "li", id="src-P3"), cls="src-meta")) == "2020 · 2001.00003"


def test_a_list_of_titles_has_nothing_to_check_and_counts_titles():
    # The trust panel leads with the best title match, says there is nothing to check (no
    # automatic-grounding line, no copied-text notes) and the status line counts matching titles.
    r = ask(titles_answer())
    mount = r["args"][0]
    trust = find(mount, "aside", cls="trust")
    assert text_of(find(trust, cls="big-label")) == "Best title match: share of question words found"
    assert text_of(find(trust, cls="nothing-to-check")) == "Nothing to check: this is a list of titles, not an answer."
    assert "Grounding" not in text_of(trust) and "Copied text" not in text_of(trust)
    assert text_of(find(r["body"], "span", role="status")) == "2 matching titles, best match 10.0/10"
    assert text_of(find(mount, cls="trust-line")) == "Best title match 10.0/10 · 0 warnings"
    weak = run_case("js/ask.js", "askSummary", [titles_answer(relevance_weak=True)])["value"]
    assert weak == "2 matching titles, best match 10.0/10, 1 warning"
    # with abstracts the panel and the status line are as before
    quoted = titles_answer(sources=[dict(x, passage=x["title"] + ". A finding.") for x in titles_answer()["sources"]])
    assert run_case("js/ask.js", "askSummary", [quoted])["value"].startswith("Answer ready: 2 sources, best match 10.0/10")


def test_the_page_description_says_ask_lists_titles_on_a_titles_only_copy():
    health = {"do": "event", "target": "document", "type": "health:update",
              "detail": {"privacy": {"llm": "stub"}, "corpus": {"titles_only": True}}}
    r = run_case("js/ask.js", "renderAsk", [EL], actions=[health])
    assert text_of(find(find(r["args"][0], cls="screen-head"), "p")) == (
        "Finds papers whose titles match your question. This copy has titles only, so there are no passages "
        "to quote or check.")
    back = dict(health, detail={"privacy": {"llm": "stub"}, "corpus": {"titles_only": False}})
    r = run_case("js/ask.js", "renderAsk", [EL], actions=[health, back])
    assert text_of(find(find(r["args"][0], cls="screen-head"), "p")).startswith("A cited answer from the papers")


def test_a_marker_keeps_the_punctuation_after_it_on_its_line():
    r = run_case("js/ask.js", "answerBlock", ["A finding [P1]. Next one [P2], more.", [{"marker": "P1"}, {"marker": "P2"}]])
    cites = find_all(r["tree"], "span", cls="cite")
    assert [text_of(c) for c in cites] == ["P1.", "P2,"]
    assert text_of(r["tree"]) == "A finding P1. Next one P2, more."


def test_a_refusal_lists_no_passage_that_shares_no_word_with_the_question():
    src = [{"marker": "P1", "citation": "Volcano seismology", "relevance": 0.0, "cited": False},
           {"marker": "P2", "citation": "Unrelated", "relevance": 0.0, "cited": False}]
    r = run_case("js/ask.js", "sourcesList", [src, "word-overlap"])
    assert r["text"] == "No passage shares a word with the question."
    r = run_case("js/ask.js", "sourcesList", [[dict(src[0], relevance=2.0), src[1]], "word-overlap"])
    assert "Volcano seismology" in r["text"] and "Unrelated" not in r["text"]


def test_a_non_latin_question_without_results_says_the_search_matches_english_words():
    body = {"question": "단백질", "answer": "No sufficiently relevant evidence found in the corpus for this question.",
            "writer": "extractive-stub", "claims": 0, "grounding": 0.0, "verifier": "stub", "sources": [],
            "top_relevance": None, "relevance_method": "word-overlap"}
    r = ask(body, value="단백질-리간드 결합 예측의 정확도")
    text = text_of(r["args"][0])
    assert "Without a language model the search matches English words only." in text
    assert "Top relevance" not in text                                   # nothing was retrieved


def test_the_demo_notice_on_a_titles_only_corpus_says_so():
    health = {"privacy": {"llm": "stub"}, "corpus": {"titles_only": True}}
    r = run_case("js/ask.js", "renderAsk", [EL],
                 actions=[{"do": "event", "target": "document", "type": "health:update", "detail": health}])
    text = text_of(find(r["args"][0], cls="demo-notice"))
    assert "This copy of the corpus has titles only (no abstracts), so answers list matching paper titles." in text
    # the connect-a-model sentence is its own span, which phones hide
    assert text_of(find(find(r["args"][0], cls="demo-notice"), "span", cls="demo-connect")) == (
        'To connect a model, see "Connect a local model (Ollama)" in phase0/README.md.')
    # Hypothesize cannot work on this copy: a calm panel says so in the form's place instead.
    r = run_case("js/hypothesize.js", "renderHypothesize", [EL],
                 actions=[{"do": "event", "target": "document", "type": "health:update", "detail": health}])
    assert find_all(r["args"][0], cls="demo-notice") == []
    panel = find(r["args"][0], cls="unavailable")
    assert text_of(find(panel, "h2")) == "Not available on this copy"
    assert "This copy has titles only." in text_of(panel)


def test_dismissing_the_demo_notice_moves_focus_to_the_screen_heading():
    code = f"""
import {{ demoModeNotice }} from '{(WEB / "js" / "dom.js").as_uri()}';
export function go() {{
  const screen = document.createElement('div');
  screen.className = 'screen';
  const h1 = document.createElement('h1');
  h1.setAttribute('tabindex', '-1');
  screen.append(h1, demoModeNotice({{ llm: 'stub' }}));
  document.body.append(screen);
  screen.querySelector('.demo-notice button').click();
  return {{ h1: document.activeElement === h1, gone: !screen.querySelector('.demo-notice') }};
}}
"""
    assert run_case(inline(code), "go", [])["value"] == {"h1": True, "gone": True}


# ---------------------------------------------------------------- Hypothesize
_ASK_DRAFT = """
import { askAbout } from '%s';
export function go(statement) {
  const notice = document.createElement('div');
  notice.id = 'notice';
  const screen = document.createElement('div');
  screen.setAttribute('data-screen', 'ask');
  const q = document.createElement('textarea');
  q.setAttribute('name', 'question');
  q.value = 'my own draft';
  screen.append(q);
  document.body.append(notice, screen);
  askAbout(statement);
  return new Promise((resolve) => setTimeout(() => {
    const filled = q.value;
    const said = notice.textContent;
    notice.querySelector('button').click();               // Undo
    resolve({ filled, said, restored: q.value });
  }, 0));
}
"""


def test_ask_about_this_offers_undo_for_a_replaced_draft():
    mod = (WEB / "js" / "hypothesize.js").as_uri()
    r = run_case(inline(_ASK_DRAFT % mod), "go", ["Adding cobalt raises the yield [2001.00001]."],
                 url="http://localhost:8080/#hypothesize")
    v = r["value"]
    assert v["filled"] == "What evidence supports this: Adding cobalt raises the yield?"
    assert v["said"].startswith("Replaced your draft question.") and "Undo" in v["said"]
    assert v["restored"] == "my own draft"


def test_the_card_heading_is_the_statement_once():
    # An extractive statement: the finding is the heading and the full statement is printed once,
    # under Rationale. A model's statement is the heading itself, once.
    stmt = 'Test whether the finding "Covalent inhibitors improve selectivity" [2001.00001] can advance: G'
    r = run_case("js/hypothesize.js", "hypothesisCard", [{"statement": stmt, "supporting": []}, {"$set": []}])
    assert text_of(find(r["tree"], "h3")) == "Covalent inhibitors improve selectivity"
    assert text_of(r["tree"]).count(stmt) == 1
    assert text_of(find(find(r["tree"], "details", cls="rationale"), "p", cls="statement")) == stmt
    stmt = "Covalent inhibitors improve selectivity of kinase X"
    r = run_case("js/hypothesize.js", "hypothesisCard", [{"statement": stmt, "supporting": []}, {"$set": []}])
    assert text_of(find(r["tree"], "h3")) == stmt and text_of(r["tree"]).count(stmt) == 1


# ---------------------------------------------------------------- Library
STATS = {"papers": 3, "with_abstract": 0, "recent_2025": 1, "chunks": 3,
         "categories": [{"id": "03_exp", "label": "Experiment design", "count": 2}],
         "years": [{"year": 2024, "count": 3}], "sources": [{"source": "arxiv", "count": 2}, {"source": "pubmed", "count": 1}]}


def library(body, actions):
    return run_case("js/library.js", "renderLibrary", [EL],
                    fetch={"/corpus/stats": {"body": STATS}, "/corpus/search": [{"body": b} for b in body]},
                    actions=actions)


def test_an_exact_identifier_hit_stands_alone_with_the_rest_behind_a_disclosure():
    body = {"query": "2510.22085", "no_match": False,
            "hits": [{"title": "The paper", "exact": True}, {"title": "Other A", "score": 0.016}, {"title": "Other B", "score": 0.015}]}
    r = library([body], [{"do": "input", "target": "input[name=q]", "value": "2510.22085"}, SUBMIT])
    sec = find(r["args"][0], "section", cls="section")
    assert text_of(find(sec, "h2")) == "Paper with identifier “2510.22085”"
    details = find(sec, "details", cls="others")
    assert text_of(find(details, "summary")) == "Other results (2 papers)" and "open" not in details["attrs"]


def test_a_title_is_not_printed_twice_and_a_titles_only_corpus_is_explained():
    r = run_case("js/library.js", "hitCard", [{"title": "Same text", "snippet": "Same text"}])
    assert find_all(r["tree"], "p", cls="snippet") == []
    r = run_case(inline(f"""
import {{ renderLibrary }} from '{(WEB / "js" / "library.js").as_uri()}';
export async function lib() {{ const m = document.createElement('div'); document.body.append(m); await renderLibrary(m).refresh(); return m; }}
"""), "lib", [], fetch={"/corpus/stats": {"body": STATS}})
    text = text_of(r["tree"])
    assert "with an abstract" not in text
    # one summary line, the titles-only copy said in its second item (the harness year is 2026)
    line = find(r["tree"], "p", cls="corpus-summary")
    assert text_of(line) == ("3 papers"
                             "titles and metadata only (abstracts not included in this copy)"
                             "0 from 2025 or later3 passages indexed")      # counted from the years (2024 only)
    assert [text_of(b) for b in find_all(line, "b")] == ["3", "0", "3"]
    assert find_all(r["tree"], cls="tiles") == []
    assert "arXiv" in text and "PubMed" in text and "arxiv" not in text.replace("arXiv", "")
    # with abstracts, the second item counts them; the recent count comes from the years
    stats = {**STATS, "with_abstract": 2, "years": [{"year": 2023, "count": 1}, {"year": 2025, "count": 2}]}
    r = run_case(inline(f"""
import {{ renderLibrary }} from '{(WEB / "js" / "library.js").as_uri()}';
export async function lib() {{ const m = document.createElement('div'); document.body.append(m); await renderLibrary(m).refresh(); return m; }}
"""), "lib", [], fetch={"/corpus/stats": {"body": stats}})
    line = find(r["tree"], "p", cls="corpus-summary")
    assert text_of(line) == "3 papers2 with an abstract2 from 2025 or later3 passages indexed"


def test_the_status_names_the_category_and_an_empty_filtered_list_says_why():
    v = run_case("js/library.js", "searchSummary", [10, False, "battery", "Energy"])["value"]
    assert v == "Showing the 10 closest papers in Energy"
    v = run_case("js/library.js", "searchSummary", [3, False, "2510.22085", "", True])["value"]
    assert v == "Found the paper with this identifier"
    r = run_case("js/library.js", "searchResults", [{"query": "q", "hits": []}, "q", {"id": "03_exp", "label": "Experiment design"}])
    assert "None of the papers that match this query best are in this category." in r["text"]


def test_removing_the_category_filter_keeps_focus_on_the_form():
    code = f"""
import {{ renderLibrary }} from '{(WEB / "js" / "library.js").as_uri()}';
export async function lib() {{
  const m = document.createElement('div'); document.body.append(m);
  await renderLibrary(m).refresh();
  m.querySelector("button[data-category='03_exp']").click();
  const remove = m.querySelector('.filter button');
  const text = remove.textContent;
  remove.click();
  return {{ text, focus: document.activeElement && document.activeElement.getAttribute('name') }};
}}
"""
    r = run_case(inline(code), "lib", [], fetch={"/corpus/stats": {"body": STATS}})
    assert r["value"] == {"text": "Remove", "focus": "q"}


def test_a_query_of_spaces_is_not_sent():
    r = library([{"query": "x", "hits": []}], [{"do": "input", "target": "input[name=q]", "value": "   "}, SUBMIT])
    assert [f for f in r["fetches"] if "/corpus/search" in f["path"]] == []
    # the message sits under the field (aria-invalid), not in an error box
    msg = find(r["body"], "p", cls="field-error")
    assert text_of(msg) == "Enter a search query."
    q = find(r["body"], "input", name="q")
    assert q["attrs"]["aria-invalid"] == "true" and msg["attrs"]["id"] in q["attrs"]["aria-describedby"].split()
    assert find_all(r["body"], "div", cls="error") == []


# ---------------------------------------------------------------- Research
def test_a_goal_of_spaces_is_not_sent():
    r = run_case("js/research.js", "renderResearch", [EL], fetch={"/domains": {"body": []}, "/jobs": {"body": []},
                                                                  "/ledger": {"body": {"entries": []}}},
                 actions=[{"do": "input", "target": "textarea[name=goal]", "value": "   "}, SUBMIT])
    assert [f for f in r["fetches"] if f["path"] == "/research"] == []
    assert text_of(find(r["body"], "p", cls="field-error", id="research-goal-error")) == "Enter a research goal."


def test_a_safety_stop_is_blocked_not_done():
    job = {"id": "j1", "status": "done", "blocked": True}
    r = run_case("js/jobs.js", "jobBadge", [job])
    assert text_of(r["tree"]) == "blocked" and "st-blocked" in r["tree"]["attrs"]["class"]
    s = run_case("js/jobs.js", "statusSentence", [{"status": "done", "result": {"stopped_reason": "safety"}}])["value"]
    assert s.startswith("blocked: the safety screen stopped this goal")
    assert text_of(run_case("js/jobs.js", "jobBadge", [{"status": "done"}])["tree"]) == "done"


def test_promoted_rows_show_the_round_of_this_run():
    rows = [{"statement": "A > B on q in chemistry", "p": 0.01, "round": 17, "run_round": 2},
            {"statement": "C > D on q in chemistry", "p": 0.02, "round": 3, "run_round": None}]
    r = run_case("js/results.js", "promotedTable", [rows])
    cells = [[text_of(td) for td in find_all(tr, "td")] for tr in find_all(r["tree"], "tr")][1:]
    assert [c[-1] for c in cells] == ["2", "earlier run"]


def test_a_run_that_promoted_nothing_says_so_plainly():
    res = {"goal": "g", "stopped_reason": "rounds", "rounds_run": 3, "promoted": [], "tested": 4, "evaluations": 10,
           "gate": "pending-human-review", "ledger": {"counts": {"promoted": 2, "total": 9}}}
    r = run_case("js/results.js", "researchResult", [res])
    assert "No claim passed the statistical gate in this run. 2 promoted in the ledger so far." in r["text"]
    assert "None is a discovery" not in r["text"] and "pending human review" not in r["text"]


# ---------------------------------------------------------------- Knowledge
ENTRY = {"id": "h1", "statement": "CCO > CCN on quality in chemistry", "status": "promoted", "p": 0.01, "round": 1}


def test_an_unknown_ledger_filter_is_reported_and_the_address_corrected():
    code = f"""
import {{ ledgerView }} from '{(WEB / "js" / "ledger.js").as_uri()}';
export function go() {{
  const notice = document.createElement('div'); notice.id = 'notice'; document.body.append(notice);
  document.body.append(ledgerView({{ entries: [{{"id": "h1", "statement": "s", "status": "promoted"}}], counts: {{ promoted: 1, total: 1 }} }},
    {{ reviews: {{ latest: {{}} }} }}));
  return {{ hash: location.hash, notice: notice.textContent }};
}}
"""
    r = run_case(inline(code), "go", [], url="http://localhost:8080/#knowledge/bogus")
    assert r["value"]["hash"] == "#knowledge/promoted"
    assert r["value"]["notice"].startswith('Unknown ledger filter "bogus"; showing promoted.')


def test_an_empty_ledger_shows_no_filters():
    r = run_case("js/ledger.js", "ledgerView", [{"entries": [], "counts": {"total": 0}}, {"filter": "all"}])
    assert find_all(r["tree"], "input") == [] and find_all(r["tree"], cls="chips") == []
    assert "The hypothesis ledger is empty." in r["text"]


def test_the_review_note_is_printed_once_and_row_buttons_name_their_claim():
    entries = [ENTRY, dict(ENTRY, id="h2", statement="CCC > CCN on quality in chemistry")]
    r = run_case("js/ledger.js", "ledgerView", [{"entries": entries, "counts": {"promoted": 2, "total": 2}},
                                                {"filter": "promoted", "reviews": {"latest": {}}}])
    assert r["text"].count("A review records a human decision.") == 1
    details = find_all(r["tree"], "button", data_details="h2")[0]
    assert details["attrs"]["aria-label"] == "Details for CCC > CCN on quality in chemistry"
    sort = find_all(r["tree"], "button", data_sort="p")[0]
    assert sort["attrs"]["aria-label"] == "Sort by p-value"
    heads = [text_of(th) for th in find_all(r["tree"], "th")]
    assert heads[:3] == ["Status", "Claim", "Details"] and heads[-1] == "Review"
    # the ledger round moved to Details; it stays reachable as a sort
    options = [text_of(o) for o in find_all(find(r["tree"], "select", name="ledger-sort"), "option")]
    assert "Ledger round, newest first" in options


# ---------------------------------------------------------------- dom.js
def test_plain_title_removes_simple_latex():
    v = run_case("js/dom.js", "plainTitle", ["\\textbf{\\textsc{HepUKE}}: a $\\alpha$-helix  model"])["value"]
    assert v == "HepUKE: a alpha-helix model"


# ---------------------------------------------------------------- follow-up fixes
def test_ask_about_this_drops_the_ellipsis_of_a_cut_finding():
    stmt = 'Test whether the finding "Generative models predict kinase…" [2001.00001] can advance: G'
    v = run_case("js/hypothesize.js", "askText", [stmt])["value"]
    assert v == 'What evidence is there that the finding "Generative models predict kinase" can advance: G?'


def test_a_long_statement_is_cut_in_the_card_heading_and_printed_in_full():
    stmt = "Doping the cathode with cobalt raises the cycle life " * 10
    r = run_case("js/hypothesize.js", "hypothesisCard", [{"statement": stmt, "supporting": []}, {"$set": []}])
    head = text_of(find(r["tree"], "h3"))
    assert len(head) <= 300 and head.endswith("…")
    assert text_of(find(r["tree"], "p", cls="statement")) == stmt.strip()


def test_the_standing_no_model_notes_are_not_drawn_as_warnings():
    notes = run_case("js/ask.js", "trustNotes", [{"writer": "extractive-stub", "verifier": "stub", "claims": 2}])["value"]
    assert [n[0] for n in notes] == ["note", "note"]


def test_the_activity_summary_names_passages_and_missing_full_text():
    v = run_case("js/about.js", "summaryText", ["papers=67708, chunks=67708, fulltext_chunks=0"])["value"]
    assert v == "papers 67,708, passages 67,708, no full text"
    v = run_case("js/about.js", "summaryText", ["fulltext_chunks=12"])["value"]
    assert v == "full-text passages 12"


def test_the_length_counter_announces_only_near_and_over_the_limit():
    r = run_case("js/ask.js", "renderAsk", [EL], fetch={},
                 actions=[{"do": "input", "target": "textarea", "value": "x" * 3600},
                          {"do": "input", "target": "textarea", "value": "x" * 3601}])
    assert find_all(r["body"], cls="char-count", aria_live="polite") == []
    assert text_of(find(r["body"], cls="sr-only", aria_live="polite")) == "Near the 4,000-character limit."
    r = run_case("js/ask.js", "renderAsk", [EL], fetch={},
                 actions=[{"do": "input", "target": "textarea", "value": "x" * 4001}])
    assert text_of(find(r["body"], cls="sr-only", aria_live="polite")) == "Over the 4,000-character limit."
