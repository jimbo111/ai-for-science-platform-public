"""DOM-level checks of the web UI modules, run in node through tests/web_harness.js (no browser).

The first group checks the harness itself (module loading, fetch stub, timers, actions, argument
markers, and the ways a case fails: a pending export, a throwing listener, an unhandled rejection,
markup APIs); the second holds baseline cases on rendering code: el(), the pval/elapsed formatters,
answerBlock, trustPanel, yearChart, hitCard (a row of the divided hit list) and claimCell; the third holds the cases of the
app-surface changes (privacy chip and footer, research results, refusals, structured claims,
robustness to odd payloads), several of them fed with payloads from the real API through
the `real_api` fixture (tests/conftest.py). Every test skips when node is absent, and the
real-payload ones also when fastapi is."""
from __future__ import annotations

from urllib.parse import quote

import pytest

from webui import EL, HarnessError, find, find_all, js_fn, js_set, requires_node, run_case, text_of

pytestmark = requires_node
START = 1767225600000                                  # the harness's default clock, 2026-01-01T00:00:00Z


def inline(code: str) -> str:
    """An inline ES module for harness checks (no file under aiscience/web is added for them)."""
    return "data:text/javascript," + quote(code)


# ---------------------------------------------------------------- the harness itself
def test_harness_refuses_app_js():
    for spec in ("app.js", "./app.js"):
        r = run_case(spec, "route", allow_error=True)
        assert not r["ok"] and "never loaded" in r["error"]["message"]


def test_missing_export_is_an_error_naming_the_exports():
    r = run_case("js/dom.js", "noSuchThing", allow_error=True)
    assert not r["ok"]
    assert "noSuchThing" in r["error"]["message"] and "pval" in r["error"]["message"]
    with pytest.raises(HarnessError):
        run_case("js/dom.js", "noSuchThing")


def test_non_function_export_is_returned_as_its_value():
    r = run_case("js/dom.js", "reducedMotion")
    assert r["value"] is False
    r = run_case("js/dom.js", "reducedMotion", media={"(prefers-reduced-motion: reduce)": True})
    assert r["value"] is True


def test_fetch_stub_answers_and_records_calls():
    r = run_case("js/api.js", "api", ["/ask", {"question": "q", "k": 3}],
                 fetch={"POST /ask": {"body": {"answer": "ok"}}})
    assert r["value"] == {"answer": "ok"}
    assert r["fetches"] == [{"method": "POST", "path": "/ask", "body": {"question": "q", "k": 3}, "matched": "POST /ask"}]
    assert [e["type"] for e in r["events"]] == ["api:reachable"]


def test_unstubbed_path_answers_404_and_network_errors_reject():
    r = run_case("js/api.js", "api", ["/nowhere"], allow_error=True)
    assert not r["ok"] and "no fetch stub for GET /nowhere" in r["error"]["message"]
    assert r["fetches"][0]["matched"] is None
    r = run_case("js/api.js", "api", ["/health"], fetch={"/health": {"reject": "connection refused"}}, allow_error=True)
    assert r["error"]["message"].startswith("Could not reach the server, so this request was not answered.")
    assert [e["type"] for e in r["events"]] == ["api:unreachable"]


def test_error_detail_from_the_server_is_the_message():
    r = run_case("js/api.js", "api", ["/x"], fetch={"/x": {"status": 422, "body": {"detail": "k must be positive"}}},
                 allow_error=True)
    assert r["error"]["message"] == "k must be positive"


def test_timers_are_virtual_and_function_markers_record_calls():
    # pollJob re-polls on a 1.5 s timer until the server reports done.
    running = {"id": "j1", "status": "running"}
    done = {"id": "j1", "status": "done", "result": None}
    r = run_case("js/jobs.js", "pollJob", ["j1", js_fn("update")],
                 fetch={"/jobs/j1": [{"body": running}, {"body": done}]}, advance_ms=5000)
    assert [c[0]["status"] for c in r["calls"]["update"]] == ["running", "done"]
    assert len(r["fetches"]) == 2                      # it stopped after 'done'
    assert r["now"] - START == 5000                    # the clock moved by exactly advance_ms


def test_set_marker_and_element_marker():
    h = {"statement": "Short claim", "score": 0.5, "novelty": 0.25, "feasibility": 0.75, "supporting": []}
    r = run_case("js/hypothesize.js", "hypothesisCard", [h, js_set(["score"])])
    labels = [text_of(n) for n in find_all(r["tree"], cls="metric-l")]
    assert labels == ["novelty", "feasibility"] and "0.25" in r["text"]
    r = run_case("js/dom.js", "el", ["p", {"text": "x"}])
    assert r["body"]["children"] == []                 # a returned node is not mounted
    r = run_case("js/claims.js", "claimCell", ["free text"], imports=["js/dom.js"])
    assert r["text"] == "free text"


def test_element_marker_is_a_mounted_element_the_export_renders_into():
    r = run_case("js/ask.js", "renderAsk", [EL])
    mount = r["args"][0]
    assert mount["tag"] == "div"
    form = find(mount, "form")
    assert find(form, "textarea", name="question")["on"] == ["input", "keydown"]   # length counter, Enter
    assert find(form, "input", name="k")["value"] == "6"
    assert form["on"] == ["apierror", "invalid", "submit"]          # 'invalid' clears a stale error box
    assert r["body"]["children"] == [mount]            # the mount is the element appended to body
    assert r["tree"]["tag"] == "textarea"              # renderAsk returns the question box


def test_async_export_waiting_on_a_virtual_timer_settles():
    mod = inline("export async function f() { await new Promise((r) => setTimeout(r, 1000)); return 42; }")
    r = run_case(mod, "f")
    assert r["value"] == 42 and r["now"] - START == 1000
    r = run_case(mod, "f", advance_ms=3000)            # the wait counts towards advance_ms
    assert r["value"] == 42 and r["now"] - START == 3000
    with pytest.raises(HarnessError, match=r"export never settled \(pending on a virtual timer\?\)"):
        run_case(mod, "f", advance_ms=500)             # advance_ms caps the wait


def test_a_never_settling_case_fails_with_a_message():
    with pytest.raises(HarnessError, match=r"export never settled \(pending on a virtual timer\?\)"):
        run_case(inline("export function f() { return new Promise(() => {}); }"), "f")
    # An import pending on a timer leaves main() waiting until the event loop empties.
    stuck = inline("await new Promise((r) => setTimeout(r, 10)); export const x = 1;")
    r = run_case("js/dom.js", "pval", [0.5], imports=[stuck], allow_error=True)
    assert not r["ok"] and "export never settled" in r["error"]["message"]
    assert "event loop emptied" in r["error"]["message"]


THROWING_BUTTON = inline(
    "export function f() { const b = document.createElement('button'); b.id = 'b';"
    " b.addEventListener('click', () => { throw new TypeError('boom'); }); document.body.append(b); return b; }")


def test_a_throwing_listener_fails_the_case():
    with pytest.raises(HarnessError, match=r"'click' listener threw TypeError: boom"):
        run_case(THROWING_BUTTON, "f", actions=[{"do": "click", "target": "#b"}])
    r = run_case(THROWING_BUTTON, "f", actions=[{"do": "click", "target": "#b"}], allow_error=True)
    assert r["ok"]                                     # the action itself did not throw, as in a browser
    assert r["listener_errors"] == [{"type": "click", "name": "TypeError", "message": "boom"}]
    assert any("boom" in c["text"] for c in r["console"])
    assert run_case(THROWING_BUTTON, "f")["listener_errors"] == []   # no click, no error


def test_an_unhandled_rejection_fails_the_case():
    mod = inline("export function f() { Promise.reject(new Error('late')); return 1; }")
    with pytest.raises(HarnessError, match="unhandled promise rejection: late"):
        run_case(mod, "f")
    r = run_case(mod, "f", allow_error=True)
    assert r["ok"] and r["value"] == 1 and r["rejections"] == ["late"]


@pytest.mark.parametrize("stmt", ["e.innerHTML = '<b>x</b>'", "e.outerHTML = '<b>x</b>'",
                                  "e.insertAdjacentHTML('beforeend', '<b>x</b>')", "void e.innerHTML"])
def test_markup_apis_throw(stmt):
    api = stmt.split(".")[1].split(" ")[0].split("(")[0]
    mod = inline(f"export function f() {{ const e = document.createElement('div'); {stmt}; return e; }}")
    with pytest.raises(HarnessError, match=f"{api} is not supported; use textContent / el"):
        run_case(mod, "f")


def test_fetch_accepts_a_url_object():
    mod = inline("export async function f() { const r = await fetch(new URL('/x?a=1', location.href)); return r.json(); }")
    r = run_case(mod, "f", fetch={"/x?a=1": {"body": {"ok": 1}}})
    assert r["value"] == {"ok": 1} and r["fetches"][0]["path"] == "/x?a=1"


def test_click_action_runs_listeners_focus_and_timers():
    # answerBlock's marker button scrolls to and focuses the source item, which flashes for 1.2 s.
    page = [["li", {"id": "src-P1", "tabindex": "-1"}]]
    sources = [{"marker": "P1"}]
    r = run_case("js/ask.js", "answerBlock", ["See [P1].", sources], page=page,
                 actions=[{"do": "click", "target": "button.marker"}])
    assert r["active"]["id"] == "src-P1"
    assert find(r["body"], "li", id="src-P1")["attrs"]["class"] == "flash"
    r = run_case("js/ask.js", "answerBlock", ["See [P1].", sources], page=page,
                 actions=[{"do": "click", "target": "button.marker"}, {"do": "advance", "ms": 1300}])
    assert find(r["body"], "li", id="src-P1")["attrs"].get("class", "") == ""


def test_unsupported_selector_is_reported_not_silently_unmatched():
    r = run_case("js/dom.js", "el", ["ul", {}], actions=[{"do": "click", "target": "li:first-child"}], allow_error=True)
    assert not r["ok"] and "not supported" in r["error"]["message"]
    r = run_case("js/dom.js", "el", ["ul", {}], actions=[{"do": "click", "target": "li"}], allow_error=True)
    assert "no element matches" in r["error"]["message"]
    for sel in ("body >> ul", "body > > ul", "> ul", "ul >", "ul + li", "ul ~ li"):
        r = run_case("js/dom.js", "el", ["ul", {}], page=[["ul", {}]], actions=[{"do": "click", "target": sel}],
                     allow_error=True)
        assert not r["ok"] and "not supported" in r["error"]["message"], sel
    assert run_case("js/dom.js", "el", ["ul", {}], page=[["ul", {}]],
                    actions=[{"do": "click", "target": "body > ul"}])["ok"]


# ---------------------------------------------------------------- baseline rendering cases
def test_el_sets_text_through_textContent_only():
    markup = '<img src=x onerror="alert(1)">'
    r = run_case("js/dom.js", "el", ["div", {"class": "c", "text": markup, "hidden": True, "title": None, "open": False},
                                     "<b>child</b>", 3])
    t = r["tree"]
    assert t["tag"] == "div"
    assert t["attrs"] == {"class": "c", "hidden": ""}             # null and false attributes are skipped
    assert t["children"] == [markup, "<b>child</b>", "3"]         # strings stay text nodes
    assert find_all(t, "img") == [] and find_all(t, "b") == []


@pytest.mark.parametrize("p, shown", [(0.0004, "<0.001"), (0.001, "0.001"), (0.0123, "0.012"), (0.5, "0.500"),
                                      (None, "—"), ("0.2", "—")])
def test_pval_formatting(p, shown):
    assert run_case("js/dom.js", "pval", [p])["value"] == shown


@pytest.mark.parametrize("ms, shown", [(0, "0:00"), (999, "0:00"), (65_000, "1:05"), (3_600_000, "60:00"),
                                       (None, "—"), (-1, "—")])
def test_elapsed_formatting(ms, shown):
    assert run_case("js/dom.js", "elapsed", [ms])["value"] == shown


def test_answer_block_on_a_plain_answer():
    text = "Bayesian optimization raises yield [P1].\n\nIt needs fewer runs [P2]. Unknown [P9] stays text."
    sources = [{"marker": "P1"}, {"marker": "P2"}]
    r = run_case("js/ask.js", "answerBlock", [text, sources])
    t = r["tree"]
    assert t["tag"] == "div" and t["attrs"]["class"] == "answer"
    paras = find_all(t, "p")
    assert len(paras) == 2
    assert text_of(paras[0]) == "Bayesian optimization raises yield P1."
    buttons = find_all(t, "button", cls="marker")
    assert [text_of(b) for b in buttons] == ["P1", "P2"]
    assert buttons[0]["attrs"]["aria-label"] == "Go to source P1" and buttons[0]["on"] == ["click"]
    assert "Unknown [P9] stays text." in text_of(paras[1])        # no button for a marker without a source
    r = run_case("js/ask.js", "answerBlock", [None, []])
    assert r["text"] == "" and len(find_all(r["tree"], "p")) == 1


def test_trust_panel_stub_verifier_and_unverified_claims():
    a = {"verifier": "stub", "grounding": 0.5, "unverified": ["Claim one.", "Claim two."]}
    r = run_case("js/ask.js", "trustPanel", [a])
    t = r["tree"]
    assert t["tag"] == "aside" and t["attrs"]["aria-label"] == "Trust panel"
    assert text_of(find(t, cls="big")) == "50%"
    bar = find(t, cls="bar")
    assert "bar-neutral" in bar["attrs"]["class"]
    assert bar["children"][0]["attrs"]["style"] == "width: 50%;"
    assert "Checked by word matching only" in r["text"] and "word matching (stub)" in r["text"]
    danger = find(t, cls="danger")
    assert text_of(find(danger, "b")) == "2 claims not verified against sources"
    assert [text_of(li) for li in find_all(danger, "li")] == ["Claim one.", "Claim two."]
    assert "No warnings raised" not in r["text"]


def test_trust_panel_without_warnings():
    r = run_case("js/ask.js", "trustPanel", [{"verifier": "llm", "confidence": 0.9}])
    assert text_of(find(r["tree"], cls="big")) == "90%"            # confidence stands in for grounding
    assert "bar-neutral" not in find(r["tree"], cls="bar")["attrs"]["class"]
    assert text_of(find(r["tree"], cls="calm")).startswith("No warnings raised")
    assert "Verifier: llm" in r["text"]


def test_trust_panel_flags_degraded_and_marginal_answers():
    a = {"verifier": "llm", "grounding": 1.0, "degraded": True, "relevance_marginal": True, "top_relevance": 3.4}
    r = run_case("js/ask.js", "trustPanel", [a])
    titles = [text_of(find(w, "b")) for w in find_all(r["tree"], cls="warning")]
    assert titles == ["Ran degraded", "Marginally on-topic"]
    assert "Best passage relevance 3.4/10" in r["text"]


def test_year_chart_sorts_years_and_scales_bars():
    years = [{"year": 2022, "count": 10}, {"year": 2020, "count": 5}, {"year": None, "count": 99}, None]
    r = run_case("js/library.js", "yearChart", [years])
    t = find(r["tree"], "div", cls="years")             # the chart; a 'Show as table' details follows it
    assert t["attrs"]["role"] == "img" and t["attrs"]["aria-label"] == "Papers by year, 2020-2022, peak 2022 with 10"
    cols = t["children"]                                 # 2021 is filled with a zero bar (linear axis)
    assert [c["attrs"]["title"] for c in cols] == ["2020: 5 papers", "2021: 0 papers", "2022: 10 papers"]
    assert [find(c, "i")["attrs"]["style"] for c in cols] == ["height: 50%;", "height: 0%;", "height: 100%;"]
    assert [text_of(find(c, "span", cls="year-label")) for c in cols] == ["2020", "2021", "2022"]


def test_year_chart_without_data():
    r = run_case("js/library.js", "yearChart", [[{"year": None, "count": 1}]])
    assert r["tree"]["attrs"]["class"] == "empty" and r["text"] == "No year data."


def test_hit_card_with_link_categories_and_relevance():
    h = {"title": "Bayesian optimization for catalyst yield", "url": "https://arxiv.org/abs/2001.00001",
         "year": 2020, "venue": "ICML", "relevance": 7.5, "snippet": "We use Bayesian optimization.",
         "categories": ["03_experiment-design-automation", "10_data-knowledge-infra"]}
    r = run_case("js/library.js", "hitCard", [h])
    t = r["tree"]
    assert t["tag"] == "li" and t["attrs"]["class"] == "hit"
    a = find(find(t, "h3"), "a")
    assert a["attrs"] == {"href": "https://arxiv.org/abs/2001.00001", "target": "_blank",
                          "rel": "noopener noreferrer"}
    assert text_of(a) == h["title"] + " (opens in new tab)"     # the suffix is .sr-only
    meta = find(t, cls="meta")
    # The hit shows no relevance figure (the score is the retrieval order, not a rating)
    assert text_of(meta) == "2020 · ICML"
    assert "relevance" not in r["text"]
    assert text_of(find(t, "p", cls="snippet")) == "We use Bayesian optimization."
    assert [text_of(c) for c in find(t, cls="hit-tags")["children"]] == ["Experiment design automation",
                                                                         "Data knowledge infra"]


def test_hit_card_with_a_non_web_url_and_no_title():
    # (An empty url is covered by test_hit_card_with_an_empty_url_is_not_a_link below.)
    r = run_case("js/library.js", "hitCard", [{"key": "arxiv:1", "url": "javascript:alert(1)", "relevance": None}])
    t = r["tree"]
    h3 = find(t, "h3")
    assert find_all(h3, "a") == [] and text_of(h3) == "arxiv:1"
    assert "relevance" not in r["text"]
    assert find_all(t, cls="hit-tags") == [] and find_all(t, cls="snippet") == []
    assert text_of(find(run_case("js/library.js", "hitCard", [{"url": "https://x.org/"}])["tree"], "h3")) == "Untitled (opens in new tab)"


def test_claim_cell_on_a_structured_statement():
    r = run_case("js/claims.js", "claimCell", ["CCO > c1ccccc1 on qed in chemistry",
                 {"arms": ["CCO"], "controls": ["c1ccccc1"], "objective": "qed",
                  "domain": "chemistry", "replicates": None}])
    t = r["tree"]
    assert t["tag"] == "span" and t["attrs"]["class"] == "claim"
    assert [text_of(c) for c in find_all(t, "code")] == ["CCO", "c1ccccc1"]
    assert text_of(find(t, cls="gt")) == ">"
    tag = find(t, cls="objective")
    # The objective tag carries its direction (higher is better), spelled out for screen readers
    assert text_of(tag) == "qed ↑ (higher is better)" and "tag" in tag["attrs"]["class"]
    free = run_case("js/claims.js", "claimCell", ["not a comparison"])["tree"]
    assert free == {"tag": "span", "attrs": {}, "children": ["not a comparison"]}


# ---- app-surface cases: research results, refusals, structured claims
HEADER = [["span", {"id": "status-chip", "class": "chip"}], ["span", {"id": "corpus-size"}],
          ["p", {"id": "nav-foot"}]]


def real_health(client, timeout=60.0):
    """The real /health response once the Copilot is built: (status, body)."""
    import time
    deadline = time.time() + timeout
    while (r := client.get("/health")).status_code == 503 and time.time() < deadline:
        time.sleep(0.05)
    return r.status_code, r.json()


def real_job(client, timeout=120.0, **body):
    import time
    jid = client.post("/research", json=body).json()["job_id"]
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = client.get(f"/jobs/{jid}").json()
        if job["status"] in ("done", "error"):
            assert job["status"] == "done", job
            return job
        time.sleep(0.05)
    raise AssertionError("research job did not finish")


def header(r):
    """The header nodes loadHealth fills, from a harness result."""
    return (find(r["body"], id="status-chip"), find(r["body"], id="corpus-size"), find(r["body"], id="nav-foot"))


# The chip and the footer follow the wired components and every egress path
def test_privacy_view_names_an_external_embedder_and_drops_self_hosted():
    v = run_case("js/health.js", "privacyView", [{"external": True, "embed_external": True, "llm": "stub"}])["value"]
    assert v["cls"] == "chip-danger" and "embeddings" in v["text"]
    assert v["foot"] == "Data leaves this machine: embeddings." and "self-hosted" not in v["foot"]
    v = run_case("js/health.js", "privacyView", [{"external": True, "llm_external": True, "embed_external": True,
                                                  "store_external": True, "llm": "openai"}])["value"]
    assert v["foot"] == "Data leaves this machine: LLM, embeddings, vector store."


def test_privacy_title_shows_effective_values_and_what_was_requested():
    p = {"external": False, "llm": "custom", "embed": "api", "verify": "stub", "verify_requested": "llm",
         "rerank": "none", "rerank_requested": "cross-encoder", "rerank_error": "ImportError", "sim": "stub"}
    v = run_case("js/health.js", "privacyView", [p])["value"]
    assert v["cls"] == "chip-ok" and v["foot"] == "Runs on self-hosted models."
    assert "verify=stub (requested llm)" in v["title"]
    assert "rerank=none (requested cross-encoder) [ImportError]" in v["title"]
    same = run_case("js/health.js", "privacyView", [{**p, "verify_requested": "stub"}])["value"]
    assert "verify=stub " in same["title"] and "requested llm" not in same["title"]


def test_header_from_the_real_health_on_stub_models(real_api):
    status, body = real_health(real_api)
    assert status == 200
    r = run_case("js/health.js", "loadHealth", [], fetch={"/health": {"body": body}}, page=HEADER)
    chip, size, foot = header(r)
    assert text_of(chip) == "demo mode (no model)" and "chip-muted" in chip["attrs"]["class"]
    assert text_of(size) == f"3 papers · {body['corpus']['chunks']} passages"
    assert text_of(foot).startswith("Demo mode: no language model is connected, and nothing leaves this machine.")
    assert [e["type"] for e in r["events"]] == ["api:reachable", "health:update"]
    assert r["events"][-1]["detail"] == body


def test_header_from_the_real_health_with_an_external_embedder(real_api, monkeypatch):
    from aiscience.models import embeddings
    stub = embeddings.StubEmbedder(dim=64)

    def offline(self, texts, prefix=""):
        out = stub.embed(list(texts))
        self._dim = out.shape[1]
        return out

    monkeypatch.setattr(embeddings.OpenAICompatEmbedder, "_embed", offline)
    monkeypatch.setenv("AISCI_EMBED", "api")
    monkeypatch.setenv("AISCI_EMBED_BASE_URL", "https://embed.example.com/v1")
    status, body = real_health(real_api)
    assert status == 200 and body["privacy"]["llm"] == "stub"
    r = run_case("js/health.js", "loadHealth", [], fetch={"/health": {"body": body}}, page=HEADER)
    chip, _, foot = header(r)
    assert "chip-danger" in chip["attrs"]["class"] and "embeddings" in text_of(chip)
    assert text_of(foot).startswith("Data leaves this machine: embeddings.")
    assert "self-hosted" not in text_of(r["body"])


# The health chip tells a server error, an unreachable server and indexing apart
def test_a_failed_build_renders_server_error_with_the_message(real_api, monkeypatch):
    monkeypatch.setenv("AISCI_VERIFY", "llm")                 # refused on the stub LLM
    status, body = real_health(real_api)
    assert status == 500
    r = run_case("js/health.js", "loadHealth", [], fetch={"/health": {"status": 500, "body": body}}, page=HEADER)
    chip, size, _ = header(r)
    assert text_of(chip) == "server error" and "chip-danger" in chip["attrs"]["class"]
    assert "AISCI_VERIFY" in chip["attrs"]["title"] and text_of(size) == ""
    last = r["events"][-1]
    assert last["type"] == "health:update" and last["detail"] is None


def test_an_unreachable_server_then_recovery_reloads_health():
    ok = {"ok": True, "chunks": 7, "corpus": {"papers": 3, "chunks": 7},
          "privacy": {"external": False, "llm": "stub", "embed": "stub"}}
    r = run_case("js/health.js", "loadHealth", [], page=HEADER,
                 fetch={"/health": [{"reject": "connection refused"}, {"body": ok}]})
    assert text_of(header(r)[0]) == "server unreachable" and len(r["fetches"]) == 1
    # any later call that reaches the server raises 'api:reachable': health loads again
    r = run_case("js/health.js", "loadHealth", [], page=HEADER, imports=["js/api.js"],
                 fetch={"/health": [{"reject": "connection refused"}, {"body": ok}]},
                 actions=[{"do": "event", "target": "document", "type": "api:reachable"}])
    chip, size, _ = header(r)
    assert len(r["fetches"]) == 2 and text_of(chip) == "demo mode (no model)" and text_of(size) == "3 papers · 7 passages"
    # without an outage first, 'api:reachable' does not reload
    r = run_case("js/health.js", "loadHealth", [], page=HEADER, fetch={"/health": {"body": ok}},
                 actions=[{"do": "event", "target": "document", "type": "api:reachable"}])
    assert len(r["fetches"]) == 1


def test_indexing_retries_until_ready():
    ok = {"ok": True, "chunks": 7, "corpus": {"papers": 3, "chunks": 7}, "privacy": {"llm": "stub", "embed": "stub"}}
    indexing = {"status": 503, "body": {"ok": False, "status": "indexing"}}
    r = run_case("js/health.js", "loadHealth", [], page=HEADER, fetch={"/health": [indexing]})
    assert text_of(header(r)[0]) == "indexing corpus…"
    r = run_case("js/health.js", "loadHealth", [], page=HEADER, fetch={"/health": [indexing, indexing, {"body": ok}]},
                 actions=[{"do": "advance", "ms": 6500}])
    assert len([f for f in r["fetches"] if not f["path"].startswith("/static/")]) == 3 and text_of(header(r)[0]) == "demo mode (no model)"


# A refusal shows no percentage, no calm "every claim matched", no 'n/a' card and no evidence
def test_trust_panel_on_a_refusal_says_no_checkable_claims():
    r = run_case("js/ask.js", "trustPanel", [{"claims": 0, "grounding": 0, "unverified": [], "verifier": "llm"}])
    assert "Every claim matched" not in r["text"] and "0%" not in r["text"] and "n/a" not in r["text"]
    assert "refusal" in r["tree"]["attrs"]["class"] and find_all(r["tree"], cls="big") == []
    assert "No checkable claims. Verifier: llm" in r["text"]
    assert find_all(r["tree"], cls="bar") == []


def test_ask_screen_on_a_real_refusal(real_api):
    a = real_api.post("/ask", json={"question": "zebra migration patterns across Antarctic ice", "k": 3}).json()
    assert a["claims"] == 0
    r = run_case("js/ask.js", "renderAsk", [EL], fetch={"POST /ask": {"body": a}},
                 actions=[{"do": "input", "target": "textarea", "value": "zebra migration"},
                          {"do": "submit", "target": "form"}])
    out = text_of(r["args"][0])
    assert "No checkable claims" in out and "Every claim matched" not in out
    assert "Cited in the answer" not in out
    if all(s["relevance"] == 0 for s in a["sources"]):
        # no retrieved passage shares a word with the question: none is listed as a near match
        assert "No passage shares a word with the question." in out
        assert "Nearest matches, not used as evidence" not in out
    # with a word in common they are the nearest matches, links as the url allows
    near = [dict(s, relevance=1.0) for s in a["sources"]]
    r = run_case("js/ask.js", "sourcesList", [near])
    assert "Nearest matches, not used as evidence" in text_of(r["tree"])
    items = find_all(r["tree"], "li", id="src-P1") + find_all(r["tree"], "li", id="src-P3")
    assert len(items) == 2
    assert find_all(items[0], "a")[0]["attrs"]["href"] == "https://arxiv.org/abs/2001.00001"
    assert find_all(items[1], "a") == []                      # url '' is not a link to the app
    assert run_case("js/ask.js", "renderAsk", [EL], fetch={"POST /ask": {"body": a}},
                    actions=[{"do": "input", "target": "textarea", "value": "zebra migration"},
                             {"do": "submit", "target": "form"}])["fetches"][0]["body"] == {"question": "zebra migration", "k": 6}


def test_sources_of_a_real_grounded_answer_are_split_by_citation(real_api):
    a = real_api.post("/ask", json={"question": "Bayesian optimization catalyst yield", "k": 3}).json()
    cited = [s["marker"] for s in a["sources"] if s["cited"]]
    other = [s["marker"] for s in a["sources"] if not s["cited"]]
    assert cited
    r = run_case("js/ask.js", "sourcesList", [a["sources"]])
    heads = [text_of(h) for h in find_all(r["tree"], "h3")]
    assert heads == ["Cited in the answer"] + (["Also retrieved (not cited)"] if other else [])
    lists = find_all(r["tree"], "ol")
    assert [li["attrs"]["id"] for li in find_all(lists[0], "li")] == [f"src-{m}" for m in cited]
    t = run_case("js/ask.js", "trustPanel", [a])["text"]
    assert f"{round(a['grounding'] * 100)}%" in t and "No checkable claims" not in t


# Claims render from structure; statements are never parsed or split
def test_a_replicated_claim_renders_apart_from_its_base():
    base = {"arms": ["CCO"], "controls": ["c1ccccc1"], "objective": "qed", "domain": "chemistry", "replicates": None}
    stmt = "CCO > c1ccccc1 on qed in chemistry"
    a = run_case("js/claims.js", "claimCell", [stmt, base])["text"]
    b = run_case("js/claims.js", "claimCell", [stmt + " (replicates=8)", {**base, "replicates": 8}])["text"]
    assert a != b and "replicates=8" in b and "replicates" not in a


def test_free_text_with_comparison_words_renders_in_full():
    stmt = "Test whether potency > baseline on assay 3 in kinases can advance: Find inhibitors"
    r = run_case("js/claims.js", "claimCell", [stmt, None])
    assert r["text"] == stmt and find_all(r["tree"], "code") == []


def test_a_supported_statement_with_a_semicolon_is_one_list_item():
    stmt = "Inhibitor A beats B on potency; replicated in two assays"
    lessons = "1 hypotheses tested; 1 supported (0 promoted)\nBuild on (supported): " + stmt
    items = {"supported": [stmt], "provisional": [], "refuted": [], "unsupported": []}
    r = run_case("js/results.js", "lessonsBlock", [lessons, items])
    lis = find_all(r["tree"], "li")
    assert [text_of(li) for li in lis] == [stmt]
    assert text_of(find_all(r["tree"], "p")[0]) == "1 hypotheses tested; 1 supported (0 promoted)"


def test_the_real_ledger_renders_every_row_from_its_claim(real_api):
    real_job(real_api, goal="improve catalyst yield", rounds=1, domains=["chemistry"], budget_evaluations=300)
    ledger = real_api.get("/ledger").json()
    structured = [e for e in ledger["entries"] if e["claim"] and e["claim"]["arms"] and e["claim"]["controls"]]
    assert structured
    # The cells must come from the claim object, not from parsing the statement: give one row a
    # statement that no longer matches its claim (no ' > ', no ' on ').
    structured[0]["statement"] = "free text that names no arms and no controls"
    # The default filter is 'promoted' and rows page by 50; show every entry, no review fetch
    r = run_case("js/ledger.js", "ledgerView", [ledger, {"filter": "all", "reviews": {"latest": {}}}])
    cells = find_all(r["tree"], "span", cls="claim")
    assert len(cells) == len(structured)
    for cell, e in zip(cells, structured):
        assert [text_of(c) for c in find_all(cell, "code")] == [" + ".join(e["claim"]["arms"]),
                                                               " + ".join(e["claim"]["controls"])]
    assert f"all {ledger['counts']['total']}" in r["text"]


# This run apart from the ledger; the stop reason names the budget; the real gate shows
def test_a_safety_stop_renders_the_gate_and_no_review_chip():
    res = {"goal": "g", "stopped_reason": "safety", "gate": "blocked-by-safety-screen", "budget_kind": "",
           "caveats": ["The goal matched the safety screen (13 §4)."], "promoted": [], "tested": 0,
           "rounds_run": 0, "evaluations": 0, "ledger": {"counts": {"promoted": 4, "total": 9}}}
    r = run_case("js/results.js", "researchResult", [res])
    assert "Stopped by the safety screen. Nothing was tested." in r["text"] and "(gate: blocked-by-safety-screen)" in r["text"]
    known = run_case("js/results.js", "researchResult", [dict(res, gate="route-to-human-biosecurity-review")])["text"]
    assert "This goal needs a human biosecurity review before it can run." in known
    assert "pending human review" not in r["text"] and "Ledger totals" not in r["text"]
    assert "Promoted this run" not in r["text"] and "§" not in r["text"]
    assert "The goal matched the safety screen." in r["text"]
    assert find(r["tree"], cls="error")["attrs"]["role"] == "alert"


@pytest.mark.parametrize("kind, shown", [("seconds", "Time budget reached"), ("evaluations", "Evaluation budget spent"),
                                         ("", "Budget spent")])
def test_budget_stop_copy_names_the_limit(kind, shown):
    res = {"goal": "g", "stopped_reason": "budget", "budget_kind": kind, "gate": "pending-human-review",
           "promoted": [], "tested": 1, "rounds_run": 1, "evaluations": 5, "ledger": {"counts": {}}}
    assert shown in run_case("js/results.js", "researchResult", [res])["text"]
    assert run_case("js/results.js", "stopCopy", [res])["value"] == shown


def test_a_real_second_run_banner_counts_only_its_own_claims(real_api):
    real_job(real_api, goal="improve catalyst yield", rounds=1, domains=["chemistry"], budget_evaluations=300)
    job = real_job(real_api, goal="a totally different goal", rounds=1, domains=["biology"], budget_evaluations=300)
    res = job["result"]
    n, total = len(res["promoted"]), res["ledger"]["counts"]["promoted"]
    assert 0 < n < total
    assert {p["domain"] for p in res["promoted"]} == {"biology"}
    r = run_case("js/results.js", "researchResult", [res])
    text = r["text"]
    assert (f"{n} new claim{'s' if n != 1 else ''} passed the statistical gate this run "
            f"({total} promoted in the ledger so far)") in text
    first = find(find(r["tree"], cls="run-summary"), cls="stat")             # this run's summary strip
    assert text_of(first) == f"{res['tested']}tested this run" and "Ledger totals" in text
    assert text_of(find(r["tree"], cls="gate")) == "pending human review"
    rows = find_all(find(find(r["tree"], cls="promoted-table"), "tbody"), "tr")
    assert len(rows) == n                                     # this run's promotions only


# Links, grouped citations, submit errors, the poll stop rule
@pytest.mark.parametrize("url, href", [("", ""), ("papers/x.pdf", ""), ("   ", ""), (None, ""),
                                       ("javascript:alert(1)", ""), ("//evil.example/x", ""),
                                       ("https://arxiv.org/abs/1", "https://arxiv.org/abs/1")])
def test_safe_href_only_links_absolute_web_urls(url, href):
    assert run_case("js/dom.js", "safeHref", [url])["value"] == href


def test_hit_card_with_an_empty_url_is_not_a_link():
    r = run_case("js/library.js", "hitCard", [{"title": "Retrieval-augmented generation", "url": ""}])
    h3 = find(r["tree"], "h3")
    assert find_all(h3, "a") == [] and text_of(h3) == "Retrieval-augmented generation"


def test_grouped_and_ranged_citations_become_one_button_per_source():
    sources = [{"marker": "P1"}, {"marker": "P2"}, {"marker": "P3"}]
    r = run_case("js/ask.js", "answerBlock", ["A [P1-P3]. B [P1, P3]. C (P2).", sources])
    buttons = [text_of(b) for b in find_all(r["tree"], "button", cls="marker")]
    assert buttons == ["P1", "P2", "P3", "P1", "P3", "P2"]   # 3 for the range, 2 for the group, 1 in parentheses
    assert text_of(r["tree"]) == "A P1 P2 P3. B P1 P3. C P2."
    # a parenthesised group with an unknown number is prose, not a citation
    r = run_case("js/ask.js", "answerBlock", ["The gene (P53) and [P9].", sources])
    assert find_all(r["tree"], "button") == [] and r["text"] == "The gene (P53) and [P9]."


def test_a_rejected_second_submission_keeps_the_running_job_card():
    running = {"id": "j1", "kind": "research", "status": "running", "params": {"goal": "g"}, "started": 1767225600}
    fetch = {"/domains": {"body": [{"name": "chemistry", "description": "molecules", "oracle": "stub"}]},
             "/jobs": {"body": []}, "/jobs/j1": {"body": running},
             "POST /research": [{"status": 202, "body": {"job_id": "j1"}},
                                {"status": 429, "body": {"detail": "10 research jobs already queued, running or cancelling"}}]}
    r = run_case("js/research.js", "renderResearch", [EL], fetch=fetch,
                 actions=[{"do": "input", "target": "textarea", "value": "find a better catalyst"},
                          {"do": "submit", "target": "form"}, {"do": "advance", "ms": 100},
                          {"do": "submit", "target": "form"}, {"do": "advance", "ms": 100}])
    mount = r["args"][0]
    posts = [f for f in r["fetches"] if f["method"] == "POST"]
    assert len(posts) == 2 and posts[0]["body"]["literature"] is False
    assert text_of(find(mount, cls="id")) == "j1"                       # the job card is still there
    err = find(mount, cls="error")
    assert text_of(err).startswith("Error: 10 research jobs already queued, running or cancelling")


@pytest.mark.parametrize("status", [429, 500, 401])
def test_a_transient_poll_failure_is_retried_not_reported_gone(status):
    done = {"id": "j1", "status": "done", "result": None}
    r = run_case("js/jobs.js", "pollJob", ["j1", js_fn("update")],
                 fetch={"/jobs/j1": [{"status": status, "body": {"detail": "slow down"}}, {"body": done}]},
                 advance_ms=5000)
    updates = r["calls"]["update"]
    assert updates[0][1] == {"retrying": 1} and updates[-1][0]["status"] == "done"
    assert not any("no longer knows" in str(u[0].get("error", "")) for u in updates)


def test_only_a_404_while_polling_means_the_job_is_gone():
    r = run_case("js/jobs.js", "pollJob", ["j1", js_fn("update")],
                 fetch={"/jobs/j1": {"status": 404, "body": {"detail": "no such job"}}}, advance_ms=5000)
    updates = r["calls"]["update"]
    assert len(updates) == 1 and updates[0][0]["status"] == "error"
    assert "no longer knows job j1" in updates[0][0]["error"] and len(r["fetches"]) == 1
