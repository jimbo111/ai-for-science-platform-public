"""Form request states on the Ask and Hypothesize screens (js/forms.js, js/ask.js,
js/hypothesize.js) and api()'s signal and error messages (js/api.js), under the node harness.

The status slot is a polite live region and says what came back.
Elapsed time, the slow-model line, 'Stop waiting', the busy message, the 300 s timeout, the
previous result kept (stale) while a new request runs and under the error box when it fails, and
headings that name the question answered.
An empty k or n is a validation error, not a silent default.
The leave-page guard holds while any wired form is busy and is released on every exit path."""
from __future__ import annotations

import json
import re
import urllib.parse
from pathlib import Path

from webui import EL, find, find_all, requires_node, run_case, text_of

pytestmark = requires_node


def slow_fetch(delays: dict[str, int]) -> str:
    """An inline module that delays the harness fetch stub's answer for these paths by virtual
    milliseconds and rejects with an AbortError when the request's signal aborts (a real fetch
    does both). The call is recorded when it is made."""
    code = f"""
const DELAY = {json.dumps(delays)};
const real = globalThis.fetch;
globalThis.fetch = (input, init = {{}}) => {{
  const ms = DELAY[new URL(String(input), location.href).pathname];
  const p = real(input, init);
  if (!ms) return p;
  return new Promise((resolve, reject) => {{
    const t = setTimeout(() => p.then(resolve, reject), ms);
    if (init.signal) init.signal.addEventListener('abort', () => {{
      clearTimeout(t);
      reject(new DOMException('The operation was aborted.', 'AbortError'));
    }});
  }});
}};
"""
    return "data:text/javascript," + urllib.parse.quote(code)


def answer(question="Q1", n_sources=2, **extra):
    srcs = [{"marker": f"P{i}", "citation": f"Paper {i}", "url": "", "relevance": 5.0, "cited": True}
            for i in range(1, n_sources + 1)]
    body = {"question": question, "answer": "A finding [P1].", "sources": srcs, "grounding": 0.5,
            "verifier": "stub", "claims": 1}
    body.update(extra)
    return {"status": 200, "body": body}


def ask(actions, fetch, delays=None, **kw):
    imports = [slow_fetch(delays)] if delays else []
    return run_case("js/ask.js", "renderAsk", [EL], fetch=fetch, imports=imports, actions=actions, **kw)


TYPE_Q1 = {"do": "input", "target": "textarea", "value": "Q1"}
SUBMIT = {"do": "submit", "target": "form"}


def status_node(body):
    return find(body, "span", role="status")


def by_class(body, cls):
    return find_all(body, cls=cls)


# ---------------------------------------------------------------- Announced results
def test_status_slot_is_a_live_region_and_announces_the_answer():
    r = ask([TYPE_Q1, SUBMIT], {"POST /ask": answer()})
    st = status_node(r["body"])
    assert st["attrs"]["aria-live"] == "polite"
    # the stub verifier is a standing note, not a warning; grounding 0.5 -> 50%
    assert re.fullmatch(r"Answer ready: \d+ sources, grounding 50%, 0 warnings", text_of(st)), text_of(st)
    assert text_of(st) == "Answer ready: 2 sources, grounding 50%, 0 warnings"


def test_declined_answer_is_not_announced_as_ready():
    r = ask([TYPE_Q1, SUBMIT], {"POST /ask": answer(claims=0, n_sources=1)})
    assert text_of(status_node(r["body"])) == "Declined to answer: 1 source shown"
    near = answer(claims=0, n_sources=2)
    for src in near["body"]["sources"]:
        src["cited"] = False
    near["body"]["sources"][1]["relevance"] = 0.0          # shares no word: not listed, not counted
    r = ask([TYPE_Q1, SUBMIT], {"POST /ask": near})
    assert text_of(status_node(r["body"])) == "Declined to answer: 1 near match shown"


def test_hypothesize_announces_the_count_and_names_the_goal():
    hyps = [{"statement": "H one", "score": 0.5}, {"statement": "H two", "score": 0.4}]
    r = run_case("js/hypothesize.js", "renderHypothesize", [EL],
                 fetch={"POST /hypothesize": {"body": {"goal": "G1", "hypotheses": hyps}}},
                 actions=[{"do": "input", "target": "textarea", "value": "G1"}, SUBMIT])
    st = status_node(r["body"])
    # two of the five asked for: the 'Weak match' notice is counted as a warning
    assert st["attrs"]["aria-live"] == "polite" and text_of(st) == "2 hypotheses ready, 1 warning"
    h2 = find(r["body"], "h2", cls="result-head")
    assert text_of(h2) == "Hypotheses“G1”"                  # the eyebrow, then the goal in quotes
    assert r["fetches"][0]["body"] == {"goal": "G1", "n": 5}


def test_a_form_owned_elsewhere_still_gets_a_live_status_and_its_done_text():
    # Library returns its own summary: the status slot is live and says how many papers were found.
    r = run_case("js/library.js", "renderLibrary", [EL],
                 fetch={"/corpus/stats": {"body": {}}, "/corpus/search": {"body": {"hits": []}}},
                 actions=[{"do": "input", "target": "input[name=q]", "value": "x"}, SUBMIT])
    st = status_node(r["body"])
    assert st["attrs"]["aria-live"] == "polite" and text_of(st) == "No matching papers."


# ---------------------------------------------------------------- Request states
def test_heading_names_the_question_the_server_answered():
    # The field was edited after submitting; the heading follows the server's echo of Q1.
    r = ask([TYPE_Q1, SUBMIT, {"do": "input", "target": "textarea", "value": "Q2"}],
            {"POST /ask": answer("Q1")})
    assert text_of(find(r["body"], "h2", cls="result-head")) == "Answer“Q1”"


def test_elapsed_time_and_slow_line_while_waiting():
    r = ask([TYPE_Q1, SUBMIT, {"do": "advance", "ms": 16000}], {"POST /ask": answer()}, delays={"/ask": 60000})
    st = status_node(r["body"])
    assert text_of(st) == "Working… Answers from self-hosted models can take a minute or more."
    clock = find(r["body"], "span", cls="elapsed")
    assert text_of(clock) == "0:16"
    assert not find_all(st, cls="elapsed"), "the ticking clock is outside the live region"
    assert "disabled" in find(r["body"], "button", type="submit")["attrs"]
    assert text_of(find(r["body"], "button", cls="stop-waiting")) == "Stop waiting"


def test_elapsed_time_changes_and_no_slow_line_before_15_s():
    r = ask([TYPE_Q1, SUBMIT, {"do": "advance", "ms": 3000}], {"POST /ask": answer()}, delays={"/ask": 60000})
    assert text_of(status_node(r["body"])) == "Working…"
    assert text_of(find(r["body"], "span", cls="elapsed")) == "0:03"


def test_a_submit_while_busy_sends_nothing_and_says_so():
    r = ask([TYPE_Q1, SUBMIT, {"do": "advance", "ms": 1000},
             {"do": "input", "target": "textarea", "value": "Q2"},
             {"do": "key", "target": "textarea", "key": "Enter"}],
            {"POST /ask": answer()}, delays={"/ask": 60000})
    assert text_of(status_node(r["body"])) == 'The previous request is still running. Choose "Stop waiting" to send a new one.'
    assert len([f for f in r["fetches"] if not f["path"].startswith("/static/")]) == 1


def test_the_progress_text_comes_back_after_the_busy_message():
    r = ask([TYPE_Q1, SUBMIT, {"do": "advance", "ms": 1000},
             {"do": "key", "target": "textarea", "key": "Enter"}, {"do": "advance", "ms": 4500}],
            {"POST /ask": answer()}, delays={"/ask": 60000})
    assert text_of(status_node(r["body"])) == "Working…"
    r = ask([TYPE_Q1, SUBMIT, {"do": "advance", "ms": 14000},
             {"do": "key", "target": "textarea", "key": "Enter"}, {"do": "advance", "ms": 5000}],
            {"POST /ask": answer()}, delays={"/ask": 60000})
    assert text_of(status_node(r["body"])).startswith("Working… Answers from self-hosted models")


def test_a_question_of_spaces_or_over_the_limit_is_not_sent():
    # The message is shown under the field, once: no error box repeats it.
    r = ask([{"do": "input", "target": "textarea", "value": "   "}, SUBMIT], {"POST /ask": answer()})
    assert r["fetches"] == []
    assert text_of(find(r["body"], "p", cls="field-error")) == "Enter a question."
    assert not by_class(r["body"], "error")
    r = ask([{"do": "input", "target": "textarea", "value": "x" * 4001}, SUBMIT], {"POST /ask": answer()})
    assert r["fetches"] == []
    assert (text_of(find(r["body"], "p", cls="field-error"))
            == "The question is 4,001 characters long; the limit is 4,000. Shorten it and try again.")
    assert text_of(find(r["body"], cls="char-count")) == "4,001 / 4,000 characters"
    r = run_case("js/hypothesize.js", "renderHypothesize", [EL], fetch={"POST /hypothesize": {"body": {}}},
                 actions=[{"do": "input", "target": "textarea", "value": "  "}, SUBMIT])
    assert r["fetches"] == [] and text_of(find(r["body"], "p", cls="field-error")) == "Enter a research goal."
    assert not by_class(r["body"], "error")


def test_a_question_of_spaces_gets_an_inline_message_under_the_field():
    # requiredText with the field: the message goes under it (aria-invalid, aria-describedby), the
    # field takes focus, and the next edit clears all three. The browser bubble is not used.
    r = ask([{"do": "input", "target": "textarea", "value": "   "}, SUBMIT], {"POST /ask": answer()})
    ta = find(r["body"], "textarea")
    msg = find(r["body"], "p", cls="field-error")
    assert text_of(msg) == "Enter a question."
    assert ta["attrs"]["aria-invalid"] == "true"
    assert msg["attrs"]["id"] in ta["attrs"]["aria-describedby"].split()
    assert r["active"] and r["active"].get("tag") == "textarea"
    r = ask([{"do": "input", "target": "textarea", "value": "   "}, SUBMIT, {"do": "input", "target": "textarea", "value": "Q1"}],
            {"POST /ask": answer()})
    ta = find(r["body"], "textarea")
    assert find_all(r["body"], "p", cls="field-error") == []
    assert "aria-invalid" not in ta["attrs"]
    assert "-error" not in ta["attrs"].get("aria-describedby", "")


_FIELD = """
import { setFieldError, clearFieldErrors, wholeNumber } from '%s';
const form = () => {
  const f = document.createElement('form');
  const label = document.createElement('label'); label.className = 'field';
  const input = document.createElement('input'); input.setAttribute('name', 'rounds'); input.setAttribute('aria-describedby', 'rounds-help');
  label.append(input); f.append(label); document.body.append(f);
  return [f, input];
};
export function twice() {
  const [f, input] = form();
  setFieldError(input, 'first');
  setFieldError(input, 'second');
  return { described: input.getAttribute('aria-describedby') };
}
export function cleared() {
  const [f, input] = form();
  setFieldError(input, 'bad');
  clearFieldErrors(f);
  return { described: input.getAttribute('aria-describedby'), invalid: input.getAttribute('aria-invalid') };
}
export function number() {
  const [f, input] = form();
  const fd = new FormData(); fd.set('rounds', '0');
  let message = '';
  try { wholeNumber(fd, 'rounds', 'Rounds', 1, 20, input); } catch (e) { message = e.message; }
  return { message, invalid: input.getAttribute('aria-invalid') };
}
"""


def _forms_url() -> str:
    return (Path(__file__).resolve().parents[1] / "aiscience" / "web" / "js" / "forms.js").as_uri()


def test_set_field_error_replaces_its_message_and_keeps_other_descriptions():
    mod = "data:text/javascript," + urllib.parse.quote(_FIELD % _forms_url())
    r = run_case(mod, "twice")
    v = r["value"]
    msgs = find_all(r["body"], "p", cls="field-error")
    assert [text_of(m) for m in msgs] == ["second"]
    assert v["described"] == "rounds-help rounds-error"
    # the message sits right after the field's wrapper (the label), not inside it
    form = find(r["body"], "form")
    assert [c.get("tag") for c in form["children"]] == ["label", "p"]


def test_clear_field_errors_and_whole_number_on_a_field():
    mod = "data:text/javascript," + urllib.parse.quote(_FIELD % _forms_url())
    r = run_case(mod, "cleared")
    v = r["value"]
    assert find_all(r["body"], "p", cls="field-error") == [] and v["described"] == "rounds-help" and v["invalid"] is None
    r = run_case(mod, "number")
    v = r["value"]
    assert v["message"] == "Rounds: enter a whole number from 1 to 20."
    assert v["invalid"] == "true" and text_of(find(r["body"], "p", cls="field-error")) == v["message"]


def test_a_long_request_is_cut_in_the_result_heading():
    long_q = "Whatlimitstheaccuracyofsurrogates" * 100
    r = ask([{"do": "input", "target": "textarea", "value": long_q[:3900]}, SUBMIT],
            {"POST /ask": answer(question=long_q[:3900])})
    head = text_of(find(r["body"], "h2", cls="result-head"))
    assert head.endswith("…”") and len(head) < 360


def test_busy_then_done_answers_the_first_question_with_one_request():
    r = ask([TYPE_Q1, SUBMIT, {"do": "advance", "ms": 1000},
             {"do": "input", "target": "textarea", "value": "Q2"},
             {"do": "key", "target": "textarea", "key": "Enter"},
             {"do": "advance", "ms": 5000}],
            {"POST /ask": answer("Q1")}, delays={"/ask": 3000})
    sent = [f for f in r["fetches"] if not f["path"].startswith("/static/")]
    assert len(sent) == 1 and sent[0]["body"]["question"] == "Q1"
    assert "Q1" in text_of(find(r["body"], "h2", cls="result-head"))
    assert text_of(status_node(r["body"])).startswith("Answer ready")
    assert find(r["body"], "span", cls="elapsed") and find_all(r["body"], cls="stop-waiting")
    extras = [n for n in find_all(r["body"], "span") if find_all(n, cls="elapsed") and n["tag"] == "span"
              and "elapsed" not in n["attrs"].get("class", "")]
    assert extras and "hidden" in extras[0]["attrs"], "the clock and the stop button hide when done"


def test_previous_result_is_kept_and_marked_stale_while_the_next_runs():
    r = ask([TYPE_Q1, SUBMIT, {"do": "advance", "ms": 2000},
             {"do": "input", "target": "textarea", "value": "Q2"}, SUBMIT, {"do": "advance", "ms": 500}],
            {"POST /ask": [answer("Q1"), answer("Q2")]}, delays={"/ask": 1000})
    out = find(r["body"], "div", cls="stale")
    assert out["attrs"]["aria-busy"] == "true"
    assert "Q1" in text_of(find(out, "h2", cls="result-head"))
    assert text_of(find(r["body"], "p", cls="stale-note")) == "Showing the previous result while the new one is prepared."


def test_stale_mark_clears_when_the_new_result_arrives():
    r = ask([TYPE_Q1, SUBMIT, {"do": "advance", "ms": 2000},
             {"do": "input", "target": "textarea", "value": "Q2"}, SUBMIT, {"do": "advance", "ms": 2000}],
            {"POST /ask": [answer("Q1"), answer("Q2")]}, delays={"/ask": 1000})
    assert not by_class(r["body"], "stale") and not by_class(r["body"], "stale-note")
    assert not [n for n in find_all(r["body"]) if "aria-busy" in n["attrs"]]
    assert "Q2" in text_of(find(r["body"], "h2", cls="result-head"))


def test_a_failed_request_keeps_the_previous_answer_under_the_error():
    r = ask([TYPE_Q1, SUBMIT, {"do": "input", "target": "textarea", "value": "Q2"}, SUBMIT],
            {"POST /ask": [answer("Q1"), {"status": 500, "body": {"detail": "model endpoint down"}}]})
    body = r["body"]
    err = find(body, "div", cls="error")
    assert "model endpoint down" in text_of(err)
    assert "The result below is from your previous request." in text_of(body)
    assert "Q1" in text_of(find(body, "h2", cls="result-head"))        # the first answer is still there
    flat = json.dumps(body)
    assert flat.index("model endpoint down") < flat.index("result-head"), "the error box sits above the result"
    assert not by_class(body, "stale")
    assert text_of(status_node(body)) == ""


def test_a_first_request_that_fails_has_no_previous_result_line():
    r = ask([TYPE_Q1, SUBMIT], {"POST /ask": {"status": 500, "body": {"detail": "boom"}}})
    assert "boom" in text_of(find(r["body"], "div", cls="error"))
    assert "previous request" not in text_of(r["body"])


def test_stop_waiting_releases_the_form_and_aborts_the_request():
    r = ask([TYPE_Q1, SUBMIT, {"do": "advance", "ms": 3000},
             {"do": "click", "target": "button.stop-waiting"}, {"do": "advance", "ms": 120000}],
            {"POST /ask": answer()}, delays={"/ask": 60000})
    body = r["body"]
    assert text_of(status_node(body)) == "Stopped waiting. The server may still finish this request."
    assert "disabled" not in find(body, "button", type="submit")["attrs"]
    assert not by_class(body, "error"), "stopping is not an error"
    # The signal reached fetch: the delayed answer never lands after the stop.
    assert not by_class(body, "answer") and not by_class(body, "result-head")
    assert "api:unreachable" not in [e["type"] for e in r["events"]]
    assert len([f for f in r["fetches"] if not f["path"].startswith("/static/")]) == 1


def test_a_request_times_out_after_five_minutes():
    r = ask([TYPE_Q1, SUBMIT, {"do": "advance", "ms": 300500}], {"POST /ask": answer()}, delays={"/ask": 900000})
    body = r["body"]
    assert "No answer after 5 minutes. The server may be overloaded or a model endpoint may be down." in text_of(
        find(body, "div", cls="error"))
    assert "disabled" not in find(body, "button", type="submit")["attrs"]


def test_hypothesize_has_the_same_timeout():
    r = run_case("js/hypothesize.js", "renderHypothesize", [EL], fetch={"POST /hypothesize": {"body": {}}},
                 imports=[slow_fetch({"/hypothesize": 900000})],
                 actions=[{"do": "input", "target": "textarea", "value": "G"}, SUBMIT, {"do": "advance", "ms": 299000}])
    assert not by_class(r["body"], "error")
    r = run_case("js/hypothesize.js", "renderHypothesize", [EL], fetch={"POST /hypothesize": {"body": {}}},
                 imports=[slow_fetch({"/hypothesize": 900000})],
                 actions=[{"do": "input", "target": "textarea", "value": "G"}, SUBMIT, {"do": "advance", "ms": 300500}])
    assert "No answer after 5 minutes" in text_of(find(r["body"], "div", cls="error"))


def test_labels_and_follow_up_hint():
    r = run_case("js/ask.js", "renderAsk", [EL])
    text = text_of(r["body"])
    assert text_of(find(find(r["body"], "label", cls="field-inline"), "span")) == "Passages" and "Passages (k)" not in text
    assert "Press Enter to send. Press Shift+Enter for a new line." in text
    # the follow-up sentence is said once, under the result heading, not in the form
    assert "Earlier questions are not remembered" not in text
    r = ask([TYPE_Q1, SUBMIT], {"POST /ask": answer()})
    assert ("Earlier questions are not remembered, so a follow-up question must repeat any context it needs."
            in text_of(find(r["body"], "p", cls="follow-up")))
    r = run_case("js/hypothesize.js", "renderHypothesize", [EL])
    text = text_of(r["body"])
    assert text_of(find(find(r["body"], "label", cls="field-inline"), "span")) == "Hypotheses" and "Hypotheses (n)" not in text
    assert "From 1 to 20." in text
    assert "Press Enter to send. Press Shift+Enter for a new line." in text


# ---------------------------------------------------------------- No silent defaults
def test_empty_k_is_a_validation_error_not_a_default():
    r = ask([TYPE_Q1, {"do": "input", "target": "input[name=k]", "value": ""}, SUBMIT], {"POST /ask": answer()})
    assert r["fetches"] == []
    assert text_of(find(r["body"], "p", cls="field-error")) == "Passages: enter a whole number from 1 to 50."
    assert "required" in find(r["body"], "input", name="k")["attrs"]


def test_k_out_of_range_is_not_sent():
    r = ask([TYPE_Q1, {"do": "input", "target": "input[name=k]", "value": "0"}, SUBMIT], {"POST /ask": answer()})
    assert r["fetches"] == []


def test_empty_n_is_a_validation_error_not_a_default():
    r = run_case("js/hypothesize.js", "renderHypothesize", [EL], fetch={"POST /hypothesize": {"body": {}}},
                 actions=[{"do": "input", "target": "textarea", "value": "G"},
                          {"do": "input", "target": "input[name=n]", "value": ""}, SUBMIT])
    assert r["fetches"] == []
    assert text_of(find(r["body"], "p", cls="field-error")) == "Hypotheses: enter a whole number from 1 to 20."
    assert "required" in find(r["body"], "input", name="n")["attrs"]


# ---------------------------------------------------------------- api.js: error messages
def test_html_error_page_shows_its_title_and_a_next_step():
    page = "<!DOCTYPE html><html><head><title>502 Bad Gateway</title></head><body><h1>nginx</h1></body></html>"
    r = run_case("js/api.js", "api", ["/x"], fetch={"/x": {"status": 502, "text": page, "headers": {"content-type": "text/html"}}},
                 allow_error=True)
    msg = r["error"]["message"]
    assert msg.startswith("502 Bad Gateway. ") and "<" not in msg
    assert "check that the server is running" in msg


def test_html_without_a_title_falls_back_to_the_status():
    r = run_case("js/api.js", "api", ["/x"], fetch={"/x": {"status": 500, "text": "<html><body>oops</body></html>"}},
                 allow_error=True)
    assert r["error"]["message"] == "500"


def test_next_step_sentence_for_429_and_none_for_422():
    r = run_case("js/api.js", "api", ["/x"], fetch={"/x": {"status": 429, "body": {"detail": "too many pending jobs"}}},
                 allow_error=True)
    assert r["error"]["message"] == "too many pending jobs"       # the server's own advice, not repeated
    r = run_case("js/api.js", "api", ["/x"], fetch={"/x": {"status": 429, "text": ""}}, allow_error=True)
    assert r["error"]["message"].endswith("The server is busy with other requests; wait a moment and try again.")
    r = run_case("js/api.js", "api", ["/x"], fetch={"/x": {"status": 422, "body": {"detail": "k must be positive"}}},
                 allow_error=True)
    assert r["error"]["message"] == "k must be positive"


def test_next_step_for_401_points_at_the_enter_token_button_not_a_reload():
    r = run_case("js/api.js", "api", ["/x"], fetch={"/x": {"status": 401, "body": {"detail": "missing or invalid API token"}}},
                 allow_error=True)
    msg = r["error"]["message"]
    assert msg.endswith("The server needs an API token. Select Enter token at the top of the page to enter it.")
    assert "Reload" not in msg


def test_plain_text_error_is_unchanged():
    r = run_case("js/api.js", "api", ["/x"], fetch={"/x": {"status": 500, "text": "Internal Server Error"}}, allow_error=True)
    assert r["error"]["message"] == "Internal Server Error"


def test_empty_detail_falls_back_to_the_status_before_the_next_step():
    r = run_case("js/api.js", "api", ["/x"], fetch={"/x": {"status": 503, "body": {"detail": ""}}}, allow_error=True)
    msg = r["error"]["message"]
    assert not msg.startswith(".") and not msg.startswith(" "), msg
    assert msg == "503. The server is not available right now; check that it is running, then try again."


def test_html_title_numeric_entities_are_decoded():
    page = "<html><head><title>Error &amp; &#x27;oops&#x27; &#39;x&#39; &#0; &#x110000; &amp;lt;</title></head></html>"
    r = run_case("js/api.js", "api", ["/x"], fetch={"/x": {"status": 502, "text": page}}, allow_error=True)
    msg = r["error"]["message"]
    assert msg.startswith("Error & 'oops' 'x' � � &lt;. "), msg
    r = run_case("js/api.js", "api", ["/x"], fetch={"/x": {"status": 502,
                 "text": "<title>Error &amp; &#x27;oops&#x27;</title>", "headers": {"content-type": "text/html"}}},
                 allow_error=True)
    assert r["error"]["message"].startswith("Error & 'oops'")


# ---------------------------------------------------------------- beforeunload across forms
FORMS_URL = (Path(__file__).resolve().parent.parent / "aiscience" / "web" / "js" / "forms.js").as_uri()


def unload_module(body: str) -> str:
    """An inline module exporting run(): it wires plain forms with forms.js's wireForm, runs `body`
    and returns `seen`, the defaultPrevented of each cancelable beforeunload that probe() sends."""
    code = f"""
import {{ wireForm }} from {json.dumps(FORMS_URL)};
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const never = () => new Promise(() => {{}});
function form(handler, opts) {{
  const f = document.createElement('form');
  const b = document.createElement('button');
  b.type = 'submit';
  const slot = document.createElement('span');
  f.append(b, slot);
  document.body.append(f);
  wireForm(f, b, slot, handler, opts);
  return f;
}}
const seen = [];
function probe() {{
  const e = new Event('beforeunload', {{ cancelable: true }});
  window.dispatchEvent(e);
  seen.push(e.defaultPrevented);
}}
export async function run() {{
{body}
  return seen;
}}
"""
    return "data:text/javascript," + urllib.parse.quote(code)


def test_leave_guard_stays_on_while_another_form_is_busy():
    r = run_case(unload_module("""
  const a = form(() => sleep(1000));
  const b = form(() => sleep(5000));
  probe();                                  // nothing running
  a.requestSubmit(); b.requestSubmit();
  await sleep(500); probe();                // both busy
  await sleep(1500); probe();               // a finished, b still busy
  await sleep(4000); probe();               // both finished
"""), "run")
    assert r["value"] == [False, True, True, False]


def test_leave_guard_is_released_on_error_timeout_and_stop():
    r = run_case(unload_module("""
  const failing = form(async () => { await sleep(1000); throw new Error('boom'); });
  const slow = form(never, { timeoutMs: 3000 });
  const stopped = form(never);
  failing.requestSubmit(); slow.requestSubmit(); stopped.requestSubmit();
  await sleep(2000); probe();               // failing errored; the other two still busy
  await sleep(2000); probe();               // slow timed out; stopped still busy
  stopped.querySelector('button.stop-waiting').click();
  await sleep(10); probe();                 // all settled
  failing.requestSubmit();                  // a second run of one form holds and releases again
  await sleep(10); probe();
  await sleep(2000); probe();
"""), "run")
    assert r["value"] == [True, True, False, True, False]
