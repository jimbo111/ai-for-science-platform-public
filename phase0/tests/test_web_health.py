"""Server state in the UI (js/health.js, js/api.js, js/forms.js) under the node harness.

While the server builds its index the chip says 'indexing corpus…', #corpus-size
shows '<stage> <done> of <total>', a muted first-start line explains the wait, and a form sent
meanwhile says it is waiting for the index; an error body from /health shows 'server error' and
the server's message.
While the server is unreachable /livez is probed every 5 s; on recovery the notice
'Reconnected to the server' shows for 3 s, the header reloads and 'app:refresh' asks for the
visible screen to refresh; a changed X-Server-Started reloads the header with a restart notice;
a tab becoming visible probes /livez.
An unreachable local model endpoint makes the chip 'model server unreachable'
(an external-egress chip keeps priority) and the 'Ran degraded' text names the endpoint, on the
Ask screen too (ask.js trustWarnings reads the last /health)."""
from __future__ import annotations

import json
import urllib.parse
from pathlib import Path

from webui import EL, find, find_all, requires_node, run_case, text_of

pytestmark = requires_node

WEB = Path(__file__).resolve().parents[1] / "aiscience" / "web"
HEADER = [["span", {"id": "status-chip", "class": "chip"}], ["span", {"id": "corpus-size"}],
          ["p", {"id": "nav-foot"}], ["div", {"id": "notice", "hidden": ""}], ["main", {"id": "main"}]]
OK = {"ok": True, "chunks": 7, "corpus": {"papers": 3, "chunks": 7},
      "privacy": {"external": False, "llm": "stub", "embed": "stub"}}
DOWN = {"reject": "connection refused"}


def indexing(stage="embedding", done=10, total=40):
    return {"status": 503, "body": {"ok": False, "status": "indexing", "stage": stage, "done": done,
                                    "total": total, "elapsed_s": 3.0}}


def started(body, value, status=200):
    """A response carrying X-Server-Started: value."""
    return {"status": status, "body": body, "headers": {"X-Server-Started": value}}


def module_url(rel: str) -> str:
    """The file URL the harness imports `rel` under, so an inline module shares its state."""
    return (WEB / rel).resolve().as_uri()


def inline(code: str) -> str:
    return "data:text/javascript," + urllib.parse.quote(code)


def header(r):
    return find(r["body"], id="status-chip"), find(r["body"], id="corpus-size")


def notice_text(r):
    box = find(r["body"], id="notice")
    return "" if "hidden" in box["attrs"] else text_of(box)


def paths(r):
    return [f["path"] for f in r["fetches"]]


# ---------------------------------------------------------------- Index-build progress
def test_indexing_shows_the_stage_and_its_count_and_the_first_start_line():
    r = run_case("js/health.js", "loadHealth", [], page=HEADER, fetch={"/health": indexing()})
    chip, size = header(r)
    assert text_of(chip) == "indexing corpus…" and "chip-muted" in chip["attrs"]["class"]
    assert text_of(size) == "embedding 10 of 40"
    line = find(r["body"], id="first-start")
    assert text_of(line) == "The first start builds the search index and takes about a minute. Later starts reuse it."
    # at the foot of the sidebar, just above #nav-foot, so the links above do not move
    ids = [n.get("attrs", {}).get("id") for n in r["body"]["children"] if isinstance(n, dict)]
    assert ids.index("first-start") == ids.index("nav-foot") - 1
    assert "hidden" not in line["attrs"] and "muted" in line["attrs"]["class"]
    assert r["events"][-1] == {"type": "health:update", "reached": "document", "detail": None}


def test_a_stage_without_a_count_shows_the_stage_alone():
    r = run_case("js/health.js", "loadHealth", [], page=HEADER, fetch={"/health": indexing("loading corpus", 0, 0)})
    assert text_of(header(r)[1]) == "loading corpus"
    r = run_case("js/health.js", "loadHealth", [], page=HEADER,
                 fetch={"/health": {"status": 503, "body": {"ok": False, "status": "indexing"}}})
    assert text_of(header(r)[1]) == "starting"


def test_progress_follows_the_build_and_the_first_start_line_goes_when_ready():
    r = run_case("js/health.js", "loadHealth", [], page=HEADER,
                 fetch={"/health": [indexing("chunking", 0, 3), indexing("embedding", 20, 40), {"body": OK}]},
                 actions=[{"do": "advance", "ms": 3100}])
    assert text_of(header(r)[1]) == "embedding 20 of 40"
    r = run_case("js/health.js", "loadHealth", [], page=HEADER,
                 fetch={"/health": [indexing("chunking", 0, 3), indexing("embedding", 20, 40), {"body": OK}]},
                 actions=[{"do": "advance", "ms": 6500}])
    chip, size = header(r)
    assert text_of(chip) == "demo mode (no model)" and text_of(size) == "3 papers · 7 passages"
    assert "hidden" in find(r["body"], id="first-start")["attrs"]


def test_corpus_size_says_passages_and_drops_an_equal_second_count():
    assert run_case("js/health.js", "corpusSize", [OK])["value"] == "3 papers · 7 passages"
    same = {**OK, "chunks": 3, "corpus": {"papers": 3, "chunks": 3}}
    assert run_case("js/health.js", "corpusSize", [same])["value"] == "3 papers"


def test_a_missing_api_token_is_not_a_server_error():
    r = run_case("js/health.js", "loadHealth", [], page=HEADER,
                 fetch={"/health": {"status": 401, "body": {"detail": "missing or invalid API token"}}})
    chip, _ = header(r)
    assert text_of(chip) == "API token needed" and "chip-warn" in chip["attrs"]["class"]
    assert notice_text(r) == ""


def test_a_failed_request_marks_the_server_unreachable_at_once():
    r = run_case("js/health.js", "loadHealth", [], page=HEADER, fetch={"/health": {"body": OK}},
                 actions=[{"do": "event", "target": "document", "type": "api:unreachable"}])
    chip, _ = header(r)
    assert text_of(chip) == "server unreachable" and "chip-danger" in chip["attrs"]["class"]
    assert text_of(find(r["body"], id="nav-foot")).startswith("The server is not answering.")


def test_build_progress_formats_large_counts():
    v = run_case("js/health.js", "buildProgress", [{"stage": "embedding", "done": 1500, "total": 67713}])["value"]
    assert v == "embedding 1,500 of 67,713"


def test_a_server_error_shows_the_message_until_health_recovers():
    err = {"status": 500, "body": {"ok": False, "status": "error",
                                   "detail": "configuration error: AISCI_LLM='olama' is not one of ..."}}
    r = run_case("js/health.js", "loadHealth", [], page=HEADER, fetch={"/health": err})
    chip, size = header(r)
    assert text_of(chip) == "server error" and "chip-danger" in chip["attrs"]["class"]
    assert "AISCI_LLM" in chip["attrs"]["title"] and text_of(size) == ""
    assert notice_text(r).startswith("Server error: configuration error: AISCI_LLM='olama'")
    # a later successful load clears the message
    code = f"""
import {{ loadHealth }} from '{module_url("js/health.js")}';
export async function twice() {{ await loadHealth(); await loadHealth(); }}
"""
    r = run_case(inline(code), "twice", [], page=HEADER, fetch={"/health": [err, {"body": OK}]})
    assert text_of(header(r)[0]) == "demo mode (no model)" and notice_text(r) == ""


# ---------------------------------------------------------------- Forms wait for the index
ASK_PENDING = inline("""
const real = globalThis.fetch;
globalThis.fetch = (input, init = {}) => {
  if (new URL(String(input), location.href).pathname !== '/ask') return real(input, init);
  const answer = real(input, init);   // recorded now, answered after 10 virtual minutes
  return new Promise((resolve) => setTimeout(() => resolve(answer), 600000));
};
""")


def health_first(*calls):
    code = f"import {{ loadHealth }} from '{module_url('js/health.js')}';\n" + "\n".join(calls)
    return inline(code)


def ask_status(r):
    return text_of(find(r["body"], "span", role="status"))


SUBMIT = [{"do": "input", "target": "textarea", "value": "Q1"}, {"do": "submit", "target": "form"}]


def test_a_form_sent_while_indexing_says_it_waits_for_the_index():
    r = run_case("js/ask.js", "renderAsk", [EL], page=HEADER,
                 imports=[ASK_PENDING, health_first("await loadHealth();")],
                 fetch={"/health": indexing("embedding", 10, 40), "POST /ask": {"body": {}}},
                 actions=SUBMIT)
    assert ask_status(r) == "Waiting for the corpus index (embedding)… your request will run when it is ready"
    assert "POST" in [f["method"] for f in r["fetches"]], "the request is still sent"


def test_the_waiting_text_turns_into_working_when_the_index_is_ready():
    r = run_case("js/ask.js", "renderAsk", [EL], page=HEADER,
                 imports=[ASK_PENDING, health_first("await loadHealth();")],
                 fetch={"/health": [indexing("embedding", 10, 40), {"body": OK}], "POST /ask": {"body": {}}},
                 actions=[*SUBMIT, {"do": "advance", "ms": 4100}])
    assert ask_status(r) == "Working…"


def test_a_form_on_a_ready_server_says_working():
    r = run_case("js/ask.js", "renderAsk", [EL], page=HEADER,
                 imports=[ASK_PENDING, health_first("await loadHealth();")],
                 fetch={"/health": {"body": OK}, "POST /ask": {"body": {}}}, actions=SUBMIT)
    assert ask_status(r) == "Working…"


# ---------------------------------------------------------------- Unreachable model server
ENDPOINT_DOWN = {"llm": {"url": "http://localhost:11434/v1", "reachable": False, "error": "ConnectError"}}


def test_an_unreachable_local_endpoint_makes_the_chip_danger():
    body = {**OK, "privacy": {"external": False, "llm": "ollama", "embed": "stub"}, "endpoints": ENDPOINT_DOWN}
    r = run_case("js/health.js", "loadHealth", [], page=HEADER, fetch={"/health": {"body": body}})
    chip, _ = header(r)
    assert text_of(chip) == "model server unreachable" and "chip-danger" in chip["attrs"]["class"]
    assert "http://localhost:11434/v1" in chip["attrs"]["title"]
    # a reachable endpoint keeps the ordinary chip
    up = {**body, "endpoints": {"llm": {"url": "http://localhost:11434/v1", "reachable": True, "error": ""}}}
    r = run_case("js/health.js", "loadHealth", [], page=HEADER, fetch={"/health": {"body": up}})
    assert text_of(header(r)[0]) == "local models"


def test_the_external_egress_chip_keeps_priority():
    body = {**OK, "privacy": {"external": True, "llm_external": True, "llm": "openai", "embed": "api"},
            "endpoints": {"embed": {"url": "http://127.0.0.1:9/v1", "reachable": False, "error": "ConnectError"}}}
    v = run_case("js/health.js", "headerView", [body])["value"]
    assert v["cls"] == "chip-danger" and v["text"].startswith("external LLM")
    assert "http://127.0.0.1:9/v1" in v["title"]


def test_the_degraded_text_names_the_unreachable_endpoint():
    body = {**OK, "endpoints": ENDPOINT_DOWN}
    v = run_case("js/health.js", "degradedMessage", [body])["value"]
    assert v == ("Could not reach the language model at http://localhost:11434/v1. "
                 "The answer fell back to quoted passages; treat it as low-confidence.")
    v = run_case("js/health.js", "degradedMessage", [OK])["value"]
    assert v == "A model or retriever fell back during this answer. Treat it as low-confidence."
    v = run_case("js/health.js", "degradedMessage", [None])["value"]
    assert v.startswith("A model or retriever fell back")


def _degraded_warning(health_body):
    """The Ask trust panel's 'Ran degraded' body after the header loaded `health_body`."""
    code = f"""
import {{ loadHealth }} from '{module_url("js/health.js")}';
import {{ trustWarnings }} from '{module_url("js/ask.js")}';
export async function run() {{
  await loadHealth();
  return trustWarnings({{ degraded: true, claims: 1, verifier: 'llm' }})
    .filter((w) => w[1] === 'Ran degraded').map((w) => w[2]);
}}
"""
    return run_case(inline(code), "run", [], page=HEADER, fetch={"/health": {"body": health_body}})["value"]


def test_the_ask_degraded_warning_names_the_endpoint_from_the_last_health():
    assert _degraded_warning({**OK, "endpoints": ENDPOINT_DOWN}) == [
        "Could not reach the language model at http://localhost:11434/v1. "
        "The answer fell back to quoted passages; treat it as low-confidence."]
    assert _degraded_warning(OK) == [
        "A model or retriever fell back during this answer. Treat it as low-confidence."]


# ---------------------------------------------------------------- Recovery without a reload
SCREENS = HEADER + [["div", {"class": "screen", "data-screen": "ask", "hidden": ""}],
                    ["div", {"class": "screen", "data-screen": "research"}]]


def test_an_outage_is_probed_every_5_s_and_recovery_refreshes_without_a_reload():
    r = run_case("js/health.js", "loadHealth", [], page=SCREENS,
                 fetch={"/health": [DOWN, {"body": OK}], "/livez": [DOWN, {"body": {"ok": True, "ready": True}}]},
                 actions=[{"do": "advance", "ms": 5000}])
    assert paths(r) == ["/health", "/livez"] and text_of(header(r)[0]) == "server unreachable"
    r = run_case("js/health.js", "loadHealth", [], page=SCREENS,
                 fetch={"/health": [DOWN, {"body": OK}], "/livez": [DOWN, {"body": {"ok": True, "ready": True}}]},
                 actions=[{"do": "advance", "ms": 10000}])
    assert paths(r) == ["/health", "/livez", "/livez", "/health"]
    assert text_of(header(r)[0]) == "demo mode (no model)"
    assert notice_text(r).startswith("Reconnected to the server")
    refresh = [e for e in r["events"] if e["type"] == "app:refresh"]
    assert refresh == [{"type": "app:refresh", "reached": "document", "detail": "research"}]
    # the probe stops once the server answers, and the notice clears itself after 3 s
    r = run_case("js/health.js", "loadHealth", [], page=SCREENS,
                 fetch={"/health": [DOWN, {"body": OK}], "/livez": [DOWN, {"body": {"ok": True, "ready": True}}]},
                 actions=[{"do": "advance", "ms": 10000}, {"do": "advance", "ms": 20000}])
    assert paths(r) == ["/health", "/livez", "/livez", "/health"] and notice_text(r) == ""


def test_no_probe_while_the_server_answers():
    r = run_case("js/health.js", "loadHealth", [], page=SCREENS, fetch={"/health": {"body": OK}},
                 actions=[{"do": "advance", "ms": 30000}])
    assert paths(r) == ["/health"]
    assert not [e for e in r["events"] if e["type"] == "app:refresh"]


def test_a_new_server_start_time_reloads_health_with_a_restart_notice():
    r = run_case("js/health.js", "loadHealth", [], page=SCREENS,
                 fetch={"/health": [started(OK, "100.000"), started(OK, "200.000")],
                        "/livez": started({"ok": True, "ready": True}, "200.000")},
                 actions=[{"do": "event", "target": "document", "type": "visibilitychange"}])
    assert paths(r) == ["/health", "/livez", "/health"]
    assert notice_text(r).startswith("The server restarted; settings and corpus shown here were refreshed.")
    reach = [e["detail"] for e in r["events"] if e["type"] == "api:reachable"]
    assert reach == [None, {"restarted": True}, None]


def test_visibility_probes_livez_and_the_same_server_changes_nothing():
    r = run_case("js/health.js", "loadHealth", [], page=SCREENS,
                 fetch={"/health": started(OK, "100.000"), "/livez": started({"ok": True, "ready": True}, "100.000")},
                 actions=[{"do": "event", "target": "document", "type": "visibilitychange"}])
    assert paths(r) == ["/health", "/livez"] and notice_text(r) == ""


# ---------------------------------------------------------------- api.js: X-Server-Started and error bodies
def test_api_remembers_the_server_start_and_flags_a_change():
    code = f"""
import {{ api, serverStarted }} from '{module_url("js/api.js")}';
export async function run() {{
  const seen = [];
  for (let i = 0; i < 4; i++) {{ await api('/livez'); seen.push(serverStarted()); }}
  return seen;
}}
"""
    r = run_case(inline(code), "run", [],
                 fetch={"/livez": [{"body": {}}, started({}, "1.0"), started({}, "1.0"), started({}, "2.0")]})
    assert r["value"] == ["", "1.0", "1.0", "2.0"]
    reach = [e["detail"] for e in r["events"] if e["type"] == "api:reachable"]
    assert reach == [None, None, None, {"restarted": True}]


def test_api_errors_carry_the_parsed_body():
    code = f"""
import {{ api }} from '{module_url("js/api.js")}';
export async function run() {{
  try {{ await api('/health'); }} catch (e) {{ return {{ status: e.status, body: e.body }}; }}
  return null;
}}
"""
    body = {"ok": False, "status": "indexing", "stage": "embedding", "done": 1, "total": 2, "elapsed_s": 0.5}
    r = run_case(inline(code), "run", [], fetch={"/health": {"status": 503, "body": body}})
    assert r["value"] == {"status": 503, "body": body}


def test_about_says_a_token_is_needed_after_a_refused_health_load():
    code = (f"import {{ loadHealth }} from '{module_url('js/health.js')}';\n"
            f"import {{ renderAbout }} from '{module_url('js/about.js')}';\n"
            "export async function go() { await loadHealth(); renderAbout(document.querySelector('#main')); }\n")
    r = run_case(inline(code), "go", [], page=HEADER,
                 fetch={"/health": {"status": 401, "body": {"detail": "missing or invalid API token"}},
                        "/log?n=20": {"status": 401, "body": {"detail": "missing or invalid API token"}}})
    main = find(r["body"], "main", id="main")
    assert "This server needs an API token before it reports its settings." in text_of(main)
    assert "Reload" not in text_of(main)
    # both pending slots say so, each with a way to open the token form again
    buttons = [b for b in find_all(main, "button") if text_of(b) == "Enter token"]
    assert len(buttons) >= 2
    assert "may be starting or unreachable" not in text_of(main)


# ---------------------------------------------------------------- corpus counts, banner retry, token form
def test_corpus_counts_are_spans_the_stylesheet_can_stack():
    r = run_case("js/health.js", "loadHealth", [], page=HEADER, fetch={"/health": {"body": OK}})
    size = header(r)[1]
    parts = [c for c in size["children"] if isinstance(c, dict)]
    assert [text_of(c) for c in parts] == ["3 papers", " · ", "7 passages"]
    assert [c["attrs"].get("class") for c in parts] == [None, "sep", None]
    assert run_case("js/health.js", "corpusParts", [OK])["value"] == ["3 papers", " · ", "7 passages"]
    same = {**OK, "chunks": 3, "corpus": {"papers": 3, "chunks": 3}}
    assert run_case("js/health.js", "corpusParts", [same])["value"] == ["3 papers"]


def test_the_banner_try_now_button_probes_at_once():
    page = HEADER + [["div", {"id": "banner", "hidden": ""}], ["button", {"id": "banner-retry", "type": "button"}]]
    r = run_case("js/health.js", "loadHealth", [], page=page, fetch={"/health": {"body": OK}, "/livez": {"body": {"ok": True}}},
                 actions=[{"do": "click", "target": "#banner-retry"}])
    assert paths(r).count("/livez") == 1
    assert "disabled" not in find(r["body"], id="banner-retry")["attrs"]   # released once the probe settled


AUTH_PAGE = HEADER + [["div", {"id": "auth", "hidden": ""}]]
_TOKEN = """
import {{ api }} from '{api}';
import '{health}';
export function go() {{ api('/ledger').catch(() => {{}}); return 'started'; }}
"""


def _token_case(actions, fetch):
    code = _TOKEN.format(api=module_url("js/api.js"), health=module_url("js/health.js"))
    return run_case(inline(code), "go", [], page=AUTH_PAGE, fetch=fetch, actions=actions)


UNAUTHORIZED = {"status": 401, "body": {"detail": "missing or invalid API token"}}


def test_the_token_form_labels_its_field_and_sets_the_chip_at_once():
    r = _token_case([], {"/ledger": UNAUTHORIZED})
    auth = find(r["body"], id="auth")
    assert "hidden" not in auth["attrs"]
    label, field = find(auth, "label"), find(auth, "input")
    assert label["attrs"]["for"] == field["attrs"]["id"] == "auth-token"
    assert text_of(label) == "This server needs an API token (AISCI_API_TOKEN):"
    chip = header(r)[0]
    assert text_of(chip) == "API token needed" and "chip-warn" in chip["attrs"]["class"]


def test_a_refused_token_is_said_in_the_danger_colour():
    r = _token_case([{"do": "input", "target": "#auth input", "value": "bad"}, {"do": "submit", "target": "#auth form"}],
                    {"/ledger": UNAUTHORIZED})
    label = find(find(r["body"], id="auth"), "label")
    assert text_of(label) == "The API token was not accepted. Enter it again:" and label["attrs"]["class"] == "auth-refused"


def test_cancel_leaves_a_way_back_to_the_token_form_without_a_reload():
    cancel = {"do": "click", "target": "#auth button[type=button]"}
    r = _token_case([cancel], {"/ledger": UNAUTHORIZED})
    assert "hidden" in find(r["body"], id="auth")["attrs"]
    assert notice_text(r).startswith("This server needs an API token; requests are refused without one.")
    assert "Enter token" in notice_text(r)
    # Enter token opens the form again; a token entered there is tried on /health
    r = _token_case([cancel, {"do": "click", "target": "#notice button"},
                     {"do": "input", "target": "#auth input", "value": "good"}, {"do": "submit", "target": "#auth form"}],
                    {"/ledger": UNAUTHORIZED, "/health": {"body": OK}})
    assert "hidden" in find(r["body"], id="auth")["attrs"]
    assert "/health" in paths(r)
    assert "api:authorized" in [e["type"] for e in r["events"]]
    assert r["storage"]["session"].get("aiscience-api-token") == "good"
