"""The Research screen (js/research.js) under the node harness.

Every number is required and bounded like the server, an empty field is not replaced by a
default, a 422 is put on the field it names with a label-based message, the Domains group is a
fieldset with visible descriptions, the q help text and a Budget summary that shows the values.
The past-jobs list re-fetches while a job is unfinished and stops once all are finished,
shows a settings column and real Open / Re-run buttons, re-run fills the form (also from the
'research:rerun' event), a job can be opened by id ('#research/<id>'), and the form's
'Submitted job <id>' line clears when that job ends.
refresh() keeps the domain ticks by name; a failed /domains load blocks submitting and is
retried. The current job sits in a section headed 'Current run'.
The browser-only parts (validation bubbles, the closed Budget details, focus) are in
tests/ui/check_research_form.js and tests/ui/check_jobs.js."""
from __future__ import annotations

import json
import urllib.parse
from pathlib import Path

from webui import EL, find, find_all, requires_node, run_case, text_of

pytestmark = requires_node

RESEARCH_JS = (Path(__file__).resolve().parents[1] / "aiscience" / "web" / "js" / "research.js").as_uri()

DOMAINS = [{"name": "chemistry", "description": "Small molecules", "objectives": ["qed"], "candidates": 40,
            "oracle": "stub"},
           {"name": "biology", "description": "Sequences", "objectives": ["fitness"], "candidates": 12,
            "oracle": "stub"}]
PARAMS = {"goal": "find a better catalyst", "rounds": 5, "q": 0.05, "domains": ["biology"],
          "budget_evaluations": 300, "budget_seconds": 120.0, "literature": True}


def job(jid="j1", status="done", params=None, **extra):
    return {"id": jid, "kind": "research", "status": status, "created": 1767225600,
            "params": params if params is not None else dict(PARAMS), **extra}


def base_fetch(**over):
    f = {"/domains": {"body": DOMAINS}, "/jobs": {"body": []},
         "/ledger": {"body": {"counts": {"total": 0}, "entries": []}}}
    f.update(over)
    return f


def research(fetch, actions=(), **kw):
    return run_case("js/research.js", "renderResearch", [EL], fetch=fetch, actions=list(actions), **kw)


def posts(r):
    return [f for f in r["fetches"] if f["method"] == "POST"]


def values(mount):
    """The form's control values by name (checkbox values: the ticked ones)."""
    out = {}
    for n in find_all(mount):
        name = n.get("attrs", {}).get("name")
        if not name:
            continue
        if n["attrs"].get("type") == "checkbox":
            if name == "domains":
                out.setdefault("domains", [])
            ticked = n.get("checked", "checked" in n["attrs"])
            if name == "domains" and ticked:
                out["domains"].append(n["attrs"]["value"])
            elif name != "domains":
                out[name] = ticked
        else:
            out[name] = n.get("value", n["attrs"].get("value", text_of(n)))
    return out


TYPE_GOAL = {"do": "input", "target": "textarea", "value": "find a better catalyst"}
SUBMIT = {"do": "submit", "target": "form"}


# ---------------------------------------------------------------- The form
def test_jobsettings_line():
    r = run_case("js/research.js", "jobSettings", [{"rounds": 3, "q": 0.1, "domains": ["chemistry", "biology"],
                                                    "literature": True}])
    assert r["text"] == "3 rounds · q 0.1 · chemistry, biology · literature"
    r = run_case("js/research.js", "jobSettings", [{"rounds": 1, "q": 0.2, "domains": None, "literature": False}])
    assert r["text"] == "1 round · q 0.2 · all domains"


def test_numbers_are_required_and_bounded_like_the_server():
    r = research(base_fetch())
    mount = r["args"][0]
    want = {"rounds": ("1", "20"), "q": ("0.001", "0.5"), "budget_evaluations": ("1", "200000"),
            "budget_seconds": ("1", "7200")}
    for name, (lo, hi) in want.items():
        a = find(mount, "input", name=name)["attrs"]
        assert "required" in a and a["min"] == lo and a["max"] == hi, (name, a)


def test_an_empty_field_is_an_error_not_a_default():
    for name, label in [("rounds", "Rounds"), ("budget_seconds", "Seconds"), ("q", "False discovery rate (q)"),
                        ("budget_evaluations", "Oracle evaluations")]:
        r = research(base_fetch(), [TYPE_GOAL, {"do": "input", "target": f"input[name={name}]", "value": ""},
                                    SUBMIT, {"do": "advance", "ms": 100}])
        assert posts(r) == [], name
        err = find(r["args"][0], cls="error")
        assert text_of(err).startswith(f"Error: {label}: enter a"), text_of(err)


def test_out_of_range_evaluations_never_reach_the_server():
    r = research(base_fetch(), [TYPE_GOAL, {"do": "input", "target": "input[name=budget_evaluations]", "value": "500000"},
                                SUBMIT, {"do": "advance", "ms": 100}])
    assert posts(r) == []
    assert "200000" in text_of(find(r["args"][0], cls="error"))


def test_submit_sends_the_numbers_and_reports_the_job_id():
    fetch = base_fetch(**{"POST /research": {"status": 202, "body": {"job_id": "j9"}},
                          "/jobs/j9": {"body": job("j9", "running")}})
    r = research(fetch, [TYPE_GOAL, SUBMIT, {"do": "advance", "ms": 100}])
    (post,) = posts(r)
    assert post["body"] == {"goal": "find a better catalyst", "rounds": 3, "q": 0.1, "budget_evaluations": 2000,
                            "budget_seconds": 600, "literature": False}
    status = find(r["args"][0], "span", role="status")
    assert text_of(status) == "Submitted job j9"


def test_a_422_names_the_field_by_its_label():
    detail = [{"loc": ["body", "budget_seconds"], "msg": "Input should be less than or equal to 7200",
               "type": "less_than_equal"}]
    fetch = base_fetch(**{"POST /research": {"status": 422, "body": {"detail": detail}}})
    r = research(fetch, [TYPE_GOAL, SUBMIT, {"do": "advance", "ms": 100}])
    text = text_of(find(r["args"][0], cls="error"))
    assert "budget_seconds" not in text
    assert text == "Error: Seconds must be at most 7,200"
    # the Budget details holding that field is opened
    assert "open" in find(r["args"][0], "details")["attrs"]


def test_fielderror_messages():
    cases = {
        "budget_evaluations: Input should be less than or equal to 200000": ("budget_evaluations", "Oracle evaluations must be at most 200,000"),
        "q: Input should be greater than 0": ("q", "False discovery rate (q) must be more than 0"),
        "rounds: Input should be a valid integer, got a number with a fractional part": ("rounds", "Rounds must be a whole number"),
        "goal: Value error, goal is blank; rounds: x": ("goal", "Research goal: Value error, goal is blank"),
    }
    for msg, (name, text) in cases.items():
        r = run_case("js/research.js", "fieldError", [msg])
        assert r["value"] == {"name": name, "text": text}, msg
    assert run_case("js/research.js", "fieldError", ["something else entirely"])["value"] is None


def test_domains_are_a_fieldset_with_visible_descriptions():
    r = research(base_fetch())
    mount = r["args"][0]
    fs = find(mount, "fieldset")
    assert text_of(find(fs, "legend")) == "Domains"
    helps = [text_of(p) for p in find_all(fs, "p", cls="help")]
    assert helps[0] == "Small moleculestested objective: qed · 40 candidates"
    assert "(stub)" in text_of(fs)
    box = find(fs, "input", value="chemistry")
    assert box["attrs"]["aria-describedby"] == find_all(fs, "p", cls="help")[0]["attrs"]["id"]


def test_domain_line_uses_the_oracle_label_when_the_server_sends_one():
    ds = [dict(DOMAINS[0], oracle_label="stub (synthetic, not a real assay)")]
    r = research(base_fetch(**{"/domains": {"body": ds}}))
    fs = find(r["args"][0], "fieldset")
    assert "(stub)" not in text_of(fs)
    assert text_of(find(fs, "p", cls="help")).endswith("40 candidates · stub (synthetic, not a real assay)")


def test_q_help_and_budget_summary():
    r = research(base_fetch(), [{"do": "input", "target": "input[name=budget_evaluations]", "value": "12000"}])
    mount = r["args"][0]
    q = find(mount, "input", name="q")
    help_p = find(mount, "p", id=q["attrs"]["aria-describedby"])
    assert text_of(help_p).startswith("Target share of false positives among promoted claims (0.1 = about 10%).")
    assert text_of(find(mount, "summary")) == "Budget: 12,000 evaluations, 600 s"
    assert "Shift+Enter" in text_of(mount)


# ---------------------------------------------------------------- Domains reload and failure
def test_failed_domains_block_submit_and_are_retried():
    fetch = base_fetch(**{"/domains": [{"reject": "offline"}, {"body": DOMAINS}],
                          "POST /research": {"status": 202, "body": {"job_id": "j1"}},
                          "/jobs/j1": {"body": job("j1", "running")}})
    r = research(fetch, [TYPE_GOAL, SUBMIT, {"do": "advance", "ms": 100}])
    assert posts(r) == []
    assert "Domains could not be loaded; retrying…" in text_of(find(r["args"][0], cls="error"))
    r = research(fetch, [TYPE_GOAL, {"do": "advance", "ms": 5100}, SUBMIT, {"do": "advance", "ms": 100}])
    assert len(posts(r)) == 1
    assert len([f for f in r["fetches"] if f["path"] == "/domains"]) == 2


# Records the address history.replaceState sets on document.body's data-url attribute.
RECORD_URL = """const replace = history.replaceState.bind(history);
history.replaceState = (s, t, u) => { document.body.setAttribute('data-url', String(u)); return replace(s, t, u); };
"""


def open_case(code: str, fetch, actions=(), **kw):
    """Runs an inline module that imports research.js and drives the object renderResearch
    returns (the harness can only call a module export). document.body's data-url is the last
    address passed to history.replaceState."""
    src = f"import {{ renderResearch }} from {json.dumps(RESEARCH_JS)};\n{RECORD_URL}{code}"
    return run_case("data:text/javascript," + urllib.parse.quote(src), "run", [EL], fetch=fetch,
                    actions=list(actions), **kw)


def test_refresh_keeps_the_ticks_by_name():
    code = """export function run(main) {
  const r = renderResearch(main);
  globalThis.__refresh = r.refresh;
  document.addEventListener('test:refresh', () => r.refresh());
  return main;
}"""
    more = DOMAINS + [{"name": "materials", "description": "Alloys", "objectives": ["hardness"], "candidates": 3}]
    fetch = base_fetch(**{"/domains": [{"body": DOMAINS}, {"body": more}]})
    r = open_case(code, fetch, [{"do": "advance", "ms": 50},
                                {"do": "click", "target": "input[value=chemistry]"},
                                {"do": "event", "target": "document", "type": "test:refresh"},
                                {"do": "advance", "ms": 50}])
    v = values(r["args"][0])
    assert v["domains"] == ["biology", "materials"]


# ---------------------------------------------------------------- Past jobs and the current run
def test_past_jobs_have_settings_and_real_buttons():
    r = research(base_fetch(**{"/jobs": {"body": [job()]}}))
    mount = r["args"][0]
    tbl = find(mount, "table")
    assert [text_of(th) for th in find_all(tbl, "th")] == ["status", "goal", "settings", "created", "actions"]
    assert "5 rounds · q 0.05 · biology · literature" in text_of(tbl)
    assert [text_of(b) for b in find_all(tbl, "button")] == ["Open", "Re-run"]
    assert find(tbl, "button", data_action="re-run")["attrs"]["aria-label"] == "Re-run with these settings"
    assert all("tabindex" not in tr["attrs"] and "clickable" not in tr["attrs"].get("class", "")
               for tr in find_all(tbl, "tr"))


def test_rerun_fills_the_form_without_submitting():
    r = research(base_fetch(**{"/jobs": {"body": [job()]}}),
                 [{"do": "advance", "ms": 50}, {"do": "click", "target": "button[data-action=re-run]"}])
    v = values(r["args"][0])
    assert v["goal"] == "find a better catalyst" and v["rounds"] == "5" and v["q"] == "0.05"
    assert v["budget_evaluations"] == "300" and v["budget_seconds"] == "120"
    assert v["literature"] is True and v["domains"] == ["biology"]
    assert posts(r) == []
    assert text_of(find(r["args"][0], "summary")) == "Budget: 300 evaluations, 120 s"


def test_rerun_event_fills_the_form():
    r = research(base_fetch(), [{"do": "advance", "ms": 50},
                                {"do": "event", "target": "document", "type": "research:rerun",
                                 "detail": {"params": dict(PARAMS, domains=None, rounds=7)}}])
    v = values(r["args"][0])
    assert v["rounds"] == "7" and v["domains"] == ["chemistry", "biology"]
    assert posts(r) == []


def test_list_refreshes_while_a_job_runs_and_stops_when_all_finish():
    fetch = base_fetch(**{"/jobs": [{"body": [job(status="running")]}, {"body": [job(status="running")]},
                                    {"body": [job(status="done")]}],
                          "/jobs/j1": [{"body": job(status="running")}, {"body": job(status="running")},
                                       {"body": job(status="done", result=None)}]})
    r = research(fetch, [{"do": "advance", "ms": 60000}])
    lists = [f for f in r["fetches"] if f["path"] == "/jobs"]
    assert 3 <= len(lists) <= 4      # every 5 s while running (plus one when the watched job ends), then none
    assert "done" in text_of(find(r["args"][0], "table"))


def test_first_mount_shows_the_newest_unfinished_job_in_a_current_run_section():
    jobs = [job("j3", "queued"), job("j2", "running"), job("j1", "done")]
    fetch = base_fetch(**{"/jobs": {"body": jobs}, "/jobs/j3": {"body": jobs[0]}})
    r = research(fetch, [{"do": "advance", "ms": 100}])
    mount = r["args"][0]
    sec = [s for s in find_all(mount, "section") if text_of(find(s, "h2")) == "Current run"]
    assert sec and "hidden" not in sec[0]["attrs"]
    assert text_of(find(sec[0], cls="id")) == "j3"


def test_no_current_run_section_without_a_job():
    r = research(base_fetch())
    sec = [s for s in find_all(r["args"][0], "section") if text_of(find(s, "h2")) == "Current run"]
    assert sec and "hidden" in sec[0]["attrs"]


def test_empty_list_points_to_knowledge_when_the_ledger_has_entries():
    r = research(base_fetch(**{"/ledger": {"body": {"counts": {"total": 4}, "entries": []}}}),
                 [{"do": "advance", "ms": 50}])
    past = text_of(r["args"][0]).split("Past jobs")[-1]
    assert past == ("No research jobs on this server yet. Results already in the ledger (from earlier runs "
                    "or the CLI) are in Knowledge.")
    r = research(base_fetch(), [{"do": "advance", "ms": 50}])
    assert text_of(r["args"][0]).split("Past jobs")[-1] == "No research jobs yet."


def test_submitted_status_clears_when_the_job_ends():
    fetch = base_fetch(**{"POST /research": {"status": 202, "body": {"job_id": "j9"}},
                          "/jobs/j9": [{"body": job("j9", "running")}, {"body": job("j9", "done", result=None)}]})
    r = research(fetch, [TYPE_GOAL, SUBMIT, {"do": "advance", "ms": 100}])
    assert text_of(find(r["args"][0], "span", role="status")) == "Submitted job j9"
    r = research(fetch, [TYPE_GOAL, SUBMIT, {"do": "advance", "ms": 5000}])
    assert text_of(find(r["args"][0], "span", role="status")) == ""


def test_open_by_id_shows_that_job_and_an_unknown_id_says_so():
    run = """export function run(main) { const r = renderResearch(main); r.open('j2'); return main; }"""
    jobs = [job("j3", "queued"), job("j2", "done")]
    fetch = base_fetch(**{"/jobs": {"body": jobs}, "/jobs/j2": {"body": jobs[1]}, "/jobs/j3": {"body": jobs[0]}})
    r = open_case(run, fetch, [{"do": "advance", "ms": 100}], url="http://localhost:8080/#research/j2")
    mount = r["args"][0]
    assert text_of(find(mount, cls="id")) == "j2"
    assert not [f for f in r["fetches"] if f["path"] == "/jobs/j3"]       # not the newest unfinished one
    assert r["body"]["attrs"]["data-url"] == "#research/j2"
    run = """export function run(main) { const r = renderResearch(main); r.open('nope'); return main; }"""
    r = open_case(run, fetch, [{"do": "advance", "ms": 100}], url="http://localhost:8080/#research/nope")
    assert "no research job nope" in text_of(r["args"][0])
    assert not [f for f in r["fetches"] if f["path"] == "/jobs/nope"]   # no poll of a 404


def test_open_button_shows_the_job_and_rewrites_the_address():
    code = """export function run(main) { renderResearch(main); return main; }"""
    jobs = [job("j1", "done")]
    fetch = base_fetch(**{"/jobs": {"body": jobs}, "/jobs/j1": {"body": jobs[0]}})
    r = open_case(code, fetch,
                  [{"do": "advance", "ms": 50}, {"do": "click", "target": "button[data-action=open]"},
                   {"do": "advance", "ms": 50}], url="http://localhost:8080/#research")
    mount = r["args"][0]
    card = find(mount, "div", cls="card")
    assert card["attrs"].get("tabindex") == "-1"
    assert r["active"] and "card" in (r["active"].get("class") or "")
    assert r["body"]["attrs"]["data-url"] == "#research/j1"


def test_first_mount_auto_open_leaves_the_address_alone():
    code = """export function run(main) { renderResearch(main); return main; }"""
    jobs = [job("j2", "running")]
    fetch = base_fetch(**{"/jobs": {"body": jobs}, "/jobs/j2": {"body": jobs[0]}})
    r = open_case(code, fetch, [{"do": "advance", "ms": 100}], url="http://localhost:8080/#research")
    assert text_of(find(r["args"][0], cls="id")) == "j2"
    assert "data-url" not in r["body"]["attrs"]


def test_an_interrupted_or_cancelled_job_is_not_polled_again():
    # pollJob stops by itself on every terminal status (research.js also stops it).
    for status in ("interrupted", "cancelled"):
        run = """export function run(main) { const r = renderResearch(main); r.open('j1'); return main; }"""
        fetch = base_fetch(**{"/jobs": {"body": [job("j1", status)]}, "/jobs/j1": {"body": job("j1", status)}})
        r = open_case(run, fetch, [{"do": "advance", "ms": 10000}], url="http://localhost:8080/#research/j1")
        polls = [f for f in r["fetches"] if f["path"] == "/jobs/j1"]
        assert len(polls) == 1, (status, len(polls))
        assert text_of(find(r["args"][0], cls="id")) == "j1"


def test_a_submitted_job_that_is_already_done_still_refreshes_knowledge():
    fetch = base_fetch(**{"POST /research": {"status": 202, "body": {"job_id": "j9"}},
                          "/jobs/j9": {"body": job("j9", "done", result=None)}})
    r = research(fetch, [TYPE_GOAL, SUBMIT, {"do": "advance", "ms": 100}])
    assert {"type": "app:refresh", "detail": "knowledge"} in [
        {"type": e["type"], "detail": e["detail"]} for e in r["events"]]
    # ... and marks the title when Research is no longer on screen by then.
    code = """export function run(main) {
  const r = renderResearch(main);
  main.querySelector('form').addEventListener('submit', () => { main.hidden = true; });
  return main;
}"""
    r = open_case(code, fetch, [TYPE_GOAL, SUBMIT, {"do": "advance", "ms": 100}])
    assert r["title"].startswith("(run finished) ")
    assert any(e["type"] == "app:refresh" and e["detail"] == "knowledge" for e in r["events"])


def test_opening_a_finished_job_does_not_refresh_knowledge():
    jobs = [job("j1", "done", result=None)]
    fetch = base_fetch(**{"/jobs": {"body": jobs}, "/jobs/j1": {"body": jobs[0]}})
    r = research(fetch, [{"do": "advance", "ms": 50}, {"do": "click", "target": "button[data-action=open]"},
                         {"do": "advance", "ms": 3000}])
    assert [f for f in r["fetches"] if f["path"] == "/jobs/j1"]
    assert not [e for e in r["events"] if e["type"] == "app:refresh"]


def test_a_failed_job_list_is_fetched_again():
    fetch = base_fetch(**{"/jobs": [{"reject": "offline"}, {"body": [job("j1", "done")]}]})
    r = research(fetch, [{"do": "advance", "ms": 100}])
    assert find_all(r["args"][0], "table") == []
    r = research(fetch, [{"do": "advance", "ms": 5100}])
    assert len([f for f in r["fetches"] if f["path"] == "/jobs"]) == 2
    assert "5 rounds" in text_of(find(r["args"][0], "table"))
