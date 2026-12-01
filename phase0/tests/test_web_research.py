"""The Research screen (js/research.js) under the node harness.

The form runs goal, domains, settings (rounds, q, literature), Budget, actions. Every number is
required and bounded like the server, an empty field is not replaced by a default, every error
shows at once inline under its field (the domains one under the legend) with 'Fix N fields
above.' in the status line, and a 422 lands on the field it names with a label-based message.
The Domains group is a fieldset of selectable cards with visible descriptions, the q help text
and a Budget summary that shows the values. The past-jobs list (ul.jobs) re-fetches while a job
is unfinished and stops once all are finished, shows each job's settings and start time and
real Open / Re-run buttons, marks the job on the card aria-current, re-run fills the form (also
from the 'research:rerun' event), a job can be opened by id ('#research/<id>'), and the form's
'Submitted job <id>' line clears when that job ends.
refresh() keeps the domain ticks by name; a failed /domains load blocks submitting and is
retried. The current job sits in a section headed 'Current run'.
The browser-only parts (the closed Budget details, focus, scrolling) are in
tests/ui/check_research_form.js and tests/ui/check_jobs.js."""
from __future__ import annotations

import json
import time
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


LOCAL_START = time.strftime("%Y-%m-%d %H:%M", time.localtime(1767225600))   # job()'s `created`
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


MESSAGES = {"rounds": "Rounds must be a whole number from 1 to 20.",
            "q": "Enter q between 0.001 and 0.5.",
            "budget_evaluations": "Oracle evaluations must be a whole number from 1 to 200,000.",
            "budget_seconds": "The time budget must be a whole number of seconds from 1 to 7,200."}


def field_error(mount, name):
    """The inline message under the field `name` (forms.js setFieldError), checked to be tied to it."""
    inp = find(mount, name=name)
    assert inp["attrs"].get("aria-invalid") == "true", (name, inp["attrs"])
    msg = find(mount, "p", cls="field-error", id=f"research-{name}-error")
    assert msg["attrs"]["id"] in inp["attrs"]["aria-describedby"].split()
    return text_of(msg)


def test_an_empty_field_is_an_error_not_a_default():
    for name in ("rounds", "budget_seconds", "q", "budget_evaluations"):
        r = research(base_fetch(), [TYPE_GOAL, {"do": "input", "target": f"input[name={name}]", "value": ""},
                                    SUBMIT, {"do": "advance", "ms": 100}])
        mount = r["args"][0]
        assert posts(r) == [], name
        assert field_error(mount, name) == MESSAGES[name]
        assert find_all(mount, cls="error") == []                   # inline, not an error box
        assert text_of(find(mount, "span", role="status")) == "Fix 1 field above."
        assert r["active"]["id"] == f"research-{name}"              # the field took focus
        if name.startswith("budget_"):
            assert "open" in find(mount, "details")["attrs"]        # the Budget disclosure opened


def test_every_error_shows_at_once_and_the_first_takes_focus():
    r = research(base_fetch(), [{"do": "advance", "ms": 50},
                                {"do": "input", "target": "input[name=rounds]", "value": "2.5"},
                                {"do": "input", "target": "input[name=q]", "value": "0.9"},
                                {"do": "click", "target": "input[value=chemistry]"},
                                {"do": "click", "target": "input[value=biology]"},
                                SUBMIT, {"do": "advance", "ms": 100}])
    mount = r["args"][0]
    assert posts(r) == []
    assert field_error(mount, "goal") == "Enter a research goal."
    assert field_error(mount, "rounds") == MESSAGES["rounds"] and field_error(mount, "q") == MESSAGES["q"]
    fs = find(mount, "fieldset")
    # the domains message sits under the legend's help line and describes the fieldset
    kids = [c for c in fs["children"] if isinstance(c, dict)]
    assert [c["tag"] for c in kids[:3]] == ["legend", "p", "p"] and text_of(kids[2]) == "Tick at least one domain."
    assert kids[2]["attrs"]["id"] in fs["attrs"]["aria-describedby"].split()
    assert text_of(find(mount, "span", role="status")) == "Fix 4 fields above."
    assert r["active"]["tag"] == "textarea"
    # an edit clears that field's message; a tick clears the domains one
    r = research(base_fetch(), [{"do": "advance", "ms": 50}, {"do": "click", "target": "input[value=chemistry]"},
                                {"do": "click", "target": "input[value=biology]"}, SUBMIT,
                                {"do": "click", "target": "input[value=biology]"}, TYPE_GOAL])
    mount = r["args"][0]
    assert find_all(mount, cls="field-error") == []
    assert "aria-invalid" not in find(mount, "textarea")["attrs"]


def test_out_of_range_evaluations_never_reach_the_server():
    r = research(base_fetch(), [TYPE_GOAL, {"do": "input", "target": "input[name=budget_evaluations]", "value": "500000"},
                                SUBMIT, {"do": "advance", "ms": 100}])
    assert posts(r) == []
    assert field_error(r["args"][0], "budget_evaluations") == MESSAGES["budget_evaluations"]


def test_form_order_and_attributes():
    r = research(base_fetch(), [{"do": "advance", "ms": 50}])
    form = find(r["args"][0], "form")
    assert "novalidate" in form["attrs"]
    order = []
    for n in find_all(form):
        a = n.get("attrs", {})
        if n["tag"] in ("textarea", "fieldset", "details") or (a.get("name") in ("rounds", "q", "literature")) \
                or (n["tag"] == "button" and a.get("type") == "submit"):
            key = a.get("name") or n["tag"]
            if key not in order:
                order.append(key)
    assert order == ["goal", "fieldset", "rounds", "q", "literature", "details", "button"]
    goal = find(form, "textarea")["attrs"]
    assert goal["enterkeyhint"] == "send"
    assert goal["aria-describedby"].split() == ["research-goal-help", "research-enter-hint"]
    assert text_of(find(form, id="research-enter-hint")) == "Enter starts · Shift+Enter adds a line"
    assert find(form, "input", name="rounds")["attrs"]["inputmode"] == "numeric"
    assert find(form, "input", name="q")["attrs"]["inputmode"] == "decimal"
    assert "details-box" in find(form, "details")["attrs"]["class"]
    assert text_of(find(form, "p", id="research-literature-help")).startswith("Adds hypotheses derived from the papers.")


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
    mount = r["args"][0]
    assert len(posts(r)) == 1
    assert field_error(mount, "budget_seconds") == "Seconds must be at most 7,200."
    assert find_all(mount, cls="error") == []
    assert text_of(find(mount, "span", role="status")) == "Fix 1 field above."
    # the Budget details holding that field is opened
    assert "open" in find(mount, "details")["attrs"]
    # a 422 naming no field of the form stays an error box
    fetch = base_fetch(**{"POST /research": {"status": 422, "body": {"detail": "something else"}}})
    r = research(fetch, [TYPE_GOAL, SUBMIT, {"do": "advance", "ms": 100}])
    assert text_of(find(r["args"][0], cls="error")).startswith("Error: ")


def test_fielderror_messages():
    cases = {
        "budget_evaluations: Input should be less than or equal to 200000": ("budget_evaluations", "Oracle evaluations must be at most 200,000"),
        "q: Input should be greater than 0": ("q", "False discovery rate q must be more than 0"),
        "rounds: Input should be a valid integer, got a number with a fractional part": ("rounds", "Rounds must be a whole number"),
        "goal: Value error, goal is blank; rounds: x": ("goal", "Research goal: Value error, goal is blank"),
    }
    for msg, (name, text) in cases.items():
        r = run_case("js/research.js", "fieldError", [msg])
        assert r["value"] == {"name": name, "text": text}, msg
    assert run_case("js/research.js", "fieldError", ["something else entirely"])["value"] is None


def test_domains_are_a_fieldset_of_selectable_cards():
    r = research(base_fetch())
    mount = r["args"][0]
    fs = find(mount, "fieldset")
    assert text_of(find(fs, "legend")) == "Domains to test"
    assert text_of(find(fs, "p", cls="help")) == "The oracle tests each ticked domain's candidates on its fixed objective."
    cards = find_all(fs, "label", cls="domain-option")
    assert len(cards) == 2 and all("card" in c["attrs"]["class"].split() for c in cards)
    card = cards[0]
    assert text_of(find(card, cls="domain-name")) == "chemistry"
    # the oracle as the shared oracle chip (dom.js oracleChip), not a tag; its text is oracleChip's
    head = find(card, cls="domain-head")
    assert find_all(head, cls="tag") == [] and len(find_all(head, cls="chip")) == 1
    assert text_of(find(card, cls="domain-desc")) == "Small molecules"
    assert text_of(find(card, cls="domain-facts")) == "tested objective: qed · 40 candidates"
    box = find(card, "input", value="chemistry")["attrs"]
    # named by the domain alone, described by the rest
    assert box["aria-labelledby"] == find(card, cls="domain-name")["attrs"]["id"]
    assert box["aria-describedby"].split() == [find(card, cls="domain-desc")["attrs"]["id"],
                                               find(card, cls="domain-facts")["attrs"]["id"]]


def test_a_placeholder_oracle_is_a_warn_chip_and_its_label_is_read_with_the_checkbox():
    ds = [dict(DOMAINS[0], oracle_kind="placeholder", oracle_label="placeholder oracle: pseudo-random score per candidate"),
          dict(DOMAINS[1], oracle_kind="heuristic", oracle_label="sequence heuristic")]
    r = research(base_fetch(**{"/domains": {"body": ds}}))
    cards = find_all(find(r["args"][0], "fieldset"), "label", cls="domain-option")
    chips = [find(find(c, cls="domain-head"), cls="chip") for c in cards]
    assert "chip-warn" in chips[0]["attrs"]["class"].split()
    assert "chip-warn" not in chips[1]["attrs"]["class"].split()
    assert chips[0]["attrs"]["title"] == "placeholder oracle: pseudo-random score per candidate"   # the full label
    hidden = find(cards[0], "span", cls="sr-only")
    assert text_of(hidden) == "Oracle: placeholder oracle: pseudo-random score per candidate"
    assert hidden["attrs"]["id"] in find(cards[0], "input")["attrs"]["aria-describedby"].split()
    assert find_all(cards[1], cls="tag") == []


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
def test_past_jobs_are_a_list_with_settings_and_real_buttons():
    long = "x " * 200
    r = research(base_fetch(**{"/jobs": {"body": [job(), job("j2", params=dict(PARAMS, goal=long))]}}),
                 [{"do": "advance", "ms": 50}])
    mount = r["args"][0]
    assert find_all(mount, "table") == []
    ul = find(mount, "ul", cls="jobs")
    rows = find_all(ul, "li", cls="job-row")
    assert len(rows) == 2
    row = rows[0]
    assert text_of(find(row, cls="chip")) == "done"
    assert text_of(find(row, cls="job-goal")) == "find a better catalyst"
    # the start time in the local time zone (node runs in this process's zone)
    assert text_of(find(row, cls="job-meta")) == f"5 rounds · q 0.05 · biology · literature · {LOCAL_START}"
    assert [text_of(b) for b in find_all(row, "button")] == ["Open", "Re-run"]
    assert find(row, "button", data_action="re-run")["attrs"]["aria-label"] == "Re-run with these settings"
    assert find(row, "button", data_action="open")["attrs"]["aria-describedby"] == find(row, cls="job-goal")["attrs"]["id"]
    # a long goal is clamped on screen, whole in the DOM and the title
    goal = find(rows[1], cls="job-goal")
    assert "clamp-2" in goal["attrs"]["class"] and text_of(goal) == long.strip() and goal["attrs"]["title"] == long.strip()
    assert all("aria-current" not in li["attrs"] for li in rows)


def test_job_date_is_the_ledger_form():
    assert run_case("js/research.js", "jobDate", [1767225600])["value"] == LOCAL_START
    assert run_case("js/research.js", "jobDate", [None])["value"] == ""


def test_the_job_on_the_card_is_marked_current_in_the_list():
    jobs = [job("j2", "done"), job("j1", "done")]
    fetch = base_fetch(**{"/jobs": {"body": jobs}, "/jobs/j1": {"body": jobs[1]}})
    r = research(fetch, [{"do": "advance", "ms": 50}, {"do": "click", "target": "li[data-job=j1] button[data-action=open]"},
                         {"do": "advance", "ms": 50}])
    rows = find_all(r["args"][0], "li", cls="job-row")
    assert [li["attrs"].get("aria-current") for li in rows] == [None, "true"]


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
    assert "done" in text_of(find(r["args"][0], "ul", cls="jobs"))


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
    assert text_of(r["args"][0]).split("Past jobs")[-1] == "No research jobs yet. Fill in a goal above and start a run."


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


def test_a_run_found_live_on_mount_gets_a_notice_that_goes_when_it_ends():
    running = job("j2", "running", progress={"phase": "testing", "round": 2, "rounds": 5})
    fetch = base_fetch(**{"/jobs": {"body": [running]},
                          "/jobs/j2": [{"body": running}, {"body": job("j2", "done", result=None)}]})
    r = research(fetch, [{"do": "advance", "ms": 100}])
    mount = r["args"][0]
    note = find(mount, cls="research-live-note")
    assert "hidden" not in note["attrs"] and "warning" in note["attrs"]["class"].split()
    assert text_of(note) == "A run is in progress: round 2 of 5. Show it"
    assert text_of(find(note, "button")) == "Show it"
    r = research(fetch, [{"do": "advance", "ms": 100}, {"do": "click", "target": ".research-live-note button"},
                         {"do": "advance", "ms": 50}])
    assert r["active"] and "card" in (r["active"].get("class") or "")        # 'Show it' reveals the card
    r = research(fetch, [{"do": "advance", "ms": 2000}])
    assert "hidden" in find(r["args"][0], cls="research-live-note")["attrs"]
    # no notice without a live job, nor for one opened or submitted from the page
    assert "hidden" in find(research(base_fetch())["args"][0], cls="research-live-note")["attrs"]
    assert run_case("js/research.js", "liveRunText", [job("j", "queued")])["value"] == "A run is queued."
    assert run_case("js/research.js", "liveRunText", [job("j", "running")])["value"] == "A run is in progress."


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
    assert find_all(r["args"][0], "ul", cls="jobs") == []
    r = research(fetch, [{"do": "advance", "ms": 5100}])
    assert len([f for f in r["fetches"] if f["path"] == "/jobs"]) == 2
    assert "5 rounds" in text_of(find(r["args"][0], "ul", cls="jobs"))
