"""The research run card and its poller (js/jobs.js) under the node harness.

A 'Stop' button at the right of the header row while the job is queued, running or cancelling,
which POSTs the cancel and says the run stops after the current oracle batch; while the cancel
is on its way or the job is stopping it reads 'Stopping…', is aria-disabled and sends nothing
more. The live block: the 48 px animation beside a headline, the <progress> (0 while queued,
indeterminate before the first report), the figures led by what the bar measures ('1 of 5
rounds done · 412 of 2,000 evaluations', also its aria-valuetext) and the time ('1:12 of 10:00
time budget'), the 'tested · promoted so far' line and a help line, and a polite round line
updated only when a round finishes. The goal on its own line over the settings line and the
'Queued m:ss · K runs ahead' headline. Finished cards: 'ran under 1 s' / '12 s' / m:ss, a failure
without its exception class and with the raw message in a closed disclosure, and the header's
Review in ledger and Re-run. An interrupted or result-lost job is a warning with 'Re-run with
these settings' (the document event 'research:rerun'), not an error; a failed poll is a warning
notice ('Not updating', 'Stopped checking') with the figures held at the last read, and polling
backs off (1.5 s, 3 s, 5 s, then 10 s) for up to 10 minutes; only a 404 ends polling. A finished
status puts a sentence in the card's live region without moving focus."""
from __future__ import annotations

import json
import urllib.parse
from pathlib import Path

import pytest

from webui import EL, find, find_all, requires_node, run_case, text_of

pytestmark = requires_node

JOBS_JS = (Path(__file__).resolve().parents[1] / "aiscience" / "web" / "js" / "jobs.js").as_uri()
START_S = 1767225600                                   # the harness clock's start, in seconds
PARAMS = {"goal": "find a better catalyst", "rounds": 5, "q": 0.1, "domains": ["chemistry", "biology"],
          "budget_evaluations": 2000, "budget_seconds": 600.0, "literature": False}


def job(status="running", jid="j1", **extra):
    return {"id": jid, "kind": "research", "status": status, "created": START_S - 30, "params": dict(PARAMS), **extra}


def module(code: str) -> str:
    return "data:text/javascript," + urllib.parse.quote(f"import * as J from {json.dumps(JOBS_JS)};\n{code}")


def card_case(updates, fetch=None, actions=(), focus=None, **kw):
    """A jobView card (focusable, as research.js makes it) fed `updates` ([job, meta] pairs) in
    order; `focus` is a selector inside the card focused after the updates."""
    code = f"""const UPDATES = {json.dumps(updates)};
const FOCUS = {json.dumps(focus)};
export function run(main) {{
  const v = J.jobView();
  v.card.setAttribute('tabindex', '-1');
  main.append(v.card);
  for (const [j, m] of UPDATES) v.update(j, m || undefined);
  if (FOCUS) v.card.querySelector(FOCUS).focus();
  return main;
}}"""
    return run_case(module(code), "run", [EL], fetch=fetch or {}, actions=list(actions), **kw)


def poll_case(fetch, advance_ms, jid="j1"):
    """A jobView card updated by pollJob(jid); calls are recorded under calls['update']."""
    code = f"""export function run(main, rec) {{
  const v = J.jobView();
  main.append(v.card);
  J.pollJob({json.dumps(jid)}, (j, m) => {{ rec(j, m === undefined ? null : m); v.update(j, m); }});
  return main;
}}"""
    return run_case(module(code), "run", [EL, {"$fn": "update"}], fetch=fetch, advance_ms=advance_ms)


def live_status(mount):
    return find(find(mount, cls="job"), "span", aria_live="polite")


# ---------------------------------------------------------------- Header and queue note
def test_goal_line_and_settings_line_from_the_parameters():
    assert run_case("js/jobs.js", "jobHeader", [PARAMS])["value"] == "5 rounds · q 0.1 · chemistry, biology"
    long = dict(PARAMS, goal="x  " * 80, rounds=1, domains=None)
    assert run_case("js/jobs.js", "jobHeader", [long])["value"] == "1 round · q 0.1 · all domains"
    assert run_case("js/jobs.js", "jobGoal", [long])["value"] == " ".join(["x"] * 80)   # not cut: the clamp does that
    r = card_case([[job(), None]])
    mount = r["args"][0]
    goal = find(mount, cls="job-card-goal")
    assert text_of(goal) == "find a better catalyst" and "clamp-2" in goal["attrs"]["class"]
    assert "title" not in goal["attrs"]                     # no layout here, so nothing is cut
    assert text_of(find(mount, cls="job-params")) == "5 rounds · q 0.1 · chemistry, biology"


def test_queued_note_counts_the_runs_ahead():
    jobs = [job("running", "j0", created=START_S - 100), job("queued", "jq", created=START_S - 60),
            job("queued", "j1"), job("queued", "j2", created=START_S - 5), job("done", "jd", created=START_S - 200)]
    r = poll_case({"/jobs/j1": {"body": job("queued")}, "/jobs": {"body": jobs}}, 100)
    assert r["calls"]["update"][0][1] == {"ahead": 2}
    assert text_of(find(r["args"][0], cls="job-headline")) == "Queued 0:30 · 2 runs ahead"
    prog = find(r["args"][0], cls="job-progress")              # the same block as running, at 0
    assert "hidden" not in prog["attrs"]
    bar = find(prog, "progress")
    assert bar["attrs"]["value"] == "0" and bar["attrs"]["aria-valuetext"] == "Queued"
    assert text_of(find(r["args"][0], cls="job-live-help")) == "Runs one at a time; this page keeps checking."
    assert run_case("js/jobs.js", "queuedNote", [job("queued"), 0])["value"] == "Queued 0:30 · starts next"
    assert "Stop" in [text_of(b) for b in find_all(r["args"][0], "button") if "hidden" not in b["attrs"]]


# ---------------------------------------------------------------- Progress
def test_progress_line_and_bar_while_running():
    started = START_S - 72
    updates = [[job(started=started, progress={"phase": "testing", "round": 1, "rounds": 5}), None],
               [job(started=started, progress={"phase": "round done", "round": 1, "rounds": 5, "evaluations": 412,
                                                "budget_evaluations": 2000, "seconds": 60.0, "budget_seconds": 600.0,
                                                "tested": 16, "promoted": 0}), None],
               [job(started=started, progress={"phase": "testing", "round": 2, "rounds": 5}), None]]
    r = card_case(updates)
    mount = r["args"][0]
    live = find(mount, cls="job-live")
    assert "hidden" not in live["attrs"]
    assert text_of(find(live, cls="job-headline")) == "Round 2 of 5 · testing on the oracle"
    line = find(live, cls="job-progress")
    assert "hidden" not in line["attrs"]
    assert [text_of(x) for x in find(line, cls="job-figures")["children"]] == \
        ["1 of 5 rounds done · 412 of 2,000 evaluations", "1:12 of 10:00 time budget"]
    assert text_of(find(live, cls="job-sofar")) == "16 tested · 0 promoted so far"
    assert text_of(find(live, cls="job-live-help")) == \
        "Results are saved to the ledger after each round. Stop keeps what has been tested."
    bar = find(line, "progress")
    assert bar["attrs"]["max"] == "1" and float(bar["attrs"]["value"]) == pytest.approx(412 / 2000)
    assert bar["attrs"]["aria-valuetext"] == "1 of 5 rounds done · 412 of 2,000 evaluations"
    assert text_of(find(mount, cls="job-time")) == ""        # the time figure says it; not twice
    rounds = find(mount, "div", cls="sr-only", aria_live="polite")
    assert text_of(rounds) == "Round 1 of 5 finished: 16 claims tested so far."
    assert "Starting" not in text_of(find(live, cls="job-headline"))


def test_round_line_is_written_only_when_a_round_finishes():
    seen_done = {"phase": "round done", "round": 2, "rounds": 3, "tested": 4}
    # Opened on a round that had already finished: not announced; nor is a phase change.
    r = card_case([[job(progress=seen_done), None], [job(progress=seen_done), None],
                   [job(progress={"phase": "proposing", "round": 3, "rounds": 3}), None]])
    assert text_of(find(r["args"][0], "div", cls="sr-only", aria_live="polite")) == ""
    r = card_case([[job(progress={"phase": "testing", "round": 1, "rounds": 2}), None],
                   [job(progress={"phase": "round done", "round": 1, "rounds": 2, "tested": 1}), None]])
    assert text_of(find(r["args"][0], "div", cls="sr-only", aria_live="polite")) == "Round 1 of 2 finished: 1 claim tested so far."


def test_progress_value_is_the_largest_share():
    p = {"phase": "round done", "round": 3, "rounds": 4, "evaluations": 10, "budget_evaluations": 1000}
    r = run_case("js/jobs.js", "progressLine", [dict(job(), progress=p, params={})])
    assert r["value"]["value"] == pytest.approx(0.75) and r["value"]["timed"] is False
    assert r["value"]["text"] == "Round 3 of 4 · round finished · 3 of 4 rounds done · 10 of 1,000 evaluations"
    assert r["value"]["figure"] == "3 of 4 rounds done · 10 of 1,000 evaluations"
    assert run_case("js/jobs.js", "progressLine", [job()])["value"] is None      # no report yet


def test_running_before_the_first_report_is_starting_with_an_indeterminate_bar():
    r = card_case([[job(started=START_S - 4), None]])
    live = find(r["args"][0], cls="job-live")
    assert text_of(find(live, cls="job-headline")) == "Starting…"
    prog = find(live, cls="job-progress")
    assert "hidden" not in prog["attrs"]
    bar = find(prog, "progress")
    assert "value" not in bar["attrs"] and bar["attrs"]["aria-valuetext"] == "Starting"
    assert [text_of(x) for x in find(prog, cls="job-figures")["children"]] == ["", "0:04 of 10:00 time budget"]


@pytest.mark.parametrize("ms, shown", [(0, "under 1 s"), (999, "under 1 s"), (12_400, "12 s"), (59_999, "59 s"),
                                       (60_000, "1:00"), (125_000, "2:05")])
def test_finished_durations(ms, shown):
    assert run_case("js/jobs.js", "duration", [ms])["value"] == shown


def test_a_finished_card_says_how_long_it_ran():
    res = {"goal": "g", "stopped_reason": "rounds", "rounds_run": 1, "gate": "pending-human-review", "promoted": [],
           "tested": 1, "evaluations": 4}
    r = card_case([[job("done", result=res, started=START_S - 12, finished=START_S), None]])
    assert text_of(find(r["args"][0], cls="job-time")) == "ran 12 s"


# ---------------------------------------------------------------- Stop
def test_running_card_has_a_stop_button_that_cancels():
    fetch = {"POST /jobs/j1/cancel": {"status": 202, "body": {"job_id": "j1", "status": "cancelling"}}}
    r = card_case([[job(), None]], fetch, [{"do": "click", "target": "button.stop"}, {"do": "advance", "ms": 10}])
    mount = r["args"][0]
    assert [f["path"] for f in r["fetches"] if f["method"] == "POST"] == ["/jobs/j1/cancel"]
    assert "Stopping after the current oracle batch. Results so far stay in the ledger." in text_of(mount)
    assert text_of(find(live_status(mount), cls="chip")) == "stopping"
    stop = find(mount, "button", cls="stop")
    assert "hidden" not in stop["attrs"]                     # still shown while cancelling ...
    assert text_of(stop) == "Stopping…" and stop["attrs"]["aria-disabled"] == "true"   # ... and says so
    assert "disabled" not in stop["attrs"]                   # still focusable


def test_stop_while_stopping_sends_nothing_and_comes_back_on_a_live_status():
    fetch = {"POST /jobs/j1/cancel": {"status": 202, "body": {"job_id": "j1", "status": "cancelling"}}}
    clicks = [{"do": "click", "target": "button.stop"}, {"do": "advance", "ms": 10}]
    r = card_case([[job(), None]], fetch, clicks + clicks)
    assert len([f for f in r["fetches"] if f["method"] == "POST"]) == 1
    # a failed cancel puts the button back
    fetch = {"POST /jobs/j1/cancel": {"status": 500, "body": {"detail": "boom"}}}
    r = card_case([[job(), None]], fetch, clicks)
    stop = find(r["args"][0], "button", cls="stop")
    assert text_of(stop) == "Stop" and "aria-disabled" not in stop["attrs"]
    # a live status other than cancelling reads 'Stop'
    r = card_case([[job("cancelling"), None], [job("running"), None]])
    assert text_of(find(r["args"][0], "button", cls="stop")) == "Stop"


def test_stop_on_a_queued_job_and_on_a_finished_one():
    fetch = {"POST /jobs/j1/cancel": {"status": 202, "body": {"job_id": "j1", "status": "cancelled"}}}
    r = card_case([[job("queued"), None]], fetch, [{"do": "click", "target": "button.stop"}, {"do": "advance", "ms": 10}],
                  focus="button.stop")
    mount = r["args"][0]
    assert "Cancelled before it started; nothing was tested." in text_of(mount)
    assert "hidden" in find(mount, "button", cls="stop")["attrs"]
    assert r["active"] and "card" in (r["active"].get("class") or "")       # focus stayed in the card
    fetch = {"POST /jobs/j1/cancel": {"status": 409, "body": {"detail": "job 'j1' has already finished (done)"}}}
    r = card_case([[job(), None]], fetch, [{"do": "click", "target": "button.stop"}, {"do": "advance", "ms": 10}])
    assert "The run had already finished." in text_of(r["args"][0])


@pytest.mark.parametrize("status", ["done", "error", "interrupted", "cancelled"])
def test_no_stop_button_once_finished(status):
    r = card_case([[job(status, result=None, error="x"), None]])
    assert "hidden" in find(r["args"][0], "button", cls="stop")["attrs"]


def test_a_cancelled_result_is_rendered_and_its_sentence_does_not_say_who_stopped_it():
    # The cancel arrived after the last check: every round ran (stopped_reason 'rounds').
    res = {"goal": "g", "stopped_reason": "rounds", "rounds_run": 3, "gate": "pending-human-review",
           "promoted": [], "tested": 4, "evaluations": 10, "ledger": {"counts": {"promoted": 0}}}
    r = card_case([[job("cancelled", result=res, started=START_S - 10, finished=START_S), None]])
    mount = r["args"][0]
    assert "Stopped after 3 rounds" in text_of(mount)
    assert text_of(live_status(mount)) == "cancelled: 0 claims passed the statistical gate, pending human review"
    assert "by you" not in text_of(live_status(mount))


# ---------------------------------------------------------------- The finished sentence
def test_done_and_error_sentences_in_the_live_region_without_moving_focus():
    res = {"goal": "g", "stopped_reason": "rounds", "rounds_run": 1, "gate": "pending-human-review",
           "promoted": [{"statement": "a", "p": 0.01}, {"statement": "b", "p": 0.02}], "tested": 4}
    r = card_case([[job(), None], [job("done", result=res), None]])
    assert text_of(live_status(r["args"][0])) == "done: 2 claims passed the statistical gate, pending human review"
    assert r["active"] is None or "card" not in (r["active"].get("class") or "")
    r = card_case([[job(), None], [job("error", error="E" * 200), None]])
    assert text_of(live_status(r["args"][0])) == "error: " + "E" * 120


# ---------------------------------------------------------------- Header actions and failures
def test_header_actions_stay_at_the_right_in_every_state():
    res = {"goal": "g", "stopped_reason": "rounds", "rounds_run": 1, "gate": "pending-human-review", "promoted": [],
           "tested": 1, "evaluations": 4}
    r = card_case([[job(), None], [job("done", result=res), None]], actions=[{"do": "click", "target": "button.rerun"}])
    acts = find(find(r["args"][0], cls="job"), cls="job-actions")
    link = find(acts, "a")
    assert text_of(link) == "Review in ledger" and link["attrs"]["href"] == "#knowledge/all"   # nothing promoted
    btn = find(acts, "button", cls="rerun")
    assert text_of(btn) == "Re-run" and btn["attrs"]["aria-label"] == "Re-run with these settings"
    assert [e["detail"] for e in r["events"] if e["type"] == "research:rerun"] == [{"params": PARAMS}]
    assert "hidden" in find(acts, "button", cls="stop")["attrs"]
    # the result shows the goal in full, so the cut header line is gone
    assert "hidden" in find(r["args"][0], cls="job-params")["attrs"]
    for status in ("error", "cancelled"):
        r = card_case([[job(status, error="ValueError: x", started=START_S - 5, finished=START_S), None]])
        acts = find(r["args"][0], cls="job-actions")
        assert [text_of(b) for b in find_all(acts, "button") if "hidden" not in b["attrs"]] == ["Re-run with these settings"]
        assert find_all(acts, "a") == []


def test_a_failure_drops_the_exception_class_and_keeps_the_raw_text_closed():
    raw = "RuntimeError: oracle process exited with code 137"
    r = card_case([[job(), None], [job("error", error=raw), None]])
    box = find(r["args"][0], cls="error")
    assert text_of(find(box, "b")) == "The run failed:"
    assert text_of(box).startswith("The run failed: oracle process exited with code 137Technical details")
    details = find(box, "details")
    assert "open" not in details["attrs"] and text_of(find(details, "summary")) == "Technical details"
    assert text_of(find(details, "pre")) == raw
    assert run_case("js/jobs.js", "failureText", ["result is not JSON-encodable (TypeError: x)"])["value"] == \
        "result is not JSON-encodable (TypeError: x)"
    # the client's own 'not known to the server' is said as it is
    r = poll_case({"/jobs/j1": {"status": 404, "body": {"detail": "no job 'j1'"}}}, 100)
    box = find(r["args"][0], cls="error")
    assert text_of(box).startswith("Error: This job is not known to the server") and find_all(box, "details") == []


# ---------------------------------------------------------------- Interrupted, result lost
def test_an_interrupted_job_is_a_warning_with_a_rerun_button():
    msg = ("The server stopped during this run. Rounds finished before the stop are saved in the ledger "
           "(see Knowledge); start the run again to continue.")
    r = card_case([[job("interrupted", error=msg), None]], actions=[{"do": "click", "target": "button.rerun"}])
    mount = r["args"][0]
    assert find(live_status(mount), cls="chip")["attrs"]["class"] == "chip st-interrupted"
    assert find_all(mount, cls="error") == []
    box = find(mount, cls="warning")
    assert msg in text_of(box) and text_of(find(box, "button")) == "Re-run with these settings"
    reruns = [e for e in r["events"] if e["type"] == "research:rerun"]
    assert reruns and reruns[0]["detail"] == {"params": PARAMS}


@pytest.mark.parametrize("status", ["done", "cancelled"])
def test_a_result_lost_job_offers_a_rerun_not_an_empty_result(status):
    r = card_case([[job(status, result=None, result_lost=True, started=START_S - 50, finished=START_S - 5), None]])
    mount = r["args"][0]
    assert "its result was not kept" in text_of(find(mount, cls="warning"))
    assert find(mount, "button", cls="rerun")
    assert "without a result payload" not in text_of(mount)


# ---------------------------------------------------------------- Polling
def test_failed_polls_are_disconnected_and_back_off():
    fetch = {"/jobs/j1": [{"reject": "offline"}, {"reject": "offline"}, {"reject": "offline"}, {"body": job()}]}
    r = poll_case(fetch, 9000)                          # failures at 0, 1.5 s and 4.5 s; the next read is due at 9.5 s
    updates = r["calls"]["update"]
    assert [u[1] for u in updates] == [{"retrying": 1, "disconnected": True}, {"retrying": 2, "disconnected": True},
                                       {"retrying": 3, "disconnected": True}]
    mount = r["args"][0]
    card = find(mount, cls="card")
    assert card["attrs"]["data-state"] == "disconnected"
    notice = find(find(mount, cls="job-conn"), cls="warning")
    assert "warn" in notice["attrs"]["class"].split()
    assert text_of(find(notice, "b")) == "Not updating"
    assert "Cannot reach the server. Still trying; this card updates when it is back." in text_of(notice)
    assert find_all(mount, cls="error") == []
    r = poll_case(fetch, 9600)                          # ... and polling continues
    assert len([f for f in r["fetches"] if not f["path"].startswith("/static/")]) == 4 and r["calls"]["update"][-1][1] is None
    assert "data-state" not in find(r["args"][0], cls="card")["attrs"]


def test_polling_gives_up_after_ten_minutes_of_failures():
    fetch = {"/jobs/j1": {"reject": "offline"}}
    r = poll_case(fetch, 15 * 60 * 1000)
    updates = r["calls"]["update"]
    assert updates[-1][1]["gaveUp"] is True and updates[-1][1]["disconnected"] is True
    n = len(r["fetches"])
    assert 60 <= n <= 66                                # 1.5 s, 3 s, 5 s, then every 10 s for 10 minutes
    assert "stopped checking" in text_of(r["args"][0])
    assert text_of(find(find(r["args"][0], cls="job-conn"), "b")) == "Stopped checking"
    assert find(r["args"][0], cls="card")["attrs"]["data-state"] == "stopped-checking"


def test_the_figures_stand_still_while_the_job_cannot_be_read():
    running = job(started=START_S - 30, progress={"phase": "testing", "round": 1, "rounds": 5})
    fetch = {"/jobs/j1": [{"body": running}, {"reject": "offline"}, {"reject": "offline"}, {"reject": "offline"}]}
    r = poll_case(fetch, 9000)                           # read at 0, failures at 1.5 s, 4.5 s and 9.5 s
    figs = find(r["args"][0], cls="job-figures")["children"]
    assert text_of(figs[1]) == "0:30 of 10:00 time budget"   # the clock of the last successful read


def test_a_404_ends_polling_with_a_message():
    r = poll_case({"/jobs/j1": {"status": 404, "body": {"detail": "no job 'j1'"}}}, 10000)
    assert len(r["fetches"]) == 1
    assert "This job is not known to the server" in r["calls"]["update"][0][0]["error"]


@pytest.mark.parametrize("status", ["interrupted", "cancelled", "done", "error"])
def test_polling_stops_on_every_finished_status(status):
    r = poll_case({"/jobs/j1": {"body": job(status, result=None, error="x")}}, 10000)
    assert len(r["fetches"]) == 1
