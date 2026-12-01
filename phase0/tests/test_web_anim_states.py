"""The seven Lottie animations on the real UI states, in the node DOM harness.

Each case is an inline module that installs a fake window.lottie (it records every load, play,
pause, goToAndStop and destroy the screens ask of the player, by animation slug), serves the real
animation files, delays chosen API answers on the virtual clock, and drives the real modules:
forms.js and ask.js (scan-rows, ask-grounding), health.js (scan-rows beside the status chip),
jobs.js and results.js (research-loop, the outcome glyphs), ledger.js, research.js and dom.js
(empty-ledger). The central property: mount and destroy calls balance across a submit, an error,
a job lifecycle and a screen refresh. tests/ui/check_anim_states.js runs the same states with the
real player in a browser under the server's CSP."""
from __future__ import annotations

import json
import re
import urllib.parse
from pathlib import Path

import pytest

from webui import find, find_all, requires_node, run_case, text_of

pytestmark = requires_node

WEB = Path(__file__).resolve().parents[1] / "aiscience" / "web"
SLUGS = ["scan-rows", "ask-grounding", "research-loop", "outcome-promoted", "outcome-unsupported",
         "outcome-refuted", "empty-ledger"]
REDUCE = "(prefers-reduced-motion: reduce)"


def _url(rel: str) -> str:
    return (WEB / rel).resolve().as_uri()


def _files() -> dict:
    return {f"/static/anim/{s}.json": {"status": 200, "text": (WEB / "anim" / f"{s}.json").read_text(encoding="utf-8")}
            for s in SLUGS}


_PRELUDE = r"""
export const log = [];
const live = new Map();          // item -> slug, for the items not yet destroyed
const tick = () => new Promise((r) => setTimeout(r, 0));
export const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
export async function settle() { for (let i = 0; i < 5; i++) await tick(); }
globalThis.lottie = {
  loadAnimation(p) {
    const slug = p.animationData.nm;
    log.push(`${slug} load loop=${p.loop}`);
    p.container.append(document.createElement('svg'));
    const item = { isLoaded: true, currentFrame: 0, totalFrames: p.animationData.op - p.animationData.ip, loop: p.loop,
      play() { log.push(`${slug} play`); },
      pause() { log.push(`${slug} pause`); },
      goToAndStop(f) { log.push(`${slug} stop ${f}`); this.currentFrame = f; },
      destroy() { log.push(`${slug} destroy`); live.delete(item); p.container.replaceChildren(); },
      addEventListener() {} };
    live.set(item, slug);
    return item;
  },
};
/* The animations still loaded, by slug. */
export const alive = () => [...live.values()].sort();
/* Delays the fetch stub's answer for these paths (virtual ms) and rejects on abort, like a real fetch. */
const DELAY = {};
export function delay(path, ms) { DELAY[path] = ms; }
const real = globalThis.fetch;
globalThis.fetch = (input, init = {}) => {
  const ms = DELAY[new URL(String(input), location.href).pathname];
  const p = real(input, init);
  if (!ms) return p;
  p.catch(() => {});             // answered later, below: not an unhandled rejection meanwhile
  return new Promise((resolve, reject) => {
    const t = setTimeout(() => p.then(resolve, reject), ms);
    if (init.signal) init.signal.addEventListener('abort', () => {
      clearTimeout(t);
      reject(new DOMException('The operation was aborted.', 'AbortError'));
    });
  });
};
/* Where each animation host sits: [slug-less summary] for the checks. */
export const hosts = (root = document.body) => [...root.querySelectorAll('span.lx')].map((h) => ({
  cls: h.getAttribute('class'), aria: h.getAttribute('aria-hidden'), drawn: h.childNodes.length > 0,
  state: h.getAttribute('data-state'),
  inLive: Boolean(h.parentNode && h.parentNode.closest && h.parentNode.closest('[aria-live],[role=status]')),
}));
"""


def scenario(body: str, imports: dict[str, str]) -> str:
    """An inline module: the prelude, the named real modules (alias -> path under web/), and
    run(main) with `body` (async; `main` is a fresh element in document.body)."""
    lines = [f"import * as {alias} from {json.dumps(_url(rel))};" for alias, rel in imports.items()]
    code = "\n".join(lines) + "\n" + _PRELUDE + f"\nexport async function run(main) {{\n{body}\n}}\n"
    return "data:text/javascript," + urllib.parse.quote(code)


def run(body: str, imports: dict[str, str], fetch: dict | None = None, **kw) -> dict:
    out = run_case(scenario(body, imports), "run", [{"$el": "div"}], fetch={**_files(), **(fetch or {})}, **kw)
    assert out["console"] == [], out["console"]
    return out


def answer(question="Q1"):
    return {"status": 200, "body": {"question": question, "answer": "A finding [P1].", "grounding": 1, "claims": 1,
                                    "verifier": "stub",
                                    "sources": [{"marker": "P1", "citation": "Paper 1", "url": "", "relevance": 5.0, "cited": True}]}}


def counts(promoted=3, unsupported=0, refuted=2):
    return {"total": 9, "duplicate": 0, "untestable": 0, "designed": 0, "tested": 5, "supported": 0,
            "unsupported": unsupported, "refuted": refuted, "promoted": promoted}


def result(n_promoted=1, **c):
    row = {"claim": "c1", "statement": "s1", "p": 0.001, "holdout_p": 0.01, "effect": 0.2, "round": 1, "domain": "chemistry"}
    return {"goal": "g", "gate": "pending-human-review", "stopped_reason": "rounds", "rounds_run": 1, "tested": 5,
            "evaluations": 40, "promoted": [dict(row, claim=f"c{i}") for i in range(n_promoted)],
            "ledger": {"counts": counts(**c)}}


def job(status, **extra):
    return {"id": "j1", "kind": "research", "status": status, "created": 1767225570, "started": 1767225575,
            "params": {"goal": "g", "rounds": 1, "q": 0.1}, **extra}


# ---------------------------------------------------------------- scan-rows and ask-grounding (forms.js, ask.js)
ASK = {"A": "js/ask.js"}
SUBMIT_Q = """
  const ask = async (q) => { main.querySelector('textarea').value = q; main.querySelector('form').requestSubmit(); };
"""


def test_a_fast_answer_mounts_nothing():
    out = run(SUBMIT_Q + """
      A.renderAsk(main);
      delay('/ask', 250);
      await ask('Q1');
      await sleep(1000);
      return { log, alive: alive(), hosts: hosts() };
    """, ASK, {"POST /ask": answer()})
    assert out["value"] == {"log": [], "alive": [], "hosts": []}
    assert not [f for f in out["fetches"] if f["path"].startswith("/static/")]   # nothing is even loaded


def test_a_slow_answer_shows_scan_rows_and_ask_grounding_then_removes_both():
    out = run(SUBMIT_Q + """
      A.renderAsk(main);
      delay('/ask', 2000);
      await ask('Q1');
      await sleep(350);
      const at350 = { log: [...log], hosts: hosts() };
      await sleep(100);
      const at450 = { log: [...log], hosts: hosts(),
        groundingInOut: Boolean(main.querySelector('div.section > div.ask-placeholder span.lx.lx-48')),
        caption: (main.querySelector('div.ask-placeholder p') || {}).textContent };
      await sleep(2000);
      return { at350, at450, log, alive: alive(), hosts: hosts(), heading: main.querySelector('h2.result-head') != null };
    """, ASK, {"POST /ask": answer()})
    v = out["value"]
    assert v["at350"]["log"] == ["scan-rows load loop=true", "scan-rows play"]
    [scan] = v["at350"]["hosts"]
    assert scan["cls"] == "lx lx-20" and scan["aria"] == "true" and scan["drawn"] and not scan["inLive"]
    assert v["at450"]["log"][-2:] == ["ask-grounding load loop=true", "ask-grounding play"]
    assert v["at450"]["groundingInOut"]
    assert v["at450"]["caption"] == "Finding passages and checking each sentence against its source"
    assert all(h["aria"] == "true" and not h["inLive"] for h in v["at450"]["hosts"])
    assert sorted(x for x in v["log"] if x.endswith("destroy")) == ["ask-grounding destroy", "scan-rows destroy"]
    assert v["alive"] == [] and v["hosts"] == [] and v["heading"]


def test_the_scan_host_sits_before_the_live_status_slot():
    out = run(SUBMIT_Q + """
      A.renderAsk(main);
      delay('/ask', 2000);
      await ask('Q1');
      await sleep(350);
      const host = main.querySelector('span.lx');
      const slot = main.querySelector('.form-actions [role=status]');
      return { next: host.nextSibling === slot, parent: host.parentNode.getAttribute('class') };
    """, ASK, {"POST /ask": answer()}, advance_ms=5000)
    assert out["value"] == {"next": True, "parent": "ask-status"}          # inside the action row's status cell


def test_a_kept_answer_gets_no_large_animation():
    out = run(SUBMIT_Q + """
      A.renderAsk(main);
      await ask('Q1');
      await sleep(100);
      delay('/ask', 2000);
      await ask('Q2');
      await sleep(1000);
      const during = { log: [...log], stale: main.querySelector('.stale') != null };
      await sleep(2000);
      return { during, alive: alive(), hosts: hosts() };
    """, ASK, {"POST /ask": answer()})
    v = out["value"]
    assert v["during"]["stale"]
    assert v["during"]["log"] == ["scan-rows load loop=true", "scan-rows play"]   # no ask-grounding over a stale answer
    assert v["alive"] == [] and v["hosts"] == []


def test_an_error_destroys_both_before_the_error_box_shows():
    out = run(SUBMIT_Q + """
      A.renderAsk(main);
      delay('/ask', 1500);
      await ask('Q1');
      await sleep(3000);
      return { log, alive: alive(), hosts: hosts(), text: main.textContent };
    """, ASK, {"POST /ask": {"status": 500, "body": {"detail": "staged failure"}}})
    v = out["value"]
    assert v["log"].count("scan-rows load loop=true") == 1 and v["log"].count("ask-grounding load loop=true") == 1
    assert v["alive"] == [] and v["hosts"] == []
    assert "staged failure" in v["text"]
    # The animation was not mistaken for a kept result.
    assert "The result below is from your previous request." not in v["text"]


def test_stop_waiting_destroys_both():
    out = run(SUBMIT_Q + """
      A.renderAsk(main);
      delay('/ask', 60000);
      await ask('Q1');
      await sleep(1000);
      const before = alive();
      main.querySelector('button.stop-waiting').click();
      await sleep(100);
      return { before, alive: alive(), hosts: hosts() };
    """, ASK, {"POST /ask": answer()})
    v = out["value"]
    assert v["before"] == ["ask-grounding", "scan-rows"]
    assert v["alive"] == [] and v["hosts"] == []


# ---------------------------------------------------------------- scan-rows beside the status chip (health.js)
HEADER = [["div", {"class": "status", "aria-live": "polite"}]]
HEALTH_OK = {"status": 200, "body": {"ok": True, "chunks": 7, "corpus": {"papers": 3, "chunks": 7},
                                     "privacy": {"external": False, "llm": "stub", "embed": "stub"}}}
INDEXING = {"status": 503, "body": {"ok": False, "status": "indexing", "stage": "embedding", "done": 1, "total": 4}}
CHIP = """
  const box = document.querySelector('.status');
  box.append(Object.assign(document.createElement('a'), { id: 'status-chip', className: 'chip', textContent: 'connecting' }));
  const size = document.createElement('span'); size.id = 'corpus-size'; box.append(size);
"""


def test_health_shows_scan_rows_while_connecting_and_indexing_and_drops_it_when_ready():
    out = run(CHIP + """
      delay('/health', 1000);
      const first = H.loadHealth();
      await sleep(350);
      const connecting = { log: [...log], hosts: hosts(), before: document.querySelector('span.lx').nextSibling.id };
      await first;                                  // 503: indexing, the mark stays
      await sleep(10);
      const indexing = { alive: alive(), chip: document.getElementById('status-chip').textContent };
      await sleep(3000 + 1000 + 50);                // the retry load: 503 again
      await sleep(3000 + 1000 + 50);                // and then 200
      return { connecting, indexing, log, alive: alive(), hosts: hosts(),
               chip: document.getElementById('status-chip').textContent };
    """, {"H": "js/health.js"}, {"/health": [INDEXING, INDEXING, HEALTH_OK]}, page=HEADER)
    v = out["value"]
    assert v["connecting"]["log"] == ["scan-rows load loop=true", "scan-rows play"]
    assert v["connecting"]["before"] == "status-chip"
    [h] = v["connecting"]["hosts"]
    assert h["cls"] == "lx lx-20" and h["aria"] == "true"
    assert v["indexing"] == {"alive": ["scan-rows"], "chip": "indexing corpus…"}
    assert v["log"].count("scan-rows load loop=true") == 1        # one mark across the repeated loads
    assert v["log"][-1] == "scan-rows destroy"
    assert v["alive"] == [] and v["hosts"] == [] and v["chip"] == "demo mode (no model)"


@pytest.mark.parametrize("answer_", [{"reject": "connection refused"}, {"status": 500, "body": {"detail": "bad setting"}}],
                         ids=["unreachable", "server-error"])
def test_health_drops_scan_rows_on_a_failure(answer_):
    out = run(CHIP + """
      delay('/health', 1000);
      await H.loadHealth();
      return { log, alive: alive(), hosts: hosts() };
    """, {"H": "js/health.js"}, {"/health": answer_}, page=HEADER)
    v = out["value"]
    assert v["log"] == ["scan-rows load loop=true", "scan-rows play", "scan-rows destroy"]
    assert v["alive"] == [] and v["hosts"] == []


def test_health_without_a_pending_chip_mounts_nothing():
    out = run(CHIP + """
      document.getElementById('status-chip').textContent = 'stub models';
      delay('/health', 1000);
      await H.loadHealth();
      return { log };
    """, {"H": "js/health.js"}, {"/health": HEALTH_OK}, page=HEADER)
    assert out["value"] == {"log": []}


# ---------------------------------------------------------------- research-loop and the outcome glyphs (jobs.js, results.js)
JOBS = {"J": "js/jobs.js"}


def test_job_lifecycle_drives_research_loop_and_plays_the_promoted_glyph_once():
    out = run(f"""
      const v = J.jobView();
      main.append(v.card);
      const step = (job, meta) => {{ v.update(job, meta); return [...log.splice(0)]; }};
      const s = {{}};
      s.queued = step({json.dumps(job("queued"))});
      await settle();
      s.queuedLoaded = log.splice(0);
      s.queuedHost = hosts();
      s.running = step({json.dumps(job("running"))});
      s.poll = step({json.dumps(job("running"))});                   // an unchanged poll asks nothing
      s.lost = step({json.dumps(job("running"))}, {{ retrying: 1, disconnected: true }});
      s.lostHost = hosts();
      s.back = step({json.dumps(job("running"))});
      s.stopping = step({json.dumps(job("cancelling"))});
      s.done = step({json.dumps(job("done", finished=1767225600, result=result(1)))});
      await settle();
      s.doneLoaded = log.splice(0);
      await sleep(200);
      s.later = log.splice(0);
      s.alive = alive();
      s.hosts = hosts();
      s.tiles = [...main.querySelectorAll('.ledger-totals .stat')].map((t) => [t.querySelector('.l').textContent, Boolean(t.querySelector('span.lx') && t.querySelector('span.lx').firstChild)]);
      v.destroy();
      s.destroyed = log.splice(0).sort();
      s.after = alive();
      return s;
    """, JOBS)
    s = out["value"]
    assert s["queued"] == [] and s["queuedLoaded"] == ["research-loop load loop=true", "research-loop stop 0"]
    [h] = s["queuedHost"]
    assert h["cls"] == "lx lx-48" and h["aria"] == "true" and not h["inLive"] and h["state"] == "queued"
    assert s["running"] == ["research-loop play"]
    assert s["poll"] == []
    assert s["lost"] == ["research-loop stop 0"] and s["lostHost"][0]["state"] == "retrying"
    assert s["back"] == ["research-loop play"]
    assert s["stopping"][0].startswith("research-loop stop ")
    assert s["done"] == ["research-loop destroy"]
    # The strip: promoted (count 3, this run promoted one) plays once after 150 ms; refuted stands
    # on its last frame; unsupported (count 0) keeps an empty box and loads nothing.
    assert sorted(s["doneLoaded"]) == sorted(["outcome-promoted load loop=false", "outcome-promoted pause",
                                              "outcome-refuted load loop=false", "outcome-refuted stop 23"])
    assert s["later"] == ["outcome-promoted play"]
    assert s["alive"] == ["outcome-promoted", "outcome-refuted"]
    # only outcome cells with a count above 0 get a 24 px host, inline before the number
    assert [h["cls"] for h in s["hosts"]] == ["lx lx-24", "lx lx-24"]
    drawn = [label for label, d in s["tiles"] if d]
    assert drawn == ["refuted (did not replicate)", "promoted"]     # unsupported (0) and total draw nothing
    assert s["destroyed"] == ["outcome-promoted destroy", "outcome-refuted destroy"] and s["after"] == []


def test_a_past_job_shows_static_glyphs_only():
    out = run(f"""
      const v = J.jobView();
      main.append(v.card);
      v.update({json.dumps(job("done", finished=1767225600, result=result(1)))});
      await sleep(1000);
      return {{ log, alive: alive() }};
    """, JOBS)
    v = out["value"]
    assert sorted(v["log"]) == ["outcome-promoted load loop=false", "outcome-promoted stop 23",
                                "outcome-refuted load loop=false", "outcome-refuted stop 23"]
    assert not [x for x in v["log"] if x.endswith(" play")]


def test_a_finished_run_that_promoted_nothing_animates_nothing():
    out = run(f"""
      const v = J.jobView({{ live: true }});
      main.append(v.card);
      v.update({json.dumps(job("done", finished=1767225600, result=result(0)))});
      await sleep(1000);
      return {{ log }};
    """, JOBS)
    assert not [x for x in out["value"]["log"] if x.endswith(" play")]


@pytest.mark.parametrize("status", ["error", "interrupted", "cancelled"])
def test_research_loop_is_destroyed_on_every_finished_status(status):
    out = run(f"""
      const v = J.jobView();
      main.append(v.card);
      v.update({json.dumps(job("running"))});
      await settle();
      v.update({json.dumps(job(status, error="x"))});
      await settle();
      return {{ alive: alive(), hosts: hosts(), log }};
    """, JOBS)
    v = out["value"]
    assert v["alive"] == [] and v["hosts"] == []
    assert v["log"][-1] == "research-loop destroy"


def test_reduced_motion_never_plays_across_the_states():
    out = run(f"""
      const v = J.jobView({{ live: true }});
      main.append(v.card);
      v.update({json.dumps(job("queued"))});
      await settle();
      v.update({json.dumps(job("running"))});
      v.update({json.dumps(job("running"))}, {{ retrying: 2 }});
      v.update({json.dumps(job("running"))});
      v.update({json.dumps(job("done", finished=1767225600, result=result(2)))});
      await sleep(1000);
      return {{ log }};
    """, JOBS, media={REDUCE: True})
    log = out["value"]["log"]
    assert not [x for x in log if x.endswith(" play")], log
    loop_meta = json.loads((WEB / "anim" / "research-loop.json").read_text())["meta"]
    assert f"research-loop stop {loop_meta['static_frames']['running']}" in log
    assert "outcome-promoted stop 23" in log and "outcome-refuted stop 23" in log


# ---------------------------------------------------------------- empty-ledger (dom.js, ledger.js, research.js)
def test_empty_box_without_an_animation_is_unchanged():
    r = run_case("js/dom.js", "emptyBox", ["No sources were retrieved."])
    assert r["tree"] == {"tag": "div", "attrs": {"class": "empty"}, "children": ["No sources were retrieved."]}


def test_the_empty_ledger_plays_once_per_session_then_stands_on_its_last_frame():
    out = run("""
      const view = L.ledgerView({ entries: [], counts: { total: 0 } }, { filter: 'all' });
      main.append(view);
      await settle();
      const first = log.splice(0);
      const box = main.querySelector('.empty');
      const shape = { host: box.firstChild.getAttribute('class'), text: box.textContent };
      D.dropAnims(main);                            // a refresh replaces the view
      main.replaceChildren(L.ledgerView({ entries: [], counts: { total: 0 } }, { filter: 'all' }));
      await settle();
      return { first, shape, second: log, alive: alive() };
    """, {"L": "js/ledger.js", "D": "js/dom.js"})
    v = out["value"]
    assert v["first"] == ["empty-ledger load loop=false", "empty-ledger play"]
    assert v["shape"] == {"host": "lx lx-48", "text": "The hypothesis ledger is empty. Start a research run to populate it."}
    assert v["second"] == ["empty-ledger destroy", "empty-ledger load loop=false", "empty-ledger stop 47"]
    assert v["alive"] == ["empty-ledger"]


def test_a_filter_with_no_match_gets_no_animation():
    entry = {"id": "e1", "status": "unsupported", "statement": "s", "claim": "c", "p": 0.4, "round": 1}
    out = run(f"""
      main.append(L.ledgerView({{ entries: [{json.dumps(entry)}], counts: {{ total: 1, unsupported: 1 }} }}, {{ filter: 'refuted' }}));
      await settle();
      return {{ log, text: main.querySelector('.empty').textContent }};
    """, {"L": "js/ledger.js"})
    assert out["value"] == {"log": [], "text": "No refuted entries. Clear filters"}


RESEARCH = {"R": "js/research.js"}
DOMAINS = {"status": 200, "body": [{"name": "chemistry", "objectives": ["quality"], "candidates": 10}]}


def test_past_jobs_first_run_text_carries_the_animation_and_a_refresh_drops_it():
    out = run("""
      const s = R.renderResearch(main);
      await sleep(100);
      const first = { log: log.splice(0), text: main.querySelector('.empty').textContent };
      s.refresh();                                  // now /jobs lists a finished job
      await sleep(100);
      return { first, second: log, alive: alive(), hosts: hosts() };
    """, RESEARCH, {"/domains": DOMAINS, "/ledger": {"status": 200, "body": {"entries": [], "counts": {"total": 0}}},
                    "/jobs": [{"status": 200, "body": []}, {"status": 200, "body": [job("done")]}]})
    v = out["value"]
    assert v["first"] == {"log": ["empty-ledger load loop=false", "empty-ledger play"],
                          "text": "No research jobs yet. Fill in a goal above and start a run."}
    assert v["second"] == ["empty-ledger destroy"] and v["alive"] == [] and v["hosts"] == []


def test_past_jobs_text_for_a_non_empty_ledger_has_no_animation():
    out = run("""
      R.renderResearch(main);
      await sleep(100);
      return { log, text: main.querySelector('.empty').textContent };
    """, RESEARCH, {"/domains": DOMAINS, "/jobs": {"status": 200, "body": []},
                    "/ledger": {"status": 200, "body": {"entries": [], "counts": {"total": 4}}}})
    assert out["value"]["log"] == [] and out["value"]["text"].startswith("No research jobs on this server yet.")


def test_opening_another_job_destroys_the_card_it_replaces():
    out = run(f"""
      const s = R.renderResearch(main);
      await sleep(100);
      s.open('j1');
      await sleep(100);
      const first = alive();
      s.open('j2');
      await sleep(100);
      const second = {{ alive: alive(), hosts: hosts().length }};
      s.open('nope');                              // not listed: a message replaces the card
      await sleep(100);
      return {{ first, second, alive: alive(), hosts: hosts(), log }};
    """, RESEARCH, {"/domains": DOMAINS,
                    "/jobs": {"status": 200, "body": [job("running"), dict(job("running"), id="j2")]},
                    "/jobs/j1": {"status": 200, "body": job("running")},
                    "/jobs/j2": {"status": 200, "body": dict(job("running"), id="j2")}}, advance_ms=400)
    v = out["value"]
    assert v["first"] == ["research-loop"]
    assert v["second"] == {"alive": ["research-loop"], "hosts": 1}
    assert v["alive"] == [] and v["hosts"] == []
    assert v["log"].count("research-loop load loop=true") == 2 and v["log"].count("research-loop destroy") == 2


# ---------------------------------------------------------------- the balance across a whole session
def test_mounts_and_destroys_balance_across_submit_error_job_and_refresh():
    out = run("""
      const ask = main.appendChild(document.createElement('div'));
      A.renderAsk(ask);
      const form = ask.querySelector('form');
      delay('/ask', 1500);
      ask.querySelector('textarea').value = 'Q1';
      form.requestSubmit();                         // a submit that answers
      await sleep(2000);
      ask.querySelector('textarea').value = 'Q2';
      form.requestSubmit();                         // and one that fails (the answer above is kept)
      await sleep(2000);
      const research = main.appendChild(document.createElement('div'));
      const s = R.renderResearch(research);
      await sleep(100);
      s.open('j1');                                 // a job: queued, running, done
      await sleep(6000);
      s.refresh();                                  // a screen refresh
      await sleep(200);
      const v = s.open('j2');                       // another job replaces the finished one's card
      await sleep(200);
      return { log, alive: alive(), hosts: hosts() };
    """, {"A": "js/ask.js", "R": "js/research.js"},
        {"POST /ask": [answer(), {"status": 500, "body": {"detail": "staged failure"}}],
         "/domains": DOMAINS,
         "/jobs": {"status": 200, "body": [job("done"), dict(job("done"), id="j2")]},
         "/jobs/j1": [{"status": 200, "body": job("queued")}, {"status": 200, "body": job("running")},
                      {"status": 200, "body": job("done", finished=1767225600, result=result(1))}],
         "/jobs/j2": {"status": 200, "body": dict(job("done", finished=1767225600, result=result(0)), id="j2")}})
    v = out["value"]
    loads = [x.split()[0] for x in v["log"] if " load " in x]
    destroys = [x.split()[0] for x in v["log"] if x.endswith(" destroy")]
    assert {"scan-rows", "ask-grounding", "research-loop", "outcome-promoted", "outcome-refuted"} <= set(loads)
    # Everything still loaded is the glyphs of the card on screen (job j2), nothing else.
    assert v["alive"] == ["outcome-promoted", "outcome-refuted"]
    assert sorted(loads) == sorted(destroys + v["alive"])
    assert len(v["hosts"]) == 2                      # j2's two non-zero outcome cells, one host each


# ---------------------------------------------------------------- the frames the code names
def test_end_frames_are_the_last_frame_of_each_file():
    ends = run_case("js/results.js", "END_FRAMES")["value"]
    for slug, frame in ends.items():
        data = json.loads((WEB / "anim" / f"{slug}.json").read_text(encoding="utf-8"))
        assert frame == data["op"] - data["ip"] - 1 == data["meta"]["static_frame"], slug
        assert data["meta"]["loop"] is False, slug
    assert set(ends) == {"outcome-promoted", "outcome-unsupported", "outcome-refuted", "empty-ledger"}


def test_every_mount_names_a_shipped_animation():
    used = set()
    for path in (WEB / "js").glob("*.js"):
        used |= set(re.findall(r"'((?:scan-rows|ask-grounding|research-loop|outcome-[a-z]+|empty-ledger))'",
                               path.read_text(encoding="utf-8")))
    assert used == set(SLUGS)
