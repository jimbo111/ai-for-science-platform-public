"""Research jobs over HTTP: POST /jobs/{id}/cancel and `progress` on GET /jobs/{id}
while a run goes. The research route hands the program the job's cancel flag and
progress setter; a fake Copilot checks the wiring, and a real one (stub models) checks that the
program stops between oracle batches and reports each round."""
from __future__ import annotations

import threading
import time

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from aiscience import api  # noqa: E402
from aiscience.jobs import JobRegistry  # noqa: E402
from aiscience.platform.program import ProgramResult  # noqa: E402

FINISHED = ("done", "error", "cancelled", "interrupted")


class FakeCop:
    """Just enough Copilot for POST /research: research() reports progress each 'round' and
    stops when should_stop() is true, like ResearchProgram.run."""

    def __init__(self):
        self.calls = []
        self.started = threading.Event()
        self.reported = threading.Event()
        self.go_on = threading.Event()          # a round waits on this (or on the cancel flag)

    def research(self, goal, *, rounds=3, should_stop=None, on_progress=None, **kw):
        self.calls.append((goal, rounds, kw))
        self.started.set()
        done = 0
        for i in range(1, rounds + 1):
            if should_stop():
                return self._result(goal, done, "cancelled")
            on_progress({"phase": "testing", "round": i, "rounds": rounds})
            self.reported.set()
            t0 = time.time()
            while not (self.go_on.is_set() or should_stop()) and time.time() - t0 < 5:
                time.sleep(0.005)
            done = i
            on_progress({"phase": "round done", "round": i, "rounds": rounds, "evaluations": 8 * i,
                         "budget_evaluations": 2000, "seconds": 0.1, "budget_seconds": 600.0,
                         "tested": 2 * i, "promoted": 0})
        return self._result(goal, done, "rounds")

    @staticmethod
    def _result(goal, rounds_run, why):
        return ProgramResult(goal=goal, rounds_run=rounds_run, promoted=[], tested=2 * rounds_run,
                             evaluations=8 * rounds_run, lessons="", stopped_reason=why,
                             summary={}, caveats=[], promoted_new=[], tested_new=2 * rounds_run)


@pytest.fixture
def client(monkeypatch):
    cop = FakeCop()
    monkeypatch.setattr(api, "_copilot", cop)
    monkeypatch.setattr(api, "_jobs", JobRegistry())
    c = TestClient(api.app)
    c.cop = cop
    yield c
    cop.go_on.set()                             # let any job still running finish
    deadline = time.time() + 10
    while time.time() < deadline and any(j.status not in FINISHED for j in api._jobs.list()):
        time.sleep(0.01)


def _wait(client, jid, statuses=FINISHED, timeout=10.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        body = client.get(f"/jobs/{jid}").json()
        if body["status"] in statuses:
            return body
        time.sleep(0.01)
    raise AssertionError(f"job {jid} never reached {statuses}: {body}")


def test_cancel_a_running_research_job(client):
    jid = client.post("/research", json={"goal": "g", "rounds": 5}).json()["job_id"]
    assert client.cop.reported.wait(5)
    running = client.get(f"/jobs/{jid}").json()
    assert running["status"] == "running"
    assert running["progress"] == {"phase": "testing", "round": 1, "rounds": 5}
    r = client.post(f"/jobs/{jid}/cancel")
    assert r.status_code == 202 and r.json() == {"job_id": jid, "status": "cancelling"}
    body = _wait(client, jid)
    assert body["status"] == "cancelled" and body["finished"] is not None
    # the program stopped at its next check and its results so far are the job's result
    assert body["result"]["stopped_reason"] == "cancelled" and body["result"]["rounds_run"] == 1
    assert body["progress"]["phase"] == "round done" and body["progress"]["round"] == 1
    # once finished, a second cancel is refused
    r = client.post(f"/jobs/{jid}/cancel")
    assert r.status_code == 409 and "already finished" in r.json()["detail"]


def test_cancel_a_queued_research_job_never_runs_it(client):
    a = client.post("/research", json={"goal": "a"}).json()["job_id"]
    b = client.post("/research", json={"goal": "b"}).json()["job_id"]
    assert client.cop.reported.wait(5)
    assert client.get(f"/jobs/{b}").json()["status"] == "queued"
    r = client.post(f"/jobs/{b}/cancel")
    assert r.status_code == 202 and r.json() == {"job_id": b, "status": "cancelled"}
    body = client.get(f"/jobs/{b}").json()
    assert body["status"] == "cancelled" and body["result"] is None and body["progress"] is None
    client.cop.go_on.set()
    assert _wait(client, a)["status"] == "done"
    time.sleep(0.05)
    assert [goal for goal, _, _ in client.cop.calls] == ["a"]
    # a cancelled job no longer holds a queue slot
    assert api._jobs.pending("research") == 0


def test_cancel_unknown_and_finished_jobs(client):
    assert client.post("/jobs/nope/cancel").status_code == 404
    client.cop.go_on.set()
    jid = client.post("/research", json={"goal": "g", "rounds": 2}).json()["job_id"]
    body = _wait(client, jid)
    assert body["status"] == "done"
    r = client.post(f"/jobs/{jid}/cancel")
    assert r.status_code == 409 and "(done)" in r.json()["detail"]
    assert client.get(f"/jobs/{jid}").json()["status"] == "done"


def test_progress_is_listed_and_ends_on_round_done(client):
    client.cop.go_on.set()
    jid = client.post("/research", json={"goal": "g", "rounds": 2}).json()["job_id"]
    body = _wait(client, jid)
    assert body["status"] == "done"
    assert body["progress"] == {"phase": "round done", "round": 2, "rounds": 2, "evaluations": 16,
                                "budget_evaluations": 2000, "seconds": 0.1,
                                "budget_seconds": 600.0, "tested": 4, "promoted": 0}
    listed = client.get("/jobs").json()
    assert listed[0]["id"] == jid and listed[0]["progress"]["phase"] == "round done"


def test_the_route_passes_this_jobs_flag_and_setter(client):
    client.cop.go_on.set()
    seen = {}

    def research(goal, **kw):
        seen.update(kw)
        return FakeCop._result(goal, 0, "rounds")

    client.cop.research = research
    jid = client.post("/research", json={"goal": "g"}).json()["job_id"]
    _wait(client, jid)
    live = api._jobs._jobs[jid]
    assert seen["should_stop"] == live.cancel.is_set
    assert seen["on_progress"] == live.set_progress
    assert {k: v for k, v in seen.items() if k not in ("should_stop", "on_progress")} == {
        "rounds": 3, "domains": None, "budget_evaluations": 2000, "budget_seconds": 600.0,
        "q": 0.1, "literature": False}


# ---- a real research program (stub models, the conftest corpus) ----

def _real_job(real_api, timeout=120.0, **body):
    jid = real_api.post("/research", json={"goal": "improve catalyst yield",
                                           "domains": ["chemistry"], **body}).json()["job_id"]
    return jid, lambda statuses=FINISHED: _wait(real_api, jid, statuses, timeout)


def test_a_real_run_reports_each_round(real_api):
    _, wait = _real_job(real_api, rounds=2, budget_evaluations=300)
    body = wait()
    assert body["status"] == "done", body
    p = body["progress"]
    assert p["phase"] == "round done" and p["rounds"] == 2
    assert p["round"] == body["result"]["rounds_run"]
    assert {"evaluations", "budget_evaluations", "seconds", "budget_seconds", "tested",
            "promoted"} <= set(p)


def test_a_real_run_stops_when_cancelled(real_api, monkeypatch):
    # Hold the program at its first progress report until the cancel is in, so the stop is
    # seen by the program's own check between oracle batches (not by a run that already ended).
    from aiscience.jobs import Job
    reported, cancelled = threading.Event(), threading.Event()
    real_set = Job.set_progress

    def held(self, progress):
        real_set(self, progress)
        if not reported.is_set():
            reported.set()
            assert cancelled.wait(10)

    monkeypatch.setattr(Job, "set_progress", held)
    jid, wait = _real_job(real_api, rounds=20, budget_evaluations=200_000)
    assert reported.wait(120)
    assert real_api.get(f"/jobs/{jid}").json()["progress"]["round"] == 1
    r = real_api.post(f"/jobs/{jid}/cancel")
    assert r.status_code == 202 and r.json()["status"] == "cancelling"
    cancelled.set()
    body = wait()
    assert body["status"] == "cancelled", body
    res = body["result"]
    assert res["stopped_reason"] == "cancelled" and res["rounds_run"] <= 1
    # the run saved its ledger before it stopped
    assert (real_api.data_dir / "ledger.json").is_file()
