"""JobRegistry cancellation and progress reports, with the job store: the submitted function
receives its Job, a queued job can be cancelled before it runs, a running one sees job.cancel and
ends 'cancelled', progress is stored under the lock and persisted, and a record left 'cancelling'
replays as 'interrupted'."""
from __future__ import annotations

import json
import threading
import time

import pytest

from aiscience.jobs import INTERRUPTED_MESSAGE, STORE_NAME, Job, JobRegistry


def _wait_status(reg: JobRegistry, jid: str, statuses, timeout: float = 5.0) -> Job:
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = reg.get(jid)
        if j is not None and j.status in statuses:
            return j
        time.sleep(0.005)
    raise AssertionError(f"job {jid} never reached {statuses}; is {reg.get(jid).status}")


def _records(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _stoppable(started: threading.Event, result=None):
    """A job function that loops until its cancel flag is set, then returns `result`."""
    def fn(job):
        started.set()
        assert job.cancel.wait(5), "never cancelled"
        return result if result is not None else {"stopped": True}
    return fn


def test_the_function_receives_its_job():
    reg = JobRegistry()
    seen = []
    jid = reg.submit("k", lambda job: seen.append(job) or {"id": job.id}, {"a": 1})
    j = _wait_status(reg, jid, ("done",))
    assert seen[0].id == jid and seen[0].params == {"a": 1}
    assert j.to_dict(full=True)["result"] == {"id": jid}


def test_cancel_a_queued_job_never_runs_it():
    reg = JobRegistry()
    gate = threading.Event()
    ran = []
    first = reg.submit("k", lambda job: gate.wait(5) and {}, {})
    second = reg.submit("k", lambda job: ran.append(1) or {}, {})
    _wait_status(reg, first, ("running",))
    assert reg.pending("k") == 2
    assert reg.cancel(second) is True
    j = reg.get(second)
    assert j.status == "cancelled" and j.finished is not None and j.started is None
    assert j.cancel.is_set()
    assert reg.pending("k") == 1                       # its slot is free at once
    gate.set()
    _wait_status(reg, first, ("done",))
    time.sleep(0.05)
    assert ran == [] and reg.get(second).status == "cancelled"
    d = reg.get(second).to_dict(full=True)
    assert d["result"] is None and d["result_lost"] is False and "error" not in d


def test_cancel_a_running_job_that_checks_its_flag():
    reg = JobRegistry()
    started = threading.Event()
    jid = reg.submit("k", _stoppable(started, {"rounds_run": 1}), {})
    assert started.wait(5)
    assert reg.cancel(jid) is True
    assert reg.get(jid).status == "cancelling"
    assert reg.cancel(jid) in (True, False)            # asking twice never raises
    j = _wait_status(reg, jid, ("cancelled",))
    assert j.finished is not None and j.started is not None
    # what it returned is kept: the run's results so far
    assert j.to_dict(full=True)["result"] == {"rounds_run": 1}
    assert reg.pending("k") == 0


def test_cancelling_counts_as_pending_and_against_the_cap():
    from aiscience.jobs import QueueFull
    reg = JobRegistry()
    started, hold = threading.Event(), threading.Event()

    def fn(job):
        started.set()
        job.cancel.wait(5)
        hold.wait(5)                                   # still stopping
        return {}

    jid = reg.submit("k", fn, {}, max_pending=1)
    assert started.wait(5)
    reg.cancel(jid)
    assert reg.get(jid).status == "cancelling" and reg.pending("k") == 1
    with pytest.raises(QueueFull):
        reg.submit("k", lambda job: {}, {}, max_pending=1)
    hold.set()
    _wait_status(reg, jid, ("cancelled",))
    assert reg.pending("k") == 0


def test_cancel_a_finished_or_unknown_job():
    reg = JobRegistry()
    done = reg.submit("k", lambda job: {}, {})
    bad = reg.submit("k", lambda job: 1 / 0, {})
    _wait_status(reg, bad, ("error",))
    assert reg.cancel(done) is False and reg.get(done).status == "done"
    assert reg.cancel(bad) is False and reg.get(bad).status == "error"
    with pytest.raises(KeyError):
        reg.cancel("nope")
    # a job cancelled while queued is finished: a second cancel is refused
    gate = threading.Event()
    blocker = reg.submit("k", lambda job: gate.wait(5) and {}, {})
    waiting = reg.submit("k", lambda job: {}, {})
    _wait_status(reg, blocker, ("running",))
    assert reg.cancel(waiting) is True and reg.cancel(waiting) is False
    gate.set()
    _wait_status(reg, blocker, ("done",))


def test_a_cancelled_job_that_raises_is_an_error():
    reg = JobRegistry()
    started = threading.Event()

    def fn(job):
        started.set()
        job.cancel.wait(5)
        raise RuntimeError("oracle down while stopping")

    jid = reg.submit("k", fn, {})
    assert started.wait(5)
    reg.cancel(jid)
    j = _wait_status(reg, jid, ("error",))
    assert "oracle down" in j.error and j.to_dict(full=True)["error"] == j.error


def test_progress_is_reported_while_running_and_kept_after():
    reg = JobRegistry()
    gate, reported = threading.Event(), threading.Event()

    def fn(job):
        job.set_progress({"phase": "testing", "round": 1, "rounds": 3})
        reported.set()
        gate.wait(5)
        job.set_progress({"phase": "round done", "round": 1, "rounds": 3, "evaluations": 40,
                          "seconds": float("inf"), "extra": (1, 2), "obj": object()})
        return {}

    jid = reg.submit("k", fn, {})
    assert reg.get(jid).to_dict()["progress"] is None
    assert reported.wait(5)
    assert reg.get(jid).to_dict()["progress"] == {"phase": "testing", "round": 1, "rounds": 3}
    gate.set()
    j = _wait_status(reg, jid, ("done",))
    p = j.to_dict(full=True)["progress"]
    assert p["phase"] == "round done" and p["evaluations"] == 40
    # stored JSON-safe: the API serves it with allow_nan=False
    assert p["seconds"] is None and p["extra"] == [1, 2] and isinstance(p["obj"], str)
    json.dumps(j.to_dict(full=True), allow_nan=False)
    # listed jobs carry it too
    assert reg.list()[0].to_dict()["progress"]["phase"] == "round done"


def test_progress_after_the_job_finished_is_ignored_and_bad_reports_raise():
    reg = JobRegistry()
    keep = []
    jid = reg.submit("k", lambda job: keep.append(job) or {}, {})
    _wait_status(reg, jid, ("done",))
    keep[0].set_progress({"phase": "late"})
    assert reg.get(jid).progress is None
    with pytest.raises(TypeError):
        keep[0].set_progress(["not", "a", "dict"])


def test_a_snapshot_reports_progress_on_the_live_job():
    reg = JobRegistry()
    gate = threading.Event()
    jid = reg.submit("k", lambda job: gate.wait(5) and {}, {})
    snap = _wait_status(reg, jid, ("running",))
    snap.set_progress({"round": 2})
    assert reg.get(jid).progress == {"round": 2}
    # and the snapshot shares the live job's cancel flag
    reg.cancel(jid)
    assert snap.cancel.is_set()
    gate.set()
    _wait_status(reg, jid, ("cancelled",))


def test_a_bare_job_keeps_its_own_progress():
    j = Job(id="x", kind="k", params={})
    j.set_progress({"round": 1, "nan": float("nan")})
    assert j.to_dict()["progress"] == {"round": 1, "nan": None}


# ---- the store ----

def test_progress_and_cancel_states_are_written_to_the_store(tmp_path):
    store = tmp_path / STORE_NAME
    reg = JobRegistry(store)
    started = threading.Event()

    def fn(job):
        job.set_progress({"phase": "testing", "round": 1, "rounds": 2})
        started.set()
        job.cancel.wait(5)
        return {"secret_result_body": 1}

    jid = reg.submit("k", fn, {"goal": "g"})
    assert started.wait(5)
    reg.cancel(jid)
    _wait_status(reg, jid, ("cancelled",))
    recs = _records(store)
    assert [r["status"] for r in recs] == ["queued", "running", "running", "cancelling", "cancelled"]
    assert recs[2]["progress"] == {"phase": "testing", "round": 1, "rounds": 2}
    assert recs[-1]["progress"] == {"phase": "testing", "round": 1, "rounds": 2}
    assert "secret_result_body" not in store.read_text()
    assert all("cancel" not in r and "registry" not in r for r in recs)

    # replayed: a cancelled run that had started lost its result; its progress survives
    d = JobRegistry(store).get(jid).to_dict(full=True)
    assert d["status"] == "cancelled" and d["result"] is None and d["result_lost"] is True
    assert d["progress"]["round"] == 1


def test_a_job_cancelled_while_queued_replays_without_a_lost_result(tmp_path):
    store = tmp_path / STORE_NAME
    reg = JobRegistry(store)
    gate = threading.Event()
    blocker = reg.submit("k", lambda job: gate.wait(5) and {}, {})
    waiting = reg.submit("k", lambda job: {}, {})
    _wait_status(reg, blocker, ("running",))
    reg.cancel(waiting)
    gate.set()
    _wait_status(reg, blocker, ("done",))
    d = JobRegistry(store).get(waiting).to_dict(full=True)
    assert d["status"] == "cancelled" and d["result"] is None and d["result_lost"] is False


def test_a_record_left_cancelling_comes_back_interrupted(tmp_path):
    store = tmp_path / STORE_NAME
    reg = JobRegistry(store)
    started = threading.Event()
    hold = threading.Event()

    def fn(job):
        job.set_progress({"phase": "round done", "round": 2, "rounds": 5})
        started.set()
        hold.wait(5)                                   # ignores the flag until released
        return {}

    jid = reg.submit("k", fn, {"goal": "g"})
    assert started.wait(5)
    reg.cancel(jid)
    assert reg.get(jid).status == "cancelling"
    # the "restart": a second registry reads the store while the first is still stopping
    reg2 = JobRegistry(store)
    d = reg2.get(jid).to_dict(full=True)
    assert d["status"] == "interrupted" and d["error"] == INTERRUPTED_MESSAGE
    assert d["progress"] == {"phase": "round done", "round": 2, "rounds": 5}
    assert reg2.pending("k") == 0
    assert reg2.cancel(jid) is False
    hold.set()
    _wait_status(reg, jid, ("cancelled",))
