"""JobRegistry: one FIFO worker per kind, an atomic queue cap, consistent job state,
failures of every kind recorded, and a bounded history."""
from __future__ import annotations

import threading
import time

import pytest

from aiscience.jobs import JobRegistry, QueueFull


def _wait_idle(reg: JobRegistry, kind: str = "k", timeout: float = 5.0) -> None:
    t0 = time.time()
    while reg.pending(kind) and time.time() - t0 < timeout:
        time.sleep(0.005)
    assert reg.pending(kind) == 0, "jobs did not finish"


class _Abort(BaseException):
    """A BaseException that is not an Exception (like a cancellation signal)."""


def test_base_exception_marks_the_job_error_and_frees_its_slot():
    reg = JobRegistry()

    def boom(_job):
        raise _Abort("cancelled")

    jid = reg.submit("k", boom, {})
    _wait_idle(reg)
    j = reg.get(jid)
    assert j.status == "error" and j.finished is not None and "_Abort" in j.error
    assert reg.pending("k") == 0
    # the worker survived: a later job of the same kind still runs
    jid2 = reg.submit("k", lambda _job: {"ok": 1}, {})
    _wait_idle(reg)
    assert reg.get(jid2).status == "done"


def test_unencodable_result_becomes_an_error():
    reg = JobRegistry()
    a = reg.submit("k", lambda _job: {"x": object()}, {})
    b = reg.submit("k", lambda _job: {"x": float("nan")}, {})
    _wait_idle(reg)
    for jid in (a, b):
        j = reg.get(jid)
        assert j.status == "error" and "JSON" in j.error and j.result is None
        assert j.to_dict(full=True)["error"] == j.error


def test_queue_cap_is_atomic():
    reg = JobRegistry()
    gate = threading.Event()
    barrier = threading.Barrier(40)
    accepted, refused = [], []

    def submitter():
        barrier.wait()
        try:
            accepted.append(reg.submit("k", lambda _job: gate.wait(5) and {}, {}, max_pending=10))
        except QueueFull:
            refused.append(1)

    threads = [threading.Thread(target=submitter) for _ in range(40)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(5)
    assert len(accepted) == 10 and len(refused) == 30
    gate.set()
    _wait_idle(reg)


def test_jobs_run_in_submission_order():
    reg = JobRegistry()
    gate = threading.Event()
    order = []

    def job(i):
        def run(_job):
            gate.wait(5)
            order.append(i)
            return {"i": i}
        return run

    for i in range(30):
        reg.submit("k", job(i), {"i": i})
    gate.set()
    _wait_idle(reg)
    assert order == list(range(30))


def test_done_is_never_seen_without_finished():
    reg = JobRegistry()
    ids = [reg.submit("k", lambda _job: {}, {}) for _ in range(200)]
    seen_bad = []
    t0 = time.time()
    while reg.pending("k") and time.time() - t0 < 5:
        for j in reg.list():
            if j.status in ("done", "error") and j.finished is None:
                seen_bad.append(j.id)
            if j.status != "queued" and j.started is None:
                seen_bad.append(j.id)
    assert seen_bad == []
    assert all(reg.get(i).status == "done" for i in ids)


def test_history_is_bounded():
    reg = JobRegistry()
    for i in range(250):
        reg.submit("k", lambda _job: {}, {"i": i})
    _wait_idle(reg)
    jobs = reg.list()
    assert len(jobs) == 200
    # the oldest were dropped; the newest are kept, newest first
    assert jobs[0].params == {"i": 249} and jobs[-1].params == {"i": 50}


def test_unfinished_jobs_are_never_pruned():
    reg = JobRegistry(max_finished=2)
    gate = threading.Event()
    done = [reg.submit("k", lambda _job: {}, {}) for _ in range(3)]
    _wait_idle(reg)
    waiting = [reg.submit("k", lambda _job: gate.wait(5) and {}, {}) for _ in range(3)]
    assert all(reg.get(j) is not None for j in waiting)
    assert sum(reg.get(j) is not None for j in done) == 2
    gate.set()
    _wait_idle(reg)


def test_reads_are_snapshots():
    reg = JobRegistry()
    jid = reg.submit("k", lambda _job: {"n": 1}, {"a": 1})
    _wait_idle(reg)
    j = reg.get(jid)
    j.status = "queued"
    assert reg.get(jid).status == "done"


def test_kinds_have_separate_workers():
    reg = JobRegistry()
    gate = threading.Event()
    reg.submit("slow", lambda _job: gate.wait(5) and {}, {})
    fast = reg.submit("fast", lambda _job: {"ok": 1}, {})
    _wait_idle(reg, "fast")
    assert reg.get(fast).status == "done" and reg.pending("slow") == 1
    gate.set()
    _wait_idle(reg, "slow")


@pytest.mark.parametrize("exc", [SystemExit, KeyboardInterrupt])
def test_fatal_exception_is_recorded_and_waiting_jobs_still_run(exc):
    reg = JobRegistry()
    gate = threading.Event()
    errors = []
    old = threading.excepthook
    threading.excepthook = lambda args: errors.append(args.exc_type)
    try:
        def fatal(_job):
            gate.wait(5)
            raise exc()

        a = reg.submit("k", fatal, {})
        b = reg.submit("k", lambda _job: {"ok": 1}, {})
        gate.set()
        _wait_idle(reg)
    finally:
        threading.excepthook = old
    assert reg.get(a).status == "error" and reg.get(b).status == "done"


# ---- job records that survive a restart ----

import json  # noqa: E402

from aiscience.jobs import INTERRUPTED_MESSAGE, STORE_NAME  # noqa: E402


def _records(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_finished_job_is_listed_after_a_restart_without_its_result(tmp_path):
    store = tmp_path / STORE_NAME
    reg = JobRegistry(store)
    ok = reg.submit("k", lambda _job: {"secret_result_body": 42}, {"goal": "g"})
    bad = reg.submit("k", lambda _job: 1 / 0, {"goal": "h"})
    _wait_idle(reg)
    assert reg.get(ok).to_dict(full=True)["result"] == {"secret_result_body": 42}
    assert reg.get(ok).to_dict()["result_lost"] is False

    reg2 = JobRegistry(store)
    jobs = {j.id: j for j in reg2.list()}
    assert set(jobs) == {ok, bad}
    d = jobs[ok].to_dict(full=True)
    assert d["status"] == "done" and d["result"] is None and d["result_lost"] is True
    assert d["params"] == {"goal": "g"} and d["finished"] is not None
    e = jobs[bad].to_dict(full=True)
    assert e["status"] == "error" and "ZeroDivisionError" in e["error"]
    assert e["result_lost"] is False
    assert reg2.pending("k") == 0


def test_store_never_holds_the_result_body(tmp_path):
    store = tmp_path / STORE_NAME
    reg = JobRegistry(store)
    reg.submit("k", lambda _job: {"secret_result_body": 42}, {"goal": "g"})
    _wait_idle(reg)
    text = store.read_text()
    assert "secret_result_body" not in text
    recs = _records(store)
    # one line per state change: queued, running, done
    assert [r["status"] for r in recs] == ["queued", "running", "done"]
    assert all("result" not in r for r in recs)


def test_a_job_left_running_comes_back_interrupted(tmp_path):
    store = tmp_path / STORE_NAME
    reg = JobRegistry(store)
    gate = threading.Event()
    running = reg.submit("k", lambda _job: gate.wait(5) and {}, {"goal": "a"})
    queued = reg.submit("k", lambda _job: {}, {"goal": "b"})
    t0 = time.time()
    while reg.get(running).status != "running" and time.time() - t0 < 5:
        time.sleep(0.005)
    # the "restart": a second registry reads the store while the first one is mid-run
    reg2 = JobRegistry(store)
    for jid in (running, queued):
        d = reg2.get(jid).to_dict(full=True)
        assert d["status"] == "interrupted" and d["error"] == INTERRUPTED_MESSAGE
    assert reg2.pending("k") == 0
    # and the interrupted state is what the store now says
    assert {r["id"]: r["status"] for r in _records(store)} == {running: "interrupted",
                                                                queued: "interrupted"}
    gate.set()
    _wait_idle(reg)


def test_replay_keeps_the_newest_200(tmp_path):
    store = tmp_path / STORE_NAME
    reg = JobRegistry(store)
    for i in range(250):
        reg.submit("k", lambda _job: {}, {"i": i})
    _wait_idle(reg)
    reg2 = JobRegistry(store)
    jobs = reg2.list()
    assert len(jobs) == 200
    assert jobs[0].params == {"i": 249} and jobs[-1].params == {"i": 50}
    assert len(_records(store)) == 200                  # compacted on load


def test_replay_tolerates_a_torn_last_line(tmp_path):
    store = tmp_path / STORE_NAME
    reg = JobRegistry(store)
    jid = reg.submit("k", lambda _job: {}, {"goal": "g"})
    _wait_idle(reg)
    with store.open("a") as f:
        f.write('{"id": "torn", "kind": "k", "sta')        # crash mid-write
    reg2 = JobRegistry(store)
    assert [j.id for j in reg2.list()] == [jid]
    # new records start on a fresh line, so the next replay reads them all
    jid2 = reg2.submit("k", lambda _job: {}, {})
    _wait_idle(reg2)
    assert {j.id for j in JobRegistry(store).list()} == {jid, jid2}


def test_new_jobs_after_a_restart_keep_running(tmp_path):
    store = tmp_path / STORE_NAME
    reg = JobRegistry(store)
    old = reg.submit("k", lambda _job: {}, {})
    _wait_idle(reg)
    reg2 = JobRegistry(store)
    new = reg2.submit("k", lambda _job: {"n": 1}, {})
    _wait_idle(reg2)
    assert reg2.get(new).to_dict(full=True)["result"] == {"n": 1}
    assert [j.id for j in reg2.list()] == [new, old]


def test_no_store_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    reg = JobRegistry()
    reg.submit("k", lambda _job: {}, {})
    _wait_idle(reg)
    assert list(tmp_path.iterdir()) == []


def test_store_directory_is_created(tmp_path):
    store = tmp_path / "data" / STORE_NAME
    reg = JobRegistry(store)
    reg.submit("k", lambda _job: {}, {})
    _wait_idle(reg)
    assert len(_records(store)) == 3


def test_unwritable_store_does_not_fail_the_job(tmp_path):
    (tmp_path / "a-file").write_text("x")
    store = tmp_path / "a-file" / STORE_NAME            # its "directory" is a file
    reg = JobRegistry(store)
    jid = reg.submit("k", lambda _job: {"ok": 1}, {})
    _wait_idle(reg)
    assert reg.get(jid).status == "done"


def test_store_is_bounded_within_one_process(tmp_path):
    store = tmp_path / STORE_NAME
    reg = JobRegistry(store, max_finished=5)
    for i in range(40):                                # 120 lines > 10 * 5
        reg.submit("k", lambda _job: {}, {"i": i})
    _wait_idle(reg)
    assert len(_records(store)) <= 10 * 5 + 1
    assert len(JobRegistry(store, max_finished=5).list()) == 5
