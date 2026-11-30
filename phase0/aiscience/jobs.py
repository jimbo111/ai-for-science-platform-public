"""Background jobs for the web API, with optional on-disk job records.

A `JobRegistry` records each submitted function as a `Job` with a status
(`queued | running | cancelling | cancelled | done | error | interrupted`), timestamps,
parameters, the latest progress report, and either the result (a JSON-encodable dict) or
the error message. Each kind of job has one worker thread, started on the first submission
of that kind, that takes jobs from a FIFO queue: jobs of one kind run one at a time, in
submission order, while later ones wait in `queued`. `submit(..., max_pending=N)` refuses
with `QueueFull` when N jobs of that kind are queued, running or cancelling; the check and
the insert happen under one lock.

The submitted function is called with its `Job` (`fn(job)`). It may read `job.cancel` (a
`threading.Event`, never serialised) to stop early and call `job.set_progress(d)` to report
where it stands; the registry stores a JSON-safe copy of `d` under its lock and returns it in
`to_dict()["progress"]`. `JobRegistry.cancel(id)` stops a job: a queued one becomes
`cancelled` at once and never runs; for a running one it sets `job.cancel` and the status
becomes `cancelling`, and when the function returns the job ends `cancelled` with whatever
result it returned (or `error` if it raised). The registry cannot interrupt a function that
does not check the flag; such a job runs to its end and is then marked `cancelled`.

The serialisation is per process only: it does not protect against a second server
worker or a CLI run on the same data directory. At most `max_finished` finished jobs are
kept; the oldest are dropped first.

Without a store (`JobRegistry()`, the default) nothing is persisted: the job table, each
finished job's result dict and each errored job's message live in the server process and
are lost on restart. With a store (`JobRegistry(data_dir / STORE_NAME)`) every state
change and every progress report appends one JSON line (the job record, progress included,
without its result body) to that file and flushes it. A new registry on the same file
replays it: the last record per id, the newest `max_finished` of them; a torn or
unreadable line is skipped. Jobs that were queued, running or cancelling when the old
process stopped come back as `interrupted` with `INTERRUPTED_MESSAGE` and their last
progress report; finished jobs keep their status and error message, but a result is never
restored (a `done` job, or a `cancelled` one that had started, from an earlier process has
`result` None and `result_lost` True). The file is rewritten as one line per kept job
after a replay and whenever more than ten lines per `max_finished` have been appended
since the last rewrite, so it stays bounded. A store that cannot be written is logged and
never fails a job. The research program itself persists its ledger and knowledge graph on
disk, so the rounds an interrupted run finished are not lost.
"""
from __future__ import annotations

import dataclasses
import json
import logging
import math
import queue
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

log = logging.getLogger(__name__)

MAX_FINISHED = 200
STORE_NAME = "jobs.jsonl"          # the store's file name inside the data directory
UNFINISHED = ("queued", "running", "cancelling")
# Statuses a replayed record cannot still be in: the process that ran the job is gone.
INTERRUPTED_ON_REPLAY = ("queued", "running", "cancelling")
# Statuses whose to_dict(full=True) carries `result` (None for a job cancelled while queued).
WITH_RESULT = ("done", "cancelled")
INTERRUPTED_MESSAGE = ("The server stopped during this run. Rounds finished before the stop are "
                       "saved in the ledger (see Knowledge); start the run again to continue.")
# Fields written to the store: every Job field except the result body, the in-process
# result_lost flag, the cancel event and the registry back-reference.
_RECORD_FIELDS = ("id", "kind", "params", "status", "created", "started", "finished", "error",
                  "progress")


class QueueFull(Exception):
    """`submit` refused a job: `max_pending` jobs of that kind are queued, running or
    cancelling."""


def _json_safe(v: Any) -> Any:
    """`v` as plain JSON data: dict keys as strings, tuples as lists, non-finite floats as None
    and anything else JSON cannot hold as its str()."""
    if v is None or isinstance(v, (bool, int, str)):
        return v
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, dict):
        return {str(k): _json_safe(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_json_safe(x) for x in v]
    return str(v)


@dataclass
class Job:
    id: str
    kind: str
    params: dict
    status: str = "queued"
    created: float = field(default_factory=time.time)
    started: float | None = None
    finished: float | None = None
    result: dict | None = None
    error: str | None = None
    result_lost: bool = False      # a finished job replayed from an earlier process's store
    progress: dict | None = None   # the latest set_progress report (JSON-safe), or None
    # Set by JobRegistry.cancel; the running function may poll it. Snapshots share the event.
    cancel: threading.Event = field(default_factory=threading.Event, repr=False, compare=False)
    # The registry that runs this job (None for a bare Job): set_progress takes its lock.
    registry: JobRegistry | None = field(default=None, repr=False, compare=False)

    def set_progress(self, progress: dict) -> None:
        """Record where the running job stands (a dict; stored as a JSON-safe copy). Under a
        registry, the update happens under its lock on the registry's own record of this job
        (so a snapshot's set_progress updates the live job too) and is appended to its store;
        a report for a job that is no longer running or cancelling is ignored."""
        if not isinstance(progress, dict):
            raise TypeError(f"progress must be a dict, got {type(progress).__name__}")
        clean = _json_safe(progress)
        if self.registry is None:
            self.progress = clean
        else:
            self.registry._set_progress(self.id, clean)

    def to_dict(self, *, full: bool = False) -> dict:
        d = {"id": self.id, "kind": self.kind, "status": self.status, "created": self.created,
             "started": self.started, "finished": self.finished, "params": self.params,
             "result_lost": self.result_lost, "progress": self.progress,
             # the safety screen stopped the run before anything was tested (the UI shows 'blocked')
             "blocked": isinstance(self.result, dict) and self.result.get("stopped_reason") == "safety"}
        if full:
            if self.status in WITH_RESULT:
                d["result"] = None if self.result_lost else self.result
            elif self.status in ("error", "interrupted"):
                d["error"] = self.error
        return d

    def record(self) -> dict:
        """The store line for this job: its state without the result body."""
        return {k: getattr(self, k) for k in _RECORD_FIELDS}


class JobRegistry:
    def __init__(self, store: Path | str | None = None, *, max_finished: int = MAX_FINISHED):
        self._jobs: dict[str, Job] = {}               # insertion order = submission order
        self._lock = threading.Lock()                 # guards the job table, job fields, workers, store
        self._queues: dict[str, queue.Queue] = {}
        self._workers: dict[str, threading.Thread] = {}
        self._max_finished = max_finished
        self._store = Path(store) if store is not None else None
        self._appended = 0                            # lines appended since the last compaction
        if self._store is not None:
            try:
                self._store.parent.mkdir(parents=True, exist_ok=True)
            except OSError as e:
                log.warning("could not create the job store's directory %s (%s)", self._store.parent, e)
            with self._lock:
                self._replay_locked()

    # ---- submission ----
    def submit(self, kind: str, fn: Callable[[Job], dict], params: dict, *,
               max_pending: int | None = None) -> str:
        """Queue `fn` to run on the `kind` worker as `fn(job)`; returns the job id. Raises
        QueueFull when `max_pending` jobs of `kind` are already queued, running or cancelling."""
        job = Job(id=uuid.uuid4().hex[:12], kind=kind, params=params, registry=self)
        with self._lock:
            if max_pending is not None and self._pending_locked(kind) >= max_pending:
                raise QueueFull(f"{max_pending} {kind} jobs already queued, running or cancelling")
            self._jobs[job.id] = job
            self._save_locked(job)
            q = self._queues.setdefault(kind, queue.Queue())
            q.put((job, fn))
            self._ensure_worker_locked(kind)
            self._prune_locked()
        return job.id

    def _ensure_worker_locked(self, kind: str) -> None:
        w = self._workers.get(kind)
        if w is None or not w.is_alive():
            w = threading.Thread(target=self._work, args=(kind, self._queues[kind]), daemon=True,
                                 name=f"jobs-{kind}")
            self._workers[kind] = w
            w.start()

    # ---- the worker ----
    def _work(self, kind: str, q: queue.Queue) -> None:
        while True:
            job, fn = q.get()
            try:
                self._run(job, fn)
            except BaseException:
                # _run re-raises only SystemExit / KeyboardInterrupt (after recording the job).
                # This worker ends; hand any waiting jobs to a fresh one, if the interpreter
                # still allows new threads.
                with self._lock:
                    if self._workers.get(kind) is threading.current_thread():
                        del self._workers[kind]
                    if not q.empty():
                        try:
                            self._ensure_worker_locked(kind)
                        except RuntimeError:          # interpreter shutting down
                            pass
                raise

    def _run(self, job: Job, fn: Callable[[Job], dict]) -> None:
        with self._lock:
            if job.status != "queued":                # cancelled while it waited: never runs
                return
            job.started = time.time()
            job.status = "running"
            self._save_locked(job)
        result, error, fatal = None, None, None
        try:
            result = fn(job)
            # The API serves the result as JSON (no NaN/Infinity); a result it cannot encode
            # becomes the job's error here instead of a 500 on every later poll.
            try:
                json.dumps(result, allow_nan=False)
            except (TypeError, ValueError) as e:
                result, error = None, f"result is not JSON-encodable ({type(e).__name__}: {e})"
        except BaseException as e:  # noqa: BLE001 - the job surface reports any failure as text
            error = f"{type(e).__name__}: {e}"
            if isinstance(e, (SystemExit, KeyboardInterrupt)):
                fatal = e
            elif not isinstance(e, Exception):
                log.warning("job %s raised %s", job.id, error)
        with self._lock:
            if error is None:
                job.result = result
            else:
                job.error = error
            job.finished = time.time()
            # A cancel requested while it ran ends 'cancelled', keeping the result it returned.
            if error is not None:
                job.status = "error"
            else:
                job.status = "cancelled" if job.cancel.is_set() else "done"
            self._save_locked(job)
            self._prune_locked()
        if fatal is not None:
            raise fatal

    # ---- cancellation and progress ----
    def cancel(self, job_id: str) -> bool:
        """Ask a job to stop. A queued job becomes 'cancelled' at once (finished now; its
        function never runs). A running job gets its `cancel` event set and the status
        'cancelling'; it ends 'cancelled' when its function returns. Returns True when this
        call cancelled the job or it is still cancelling (asking twice is harmless), False when
        it had already finished (done, error, cancelled or interrupted). Raises KeyError for an
        unknown id."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise KeyError(job_id)
            if job.status == "queued":
                job.cancel.set()
                job.status = "cancelled"
                job.finished = time.time()
                self._save_locked(job)
                self._prune_locked()
                return True
            if job.status == "running":
                job.cancel.set()
                job.status = "cancelling"
                self._save_locked(job)
                return True
            return job.status == "cancelling"

    def _set_progress(self, job_id: str, progress: dict) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.status not in ("running", "cancelling"):
                return
            job.progress = progress
            self._save_locked(job)

    # ---- reads (snapshots built under the lock) ----
    def get(self, job_id: str) -> Job | None:
        with self._lock:
            j = self._jobs.get(job_id)
            return dataclasses.replace(j) if j is not None else None

    def pending(self, kind: str) -> int:
        """Jobs of `kind` not yet finished (queued + running + cancelling)."""
        with self._lock:
            return self._pending_locked(kind)

    def list(self) -> list[Job]:
        """Every kept job, newest first."""
        with self._lock:
            jobs = [dataclasses.replace(j) for j in self._jobs.values()]
        return sorted(jobs, key=lambda j: j.created, reverse=True)

    # ---- helpers (caller holds self._lock) ----
    def _pending_locked(self, kind: str) -> int:
        return sum(1 for j in self._jobs.values()
                   if j.kind == kind and j.status in UNFINISHED)

    def _prune_locked(self) -> None:
        finished = [jid for jid, j in self._jobs.items() if j.status not in UNFINISHED]
        for jid in finished[:max(0, len(finished) - self._max_finished)]:
            del self._jobs[jid]

    # ---- the store (caller holds self._lock) ----
    def _save_locked(self, job: Job) -> None:
        """Append `job`'s record to the store and flush it. A store that cannot be written
        is logged and never fails the job."""
        if self._store is None:
            return
        try:
            line = json.dumps(job.record(), default=str, allow_nan=False)
        except (TypeError, ValueError) as e:
            log.warning("job %s: record not written to %s (%s)", job.id, self._store, e)
            return
        try:
            with self._store.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
                f.flush()
        except OSError as e:
            log.warning("job %s: could not append to %s (%s)", job.id, self._store, e)
            return
        self._appended += 1
        # A job writes three lines plus one per progress report; rewrite the file from the
        # kept jobs once it holds far more lines than the history bound, so it does not grow
        # for ever.
        if self._appended > 10 * max(self._max_finished, 1):
            self._compact_locked()

    def _compact_locked(self) -> None:
        """Rewrite the store as one record per kept job (via a temporary file and an atomic
        replace). Also drops a torn last line left by a crash."""
        tmp = self._store.with_name(self._store.name + ".tmp")
        try:
            with tmp.open("w", encoding="utf-8") as f:
                for j in self._jobs.values():
                    try:
                        f.write(json.dumps(j.record(), default=str, allow_nan=False) + "\n")
                    except (TypeError, ValueError):
                        continue
                f.flush()
            tmp.replace(self._store)
            self._appended = 0
        except OSError as e:
            log.warning("could not rewrite the job store %s (%s)", self._store, e)

    def _replay_locked(self) -> None:
        """Load the store written by an earlier process (see the module docstring)."""
        last: dict[str, dict] = {}
        try:
            with self._store.open(encoding="utf-8", errors="replace") as f:
                lines = f.readlines()
        except FileNotFoundError:
            lines = []
        except OSError as e:
            log.warning("could not read the job store %s (%s); starting empty", self._store, e)
            lines = []
        skipped = 0
        for line in lines:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                skipped += 1                          # a torn last line, or garbage
                continue
            if not (isinstance(rec, dict) and isinstance(rec.get("id"), str)
                    and isinstance(rec.get("kind"), str) and isinstance(rec.get("status"), str)):
                skipped += 1
                continue
            last.pop(rec["id"], None)                 # keep the latest position as well
            last[rec["id"]] = rec
        if skipped:
            log.warning("job store %s: skipped %d unreadable line(s)", self._store, skipped)
        jobs = []
        for rec in last.values():
            job = self._job_from_record(rec)
            if job is not None:
                jobs.append(job)
        jobs.sort(key=lambda j: j.created)
        for job in jobs[max(0, len(jobs) - self._max_finished):]:
            self._jobs[job.id] = job
        if lines:
            self._compact_locked()                    # interrupted states on disk, file bounded

    @staticmethod
    def _job_from_record(rec: dict) -> Job | None:
        def num(v):
            return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None

        created = num(rec.get("created"))
        if created is None:
            return None
        params = rec.get("params")
        error = rec.get("error")
        progress = rec.get("progress")
        job = Job(id=rec["id"], kind=rec["kind"], params=params if isinstance(params, dict) else {},
                  status=rec["status"], created=created, started=num(rec.get("started")),
                  finished=num(rec.get("finished")),
                  error=error if isinstance(error, str) else None,
                  progress=_json_safe(progress) if isinstance(progress, dict) else None)
        if job.status in INTERRUPTED_ON_REPLAY:
            job.status = "interrupted"
            job.error = INTERRUPTED_MESSAGE
        elif job.status == "done" or (job.status == "cancelled" and job.started is not None):
            job.result_lost = True                    # it returned a result this process lacks
        return job
