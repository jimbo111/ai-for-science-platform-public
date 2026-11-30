"""Run log: one JSON line per recorded event (architecture 07 §4, 11 §C9-precursor).

The app, discovery loop, campaigns, research program and federated frontier call
`RunLog.record` for questions, hypothesis batches, discovery runs, gate decisions and
similar events. The log is `<data_dir>/runlog.jsonl`, a plain file created with mode
0644 (subject to the umask) that this class only ever appends to. Nothing else protects
it: there is no hash chain, signature or integrity check, so any process that can write
the file can edit or delete lines without detection. It is an audit trail for honest
operators, not a tamper-evidence layer. Immutable storage (e.g. object storage with an
object lock) is not implemented.

Each line is `json.dumps` of the payload plus the record's own `ts` and `event` keys,
which replace payload keys of the same name (so a `GateDecision`'s `ts` is overwritten
by the time of recording). Values json cannot encode are written as `str(value)`, and
non-finite floats are written as the bare tokens NaN / Infinity / -Infinity, which
Python's json reads back but strict JSON parsers reject.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any


class RunLog:
    def __init__(self, data_dir: str | Path):
        self.path = Path(data_dir) / "runlog.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, event: str, payload: dict[str, Any], *, ts: float | None = None) -> None:
        # payload FIRST, so the record's own "ts"/"event" win: a payload key of either name is
        # silently replaced (no error, no renamed copy)
        line = json.dumps(
            {**payload, "ts": ts if ts is not None else time.time(), "event": event},
            ensure_ascii=False, default=str,
        )
        # O_APPEND puts each write at the current end of the file, so writers in other threads or
        # processes do not overwrite each other's earlier lines. No lock is taken, so a line long
        # enough to be written in several write() calls can still interleave with another writer's.
        with os.fdopen(os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644), "a",
                       encoding="utf-8") as f:
            f.write(line + "\n")

    def tail(self, n: int = 20) -> list[dict]:
        if not self.path.exists() or n <= 0:                 # n<=0 means "nothing"; [-0:] dumped ALL
            return []
        import collections
        # deque(maxlen=n): O(n) memory, not O(file). errors="replace": a line torn inside a
        # multi-byte character decodes to U+FFFD, fails json.loads below and is skipped, instead
        # of a UnicodeDecodeError that failed GET /log and `cli log` for the whole file.
        with open(self.path, encoding="utf-8", errors="replace") as f:
            lines = list(collections.deque(f, maxlen=n))
        out: list[dict] = []
        for x in lines:
            if not x.strip():
                continue
            try:
                out.append(json.loads(x))
            except (json.JSONDecodeError, ValueError):
                continue                                   # skip a torn/corrupt line, keep the rest readable
        return out
