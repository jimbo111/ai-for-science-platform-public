"""Human reviews of promoted claims: an append-only `<data_dir>/reviews.jsonl`.

A promoted ledger entry passed the statistics (stream-level BH and a held-out replication); a
review is the separate human decision about it. Each review is one JSON line

    {"entry_id": "...", "decision": "approved" | "rejected", "note": "...", "reviewer": "...",
     "ts": <epoch seconds>}

appended to `reviews.jsonl` in the data directory. A second review of the same entry is a new
line; `latest()` returns the last line per entry, and every earlier line stays in the file.

This file is kept apart from `ledger.json` on purpose: recording a review never reads-modifies-
writes the ledger, so it cannot race a research program that is saving it, and it never changes
a p-value, a status or any other part of the statistical record. Nothing here checks who the
reviewer is: `reviewer` is free text (optional), so a review is only as trustworthy as access to
whatever records it (the API without AISCI_API_TOKEN is open to anyone who can reach its port).

Whether an entry may be reviewed (it exists and is 'promoted') is the caller's check, against the
ledger it reads; `awaiting_review()` lists the promoted entries that have no review yet.

Standard library only (no fastapi, no retrieval stack), so the API and the CLI can both use it.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Iterable

log = logging.getLogger(__name__)

REVIEWS_FILE = "reviews.jsonl"
DECISIONS = ("approved", "rejected")
NOTE_MAX = 2000          # characters, after stripping surrounding whitespace
REVIEWER_MAX = 80        # characters, after collapsing whitespace

_write_lock = threading.Lock()


class ReviewError(ValueError):
    """A review that cannot be recorded: an unknown decision, a note or reviewer name that is too
    long or not text, or an empty entry id. The message names the field."""


def reviews_path(data_dir: str | Path) -> Path:
    return Path(data_dir) / REVIEWS_FILE


def _clean(entry_id, decision, note, reviewer) -> tuple[str, str, str, str]:
    """Validate and normalise one review's fields; ReviewError names the first bad one. The
    decision must be exactly 'approved' or 'rejected' (no case folding: a typo is an error, not
    a different decision). The note keeps its line breaks; the reviewer name is one line."""
    if not isinstance(entry_id, str) or not entry_id.strip():
        raise ReviewError("entry_id must be a non-empty string")
    if decision not in DECISIONS:
        raise ReviewError(f"decision must be one of {list(DECISIONS)} (got {decision!r})")
    note = "" if note is None else note
    reviewer = "" if reviewer is None else reviewer
    if not isinstance(note, str):
        raise ReviewError("note must be text")
    if not isinstance(reviewer, str):
        raise ReviewError("reviewer must be text")
    note = note.strip()
    reviewer = " ".join(reviewer.split())
    if len(note) > NOTE_MAX:
        raise ReviewError(f"note is {len(note)} characters; at most {NOTE_MAX} are allowed")
    if len(reviewer) > REVIEWER_MAX:
        raise ReviewError(f"reviewer is {len(reviewer)} characters; at most {REVIEWER_MAX} are allowed")
    return entry_id, decision, note, reviewer


def add(data_dir: str | Path, entry_id: str, decision: str, *, note: str = "", reviewer: str = "",
        ts: float | None = None) -> dict:
    """Append one review to `<data_dir>/reviews.jsonl` (created, with the directory, when
    absent) and return the record written. Raises ReviewError for a bad field; nothing is
    written then. It does not look at the ledger: check that `entry_id` is a promoted entry
    first."""
    entry_id, decision, note, reviewer = _clean(entry_id, decision, note, reviewer)
    record = {"entry_id": entry_id, "decision": decision, "note": note, "reviewer": reviewer,
              "ts": float(ts) if ts is not None else time.time()}
    data = (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8")
    path = reviews_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    # O_APPEND puts the line at the end of the file even with writers in other processes; one
    # write() call per line, and the lock keeps this process's threads from interleaving.
    with _write_lock:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        try:
            view = memoryview(data)
            while view:
                n = os.write(fd, view)
                view = view[n:]
        finally:
            os.close(fd)
    return record


def _valid(rec) -> bool:
    if not isinstance(rec, dict):
        return False
    ts = rec.get("ts")
    if isinstance(ts, bool) or not isinstance(ts, (int, float)):
        return False
    try:
        _clean(rec.get("entry_id"), rec.get("decision"), rec.get("note"), rec.get("reviewer"))
    except ReviewError:
        return False
    return True


def records(data_dir: str | Path) -> list[dict]:
    """Every review in `<data_dir>/reviews.jsonl`, in file (recording) order; [] when the file
    does not exist. A line that is not JSON or not a valid review (a torn write, a hand edit) is
    skipped with a warning, so one bad line does not hide the rest."""
    path = reviews_path(data_dir)
    if not path.exists():
        return []
    out: list[dict] = []
    skipped = 0
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                skipped += 1
                continue
            if not _valid(rec):
                skipped += 1
                continue
            out.append({"entry_id": rec["entry_id"], "decision": rec["decision"],
                        "note": rec.get("note") or "", "reviewer": rec.get("reviewer") or "",
                        "ts": rec["ts"]})
    if skipped:
        log.warning("%s: skipped %d line(s) that are not valid reviews", path, skipped)
    return out


def latest(data_dir: str | Path) -> dict[str, dict]:
    """{entry_id: the last review recorded for it} (the last line in the file wins)."""
    return {r["entry_id"]: r for r in records(data_dir)}


def awaiting_review(entries: Iterable, latest_reviews: dict) -> list:
    """The promoted entries (objects with `id` and `status`, e.g. LedgerEntry) that have no
    review in `latest_reviews`, in the order given."""
    return [e for e in entries
            if getattr(e, "status", None) == "promoted" and getattr(e, "id", None) not in latest_reviews]
