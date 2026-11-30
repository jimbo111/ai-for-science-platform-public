"""About the running service: GET /log, the recent run-log activity.

GET /log?n=20 (1..200) returns up to n events from the last n lines of
`<data_dir>/runlog.jsonl` (blank or torn lines among them are skipped), oldest first (the order
RunLog.tail reads them; [] when there is no log yet), as [{ts, event, summary}]: `ts` is the
event's epoch seconds (None when the record has no finite numeric ts), `event` its type ('' when
not a string) and `summary` the one-line text aiscience.surface.summarise_event builds. No payload
goes out beyond that summary; an ask event's summary does include the first 80 characters of the
question, which the run log already stores.

The data dir is the one the running Copilot uses when it has been built; otherwise it is read
from the settings (config.load), so reading the log never starts the index build. A configuration
error is a JSON 500 naming the setting, as elsewhere.
"""
from __future__ import annotations

import math
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query

from ..governance.provenance import RunLog
from ..surface import summarise_event

router = APIRouter()

LOG_MAX = 200


def _data_dir():
    from .. import api
    cop = api._copilot
    if cop is not None:
        return cop.settings.data_dir
    from ..config import load
    try:
        return load().data_dir
    except ValueError as e:
        raise HTTPException(500, f"configuration error: {e}") from e


def _row(event) -> dict:
    if not isinstance(event, dict):
        return {"ts": None, "event": "", "summary": summarise_event(event)}
    ts = event.get("ts")
    kind = event.get("event")
    ok_ts = isinstance(ts, (int, float)) and not isinstance(ts, bool) and math.isfinite(ts)
    return {"ts": ts if ok_ts else None,
            "event": kind if isinstance(kind, str) else "",
            "summary": summarise_event(event)}


@router.get("/log")
def run_log(n: int = Query(default=20, ge=1, le=LOG_MAX)) -> list[dict]:
    data_dir = Path(_data_dir())
    if not (data_dir / "runlog.jsonl").exists():     # RunLog() would create the data dir
        return []
    return [_row(e) for e in RunLog(data_dir).tail(n)]
