"""Human review of promoted claims: POST /ledger/{entry_id}/review records one, GET /reviews lists
the latest review per entry and how many promoted entries still await one.

Reviews live in `<data_dir>/reviews.jsonl` (aiscience/reviews.py), never in ledger.json: a review
records a human decision and does not change the statistics. /ledger is unchanged; the UI joins
GET /reviews to the ledger entries by id."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from .. import reviews as _reviews

# The api module's logger, like the knowledge routes.
log = logging.getLogger("aiscience.api")

router = APIRouter()


class ReviewReq(BaseModel):
    # An unknown field (e.g. a misspelt 'reviewer') is a 422, not silently dropped.
    model_config = ConfigDict(extra="forbid")
    decision: Literal["approved", "rejected"]
    note: str = Field(default="", max_length=_reviews.NOTE_MAX)
    reviewer: str = Field(default="", max_length=_reviews.REVIEWER_MAX)


def _ledger(data_dir: Path):
    """The ledger in `data_dir` (empty when the file does not exist); a 500 when it is unreadable."""
    from ..reasoning.ledger import HypothesisLedger
    path = data_dir / "ledger.json"
    try:
        return HypothesisLedger.load(path) if path.exists() else HypothesisLedger()
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        log.warning("ledger.json unreadable: %s: %s", type(e).__name__, e)
        raise HTTPException(500, f"ledger.json is unreadable or malformed ({type(e).__name__}); "
                                 "it will not recover by retrying") from None


def _latest(data_dir: Path) -> dict:
    try:
        return _reviews.latest(data_dir)
    except OSError as e:
        log.warning("reviews.jsonl unreadable: %s: %s", type(e).__name__, e)
        raise HTTPException(500, f"reviews.jsonl is unreadable ({type(e).__name__}); "
                                 "see the server log") from None


@router.post("/ledger/{entry_id}/review", status_code=201)
def review(entry_id: str, req: ReviewReq) -> dict:
    # Record a human review of a promoted ledger entry: 201 with the record; 404 for an id the
    # ledger does not hold, 409 for an entry that is not 'promoted', 422 for a bad body. Appends to
    # reviews.jsonl and a 'review' event to the run log; ledger.json is not written. (A comment,
    # not a docstring: a docstring would change /openapi.json.)
    from .. import api
    cop = api._cop()
    data_dir = Path(cop.settings.data_dir)
    entry = _ledger(data_dir).entries.get(entry_id)
    if entry is None:
        raise HTTPException(404, f"no ledger entry {entry_id!r}")
    if entry.status != "promoted":
        raise HTTPException(409, f"ledger entry {entry_id!r} is {entry.status!r}; "
                                 "only promoted entries are reviewed")
    try:
        record = _reviews.add(data_dir, entry_id, req.decision, note=req.note, reviewer=req.reviewer)
    except _reviews.ReviewError as e:
        raise HTTPException(422, str(e)) from None
    run_log = getattr(cop, "log", None)
    if run_log is not None:
        run_log.record("review", {"entry_id": record["entry_id"], "decision": record["decision"],
                                  "reviewer": record["reviewer"], "note": record["note"]})
    return record


@router.get("/reviews")
def reviews() -> dict:
    # {"latest": {entry_id: the last review recorded for it}, "awaiting_review": the number of
    # promoted ledger entries with no review}.
    from .. import api
    data_dir = Path(api._cop().settings.data_dir)
    latest = _latest(data_dir)
    led = _ledger(data_dir)
    return {"latest": latest,
            "awaiting_review": len(_reviews.awaiting_review(led.entries.values(), latest))}
