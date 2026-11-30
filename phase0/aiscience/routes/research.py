"""The research screen: GET /domains, POST /research (a queued research-program job),
GET /jobs, GET /jobs/{id} (status, progress, and the result or error once finished) and
POST /jobs/{id}/cancel."""
from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, HTTPException
from pydantic import AfterValidator, BaseModel, Field

from ..jobs import QueueFull
from ._payload_runs import _domain_registry, _program_result_dict, domains_payload
from .ask import _not_blank

router = APIRouter()


class ResearchReq(BaseModel):
    goal: Annotated[str, Field(min_length=1), AfterValidator(_not_blank)]
    rounds: int = Field(default=3, ge=1, le=20)
    domains: list[str] | None = None
    budget_evaluations: int = Field(default=2000, ge=1, le=200_000)
    budget_seconds: float = Field(default=600.0, gt=0, le=7200)
    q: float = Field(default=0.1, gt=0, lt=1)
    literature: bool = False          # explicit: omitted means no literature proposals (as in the CLI)


@router.get("/domains")
def domains() -> list:
    from .. import api
    return domains_payload(api._cop())


@router.post("/research", status_code=202)
def research(req: ResearchReq) -> dict:
    # Queue a research-program run: 202 {"job_id"}. The job runs on the research worker thread,
    # one at a time in submission order; 429 once api.MAX_PENDING_RESEARCH jobs are queued,
    # running or cancelling. The run stops between oracle batches once POST /jobs/{id}/cancel
    # sets the job's cancel flag, and reports each step of a round as the job's progress.
    # (A comment, not a docstring: a docstring would change /openapi.json.)
    from .. import api
    cop = api._cop()
    if req.domains is not None:
        known = list(_domain_registry(cop))
        unknown = [d for d in req.domains if d not in known]
        if not req.domains:
            raise HTTPException(400, f"no domains selected; available: {known}")
        if unknown:
            raise HTTPException(400, f"unknown domain(s) {unknown}; available: {known}")
    params = req.model_dump()

    def run(job) -> dict:
        res = cop.research(req.goal, rounds=req.rounds, domains=req.domains,
                           budget_evaluations=req.budget_evaluations,
                           budget_seconds=req.budget_seconds, q=req.q, literature=req.literature,
                           should_stop=job.cancel.is_set, on_progress=job.set_progress)
        return _program_result_dict(res)

    limit = api.MAX_PENDING_RESEARCH
    try:
        return {"job_id": api.jobs_registry().submit("research", run, params, max_pending=limit)}
    except QueueFull:
        raise HTTPException(429, f"{limit} research runs are already queued or running. Wait for one to "
                                 "finish, or stop one, then start this run.") from None


@router.get("/jobs")
def jobs() -> list:
    from .. import api
    return [j.to_dict() for j in api.jobs_registry().list()]


@router.get("/jobs/{job_id}")
def job(job_id: str) -> dict:
    from .. import api
    j = api.jobs_registry().get(job_id)
    if j is None:
        raise HTTPException(404, f"no job {job_id!r}")
    return j.to_dict(full=True)


@router.post("/jobs/{job_id}/cancel", status_code=202)
def cancel_job(job_id: str) -> dict:
    """Stop a job: 202 {job_id, status}. A queued job is 'cancelled' at once and never runs; a
    running one becomes 'cancelling' and stops after its current oracle batch (results so far
    stay in the ledger), then ends 'cancelled'. 404 for an unknown id, 409 when the job has
    already finished."""
    from .. import api
    reg = api.jobs_registry()
    try:
        accepted = reg.cancel(job_id)
    except KeyError:
        raise HTTPException(404, f"no job {job_id!r}") from None
    j = reg.get(job_id)
    status = j.status if j is not None else "cancelled"     # pruned at once: it was finished
    if not accepted:
        raise HTTPException(409, f"job {job_id!r} has already finished ({status})")
    return {"job_id": job_id, "status": status}
