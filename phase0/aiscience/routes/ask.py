"""POST /ask: a grounded, cited answer. Also defines the request-text type (`Text`) that the
hypothesize route shares.

Besides the answer and its trust signals, the response says who wrote the answer (`writer`:
'extractive-stub' when no language model is connected and the sentences are quoted from the
passages, else the model name), what the relevance number measures (`relevance_method`:
'word-overlap' under the stub, else 'model') and whether that number is low enough to read as
possibly off-topic (`relevance_weak`, a display caution only: the retrieval floor is separate).
Each source carries the passage it was retrieved for (`passage`, at most PASSAGE_MAX
characters), its paper's `title` and `year`, and whether the answer cites it (`cited`). The
wording rules live in aiscience/surface.py, shared with the CLI."""
from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter
from pydantic import AfterValidator, BaseModel, Field

from ..knowledge.citations import _cite_nums
from ..surface import relevance_method, weak_relevance, writer_label

router = APIRouter()

PASSAGE_MAX = 800        # characters of the retrieved chunk returned per source


def _not_blank(v: str) -> str:
    if not v.strip():
        raise ValueError("must not be blank")
    return v


Text = Annotated[str, Field(min_length=1, max_length=4000), AfterValidator(_not_blank)]


class AskReq(BaseModel):
    question: Text
    k: int = Field(default=6, ge=1, le=50)


@router.post("/ask")
def ask(req: AskReq) -> dict:
    from .. import api
    cop = api._cop()
    a = cop.ask(req.question, k=req.k)
    llm = getattr(cop, "llm", None)
    method = relevance_method(llm)
    # The same parser the verifier uses ([P1], [P1-P3], [P1, P3], (P2)), so a source cited through
    # a range or a group is not listed as "not cited".
    cited = set(_cite_nums(a.text, len(a.hits)))
    return {
        "question": a.question, "answer": a.text,
        # who wrote the answer: 'extractive-stub' (sentences quoted from the passages, so a
        # grounding of 1.0 is automatic) or the configured model's name. A real model whose
        # completion failed falls back to the extractive text without changing this label;
        # `degraded` is set then.
        "writer": writer_label(llm),
        # `grounding` measures whether each sentence matches its cited passage, not whether the
        # answer is correct. `confidence` is kept as an alias for older clients.
        "grounding": a.grounding, "confidence": a.confidence,
        # number of checkable claims: 0 means the system declined to answer (a refusal), which
        # a grounding of 0 alone cannot tell apart from "every claim failed"
        "claims": len(a.claims),
        "unverified": a.unverified,
        # the same trust signals the CLI prints: whether the answer ran degraded (and the first
        # error behind it), whether relevance could be verified, whether it is only marginally
        # on-topic, and which verifier and reranker ran
        "degraded": a.degraded, "degraded_reason": a.degraded_reason,
        "relevance_unverified": a.relevance_unverified,
        "relevance_marginal": a.relevance_marginal, "top_relevance": a.top_relevance,
        # what top_relevance (and each source's relevance) measures, and whether it is below the
        # display caution (surface.WEAK_RELEVANCE); neither changes which passages are kept
        "relevance_method": method,
        "relevance_weak": weak_relevance(a.top_relevance, method),
        "verifier": a.verifier,   # which claim verifier ran (stub/llm/nli)
        "verifier_failures": a.verifier_failures,   # claims not checked because the verifier failed
        "reranker": a.reranker, "reranker_failed": a.reranker_failed,
        "sources": [{"marker": f"P{i+1}", "citation": h.citation, "relevance": h.relevance,
                     "url": h.paper.url, "cited": (i + 1) in cited,
                     "title": h.paper.title, "year": h.paper.year,
                     "passage": (h.chunk.text or "")[:PASSAGE_MAX]}
                    for i, h in enumerate(a.hits)],
    }
