"""POST /hypothesize: grounded hypotheses for a research goal."""
from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel, Field

from ..surface import EXTRACTIVE_STUB, writer_label
from .ask import Text
from .library import find_paper, paper_lookup, paper_url, titles_only

router = APIRouter()


class HypReq(BaseModel):
    goal: Text
    n: int = Field(default=5, ge=1, le=50)


def _support_item(lookup: dict, key: str) -> dict:
    """{key, title, year, url} for a supporting cite key found in the corpus (url falls back to a
    doi.org / arxiv.org link, see `paper_url`); just {key} for a key the corpus does not hold."""
    p = find_paper(lookup, key)
    if p is None:
        return {"key": key}
    return {"key": key, "title": p.title, "year": p.year, "url": paper_url(p)}


def _hyp_llm(cop):
    gen = getattr(cop, "hypotheses", None)
    return getattr(gen, "llm", None) or getattr(cop, "llm", None)


def _lookup(cop) -> dict:
    # Titles and links are an enrichment of the supporting keys: a Copilot whose paper list cannot
    # be read (no corpus settings, the corpus file gone) still answers, with bare {key} items.
    try:
        return paper_lookup(cop)
    except (AttributeError, OSError, ValueError):
        return {}


@router.post("/hypothesize")
def hypothesize(req: HypReq) -> dict:
    from .. import api
    cop = api._cop()
    hyps = cop.hypothesize(req.goal, n=req.n)
    # Every hypothesis of one call carries the same `generator` (the path that produced them:
    # 'llm', 'extractive' for the stub LLM, 'extractive-fallback:<reason>' when the configured
    # LLM produced none of them); `degraded` is true for a fallback.
    generator = hyps[0].generator if hyps else ""
    # `writer`: who wrote the statements. The configured model's name only when the LLM path
    # produced them; 'extractive-stub' when they were built from retrieved passages (the stub
    # LLM or a fallback). With no hypotheses it names the configured LLM.
    llm_label = writer_label(_hyp_llm(cop))
    writer = llm_label if (generator == "llm" or not hyps) else EXTRACTIVE_STUB
    lookup = _lookup(cop) if hyps else {}
    # `empty_reason` when no hypothesis came back: 'titles_only' when no language model is
    # connected and the corpus has no abstracts (every passage is a title, which the extractive
    # path cannot build from, so no goal can succeed), else 'no_relevant_passages'; '' with
    # hypotheses.
    empty_reason = "" if hyps else ("titles_only" if writer == EXTRACTIVE_STUB and titles_only(cop)
                                    else "no_relevant_passages")
    return {"goal": req.goal, "requested": req.n, "generator": generator, "writer": writer,
            "degraded": generator.startswith("extractive-fallback"), "empty_reason": empty_reason,
            "hypotheses": [
                {"statement": h.statement, "score": round(h.score, 3), "novelty": h.novelty,
                 "feasibility": h.feasibility, "kind": h.kind,
                 "supporting": [_support_item(lookup, k) for k in h.supporting],
                 "rationale": h.rationale} for h in hyps]}
