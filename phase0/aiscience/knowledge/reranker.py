"""Cross-encoder reranker — architecture 03 §1 ("Rerank | BGE-reranker-v2-m3 cross-encoder → top 15-20").

Phase 0 shipped WITHOUT this stage: the RCS relevance score doubled as the reranker. This module is
the opt-in seam for a dedicated cross-encoder that jointly attends to (query, passage), via
`AISCI_RERANK=cross-encoder` (mirrors the `AISCI_VERIFY=nli` seam: lazy, optional
`sentence-transformers` dep, graceful fallback when unavailable).

It has not been shown to help. Measured on the 67,713-paper corpus with the bge-small embedder
(eval/results/retrieval-matrix-67713-bgesmall-{minilm,base,v2m3}.json), all three cross-encoders
(MiniLM, bge-base, bge-reranker-v2-m3) lowered probe top-1 at the fused stage: exact hit@1 10 of 15
without a reranker against 7, 6 and 5 with one; CONCEPT hit@1 14 against 10, 7 and 9. In the shipped
pipeline the stub RCS re-sort then discards most of its effect.

Keyless, the default is a **NO-OP pass-through**. A lexical keyless reranker (IDF-weighted query
coverage, etc.) was also benchmarked *net-negative* on the CONCEPT metric — it trades hard-query
hit@5 for a hit@1 bump — so none is shipped.

When the requested cross-encoder cannot be built, `build_reranker` returns a `NoOpReranker`
(name 'none') whose `load_error` says why ('<ExceptionName>: <message>'), so the effective config
line and /health can report it; Settings are never mutated. A cross-encoder that fails during a
query is reported by the retriever on the Answer (`reranker_failed`, `degraded`).
"""
from __future__ import annotations

import sys
from typing import Protocol


class Reranker(Protocol):
    name: str

    def rerank(self, query: str, passages: list[str]) -> list[float]:
        """A relevance score per passage (higher = more relevant). Same length as `passages`."""
        ...


class NoOpReranker:
    """Keyless default: identity. Returns all-equal scores so a stable sort preserves the
    upstream fused order — a guaranteed no behavior change vs. the pre-seam pipeline.

    `load_error` is '' when no reranker was requested, else why the requested one could not be
    built ('<ExceptionName>: <message>', at most 300 characters)."""
    name = "none"

    def __init__(self, load_error: str = ""):
        self.load_error = load_error

    def rerank(self, query: str, passages: list[str]) -> list[float]:
        return [0.0] * len(passages)


class CrossEncoderReranker:
    """Real cross-encoder (BGE-reranker-v2-m3 class) via sentence-transformers. Lazy + optional dep,
    exactly like NLIVerifier. `predict` returns a relevance logit per (query, passage) pair."""
    name = "cross-encoder"

    def __init__(self, model: str = "BAAI/bge-reranker-v2-m3"):
        from sentence_transformers import CrossEncoder   # lazy (optional dep)
        self._m = CrossEncoder(model)

    def rerank(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        scores = self._m.predict([(query, p) for p in passages])
        return [float(s) for s in scores]


def build_reranker(settings) -> Reranker:
    """Select the reranker from AISCI_RERANK ('cross-encoder' or its aliases 'ce'/'bge'; anything
    else, including 'none', gives the no-op — Settings validation rejects unknown values first).

    A requested cross-encoder that cannot be built (missing sentence-transformers dep, an
    un-downloadable model) degrades to a `NoOpReranker` carrying `load_error`, with one stderr
    line, instead of breaking retrieval. `settings` is read, never modified."""
    mode = getattr(settings, "rerank", "none")
    if mode in ("cross-encoder", "ce", "bge"):
        try:
            return CrossEncoderReranker(getattr(settings, "rerank_model", "BAAI/bge-reranker-v2-m3"))
        except Exception as e:   # noqa: BLE001 - optional dep / model download can fail; degrade
            print(f"⚠ AISCI_RERANK={mode} but the cross-encoder is unavailable ({type(e).__name__}) — "
                  "falling back to no-op rerank (keyless order unchanged).", file=sys.stderr)
            return NoOpReranker(load_error=f"{type(e).__name__}: {e}"[:300])
    return NoOpReranker()
