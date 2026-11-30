"""Shared reporting helpers for the retrieval evals: counts with 95% Wilson intervals, and the
rank-1 tie under the retriever's final sort.

The evals run 15 probes and 16 domain questions, so one query moves a rate by 6-7 points and a
bare percentage hides that. `count` prints 'k/n (xx%) [lo-hi]'. Under the stub models the paper
at rank 1 is often decided by a tie-break; `rank1_tie` returns the hits that share hits[0]'s
final sort key, so a script can print the range hit@1 could take over the orders of those ties.
"""
from __future__ import annotations

import math

_Z95 = 1.959963984540054        # two-sided 95% normal quantile


def wilson(k: int, n: int, z: float = _Z95) -> tuple[float, float]:
    """Wilson score interval (lo, hi) for k successes in n trials; (0.0, 1.0) when n is 0."""
    if n <= 0:
        return 0.0, 1.0
    if not 0 <= k <= n:
        raise ValueError(f"need 0 <= k <= n, got k={k} n={n}")
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    centre = (p + z2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def count(k: int, n: int) -> str:
    """'k/n (xx%) [lo-hi]' with the 95% Wilson interval; 'k/0 (n/a)' for an empty set."""
    if n <= 0:
        return f"{k}/0 (n/a)"
    lo, hi = wilson(k, n)
    return f"{k}/{n} ({k / n:.0%}) [{lo:.2f}-{hi:.2f}]"


def final_key(store, query: str, hit, llm=None) -> tuple:
    """The part of `Retriever._retrieve`'s final sort key that decides rank 1 before the fused
    score: (selection relevance rounded to 0.1, rerank, IDF coverage of title + shown passage).

    The selection relevance is the score of the chunk that won the paper's slot. For a promoted
    hit that is its title chunk, not the shown passage, so with `llm` given it is re-scored
    (`llm.score_relevance(query, title text)`, deterministic under the stub). Without `llm`, or
    for a paper with no title chunk, the shown passage's relevance stands in. A promoted hit's
    `rerank` is the shown passage's, not the title's (both 0.0 with no reranker configured). A
    missing relevance counts as 0.0, although the retriever keeps such a hit in its fused slot."""
    rel = hit.relevance
    if llm is not None and getattr(hit, "promoted", False):
        title = next((c for c in store.chunks_of(hit.paper.id) if c.section == "title"), None)
        if title is not None:
            rel = llm.score_relevance(query, title.text)
    return (round(rel or 0.0, 1), hit.rerank,
            store.query_idf_coverage(query, hit.paper.title + " " + hit.chunk.text))


def tie_llm(llm):
    """`llm` when it is the stub, else None: the stub re-scores a promoted title for free and
    deterministically, while a real LLM would cost one extra model call per promoted hit (and its
    score need not reproduce the retriever's), so the shown passage's relevance stands in and the
    tie range is approximate."""
    return llm if getattr(llm, "name", None) == "stub" else None


def rank1_tie(store, query: str, hits: list, llm=None) -> list:
    """The hits whose `final_key` equals hits[0]'s, in their returned order (hits[0] first);
    [] for no hits. Only the returned hits are compared: candidates that lost per-paper dedup
    or fell outside k_final are not."""
    if not hits:
        return []
    lead = final_key(store, query, hits[0], llm)
    return [h for h in hits if final_key(store, query, h, llm) == lead]


def hit1_range(tied: list, is_hit) -> tuple[int, int]:
    """(lowest, highest) hit@1 (0 or 1) over the orders of a rank-1 tie: 1 at worst only when
    every tied hit is a hit, 1 at best when any is."""
    flags = [bool(is_hit(h)) for h in tied]
    return int(bool(flags) and all(flags)), int(any(flags))
