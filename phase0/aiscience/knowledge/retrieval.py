"""Retriever: hybrid search (dense + BM25 via Reciprocal Rank Fusion) -> RCS
(LLM relevance score + contextual summary) -> grounded answer.

Mirrors the architecture's scientific-RAG pipeline (03 §1). An optional cross-encoder
reranker (`_apply_reranker`, opt-in through AISCI_RERANK; it keeps a RERANK_TOP=20 window)
runs on the fused candidates before RCS. The RCS relevance orders the candidates for
per-paper selection, and by default (AISCI_FINAL_SORT=relevance) the final order sorts on that
selection relevance with an IDF-coverage tiebreak; the opt-in AISCI_FINAL_SORT=blend sorts on a
convex blend of the fused (or reranker) score and the relevance instead (`_blend_scores`).
Answers cite [P#] mapped to specific passages, and every claim is verified (citations.py)
before it's trusted.
"""
from __future__ import annotations

import concurrent.futures as cf
import math
from dataclasses import dataclass

from .citations import verify_answer
from ..config import check_final_sort, env_final_sort, env_sort_alpha
from .store import InMemoryVectorStore
from ..models.gateway import LLM, split_sentences
from ..types import Answer, Hit

RCS_WORKERS = 8   # parallelize the per-candidate RCS LLM calls (big win for real LLMs)


# Below this RCS relevance (0-10 scale) the top hit is at best marginally relevant
# (e.g. a stray common-word overlap) -> we must NOT present a confident answer or
# emit filler hypotheses. With the lexical stub a single shared word scores ~1.7,
# so the floor sits above that; a real LLM/embedder scores relevance semantically.
RELEVANCE_FLOOR = 3.0


@dataclass
class RetrievalDiag:
    """Per-call diagnostics of `Retriever._retrieve`, returned (not stored on the retriever) so
    concurrent calls cannot overwrite each other's verdict.

    `rcs_failures` counts RCS relevance/summary calls that raised; `rerank_failed` is True when a
    real reranker raised or returned unusable scores (the fused order was kept); `reason` is the
    first RCS error ('<ExceptionName>: <message>', at most 300 characters), else the reranker's
    ('reranker: ...'), else ''."""
    rcs_failures: int = 0
    rerank_failed: bool = False
    reason: str = ""

    @property
    def failures(self) -> int:
        """Retrieval-stage failures as one count: the RCS failures plus 1 for a failed reranker."""
        return self.rcs_failures + int(self.rerank_failed)


def _err(e: BaseException, prefix: str = "") -> str:
    """'<prefix><ExceptionName>: <message>' cut to 300 characters (for `Answer.degraded_reason`)."""
    return f"{prefix}{type(e).__name__}: {e}"[:300]


def _first(*reasons: str) -> str:
    return next((r for r in reasons if r), "")


def _slot_sort(items: list, unscored, key) -> list:
    """Sort `items` descending on `key`, except that every item for which `unscored(item)` is
    true keeps its current index; the scored items fill the remaining slots in sorted order.

    Used for a partial RCS outage: a hit whose relevance call failed has no score to compare, so
    it stays where the fused (post-reranker) order put it instead of sorting as 0.0 below every
    scored hit. With no unscored items this is exactly `sorted(items, key=key, reverse=True)`
    (stable)."""
    ranked = iter(sorted((x for x in items if not unscored(x)), key=key, reverse=True))
    return [x if unscored(x) else next(ranked) for x in items]


def _minmax(values: list[float]) -> list[float]:
    """Min-max normalise to [0, 1] over the finite values. A non-finite value (a reranker score
    demoted to -inf) maps to 0.0; when every finite value is equal (or there is none) every
    value maps to 0.0, since the term then carries no ordering information."""
    finite = [v for v in values if math.isfinite(v)]
    if not finite:
        return [0.0] * len(values)
    lo, hi = min(finite), max(finite)
    if hi <= lo:
        return [0.0] * len(values)
    return [(v - lo) / (hi - lo) if math.isfinite(v) else 0.0 for v in values]


def _blend_scores(signal: list[float], relevance: list, alpha: float) -> list[float]:
    """Blend key for AISCI_FINAL_SORT=blend, one value per hit: alpha * min-max(signal) +
    (1 - alpha) * relevance / 10 (relevance clipped to 0-10). `signal` is the fused score, or the
    reranker score when a real reranker ran. A hit whose relevance is None (its RCS call failed)
    has no relevance term: its key is the normalised signal alone."""
    norm = _minmax(signal)
    out = []
    for n, rel in zip(norm, relevance):
        if rel is None:
            out.append(n)
        else:
            out.append(alpha * n + (1.0 - alpha) * min(1.0, max(0.0, rel / 10.0)))
    return out


def _n_grounded(ans: Answer) -> int:
    return sum(1 for c in ans.claims if c.supported)


def _rrf(rankings: list[list[int]], kconst: int = 60) -> dict[int, float]:
    """Reciprocal Rank Fusion over rows. Rank-based -> no score-scale mismatch."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, row in enumerate(ranking):
            fused[row] = fused.get(row, 0.0) + 1.0 / (kconst + rank + 1)
    return fused


class Retriever:
    # after a cross-encoder rerank, keep this many candidates for the (expensive) RCS stage —
    # architecture 03 §1 "cross-encoder -> top 15-20". No-op when no reranker is configured.
    RERANK_TOP = 20

    def __init__(self, store: InMemoryVectorStore, llm: LLM, verifier=None, reranker=None,
                 refine_rounds: int = 0, final_sort: str | None = None,
                 sort_alpha: float | None = None):
        """`final_sort` ('relevance' | 'blend') and `sort_alpha` ([0, 1]) choose the final order
        of an RCS retrieve (see `_retrieve`; rcs=False keeps the fused, post-reranker order).
        None takes AISCI_FINAL_SORT / AISCI_SORT_ALPHA from the environment (defaults 'relevance'
        and 0.5). Both are validated: a bad value raises ValueError."""
        self.final_sort, self.sort_alpha = check_final_sort(
            env_final_sort() if final_sort is None else final_sort,
            env_sort_alpha() if sort_alpha is None else sort_alpha)
        self.store = store
        self.llm = llm
        self.verifier = verifier        # claim-level fact-checker; None -> token-overlap stub
        self.reranker = reranker        # cross-encoder reranker; None/NoOp -> fused order unchanged
        self.refine_rounds = max(0, int(refine_rounds))   # OpenScholar self-feedback rounds (0 = off)
        # diagnostics for the last call: did the (networked) LLM degrade?
        self.last_rcs_failures = 0          # RCS calls that failed + 1 for a failed reranker
        self.last_synthesis_degraded = False  # generative compose fell back to extractive

    def retrieve(self, query: str, *, k_final: int = 6, k_first: int = 30,
                 rcs: bool = True) -> list[Hit]:
        """Public retrieve: returns at most k_final hits, one per paper. Only k_first dense and
        k_first sparse rows are searched (the candidate pool is max(3*k_final, k_first) of their
        fused union), so fewer than k_final come back when that pool holds fewer distinct papers.
        Per-call diagnostics are returned internally by `_retrieve`; `last_rcs_failures` (RCS
        failures plus 1 for a failed reranker) is set here as a best-effort convenience and is NOT
        concurrency-safe — read `Answer.degraded`."""
        hits, diag = self._retrieve(query, k_final=k_final, k_first=k_first, rcs=rcs)
        self.last_rcs_failures = diag.failures
        return hits

    def _retrieve(self, query: str, *, k_final: int = 6, k_first: int = 30,
                  rcs: bool = True) -> tuple[list[Hit], RetrievalDiag]:
        """Hybrid retrieve + RCS rerank. Returns (deduped hits, RetrievalDiag).
        Diagnostics are RETURNED (not stashed on self) so concurrent calls can't clobber
        each other's verdict."""
        if k_final <= 0:          # nothing can be returned: skip the search and every RCS call
            return [], RetrievalDiag()
        dense = self.store.dense_search(query, k_first)
        sparse = self.store.sparse_search(query, k_first)
        fused = _rrf([[r for r, _ in dense], [r for r, _ in sparse]])
        if not fused:
            return [], RetrievalDiag()
        dmap, smap = dict(dense), dict(sparse)
        candidates = sorted(fused, key=lambda r: -fused[r])[: max(k_final * 3, k_first)]

        hits: list[Hit] = []
        for row in candidates:
            chunk = self.store.chunk_at(row)
            paper = self.store.paper_of(chunk)
            hits.append(Hit(chunk=chunk, paper=paper, score=fused[row],
                            dense=dmap.get(row, 0.0), sparse=smap.get(row, 0.0)))
        # Cross-encoder rerank (architecture 03 §1): a real cross-encoder joint-attends over
        # (query, passage); measured, it lowered probe top-1 (see reranker.py). Runs BEFORE RCS.
        # NO-OP unless a real reranker is configured: keyless, every h.rerank stays 0.0 so the sort
        # keys below reproduce the exact pre-seam fused order (a lexical keyless reranker was
        # measured net-negative, so we ship none). A reranker failure keeps that order too, and is
        # reported in the diagnostics.
        rr_errors: list[str] = []
        rerank_failed = self._apply_reranker(query, hits, k_final, rr_errors)
        if not rcs:
            hits.sort(key=lambda h: (h.rerank, h.score), reverse=True)
            return self._dedup(hits, k_final), RetrievalDiag(
                rerank_failed=rerank_failed, reason=_first(*rr_errors))

        # Phase 1 — score_relevance on ALL candidates (needed to rerank), in parallel.
        # A per-passage failure leaves h.relevance None. Such a hit keeps its slot in the fused
        # (post-reranker) order and the scored hits are sorted around it (`_slot_sort`): with no
        # score it is neither promoted nor buried below scored, possibly irrelevant, hits.
        errors: list[str] = []
        rel_fail = self._rcs_map(
            hits, lambda h: setattr(h, "relevance", self.llm.score_relevance(query, h.chunk.text)),
            errors)
        hits = _slot_sort(hits, lambda h: h.relevance is None,
                          lambda h: (h.relevance, h.rerank, h.score))
        scored = {h.chunk.id: h for h in hits}
        # Dedup to the k_final survivors BEFORE the expensive summaries: a
        # contextual summary is only ever read for a FINAL hit, so summarizing the
        # candidates that lose per-paper dedup is pure waste on the real-LLM path
        # (~40% of RCS model calls).
        deduped = self._dedup(hits, k_final)
        # The selection scores decide the final order: a paper that won its slot on its title
        # keeps that rank after its passage is swapped for a body chunk (step 2).
        sel = {id(h): (h.relevance, h.rerank) for h in deduped}
        rescore = self._promote_titles(deduped, scored)
        # Phase 2 — summarize ONLY the survivors, in parallel, and re-score a promoted passage that
        # was not scored in phase 1, so h.relevance describes the passage actually shown.
        sum_fail = self._rcs_map(deduped, lambda h: self._finalize(query, h, id(h) in rescore),
                                 errors)
        # Final order. h.relevance stays the shown passage's score, for display and for the
        # relevance floor in `answer` (a gate in both modes; the sort never changes it).
        if self.final_sort == "blend":
            # Opt-in experiment: a convex blend of the min-max-normalised fused score (selection
            # chunk's; the selection rerank score instead when a real reranker ran) and the
            # selection relevance / 10, weighted by sort_alpha. A hit with no selection relevance
            # is keyed on the normalised score alone. Ties keep the selection order (stable sort).
            use_rerank = (self.reranker is not None and not rerank_failed
                          and getattr(self.reranker, "name", "none") != "none")
            keys = _blend_scores([sel[id(h)][1] if use_rerank else h.score for h in deduped],
                                 [sel[id(h)][0] for h in deduped], self.sort_alpha)
            order = sorted(range(len(deduped)), key=lambda i: keys[i], reverse=True)
            deduped = [deduped[i] for i in order]
        else:
            # Default: selection relevance (rounded to 0.1, so near-ties count as ties), selection
            # rerank, IDF coverage of the paper title + the SHOWN passage, then the fused score. A
            # survivor with no selection relevance keeps its slot (`_slot_sort`).
            deduped = _slot_sort(
                deduped, lambda h: sel[id(h)][0] is None,
                lambda h: (round(sel[id(h)][0], 1), sel[id(h)][1],
                           self.store.query_idf_coverage(query, h.paper.title + " " + h.chunk.text),
                           h.score))
        return deduped, RetrievalDiag(rcs_failures=rel_fail + sum_fail, rerank_failed=rerank_failed,
                                      reason=_first(*errors, *rr_errors))

    def _finalize(self, query: str, h: Hit, rescore: bool = False) -> None:
        """Summarize `h` and, when `rescore`, score its (promoted) passage. The two calls are
        independent: a failed re-score leaves relevance None and still writes the summary. The
        first error is re-raised afterwards so `_rcs_map` counts one failure for the hit."""
        err: Exception | None = None
        if rescore:
            try:
                h.relevance = self.llm.score_relevance(query, h.chunk.text)
            except Exception as e:   # noqa: BLE001 - re-raised below, after the summary
                err = e
        try:
            h.summary = self.llm.summarize_for_query(query, h.chunk.text)
        except Exception as e:   # noqa: BLE001 - re-raised below
            err = err or e
        if err is not None:
            raise err

    def _promote_titles(self, hits: list[Hit], scored: dict[str, Hit] | None = None) -> set[int]:
        """Swap a title-only hit for its paper's substantive passage, in place.

        A title is indexed as its own chunk because it's high-signal for FINDING a
        paper — but it's a locator, not evidence. BM25 length normalization and the
        dense arm both favor 64-char titles over 1000-char abstracts, and the RCS
        relevance |query & passage| / |query| saturates at 10.0 for any title
        containing the query words, so titles swept the candidate pool (27 of 30 on
        a real query) and per-paper dedup then kept the title and dropped the
        abstract. Answers came back as five restated titles with zero findings —
        and the trust layer certified them, correctly: they ARE grounded in their
        passages. Groundedness can't detect uninformativeness.

        Retrieval still matches on titles, and the final sort ranks the paper on its
        title's selection score (see `_retrieve`); only the passage we READ from changes.
        `scored` maps chunk id -> candidate hit with its phase-1 RCS scores. Among the
        paper's body chunks that were scored (relevance not None) the shown one is the
        best by (relevance, rerank, earliest ordinal), and its relevance and rerank are
        copied over. With no scored body chunk the first body chunk is shown with
        relevance None. Returns the ids (`id(hit)`) of the hits whose new passage still
        needs a relevance call. A paper with no body keeps its title."""
        scored = scored or {}
        rescore: set[int] = set()
        for h in hits:
            if h.chunk.section != "title":
                continue
            body = [c for c in self.store.chunks_of(h.paper.id) if c.section != "title"]
            if not body:
                continue
            ranked = [(scored[c.id], c) for c in body
                      if c.id in scored and scored[c.id].relevance is not None]
            h.promoted = True
            if ranked:
                best, chunk = max(ranked, key=lambda t: (t[0].relevance, t[0].rerank, -t[1].ordinal))
                h.chunk, h.relevance, h.rerank = chunk, best.relevance, best.rerank
            else:
                h.chunk, h.relevance = body[0], None
                rescore.add(id(h))
        return rescore

    def _apply_reranker(self, query: str, hits: list[Hit], k_final: int,
                        errors: list[str] | None = None) -> bool:
        """Cross-encoder rerank the fused candidates in place, then keep a window for RCS.

        No-op (returns False) when no real reranker is set (name 'none'/None) or on empty hits.
        Returns True when the reranker failed: `rerank()` raised, returned a score list of the
        wrong length (or none at all), or a score `float()` cannot convert. Then every h.rerank
        stays 0.0, the fused order and the full candidate list are kept, and a 'reranker: ...'
        reason is appended to `errors` when given. A NaN/inf score is not a failure: that pair is
        demoted to the bottom."""
        r = self.reranker
        if r is None or getattr(r, "name", "none") == "none" or not hits:
            return False
        try:
            scores = r.rerank(query, [h.chunk.text for h in hits])
            if len(scores) != len(hits):    # a misbehaving reranker: ignore rather than misalign
                raise ValueError(f"returned {len(scores)} scores for {len(hits)} passages")
            values = [float(s) for s in scores]
        except Exception as e:   # noqa: BLE001 - reranker down or unusable -> keep fused order
            if errors is not None:
                errors.append(_err(e, "reranker: "))
            return True
        for h, v in zip(hits, values):
            # a NaN/inf score has undefined sort behavior and could stick a broken pair to the top
            # window; demote it to the bottom so a real hit is never displaced by a degraded score.
            h.rerank = v if math.isfinite(v) else float("-inf")
        hits.sort(key=lambda h: (h.rerank, h.score), reverse=True)
        # Keep >= RERANK_TOP chunks (bounds the expensive RCS), but EXTEND the window until it covers
        # k_final DISTINCT papers — else a few multi-chunk papers can fill the top-RERANK_TOP and
        # starve per-paper dedup, silently returning fewer than k_final results (worse than no-op).
        seen: set[str] = set()
        keep = 0
        for h in hits:
            keep += 1
            seen.add(h.paper.id)
            if keep >= self.RERANK_TOP and len(seen) >= k_final:
                break
        del hits[keep:]
        return False

    def _rcs_map(self, hits: list[Hit], work, errors: list[str] | None = None) -> int:
        """Run `work(h)` over `hits`; return how many raised. A per-passage failure (LLM down/flaky
        after retries) is absorbed — the hit keeps its default (relevance None / summary "") so the
        batch degrades instead of crashing. Each failure appends '<ExceptionName>: <message>' (at
        most 300 characters) to `errors` when given; in the threaded path the order is completion
        order.

        The thread pool only pays off for a network-bound real LLM. With the stub models the two
        8-thread pools add about 3.6 ms of overhead to about 1.5 ms of work (pure-Python, GIL-bound
        token math), so the stage runs serially when there is nothing to overlap. Results and the
        failure count are identical."""
        failures: list[str] = []

        def _do(h: Hit) -> None:
            try:
                work(h)
            except Exception as e:   # noqa: BLE001 - degrade per-passage, never crash the batch
                failures.append(_err(e))            # list.append is GIL-atomic
        if RCS_WORKERS <= 1 or getattr(self.llm, "name", "stub") == "stub" or len(hits) <= 1:
            for h in hits:                               # serial: no pool to overlap GIL-bound work
                _do(h)
        else:
            with cf.ThreadPoolExecutor(max_workers=RCS_WORKERS) as ex:
                list(ex.map(_do, hits))
        if errors is not None:
            errors.extend(failures)
        return len(failures)

    @staticmethod
    def _prune_offsignal(hits: list[Hit]) -> list[Hit]:
        """Drop hits RCS scored as clearly irrelevant (relevance 0.0) so the answer isn't padded
        with unrelated citations. Keeps relevance-None hits (RCS degraded — don't over-filter) and
        never returns empty when given a non-empty list (falls back to the single best hit)."""
        kept = [h for h in hits if h.relevance is None or h.relevance > 0.0]
        if kept:
            return kept
        return hits[:1]

    @staticmethod
    def _dedup(hits: list[Hit], k_final: int) -> list[Hit]:
        """One passage per paper at the top (diversity), then take k_final."""
        if k_final <= 0:                      # k<=0 means "no hits", not "one hit" (the >= check
            return []                         # below would otherwise keep the first appended hit)
        seen: set[str] = set()
        out: list[Hit] = []
        for h in hits:
            if h.paper.id in seen:
                continue
            seen.add(h.paper.id)
            out.append(h)
            if len(out) >= k_final:
                break
        return out

    def answer(self, query: str, *, k_final: int = 6) -> Answer:
        """Retrieve, compose and verify a grounded answer for `query`.

        Diagnostics carried on the Answer: `rcs_failures` (RCS failures plus 1 for a failed
        reranker), `reranker` (the reranker's name, 'none' when absent), `reranker_failed`,
        `degraded` (any retrieval, synthesis or verifier failure) and `degraded_reason` (the first
        error: retrieval, then synthesis, then the verifier's)."""
        hits, diag = self._retrieve(query, k_final=k_final)
        rcs_failures = diag.failures                 # RCS failures + 1 for a failed reranker
        self.last_rcs_failures = rcs_failures        # best-effort convenience (see retrieve)
        rname = getattr(self.reranker, "name", "none") if self.reranker is not None else "none"
        # The floor asks "is the MOST relevant hit relevant enough?" — take the MAX relevance, not
        # hits[0]'s: the final sort keys on the SELECTION relevance (rounded) and an IDF tiebreak
        # (or, with AISCI_FINAL_SORT=blend, on the fused score too), while h.relevance is the
        # SHOWN passage's score, so hits[0] can be a below-floor lead
        # while a co-survivor is above the floor, which would wrongly floor a relevant query
        # (hardening regression). max is None-safe: None iff EVERY RCS relevance call failed.
        _rels = [h.relevance for h in hits if h.relevance is not None]
        top_rel = max(_rels) if _rels else None
        # When RCS fully degraded (every relevance call failed), top_rel is unknowable, so
        # the relevance floor below cannot protect against an off-topic query.
        # We still answer (graceful degradation), but flag it so it's never SILENTLY
        # presented as confidently-relevant.
        relevance_unverified = bool(hits) and top_rel is None and diag.rcs_failures > 0
        # Guard: don't present a confident answer when nothing is actually relevant
        # (confidence measures faithfulness-to-passage, not relevance-to-question).
        if not hits or (top_rel is not None and top_rel < RELEVANCE_FLOOR):
            # report which verifier WOULD have run (the API exposes this field) instead of "" — the
            # no-evidence path skips verify_answer (no claims), but the field's contract still holds.
            vname = getattr(self.verifier, "name", "stub") if self.verifier is not None else "stub"
            # Carry the degradation flags onto the floor-path answer: a partial RCS OUTAGE
            # (rcs_failures>0: a relevant hit may have no score while a scored co-survivor is below the
            # floor, or top_rel is unknowable) or a failed reranker must NOT be presented as a clean
            # "no relevant evidence" verdict — the API/CLI surface these to monitoring, which would
            # otherwise miss the outage.
            return Answer(question=query, hits=hits[:k_final], verifier=vname,
                          text="No sufficiently relevant evidence found in the corpus for this question.",
                          degraded=rcs_failures > 0, rcs_failures=rcs_failures,
                          relevance_unverified=relevance_unverified, top_relevance=top_rel,
                          degraded_reason=diag.reason, reranker=rname,
                          reranker_failed=diag.rerank_failed)

        # Prune the off-signal tail: once the LEAD hit clears the floor, RCS may still
        # have scored co-survivors as clearly irrelevant (relevance 0.0). The EXTRACTIVE stub composes
        # one cited sentence per hit, so those pad the prose + Sources with unrelated papers under a
        # confident banner. Drop them for the extractive path only — there each surviving claim is its
        # own passage, so pruning can't strip a real claim's grounding. On the GENERATIVE path we keep
        # the full set (a low-relevance passage may still ground a synthesized sub-claim, which the
        # attribution layer needs); its display padding is handled by the cited/not-cited split in the
        # CLI. `_prune_offsignal` keeps RCS-degraded (None) hits and never empties a non-empty list.
        # The gate is the LLM's name, not the compose path: when a real LLM fails and
        # `_compose_grounded` falls back to extractive text, the hits are NOT pruned.
        if getattr(self.llm, "name", "stub") == "stub":
            hits = self._prune_offsignal(hits)
        text, synthesis_degraded, synthesis_reason = self._compose_grounded(query, hits)
        self.last_synthesis_degraded = synthesis_degraded
        ans = Answer(question=query, text=text, hits=hits)
        ans.degraded = rcs_failures > 0 or synthesis_degraded
        ans.degraded_reason = _first(diag.reason, synthesis_reason)   # verify_answer keeps it if set
        ans.reranker = rname
        ans.reranker_failed = diag.rerank_failed
        ans.relevance_unverified = relevance_unverified
        ans.top_relevance = top_rel
        # A lead hit that only marginally clears the floor is often a stray lexical overlap, not a
        # semantic match. Surface that so a confident-looking, cited answer built from
        # barely-relevant papers is never presented as if it were clearly on-topic.
        ans.relevance_marginal = top_rel is not None and top_rel < RELEVANCE_FLOOR + 1.0
        ans.rcs_failures = rcs_failures              # carry on the Answer (not shared state — #10)
        # verify_answer sets ans.verifier, ans.verifier_failures and ORs a verifier failure into
        # ans.degraded (its reason only when none is set yet).
        # Sentence-grounded attribution: re-cite each sentence to the passage that
        # actually grounds it (architecture/16) — a weak self-hosted writer paraphrases
        # faithfully but miscites; attribution repairs the citation, fabrications stay
        # flagged. No-op for the extractive stub (its citations are already precise).
        verify_answer(ans, self.verifier, attribute=True)
        return self._refine(query, ans, k_final)

    def _refine(self, query: str, ans: Answer, k_final: int) -> Answer:
        """Iterative self-feedback / claim-repair (OpenScholar, architecture 03 §1/§3): if a REAL
        generator left claims unverifiable, re-retrieve with a claim-derived query, regenerate, and
        keep the regenerated answer only if it has at least one claim, no fewer grounded claims than
        the current answer, and strictly fewer unverified ones (else stop — bounded, no drift).

        New passages from the sub-retrieval were scored against the query PLUS the doubted claims,
        so they are re-scored against the user's question and dropped at relevance None or 0.0. The
        sub-retrieval's failures (RCS, reranker) and the re-scoring's are added to the candidate's
        rcs_failures and mark it degraded, with the first error kept in degraded_reason;
        top_relevance and relevance_marginal are recomputed over the merged hits. NO-OP for the
        extractive stub (never fabricates), when refine_rounds=0 — so keyless behaviour and the
        16/16 integrity gate never enter this path — and once the verifier failed on the current
        answer (ans.verifier_failures > 0): its unverified claims were never checked, so they are not
        evidence that a refinement is needed, and a re-check would call the failing verifier again."""
        if self.refine_rounds <= 0 or getattr(self.llm, "name", "stub") == "stub":
            return ans
        for _ in range(self.refine_rounds):
            if not ans.unverified or ans.verifier_failures > 0:
                break
            # a query derived from the FLAGGED claims pulls evidence that grounds (or refutes) them
            subq = query + " " + " ".join(ans.unverified[:3])
            extra, diag = self._retrieve(subq, k_final=k_final)
            extra_fail = diag.failures
            seen = {h.chunk.id for h in ans.hits}
            new = [h for h in extra if h.chunk.id not in seen]
            for h in new:
                h.relevance = None          # a failed re-score must not keep the sub-query's score
            errors: list[str] = []
            extra_fail += self._rcs_map(
                new, lambda h: setattr(h, "relevance", self.llm.score_relevance(query, h.chunk.text)),
                errors)
            new = [h for h in new if h.relevance]          # drop None (failed) and 0.0 (off-topic)
            merged = ans.hits + new
            merged = merged[: max(k_final * 2, len(ans.hits))]
            text, degraded, reason = self._compose_grounded(query, merged)
            cand = Answer(question=query, text=text, hits=merged)
            cand.degraded = ans.degraded or degraded or extra_fail > 0
            cand.degraded_reason = _first(ans.degraded_reason, diag.reason, *errors, reason)
            cand.rcs_failures = ans.rcs_failures + extra_fail
            cand.reranker = ans.reranker
            cand.reranker_failed = ans.reranker_failed or diag.rerank_failed
            rels = [h.relevance for h in merged if h.relevance is not None]
            cand.top_relevance = max(rels) if rels else None
            cand.relevance_unverified = ans.relevance_unverified and cand.top_relevance is None
            cand.relevance_marginal = (cand.top_relevance is not None
                                       and cand.top_relevance < RELEVANCE_FLOOR + 1.0)
            verify_answer(cand, self.verifier, attribute=True)
            if (cand.claims and _n_grounded(cand) >= _n_grounded(ans)
                    and len(cand.unverified) < len(ans.unverified)):
                ans = cand                              # accept a strict improvement only
            else:
                break                                   # no gain -> stop (bounded, no drift)
        return ans

    def _compose(self, query: str, hits: list[Hit]) -> str:
        """Back-compat: grounded synthesis text only (see `_compose_grounded`)."""
        return self._compose_grounded(query, hits)[0]

    def _compose_grounded(self, query: str, hits: list[Hit]) -> tuple[str, bool, str]:
        """Grounded synthesis -> (text, synthesis_degraded, reason). Real LLM generates from
        numbered context with [P#] citations; the stub (and any LLM unavailable after
        retries) stitches the per-passage RCS summaries so it stays strictly extractive
        (no fabrication); an empty or whitespace-only completion counts as unavailable. `reason`
        is '<ExceptionName>: <message>' (at most 300 characters) when the completion raised,
        'empty completion' for an empty one, else ''. Returns the degraded flag instead of
        mutating self."""
        if getattr(self.llm, "name", "stub") == "stub":
            return self._extractive(hits), False, ""
        context = "\n".join(
            f"[P{i+1}] {h.summary or h.chunk.text}  (source: {h.citation})"
            for i, h in enumerate(hits)
        )
        # Directive prompt tuned for small self-hosted writers (qwen2.5:3b): the real-model eval
        # showed the two integrity failures were a meta-preamble ("The passage discusses…", often
        # ungrounded) plus occasional dropped/parenthesised citations. Each rule targets one of those.
        prompt = (
            f"Question: {query}\n\n"
            f"Context passages (use ONLY these):\n{context}\n\n"
            "Write a direct, self-contained answer to the question in 3-6 sentences. Rules:\n"
            "1. End EVERY sentence with the [P#] tag(s) it is drawn from — e.g. [P1] or [P1][P3]. "
            "Use square brackets only; never parentheses, never a bare number.\n"
            "2. State findings directly. Do NOT describe the sources — never write \"the passage\", "
            "\"the context\", \"the study\", or \"this paper\".\n"
            "3. Use ONLY the context above. If it does not answer the question, say exactly that.\n"
            "Answer:"
        )
        try:
            text = self.llm.complete(prompt, max_tokens=400)
        except Exception as e:  # noqa: BLE001 - LLM down after retries: ground extractively
            return self._extractive(hits), True, _err(e)
        if not isinstance(text, str) or not text.strip():   # an empty completion is a failed generation
            return self._extractive(hits), True, "empty completion"
        return text, False, ""

    @staticmethod
    def _extractive(hits: list[Hit]) -> str:
        """Strictly extractive synthesis: cite EVERY sentence with its source
        passage so the verifier confirms each (no genuine extract left uncited).
        Used by the stub and as the no-fabrication fallback when the LLM is down."""
        lines: list[str] = []
        for i, h in enumerate(hits):
            passage = h.summary or h.chunk.text
            for sent in (split_sentences(passage) or [passage]):
                # strip trailing . ! ? so a passage ending in '?'/'!' can't leave its
                # [P#] marker on its own sentence (which the verifier would orphan)
                lines.append(f"{sent.rstrip('.!? ')} [P{i+1}].")
        return " ".join(lines)
