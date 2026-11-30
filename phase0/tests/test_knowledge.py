"""Tests for ingestion, chunking, store, retrieval, and citation verification."""
from __future__ import annotations

import json

import pytest

from aiscience.knowledge.chunking import chunk_text
from aiscience.knowledge.citations import verify_answer
from aiscience.knowledge.ingest import build_chunks, load_corpus


def test_chunk_text_empty_and_basic():
    assert chunk_text("") == []
    assert chunk_text("   ") == []
    one = chunk_text("One sentence only.")
    assert one == ["One sentence only."]
    long = chunk_text(" ".join(f"Sentence number {i}." for i in range(50)), max_chars=80)
    assert len(long) > 1
    assert all(len(c) <= 200 for c in long)


def test_load_corpus_and_chunks(tmp_path):
    recs = [
        {"title": "A", "abstract": "alpha beta gamma.", "arxiv_id": "9.1", "year": 2021},
        {"title": "", "abstract": "no title -> skipped"},          # edge: skipped
        {"title": "B", "abstract": "", "doi": "10.1/x"},            # edge: empty abstract
        {"title": "A", "abstract": "dup", "arxiv_id": "9.1"},       # edge: duplicate id
    ]
    p = tmp_path / "c.json"
    p.write_text(json.dumps(recs), encoding="utf-8")
    papers = load_corpus(p)
    assert [pp.title for pp in papers] == ["A", "B"]               # skip empty + dedup
    chunks = build_chunks(papers)
    # every paper has a title chunk; A also has an abstract chunk
    assert any(c.section == "title" and c.paper_id == "arxiv:9.1" for c in chunks)
    assert any(c.section == "abstract" for c in chunks)


def test_load_corpus_is_robust_to_mis_shaped_input(tmp_path):
    # A {"papers":[...]} wrapper or a single null/scalar row aborted the WHOLE ingest
    # with a cryptic AttributeError. Tolerate the wrapper + skip garbage rows; fail loud on a non-list.
    def w(name, obj):
        p = tmp_path / name
        p.write_text(json.dumps(obj), encoding="utf-8")
        return p
    # wrapper shape
    assert [p.title for p in load_corpus(w("a.json", {"papers": [{"title": "A", "arxiv_id": "1"}]}))] == ["A"]
    # a null / scalar row among good ones is SKIPPED, not fatal
    recs = [{"title": "Good", "arxiv_id": "2"}, None, 42, {"title": "Also", "arxiv_id": "3"}]
    assert [p.title for p in load_corpus(w("b.json", recs))] == ["Good", "Also"]
    # a top-level scalar/JSON-int fails with a CLEAR error, not 'int is not iterable'
    import pytest
    with pytest.raises(ValueError, match="JSON array"):
        load_corpus(w("c.json", 42))
    # a scalar string in a list field must NOT explode into characters; a string year parses
    p = load_corpus(w("d.json", [{"title": "T", "arxiv_id": "9", "authors": "Bob",
                                  "categories": "cs.AI", "year": "2020"}]))[0]
    assert p.authors == () and p.categories == () and p.year == 2020


def test_dedup_with_nonpositive_k_returns_empty(retriever):
    # _dedup checked len>=k AFTER appending, so k<=0 returned ONE hit. k<=0 -> [].
    from aiscience.knowledge.retrieval import Retriever
    assert Retriever._dedup([], 0) == []
    hits = retriever.retrieve("catalyst yield", k_final=0)
    assert hits == []


def test_inmemory_embedding_cache_avoids_reembedding(papers, tmp_path):
    # A fingerprint-keyed cache lets a restart / eval-rerun skip re-embedding
    # the whole corpus (the dev-loop cost is ~123s with real nomic).
    import numpy as np

    from aiscience.knowledge.ingest import build_chunks
    from aiscience.knowledge.store import InMemoryVectorStore

    class _CountingEmbedder:
        name = "count"

        def __init__(self):
            self.dim = 8
            self.calls = 0            # CORPUS embeds (the expensive re-embed the cache avoids)
            self.probe_calls = 0      # cheap fixed-probe canary embeds, counted separately

        def embed(self, texts):
            self.calls += 1
            return np.ones((len(texts), self.dim), dtype=np.float32) / np.sqrt(self.dim)

        def embed_query(self, texts):
            self.probe_calls += 1
            return np.ones((len(texts), self.dim), dtype=np.float32) / np.sqrt(self.dim)

    chunks = build_chunks(papers)
    emb = _CountingEmbedder()
    s1 = InMemoryVectorStore(emb, cache_dir=tmp_path)
    s1.index(papers, chunks)
    assert emb.calls == 1                       # cold: embedded once
    s2 = InMemoryVectorStore(emb, cache_dir=tmp_path)
    s2.index(papers, chunks)
    assert emb.calls == 1                       # warm: cache hit, no re-embed
    assert np.allclose(s1._matrix, s2._matrix)
    # a different corpus must NOT collide on the fingerprint -> re-embed
    s3 = InMemoryVectorStore(emb, cache_dir=tmp_path)
    s3.index(papers, chunks[:1])
    assert emb.calls == 2

    # no cache_dir -> no caching (the default for direct construction / tests)
    emb2 = _CountingEmbedder()
    InMemoryVectorStore(emb2).index(papers, chunks)
    InMemoryVectorStore(emb2).index(papers, chunks)
    assert emb2.calls == 2


def test_embedding_cache_rehydrates_offline_after_online_index(papers, tmp_path):
    # double-check regression: the model-behavior canary was folded into the cache KEY, so it required
    # a LIVE embed call to even look up the cache — an offline restart (endpoint briefly down) then
    # CRASHED instead of rehydrating. The key must stay static/offline-safe; drift detection lives
    # inside the .npz and degrades gracefully when the endpoint is unreachable.
    import numpy as np

    from aiscience.knowledge.ingest import build_chunks
    from aiscience.knowledge.store import InMemoryVectorStore

    class _ApiEmb:
        name = "api"
        _model = "nomic-embed-text"
        def __init__(self, offline=False):
            self._dim = 8
            self.offline = offline
            self.calls = 0
        @property
        def dim(self):
            if self.offline:
                raise RuntimeError("endpoint down")
            return self._dim
        def embed(self, texts):
            if self.offline:
                raise RuntimeError("endpoint down")
            self.calls += 1
            return np.full((len(texts), self._dim), 0.3, dtype=np.float32)
        def embed_query(self, texts):
            if self.offline:
                raise RuntimeError("endpoint down")
            return np.full((len(texts), self._dim), 0.3, dtype=np.float32)

    chunks = build_chunks(papers)
    InMemoryVectorStore(_ApiEmb(), cache_dir=tmp_path).index(papers, chunks)   # online: writes cache
    off = _ApiEmb(offline=True)
    InMemoryVectorStore(off, cache_dir=tmp_path).index(papers, chunks)          # offline restart: must NOT crash
    assert off.calls == 0                                                       # rehydrated from cache


def test_embedding_cache_invalidates_when_model_output_changes(papers, tmp_path):
    # Two embedders with the SAME static signature but DIFFERENT output (a same-tag model
    # updated in place) must NOT share the cache. They map to the same cache file; the canary stored in
    # it differs from the second embedder's, so the second re-embeds instead of serving stale vectors.
    import numpy as np

    from aiscience.knowledge.ingest import build_chunks
    from aiscience.knowledge.store import InMemoryVectorStore

    class _DriftEmbedder:
        name = "api"                     # identical static identity (name/model/dim) for both instances
        _model = "nomic-embed-text"

        def __init__(self, scale):
            self.dim = 8
            self._scale = scale
            self.calls = 0

        def embed(self, texts):
            self.calls += 1
            return np.full((len(texts), self.dim), self._scale, dtype=np.float32)

        def embed_query(self, texts):
            return np.full((len(texts), self.dim), self._scale, dtype=np.float32)

    chunks = build_chunks(papers)
    a = _DriftEmbedder(0.1)
    InMemoryVectorStore(a, cache_dir=tmp_path).index(papers, chunks)
    b = _DriftEmbedder(0.9)              # same tag, DIFFERENT weights -> different canary
    s = InMemoryVectorStore(b, cache_dir=tmp_path)
    s.index(papers, chunks)
    assert b.calls == 1                  # re-embedded (did NOT serve a's stale cached vectors)
    assert np.allclose(s._matrix, 0.9)   # fresh vectors, not the 0.1 cache


def test_max_similarity_batch_matches_single(store):
    # The batched novelty signal must equal the per-text computation
    # (one embed + one matrix product instead of N).
    texts = ["bayesian optimization for catalyst yield", "protein structure prediction",
             "zzz totally unrelated nonsense qqq"]
    batch = store.max_similarity_batch(texts)
    single = [store.max_similarity(t) for t in texts]
    assert len(batch) == len(texts)
    assert all(abs(b - s) < 1e-6 for b, s in zip(batch, single))
    assert store.max_similarity_batch([]) == []     # edge: empty


def test_retrieval_is_relevant_and_grounded(retriever):
    hits = retriever.retrieve("catalyst yield optimization", k_final=3)
    assert hits
    assert hits[0].paper.arxiv_id == "1"          # most relevant paper surfaces first
    assert all(h.relevance is not None for h in hits)   # RCS ran
    assert len({h.paper.id for h in hits}) == len(hits)  # one passage per paper


def test_retrieval_empty_query_safe(retriever):
    # should not raise on an unrelated/empty query, and still returns a list (possibly empty)
    assert isinstance(retriever.retrieve("", k_final=3), list)
    ans = retriever.answer("zzzz-nonexistent-term-qwxyz")
    assert ans.text  # always returns something, never crashes


def test_no_confident_answer_for_irrelevant_query(retriever):
    # a query with no token overlap must NOT yield a confident answer
    ans = retriever.answer("qwerty zxcvb asdfgh nonsense unrelated")
    assert "No sufficiently relevant" in ans.text
    assert ans.confidence == 0.0          # no fabricated confidence
    assert ans.claims == []


def test_answer_is_cited_and_verified(retriever):
    ans = retriever.answer("how to improve catalyst yield", k_final=3)
    assert "[P1]" in ans.text                       # inline citation present
    assert ans.claims                               # claims extracted
    assert 0.0 <= ans.confidence <= 1.0


def test_stub_answer_every_sentence_is_cited_and_verified(retriever):
    # extractive stub answers must carry a citation on EVERY sentence and verify
    ans = retriever.answer("how to improve catalyst yield", k_final=3)
    assert all(c.passage_id is not None for c in ans.claims)   # no uncited sentence
    assert ans.unverified == []                                # all extracts verify
    assert ans.confidence == 1.0


def test_cite_nums_expands_ranges():
    # a range marker [P1-P3] / [P1 to P3] parsed to ZERO citations (dropped the citation,
    # flagged the claim unverified). It must expand to the full inclusive set.
    from aiscience.knowledge.citations import _cite_nums
    assert _cite_nums("x [P1-P3]") == [1, 2, 3]
    assert _cite_nums("x [P1 to P3]") == [1, 2, 3]
    assert _cite_nums("x [P1–P3]") == [1, 2, 3]              # en-dash
    assert _cite_nums("x [P1, P4]") == [1, 4]                # comma group unchanged
    assert _cite_nums("a [P1][P2]") == [1, 2]               # adjacent markers unchanged


def test_dense_search_ties_break_deterministically_by_row(store):
    # Equal-score ties were ordered non-deterministically, and the InMemory vs Qdrant
    # divergence changed which papers RRF cited. Ties must break by ascending row, store-independently.
    import numpy as np
    # force an all-equal score row so every candidate ties
    store._matrix = np.ones((5, store.embedder.dim), dtype=np.float32) / np.sqrt(store.embedder.dim)
    res = store.dense_search("anything", k=5)
    rows = [r for r, _ in res]
    assert rows == sorted(rows)                              # ascending row order on a total tie


def test_extractive_answer_prunes_offsignal_padding(retriever):
    # Once the lead hit clears the floor, the extractive stub must not compose and cite every
    # co-survivor (including rel=0.0 passages with zero query overlap), which would pad the prose and
    # Sources with unrelated papers under a confident banner. The off-signal (relevance 0.0) tail must be pruned
    # so every cited hit carries real signal, while a valid answer is never emptied.
    ans = retriever.answer("Bayesian optimization catalyst reaction yield", k_final=6)
    assert ans.hits                                              # not emptied
    assert all(h.relevance is None or h.relevance > 0.0 for h in ans.hits)   # no rel=0.0 padding
    assert ans.top_relevance is not None                        # relevance signal surfaced for display


def _answer(text, passages):
    from aiscience.types import Answer, Chunk, Hit, Paper
    hits = [Hit(chunk=Chunk(id=f"c{i}", paper_id="p", text=t),
                paper=Paper(id="p", title="t", abstract=""), score=1.0, summary=t)
            for i, t in enumerate(passages)]
    return Answer(question="q", text=text, hits=hits)


def test_trust_layer_flags_short_uncited_claim():
    # A short fabricated sentence must not slip past the verifier
    a = _answer("Transformers improve LMs [P1]. Aspirin cures cancer.",
                ["Transformers improve language models"])
    verify_answer(a)
    assert any("Aspirin" in u for u in a.unverified) and a.confidence < 1.0


def test_trust_layer_rejects_negation_flip():
    # A claim asserting the opposite of its cited passage must fail
    a = _answer("Drug X does not improve survival [P1].", ["Drug X does improve survival in patients"])
    verify_answer(a)
    assert a.claims[0].supported is False


def test_trust_layer_verifies_all_cited_markers():
    # A claim supported by its SECOND cited passage must verify
    a = _answer("Quantum error correction uses surface codes [P1][P2].",
                ["unrelated catalysis chemistry text", "quantum error correction uses surface codes"])
    verify_answer(a)
    assert a.claims[0].supported is True


def test_citation_verification_flags_unsupported(retriever):
    from aiscience.types import Answer, Hit
    hits = retriever.retrieve("catalyst yield", k_final=2)
    # a fabricated claim citing P1 that shares no content with the passage
    ans = Answer(question="q", text="The moon is made of green cheese [P1].", hits=hits)
    verify_answer(ans)
    assert ans.unverified                            # caught, not silently passed
    assert ans.claims[0].supported is False


class _FlakyLLM:
    """A 'real' (non-stub) LLM that can fail RCS and/or synthesis, to prove
    answer() degrades gracefully instead of crashing (B1)."""
    name = "openai"   # non-stub -> exercises the generative compose path

    def __init__(self, *, fail_rcs: bool = False, fail_complete: bool = False):
        self._fail_rcs = fail_rcs
        self._fail_complete = fail_complete

    def score_relevance(self, query: str, passage: str) -> float:
        if self._fail_rcs:
            raise RuntimeError("LLM endpoint 503 (after retries)")
        return 5.0

    def summarize_for_query(self, query: str, passage: str, max_words: int = 60) -> str:
        if self._fail_rcs:
            raise RuntimeError("LLM endpoint 503 (after retries)")
        return passage[:80]

    def complete(self, prompt: str, *, max_tokens: int = 512, temperature: float = 0.0) -> str:
        if self._fail_complete:
            raise RuntimeError("LLM endpoint 503 (after retries)")
        return "Synthesized answer grounded in [P1]."


def test_answer_survives_rcs_failure(store):
    from aiscience.knowledge.retrieval import Retriever
    r = Retriever(store, _FlakyLLM(fail_rcs=True))
    ans = r.answer("how to improve catalyst yield", k_final=3)   # must not raise
    assert ans.hits                                # still returned, ranked by fused score
    assert ans.degraded is True                    # flagged, not silent
    assert r.last_rcs_failures > 0                 # every RCS call failed but was absorbed
    assert all(h.relevance is None for h in ans.hits)   # degraded to fused-score ranking


class _CountingLLM:
    """Counts RCS calls so we can prove summaries are computed only for survivors."""
    name = "openai"

    def __init__(self):
        self.n_score = 0
        self.n_summarize = 0

    def score_relevance(self, q, p):
        self.n_score += 1
        return 5.0

    def summarize_for_query(self, q, p, max_words=60):
        self.n_summarize += 1
        return p[:60]

    def complete(self, prompt, *, max_tokens=512, temperature=0.0):
        return "answer [P1]."


def test_rcs_summarizes_only_survivors_not_all_candidates(store):
    # A contextual summary is only ever read for a FINAL (deduped) hit, so
    # summarizing the candidates that lose per-paper dedup is pure waste (a real
    # generation call each, on the self-hosted-LLM path).
    from aiscience.knowledge.retrieval import Retriever
    llm = _CountingLLM()
    hits = Retriever(store, llm).retrieve("catalyst yield optimization", k_final=2)
    assert llm.n_score > llm.n_summarize           # scored MORE candidates than summarized
    assert llm.n_summarize == len(hits)            # summaries computed only for the survivors
    assert all(h.summary for h in hits)            # survivors still carry summaries (compose needs them)


def test_answer_diagnostics_live_on_the_answer_not_shared_state(store):
    # Per-answer diagnostics must not be re-read from mutable instance state
    # (racy under concurrent ask()) — they belong to the Answer object.
    from aiscience.knowledge.retrieval import Retriever
    r = Retriever(store, _FlakyLLM(fail_rcs=True))
    ans = r.answer("how to improve catalyst yield", k_final=3)
    assert ans.degraded is True and ans.relevance_unverified is True
    r.retrieve("an unrelated later query", k_final=3)   # mutates the instance fields
    assert ans.degraded is True and ans.relevance_unverified is True   # the verdict is unchanged


def test_answer_flags_relevance_unverified_on_full_rcs_degradation(store):
    # When RCS fully degrades, relevance can't be assessed so the floor can't
    # protect — the answer must NOT silently look confidently-relevant; it carries an
    # explicit relevance_unverified flag (graceful degradation preserved: still answers).
    from aiscience.knowledge.retrieval import Retriever
    r = Retriever(store, _FlakyLLM(fail_rcs=True))
    ans = r.answer("how to improve catalyst yield", k_final=3)
    assert ans.degraded is True
    assert ans.relevance_unverified is True        # relevance unknown -> flagged, not silent
    assert ans.hits                                # graceful degradation: still answers


def test_answer_relevance_verified_when_rcs_healthy(store):
    from aiscience.knowledge.retrieval import Retriever
    ans = Retriever(store, _FlakyLLM()).answer("how to improve catalyst yield", k_final=3)
    assert ans.relevance_unverified is False       # RCS ran -> relevance was assessed


def test_answer_survives_synthesis_failure(store):
    from aiscience.knowledge.retrieval import Retriever
    r = Retriever(store, _FlakyLLM(fail_complete=True))   # RCS ok, generation down
    ans = r.answer("how to improve catalyst yield", k_final=3)   # must not raise
    assert ans.degraded is True
    assert "[P1]" in ans.text                      # extractive fallback stays grounded
    assert ans.confidence == 1.0                   # extracted sentences verify


def test_answer_not_degraded_when_llm_healthy(store):
    from aiscience.knowledge.retrieval import Retriever
    ans = Retriever(store, _FlakyLLM()).answer("how to improve catalyst yield", k_final=3)
    assert ans.degraded is False
    assert "[P1]" in ans.text


def test_question_in_passage_does_not_orphan_citation():
    """Regression: a passage sentence ending in '?' must keep its [P#] marker —
    otherwise the verifier splits on '? ' and spuriously flags grounded text."""
    from aiscience.knowledge.ingest import build_chunks
    from aiscience.knowledge.retrieval import Retriever
    from aiscience.knowledge.store import InMemoryVectorStore
    from aiscience.models.embeddings import StubEmbedder
    from aiscience.models.gateway import StubLLM
    from aiscience.types import Paper

    papers = [Paper(id="q1", title="LLMs for scientific discovery",
                    abstract="How can LLMs accelerate scientific discovery? "
                             "We study large language models for research ideation.",
                    arxiv_id="q1")]
    s = InMemoryVectorStore(StubEmbedder(64))
    s.index(papers, build_chunks(papers))
    ans = Retriever(s, StubLLM()).answer("how can LLMs accelerate scientific discovery research")
    assert ans.unverified == []                              # no orphaned citation
    assert all(c.passage_id is not None for c in ans.claims)  # every sentence stays cited
    assert ans.confidence == 1.0


class _ConstRelevanceLLM:
    """Scores every passage at a fixed relevance — to pin the RELEVANCE_FLOOR."""
    name = "stub"

    def __init__(self, rel: float):
        self._rel = rel

    def score_relevance(self, query, passage):
        return self._rel

    def summarize_for_query(self, query, passage, max_words=60):
        return passage[:60]

    def complete(self, prompt, *, max_tokens=512, temperature=0.0):
        return "grounded [P1]."


def test_relevance_floor_rejects_marginal_overlap(store):
    """A marginal relevance (~a stray common-word overlap on the lexical stub)
    must NOT clear the floor — for answers OR hypotheses (B3 + the floor bump)."""
    from aiscience.knowledge.retrieval import RELEVANCE_FLOOR, Retriever
    from aiscience.reasoning.hypotheses import HypothesisGenerator
    assert RELEVANCE_FLOOR > 2.0                    # pin: 1-common-word noise (~1.7) is below the floor
    r = Retriever(store, _ConstRelevanceLLM(2.0))
    assert "No sufficiently relevant" in r.answer("how to improve catalyst yield").text
    assert HypothesisGenerator(r, _ConstRelevanceLLM(2.0)).generate("improve catalyst yield", n=2) == []


def test_load_corpus_coerces_nonstring_fields_instead_of_aborting(tmp_path):
    # hardening: a mistyped field (list/number from a malformed scraper row) must skip/coerce that
    # ONE row, not AttributeError the whole load — the documented "skip garbage row" contract.
    import json
    from aiscience.knowledge.ingest import load_corpus
    corpus = [{"title": "good one", "abstract": "x"},
              {"title": ["bad", "list"], "abstract": "y"},            # non-string title -> skipped
              {"title": "good two", "abstract": ["a", "b"]},          # non-string abstract -> coerced
              {"title": "good three", "abstract": "z", "arxiv_id": [1]}]  # non-string arxiv_id -> coerced
    p = tmp_path / "c.json"
    p.write_text(json.dumps(corpus), encoding="utf-8")
    papers = load_corpus(p)
    titles = {pp.title for pp in papers}
    assert {"good one", "good two", "good three"} <= titles          # good rows survive


# ---- Reference tests that pin InMemoryVectorStore's dense and BM25 ranking ----

class _AxisEmbedder:
    """Query vector = the first unit axis, so dense scores are exactly column 0 of the matrix."""
    name = "axis"

    def __init__(self, dim=4):
        self.dim = dim

    def embed(self, texts):
        import numpy as np
        return np.zeros((len(texts), self.dim), dtype=np.float64)

    def embed_query(self, texts):
        import numpy as np
        q = np.zeros((len(texts), self.dim), dtype=np.float64)
        q[:, 0] = 1.0
        return q


def _scored_store(scores):
    """An InMemoryVectorStore whose dense_search scores are exactly `scores` (row i -> scores[i])."""
    import numpy as np

    from aiscience.knowledge.store import InMemoryVectorStore
    s = InMemoryVectorStore(_AxisEmbedder())
    m = np.zeros((len(scores), 4), dtype=np.float64)
    m[:, 0] = scores
    s._matrix = m
    return s


def _reference_dense_order(scores, k):
    import numpy as np
    scores = np.asarray(scores, dtype=np.float64)
    return [int(i) for i in np.lexsort((np.arange(scores.size), -np.round(scores, 6)))[:k]]


def test_dense_search_matches_full_lexsort_reference_on_partition_branch():
    # The partition branch (k < n) must equal a full (-score, row) lexsort, including under ties.
    import numpy as np
    rng = np.random.default_rng(7)
    n = 40
    matrices = {
        "random": rng.random(n),
        "all-tie": np.full(n, 0.25),
        "small-int": rng.integers(0, 4, n).astype(np.float64),
    }
    for label, scores in matrices.items():
        s = _scored_store(scores)
        for k in (1, n // 2):
            got = [r for r, _ in s.dense_search("q", k)]
            assert got == _reference_dense_order(scores, k), (label, k)
            assert all(abs(sc - scores[r]) < 1e-12 for r, sc in s.dense_search("q", k))  # raw scores


def _reference_bm25(chunks, query, k1=1.5, b=0.75):
    """Ten-line pure-Python Okapi BM25 (Lucene-style idf) -> [(row, score)] ordered by (-score, row)."""
    import math
    import re
    toks = [re.findall(r"[a-z0-9]+", c.text.lower()) for c in chunks]
    n, avg = len(toks), (sum(map(len, toks)) / len(toks)) or 1.0
    df = {t: sum(t in set(d) for d in toks) for t in {t for d in toks for t in d}}
    out = {}
    for t in set(re.findall(r"[a-z0-9]+", query.lower())) & set(df):
        idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
        for row, d in enumerate(toks):
            if d.count(t):
                out[row] = out.get(row, 0.0) + idf * d.count(t) * (k1 + 1) / (
                    d.count(t) + k1 * (1 - b + b * (len(d) or 1) / avg))
    return sorted(out.items(), key=lambda rs: (-rs[1], rs[0]))


def test_sparse_search_matches_reference_okapi_bm25(store):
    for q in ("catalyst yield", "protein structure deep learning", "retrieval augmented scientific",
              "MACE force fields molecular dynamics", "the a with", "zzz nothing", "learning"):
        for k in (1, 3, 30):
            got = store.sparse_search(q, k)
            ref = _reference_bm25(store.chunks, q)[:k]
            assert [r for r, _ in got] == [r for r, _ in ref], (q, k)
            assert all(abs(a - b) < 1e-9 for (_, a), (_, b) in zip(got, ref)), (q, k)


def test_sparse_search_breaks_equal_scores_by_ascending_row():
    from aiscience.knowledge.store import InMemoryVectorStore
    from aiscience.models.embeddings import StubEmbedder
    from aiscience.types import Chunk, Paper
    # rows 3i hold "gamma alpha beta" (a lower score); every other row holds the identical
    # "alpha beta" text, so those rows tie exactly and must rank by ascending row, both through the
    # partition branch (k smaller than the scored set) and through the full sort.
    texts = ["gamma alpha beta" if i % 3 == 0 else "alpha beta" for i in range(60)]
    papers = [Paper(id=f"p{i}", title=t, abstract="") for i, t in enumerate(texts)]
    chunks = [Chunk(id=f"p{i}::1", paper_id=f"p{i}", text=t) for i, t in enumerate(texts)]
    s = InMemoryVectorStore(StubEmbedder(dim=16))
    s.index(papers, chunks)
    tied = [i for i in range(60) if i % 3]
    assert [r for r, _ in s.sparse_search("alpha beta", 2)] == tied[:2]
    assert [r for r, _ in s.sparse_search("alpha beta", 25)] == tied[:25]
    assert [r for r, _ in s.sparse_search("alpha beta", 100)] == tied + list(range(0, 60, 3))


def test_dense_and_sparse_search_nonpositive_k_return_empty(store):
    for k in (0, -1):
        assert store.dense_search("catalyst yield", k) == []
        assert store.sparse_search("catalyst yield", k) == []


def test_query_idf_coverage_reference_values(store):
    import math
    n = store.size                                   # 8 chunks; df(catalyst) = 2, df(zzz) = 0
    idf = lambda df: math.log(1 + (n - df + 0.5) / (df + 0.5))   # noqa: E731
    assert store.query_idf_coverage("catalyst zzz", "a catalyst here") == \
        pytest.approx(idf(2) / (idf(2) + idf(0)))
    assert store.query_idf_coverage("catalyst", "no match") == 0.0
    assert store.query_idf_coverage("catalyst", "Catalyst!") == 1.0
    assert store.query_idf_coverage("", "anything") == 0.0
    assert store.query_idf_coverage("???", "anything") == 0.0


# ---- Zero-norm queries and a noise-robust dense tie-break ----

def test_zero_vector_query_returns_no_dense_hits(store):
    # A query with no [a-z0-9] token embeds to the zero vector under the stub embedder. Returning
    # rows 0..k-1 at score 0.0 would make retrieve() serve the first papers of the corpus.
    from aiscience.knowledge.retrieval import Retriever
    from aiscience.models.gateway import StubLLM
    for q in ("???", "量子化学", "αβγ"):
        assert store.dense_search(q, 3) == []
        assert store.sparse_search(q, 3) == []
        assert Retriever(store, StubLLM()).retrieve(q) == []
    assert store.dense_search("catalyst", 3)                 # a non-zero query still searches


def test_dense_search_all_equal_nonzero_scores_still_returned():
    # Only an all-zero QUERY vector is "no hits"; a non-zero query whose scores all tie is a full tie.
    s = _scored_store([0.0] * 6)
    assert [r for r, _ in s.dense_search("q", 3)] == [0, 1, 2]


def test_dense_tie_break_ignores_float_noise_below_six_decimals():
    # Scores equal to 6 decimals are ties broken by ascending row; a store that recomputes the dot
    # product (Qdrant re-normalises) differs in the 8th digit, so an exact-equality tie-break left the
    # order to float noise. Raw scores are still returned.
    noise = [5e-8, 4e-8, 3e-8, 2e-8, 1e-8, 0.0]
    scores = [0.5 + e for e in noise] + [0.1] * 34          # row 0 is noisily "highest" ... row 5 lowest
    s = _scored_store(scores)
    for k in (3, 6, 40):                                     # partition branch and full-sort branch
        res = s.dense_search("q", k)
        assert [r for r, _ in res] == list(range(min(k, 40)))
        assert res[0][1] == pytest.approx(0.5 + 5e-8, abs=1e-15)
    rev = _scored_store([0.5 + e for e in reversed(noise)] + [0.1] * 34)
    assert [r for r, _ in rev.dense_search("q", 3)] == [0, 1, 2]   # not [5, 4, 3]


# ---- A verified embedding cache ----

class _MockApiEmbedder:
    """Mimics OpenAICompatEmbedder's identity (name, _model, _base_url, _doc_prefix, lazy `dim`).
    Every instance has the SAME static signature, so only the canary can tell two models apart.
    `scale` stands for the model weights; `dim` for its width; `query_down` makes the canary fail."""
    name = "api"
    _model = "nomic-embed-text"
    _base_url = "http://localhost:11434/v1"
    _doc_prefix = "search_document: "

    def __init__(self, scale=0.3, dim=8, query_down=False, offline=False):
        self._dim, self._scale, self.query_down, self.offline = dim, scale, query_down, offline
        self.calls = 0            # document (corpus) embeds
        self.query_calls = 0

    @property
    def dim(self):
        if self.offline:
            raise RuntimeError("endpoint down")
        return self._dim

    def _vecs(self, n):
        import numpy as np
        v = np.zeros((n, self._dim), dtype=np.float32)
        v[:, 0], v[:, 1] = self._scale, 1.0
        return v / np.linalg.norm(v[0])

    def embed(self, texts):
        if self.offline:
            raise RuntimeError("endpoint down")
        self.calls += 1
        return self._vecs(len(texts))

    def embed_query(self, texts):
        self.query_calls += 1
        if self.offline or self.query_down:
            raise RuntimeError("endpoint down")
        return self._vecs(len(texts))


def _emb_files(d):
    return sorted(p.name for p in d.glob("emb-*.npz"))


def test_cache_is_not_written_without_a_canary(papers, tmp_path):
    # A cache written while the canary call failed carried no canary and was then accepted
    # for ANY later model under the same signature: a changed model made 0 embeds and got old vectors.
    import numpy as np

    from aiscience.knowledge.store import InMemoryVectorStore
    chunks = build_chunks(papers)
    a = _MockApiEmbedder(scale=0.1, query_down=True)
    InMemoryVectorStore(a, cache_dir=tmp_path).index(papers, chunks)
    assert a.query_calls == 2                        # canary retried once, then the write is skipped
    assert _emb_files(tmp_path) == []
    b = _MockApiEmbedder(scale=0.9)                  # same tag, different weights
    s = InMemoryVectorStore(b, cache_dir=tmp_path)
    s.index(papers, chunks)
    assert b.calls == 1
    assert np.allclose(s._matrix, b._vecs(len(chunks)))


def test_canaryless_cache_is_a_miss_when_a_canary_is_available(papers, tmp_path):
    import numpy as np

    from aiscience.knowledge.store import InMemoryVectorStore
    chunks = build_chunks(papers)
    InMemoryVectorStore(_MockApiEmbedder(scale=0.1), cache_dir=tmp_path).index(papers, chunks)
    [name] = _emb_files(tmp_path)
    with np.load(tmp_path / name) as z:              # strip the canary: an unverifiable cache
        m = z["m"]
    with open(tmp_path / name, "wb") as f:
        np.savez_compressed(f, m=m)
    b = _MockApiEmbedder(scale=0.9)
    InMemoryVectorStore(b, cache_dir=tmp_path).index(papers, chunks)
    assert b.calls == 1                              # re-embedded, not served the unverified matrix


def test_cache_of_another_width_is_a_miss(papers, tmp_path):
    # A dim-8 cache rehydrated for a dim-16 model, and every dense_search then raised a raw
    # 'matmul: Input operand 1 has a mismatch in its core dimension 0' ValueError.
    from aiscience.knowledge.store import InMemoryVectorStore
    chunks = build_chunks(papers)
    for i, emb in enumerate((_MockApiEmbedder(dim=16), _MockApiEmbedder(dim=16, query_down=True))):
        d = tmp_path / str(i)
        InMemoryVectorStore(_MockApiEmbedder(dim=8), cache_dir=d).index(papers, chunks)
        s = InMemoryVectorStore(emb, cache_dir=d)          # 2nd: no canary, width from the known dim
        s.index(papers, chunks)
        assert emb.calls == 1 and s._matrix.shape[1] == 16
        if not emb.query_down:
            assert s.dense_search("catalyst", 3)


def test_cache_with_non_finite_values_is_a_miss(papers, tmp_path):
    import numpy as np

    from aiscience.knowledge.store import InMemoryVectorStore
    chunks = build_chunks(papers)
    InMemoryVectorStore(_MockApiEmbedder(), cache_dir=tmp_path).index(papers, chunks)
    [name] = _emb_files(tmp_path)
    with np.load(tmp_path / name) as z:
        payload = {"m": z["m"].copy(), "canary": z["canary"]}
    payload["m"][0, 0] = np.nan
    with open(tmp_path / name, "wb") as f:
        np.savez_compressed(f, **payload)
    emb = _MockApiEmbedder()
    s = InMemoryVectorStore(emb, cache_dir=tmp_path)
    s.index(papers, chunks)
    assert emb.calls == 1 and np.isfinite(s._matrix).all()


def test_cache_files_are_named_by_signature_and_superseded_ones_removed(papers, tmp_path):
    # Cache files were never removed (8 files, 78 MB, only the newest reachable).
    import re

    import numpy as np

    from aiscience.knowledge.store import InMemoryVectorStore
    chunks = build_chunks(papers)
    legacy = tmp_path / "emb-0123456789abcdef.npz"           # pre-rename name, unreachable now
    with open(legacy, "wb") as f:
        np.savez_compressed(f, m=np.zeros((1, 8)))
    unrelated = tmp_path / "emb-notes.npz"                    # not a cache name: left alone
    unrelated.write_bytes(b"x")
    emb = _MockApiEmbedder()
    InMemoryVectorStore(emb, cache_dir=tmp_path).index(papers, chunks)
    InMemoryVectorStore(emb, cache_dir=tmp_path).index(papers, chunks[:3])   # another corpus
    files = [f for f in _emb_files(tmp_path) if f != unrelated.name]
    assert len(files) == 1 and re.fullmatch(r"emb-[0-9a-f]{8}-[0-9a-f]{16}\.npz", files[0])
    assert unrelated.exists() and not list(tmp_path.glob("*.tmp"))
    # a different embedder signature keeps its own file
    other = _MockApiEmbedder()
    other._model = "another-model"
    InMemoryVectorStore(other, cache_dir=tmp_path).index(papers, chunks)
    assert len([f for f in _emb_files(tmp_path) if f != unrelated.name]) == 2


def test_offline_rehydrate_is_rechecked_on_first_successful_query(papers, tmp_path):
    # An offline restart with the same model still rehydrates with 0 embeds; once
    # the endpoint answers, the canary is checked once, and a changed model is a clear error naming
    # the cache file instead of silently ranking with the old vectors.
    from aiscience.knowledge.store import InMemoryVectorStore
    chunks = build_chunks(papers)
    InMemoryVectorStore(_MockApiEmbedder(scale=0.1), cache_dir=tmp_path).index(papers, chunks)
    [name] = _emb_files(tmp_path)

    same = _MockApiEmbedder(scale=0.1, offline=True)
    s = InMemoryVectorStore(same, cache_dir=tmp_path)
    s.index(papers, chunks)
    assert same.calls == 0
    same.offline = False                                     # endpoint back, same model
    assert s.dense_search("catalyst", 3)
    assert s.dense_search("catalyst", 3)

    changed = _MockApiEmbedder(scale=0.9, offline=True)
    s = InMemoryVectorStore(changed, cache_dir=tmp_path)
    s.index(papers, chunks)
    assert changed.calls == 0
    changed.offline = False                                  # endpoint back, DIFFERENT model
    with pytest.raises(RuntimeError, match=name):
        s.dense_search("catalyst", 3)
    with pytest.raises(RuntimeError, match=name):           # stays refused, never ranks stale rows
        s.max_similarity("catalyst")
    assert _emb_files(tmp_path) == []                        # the stale file is removed


def test_offline_cache_check_wording_distinguishes_missing_fingerprint_from_changed_model(
        papers, tmp_path):
    # A canary-less file accepted offline could not be verified; the error must say that, not claim
    # the model changed. A real canary mismatch keeps the 'produces different vectors' wording.
    import numpy as np

    from aiscience.knowledge.store import InMemoryVectorStore
    chunks = build_chunks(papers)
    InMemoryVectorStore(_MockApiEmbedder(scale=0.1), cache_dir=tmp_path).index(papers, chunks)
    [name] = _emb_files(tmp_path)
    with np.load(tmp_path / name) as z:                       # strip the canary
        m = z["m"]
    with open(tmp_path / name, "wb") as f:
        np.savez_compressed(f, m=m)
    emb = _MockApiEmbedder(scale=0.1, offline=True)           # even the SAME model cannot vouch for it
    s = InMemoryVectorStore(emb, cache_dir=tmp_path)
    s.index(papers, chunks)
    assert emb.calls == 0
    emb.offline = False
    with pytest.raises(RuntimeError) as ei:
        s.dense_search("catalyst", 3)
    msg = str(ei.value)
    assert name in msg and "no stored fingerprint" in msg and "could not be verified" in msg
    assert "deleted" in msg and "restart" in msg and "different vectors" not in msg
    assert _emb_files(tmp_path) == []

    InMemoryVectorStore(_MockApiEmbedder(scale=0.1), cache_dir=tmp_path).index(papers, chunks)
    [name] = _emb_files(tmp_path)
    changed = _MockApiEmbedder(scale=0.9, offline=True)
    s = InMemoryVectorStore(changed, cache_dir=tmp_path)
    s.index(papers, chunks)
    changed.offline = False
    with pytest.raises(RuntimeError) as ei:
        s.dense_search("catalyst", 3)
    msg = str(ei.value)
    assert name in msg and "produces different vectors" in msg and "no stored fingerprint" not in msg


def test_offline_cache_check_blocks_concurrent_queries_until_the_verdict(papers, tmp_path):
    # The pending check was cleared BEFORE the slow probe ran, so a second query arriving while the
    # first was still probing saw nothing pending and ranked with the stale matrix. Both must refuse.
    import threading

    from aiscience.knowledge.store import InMemoryVectorStore

    class _SlowProbe(_MockApiEmbedder):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.probe_calls = 0
            self.probing = threading.Event()
            self.release = threading.Event()

        def probe(self, text):
            if self.offline:
                raise RuntimeError("endpoint down")
            self.probe_calls += 1
            self.probing.set()
            assert self.release.wait(10)
            return self._vecs(1)[0]

    chunks = build_chunks(papers)
    InMemoryVectorStore(_MockApiEmbedder(scale=0.1), cache_dir=tmp_path).index(papers, chunks)
    emb = _SlowProbe(scale=0.9, offline=True)                 # model B, endpoint down at index time
    s = InMemoryVectorStore(emb, cache_dir=tmp_path)
    s.index(papers, chunks)
    assert emb.calls == 0
    emb.offline = False

    out: dict[str, object] = {}

    def run(tag):
        try:
            out[tag] = s.dense_search("catalyst", 3)
        except RuntimeError as e:                             # noqa: PERF203
            out[tag] = e

    t1 = threading.Thread(target=run, args=("t1",))
    t1.start()
    assert emb.probing.wait(10)                               # t1 is inside the slow probe
    t2 = threading.Thread(target=run, args=("t2",))
    t2.start()
    t2.join(0.5)                                              # old code: t2 ranks stale rows here
    emb.release.set()
    t1.join(10)
    t2.join(10)
    assert not t1.is_alive() and not t2.is_alive()
    for tag in ("t1", "t2"):
        assert isinstance(out[tag], RuntimeError), f"{tag} returned rows: {out[tag]!r}"
        assert "produces different vectors" in str(out[tag])
    assert emb.probe_calls == 1                               # checked exactly once


def test_dense_search_query_width_mismatch_is_a_clear_error(papers):
    from aiscience.knowledge.store import InMemoryVectorStore
    emb = _MockApiEmbedder(dim=8)
    s = InMemoryVectorStore(emb)
    s.index(papers, build_chunks(papers))
    emb._dim = 16                                            # the model behind the endpoint changed
    with pytest.raises(RuntimeError, match="8-dim"):
        s.dense_search("catalyst", 3)


def test_index_rejects_an_embedder_that_drops_rows(papers, tmp_path):
    # A short matrix was accepted (a (3, d) matrix for 6 chunks), so dense rows no longer
    # matched their chunks and search returned the wrong chunk at full score.
    from aiscience.knowledge.store import InMemoryVectorStore

    class _Short(_MockApiEmbedder):
        def embed(self, texts):
            return super().embed(texts)[: len(texts) // 2]

    chunks = build_chunks(papers)
    for cache_dir in (None, tmp_path):
        with pytest.raises(RuntimeError, match="rows"):
            InMemoryVectorStore(_Short(), cache_dir=cache_dir).index(papers, chunks)
    assert _emb_files(tmp_path) == []                        # nothing cached


def test_canary_uses_the_embedders_cheap_probe(papers, tmp_path):
    # The canary went through embed_query (post_json's 4 attempts at 120 s on a hung endpoint);
    # an embedder with probe() is asked once through it instead.
    import numpy as np

    from aiscience.knowledge.store import InMemoryVectorStore

    class _Probed(_MockApiEmbedder):
        probes = 0

        def probe(self, text):
            self.probes += 1
            return self._vecs(1)[0]

    emb = _Probed()
    InMemoryVectorStore(emb, cache_dir=tmp_path).index(papers, build_chunks(papers))
    assert emb.probes == 1 and emb.query_calls == 0
    emb2 = _Probed()
    InMemoryVectorStore(emb2, cache_dir=tmp_path).index(papers, build_chunks(papers))
    assert emb2.calls == 0 and emb2.probes == 1 and emb2.query_calls == 0
    with np.load(tmp_path / _emb_files(tmp_path)[0]) as z:
        assert z["canary"].shape == (8,)


def test_cache_temp_file_is_unique_per_thread(papers, tmp_path, monkeypatch):
    import os
    import threading

    from aiscience.knowledge import store as store_mod
    seen = []
    real = os.replace
    monkeypatch.setattr(store_mod.os, "replace", lambda a, b: (seen.append(str(a)), real(a, b)))
    store_mod.InMemoryVectorStore(_MockApiEmbedder(), cache_dir=tmp_path).index(papers, build_chunks(papers))
    assert seen and f".{os.getpid()}.{threading.get_ident()}.tmp" in seen[0]
