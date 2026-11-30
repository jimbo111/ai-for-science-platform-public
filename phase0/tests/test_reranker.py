"""Cross-encoder reranker seam — architecture 03 §1 (Retrieve -> RERANK -> RCS).

Phase 0 shipped WITHOUT a dedicated cross-encoder (the RCS relevance doubled as the reranker).
Keyless the default is a NO-OP pass-through (a lexical keyless reranker was measured net-negative
on the CONCEPT metric — it trades hit@5 for hit@1), so we do not ship one; a real cross-encoder is
opt-in via AISCI_RERANK. Measured on the 67,713-paper corpus, three cross-encoders lowered probe
top-1 at the fused stage (exact hit@1 10 of 15 against 7, 6 and 5), so these tests pin the seam's
mechanics and its failure reporting, not a quality lift.
"""
from __future__ import annotations

import sys

import pytest

from aiscience.knowledge.retrieval import Retriever
from aiscience.models.gateway import StubLLM


class _MockCE:
    """A fake cross-encoder that scores a passage by presence of a target token (higher = better)."""
    name = "cross-encoder"

    def __init__(self, target: str):
        self.target = target

    def rerank(self, query: str, passages: list[str]) -> list[float]:
        return [3.0 if self.target in p.lower() else -3.0 for p in passages]


class _BrokenCE:
    name = "cross-encoder"

    def rerank(self, query, passages):
        raise RuntimeError("model server down")


def test_noop_reranker_is_identity():
    from aiscience.knowledge.reranker import NoOpReranker
    r = NoOpReranker()
    assert r.name == "none"
    assert r.rerank("q", ["a", "b", "c"]) == [0.0, 0.0, 0.0]   # all-equal -> stable sort keeps fused order
    assert r.rerank("q", []) == []


def test_build_reranker_defaults_to_noop(monkeypatch):
    from aiscience.config import Settings
    from aiscience.knowledge.reranker import NoOpReranker, build_reranker
    monkeypatch.delenv("AISCI_RERANK", raising=False)
    assert isinstance(build_reranker(Settings()), NoOpReranker)   # keyless default


def test_build_reranker_falls_back_when_model_unavailable(monkeypatch):
    # requested but sentence-transformers missing -> graceful no-op, never a crash. The import is
    # made to fail explicitly so the test never reaches the network on a machine that has the extra.
    from aiscience.config import Settings
    from aiscience.knowledge.reranker import NoOpReranker, build_reranker
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    monkeypatch.setenv("AISCI_RERANK", "cross-encoder")
    monkeypatch.setenv("AISCI_RERANK_MODEL", "definitely-not-a-real/model-#####")
    assert isinstance(build_reranker(Settings()), NoOpReranker)


def _inject_fake_cross_encoder(monkeypatch):
    """Make `from sentence_transformers import CrossEncoder` return a fake recording the model id
    and every predict() input, scoring each pair by passage length (numpy float32, as the real
    model returns)."""
    import types

    import numpy as np

    fake = types.ModuleType("sentence_transformers")
    record = {"model": None, "predict": []}

    class _FakeCE:
        def __init__(self, model, *a, **k):
            record["model"] = model

        def predict(self, pairs, **kwargs):
            pairs = list(pairs)
            record["predict"].append(pairs)
            return np.array([float(len(p)) for _, p in pairs], dtype=np.float32)

    fake.CrossEncoder = _FakeCE
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake)
    return record


def test_cross_encoder_reranker_sends_query_passage_pairs(monkeypatch):
    # AISCI_RERANK=cross-encoder had no test that ran CrossEncoderReranker itself
    from aiscience.knowledge.reranker import CrossEncoderReranker
    rec = _inject_fake_cross_encoder(monkeypatch)
    r = CrossEncoderReranker("some/reranker")
    assert rec["model"] == "some/reranker" and r.name == "cross-encoder"
    scores = r.rerank("q", ["a", "bb"])
    assert rec["predict"] == [[("q", "a"), ("q", "bb")]]        # (query, passage) order, per passage
    assert scores == [1.0, 2.0] and all(type(x) is float for x in scores)
    assert r.rerank("q", []) == [] and len(rec["predict"]) == 1  # empty input never calls the model


def test_build_reranker_builds_the_cross_encoder_when_available(monkeypatch):
    from aiscience.config import Settings
    from aiscience.knowledge.reranker import CrossEncoderReranker, build_reranker
    rec = _inject_fake_cross_encoder(monkeypatch)
    monkeypatch.setenv("AISCI_RERANK", "ce")                     # alias of cross-encoder
    monkeypatch.setenv("AISCI_RERANK_MODEL", "some/reranker")
    rr = build_reranker(Settings())
    assert isinstance(rr, CrossEncoderReranker) and rec["model"] == "some/reranker"


def test_reranker_promotes_the_targeted_passage(store):
    # the SEAM works: a cross-encoder that scores the protein passage highest promotes that
    # paper to #1 even when the lexical fused order (paraphrase query) ranked it lower. This is
    # the exact mechanism behind the real-model retrieval lift.
    r = Retriever(store, StubLLM(), reranker=_MockCE("protein"))
    hits = r.retrieve("how do models fold amino acid chains into 3d shapes", k_final=4, rcs=False)
    assert hits[0].paper.id == "arxiv:4"                          # promoted by the cross-encoder


@pytest.mark.parametrize("rcs", [False, True])
def test_noop_reranker_is_behaviorally_identical_to_none(store, rcs):
    # keyless: the NoOp reranker the builder returns must reproduce the no-reranker order EXACTLY
    from aiscience.knowledge.reranker import NoOpReranker
    q = "bayesian optimization catalyst yield"
    base = Retriever(store, StubLLM()).retrieve(q, k_final=4, rcs=rcs)
    seamed = Retriever(store, StubLLM(), reranker=NoOpReranker()).retrieve(q, k_final=4, rcs=rcs)
    assert [h.chunk.id for h in base] == [h.chunk.id for h in seamed]


def test_broken_reranker_degrades_to_fused_order(store):
    # a reranker that raises must not crash retrieval — fall back to the fused order.
    q = "bayesian optimization catalyst yield"
    base = Retriever(store, StubLLM()).retrieve(q, k_final=4, rcs=False)
    broken = Retriever(store, StubLLM(), reranker=_BrokenCE()).retrieve(q, k_final=4, rcs=False)
    assert [h.paper.id for h in broken] == [h.paper.id for h in base]


class _BigCE:
    """Scores 'big'-paper chunks highest, so they fill the RERANK_TOP window."""
    name = "cross-encoder"
    def rerank(self, q, passages):
        return [1.0 if "big" in p else 0.0 for p in passages]


class _NaNCE:
    """Emits NaN for the first candidate (fp16 overflow / degenerate pair) and finite for the rest."""
    name = "cross-encoder"
    def rerank(self, q, passages):
        return [float("nan")] + [float(len(passages) - i) for i in range(1, len(passages))]


def _multi_chunk_store():
    from aiscience.knowledge.store import InMemoryVectorStore
    from aiscience.models.embeddings import StubEmbedder
    from aiscience.types import Chunk, Paper
    papers, chunks = [], []
    for pid in ("B1", "B2"):                       # 2 papers x 9 chunks = 18 chunks -> fill top-20
        papers.append(Paper(id=pid, title=pid, abstract="shared", year=2020, arxiv_id=pid))
        chunks += [Chunk(id=f"{pid}::{o}", paper_id=pid, text="big shared text", ordinal=o) for o in range(9)]
    for i in range(8):                             # 8 single-chunk small papers
        pid = f"S{i}"
        papers.append(Paper(id=pid, title=pid, abstract="shared", year=2020, arxiv_id=pid))
        chunks.append(Chunk(id=f"{pid}::0", paper_id=pid, text="small shared text", ordinal=0))
    s = InMemoryVectorStore(StubEmbedder(dim=64))  # 26 chunks <= 30 -> all are candidates
    s.index(papers, chunks)
    return s


def test_reranker_truncation_is_dedup_aware():
    from aiscience.knowledge.retrieval import Retriever
    from aiscience.models.gateway import StubLLM
    hits = Retriever(_multi_chunk_store(), StubLLM(), reranker=_BigCE()).retrieve("shared", k_final=6, rcs=False)
    assert len({h.paper.id for h in hits}) == 6      # not starved to 2-4 by the top-20-chunk cut


def test_reranker_nan_score_does_not_displace_real_hits():
    from aiscience.knowledge.retrieval import Retriever
    from aiscience.models.gateway import StubLLM
    hits = Retriever(_multi_chunk_store(), StubLLM(), reranker=_NaNCE()).retrieve("shared", k_final=6, rcs=False)
    assert len(hits) == 6                            # no crash, still returns k_final papers


# --- Report the reranker that ran and flag its failures --------------------------
_Q = "bayesian optimization catalyst yield"


class _NoneCE:
    """Returns a non-numeric score per passage (a broken model wrapper)."""
    name = "cross-encoder"

    def rerank(self, q, passages):
        return [None] * len(passages)


class _ShortCE:
    """Returns one score too few (a misbehaving reranker)."""
    name = "cross-encoder"

    def rerank(self, q, passages):
        return [1.0] * (len(passages) - 1)


def test_unavailable_cross_encoder_says_why_without_mutating_settings(monkeypatch):
    from aiscience.config import Settings
    from aiscience.knowledge.reranker import NoOpReranker, build_reranker
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)   # import fails
    monkeypatch.setenv("AISCI_RERANK", "cross-encoder")
    s = Settings()
    before = dict(vars(s))
    rr = build_reranker(s)
    assert isinstance(rr, NoOpReranker) and rr.name == "none"
    assert rr.load_error.startswith(("ImportError", "ModuleNotFoundError"))
    assert vars(s) == before                                    # Settings are read, not changed
    assert "rerank=cross-encoder->none" in s.summary(rerank_effective=rr.name)   # effective mode
    assert NoOpReranker().load_error == ""                      # nothing requested, nothing failed


def test_non_numeric_reranker_scores_keep_the_fused_order(store):
    base = Retriever(store, StubLLM()).retrieve(_Q, k_final=4, rcs=False)
    r = Retriever(store, StubLLM(), reranker=_NoneCE())
    hits = r.retrieve(_Q, k_final=4, rcs=False)                 # a non-numeric score does not raise
    assert [h.chunk.id for h in hits] == [h.chunk.id for h in base]
    assert all(h.rerank == 0.0 for h in hits)
    assert r.last_rcs_failures == 1                             # the reranker failure is counted


@pytest.mark.parametrize("ce", [_BrokenCE, _NoneCE, _ShortCE])
def test_failed_reranker_marks_the_answer_degraded(store, ce):
    base = Retriever(store, StubLLM()).answer(_Q, k_final=4)
    ans = Retriever(store, StubLLM(), reranker=ce()).answer(_Q, k_final=4)
    assert ans.reranker == "cross-encoder"
    assert ans.reranker_failed is True
    assert ans.degraded is True                                 # was False: the failure was swallowed
    assert ans.rcs_failures == 1
    assert ans.degraded_reason.startswith("reranker: ")
    assert [h.chunk.id for h in ans.hits] == [h.chunk.id for h in base.hits]   # no ranking change
    assert base.degraded is False and base.reranker == "none" and base.reranker_failed is False


def test_broken_reranker_reason_names_the_error(store):
    ans = Retriever(store, StubLLM(), reranker=_BrokenCE()).answer(_Q, k_final=4)
    assert ans.degraded_reason == "reranker: RuntimeError: model server down"


def test_working_reranker_is_named_and_not_degraded(store):
    ans = Retriever(store, StubLLM(), reranker=_MockCE("protein")).answer(_Q, k_final=4)
    assert ans.reranker == "cross-encoder" and ans.reranker_failed is False
    assert ans.degraded is False and ans.rcs_failures == 0 and ans.degraded_reason == ""


def test_reranker_window_bounds_the_rcs_calls():
    # with rcs=True, relevance is scored only for the RERANK_TOP window (extended until it covers
    # k_final papers), not for the whole fused pool
    class _CountingLLM(StubLLM):
        calls = 0

        def score_relevance(self, q, p):
            type(self).calls += 1
            return super().score_relevance(q, p)

    store = _multi_chunk_store()                                # 26 candidate chunks
    hits = Retriever(store, _CountingLLM(), reranker=_BigCE()).retrieve("shared", k_final=6)
    assert len({h.paper.id for h in hits}) == 6
    # 18 'big' chunks (2 papers) + 2 small reach RERANK_TOP=20 with 4 papers; 2 more small ones
    # reach k_final=6 papers -> a 22-chunk window of the 26 candidates
    assert _CountingLLM.calls == 22
