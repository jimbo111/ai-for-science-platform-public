"""The HTTP API is a product surface — it must carry the same trust signals the CLI does."""
from __future__ import annotations

import pytest

from aiscience.types import Answer, Chunk, Claim, Hit, Hypothesis, Paper


def _degraded_answer():
    """An answer whose RCS relevance scoring failed: `degraded` and `relevance_unverified` are
    set by RCS relevance-scoring failures (a reranker that raises is absorbed in
    `_apply_reranker` and sets neither flag; it sets `reranker_failed`). The answer is grounded
    in the top retrieved passages, but relevance-to-question could never be assessed."""
    a = Answer(question="q", text="Some claim [P1].", hits=[])
    a.claims = [Claim(text="Some claim [P1].", passage_id="c1", supported=True)]
    a.degraded = True
    a.relevance_unverified = True
    a.degraded_reason = "HTTPStatusError: HTTP 404 from http://llm/v1: model not found"
    return a


def _hit(i: int) -> Hit:
    p = Paper(id=f"p{i}", title=f"Paper {i}", abstract="text", year=2020, arxiv_id=str(i),
              url=f"https://arxiv.org/abs/{i}")
    return Hit(chunk=Chunk(id=f"p{i}::1", paper_id=p.id, text="text"), paper=p, score=1.0 / i)


def _ask_with(monkeypatch, answer):
    pytest.importorskip("fastapi")
    from aiscience import api

    class FakeCop:
        def ask(self, q, k=6):
            return answer

    monkeypatch.setattr(api, "_cop", lambda: FakeCop())
    return api.ask(api.AskReq(question="q"))


def test_ask_response_carries_degradation_flags(monkeypatch):
    body = _ask_with(monkeypatch, _degraded_answer())
    # Without these, an API consumer sees 100% confidence and no hint that the
    # relevance floor never ran — the exact hole the CLI warns about loudly.
    assert body["degraded"] is True
    assert body["relevance_unverified"] is True
    assert body["degraded_reason"].startswith("HTTPStatusError: HTTP 404")


def test_ask_response_carries_verifier_and_reranker_state(monkeypatch):
    a = _degraded_answer()
    a.verifier, a.verifier_failures = "llm", 2
    a.reranker, a.reranker_failed = "cross-encoder", True
    body = _ask_with(monkeypatch, a)
    assert body["verifier"] == "llm" and body["verifier_failures"] == 2
    assert body["reranker"] == "cross-encoder" and body["reranker_failed"] is True
    assert body["claims"] == 1


def test_refusal_has_no_claims_and_cites_no_source(monkeypatch):
    a = Answer(question="q", text="The corpus does not cover this question.", hits=[_hit(1), _hit(2)])
    body = _ask_with(monkeypatch, a)
    assert body["claims"] == 0 and body["grounding"] == 0.0
    assert [s["cited"] for s in body["sources"]] == [False, False]


def test_sources_cited_through_ranges_groups_and_parentheses(monkeypatch):
    hits = [_hit(i) for i in range(1, 6)]
    a = Answer(question="q", text="A [P1-P2]. B [P4, P1]. C (P3). D (P9).", hits=hits)
    a.claims = [Claim(text="A", passage_id="c1", supported=True)]
    body = _ask_with(monkeypatch, a)
    assert [s["cited"] for s in body["sources"]] == [True, True, True, True, False]


@pytest.mark.parametrize("generator, degraded", [("llm", False), ("extractive", False),
                                                  ("extractive-fallback:empty-completion", True)])
def test_hypothesize_reports_the_path_that_ran(monkeypatch, generator, degraded):
    pytest.importorskip("fastapi")
    from aiscience import api

    class FakeCop:
        def hypothesize(self, goal, n=5):
            return [Hypothesis(statement="s", rationale="r", generator=generator)]

    monkeypatch.setattr(api, "_cop", lambda: FakeCop())
    body = api.hypothesize(api.HypReq(goal="g"))
    assert body["generator"] == generator and body["degraded"] is degraded


def test_hypothesize_with_a_failing_llm_is_degraded(tmp_path, monkeypatch):
    """A real Copilot whose LLM raises: the hypotheses are the extractive fallback and the
    response says so."""
    pytest.importorskip("fastapi")
    import dataclasses
    import json

    from conftest import _PAPERS

    from aiscience import api
    from aiscience.app import Copilot
    from aiscience.config import Settings

    recs = [{**dataclasses.asdict(p), "categories": list(p.categories), "authors": list(p.authors)}
            for p in _PAPERS]
    corpus = tmp_path / "papers.json"
    corpus.write_text(json.dumps(recs), encoding="utf-8")
    cop = Copilot(Settings(corpus_path=corpus, data_dir=tmp_path / "data"))

    def down(*a, **kw):
        raise ConnectionError("llm down")

    monkeypatch.setattr(cop.hypotheses.llm, "name", "custom", raising=False)
    monkeypatch.setattr(cop.hypotheses.llm, "complete", down)
    monkeypatch.setattr(api, "_cop", lambda: cop)
    body = api.hypothesize(api.HypReq(goal="catalyst yield", n=2))
    assert body["hypotheses"], body
    assert body["degraded"] is True and body["generator"].startswith("extractive-fallback")
