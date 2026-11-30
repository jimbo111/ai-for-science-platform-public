"""Retrieval diagnostics reach the Answer.

A bad key, a wrong model name and an outage each report their cause instead of ending as the same
extractive fallback. `_retrieve` returns a `RetrievalDiag`, `_compose_grounded` returns a reason,
and `answer()` puts the first one in `Answer.degraded_reason`. `_refine` does not retry an answer whose claims the verifier
could not check.
"""
from __future__ import annotations

import httpx

from aiscience.knowledge.retrieval import RetrievalDiag, Retriever
from aiscience.models.gateway import OpenAICompatLLM, StubLLM

_Q = "bayesian optimization for catalyst yield"
_BODY = '{"error": {"message": "model \\"qwen\\" not found, try pulling it first"}}'


def _llm_404() -> OpenAICompatLLM:
    llm = OpenAICompatLLM("http://localhost:11434/v1", "qwen")
    llm._client = httpx.Client(
        transport=httpx.MockTransport(lambda req: httpx.Response(404, text=_BODY)),
        base_url="http://localhost:11434/v1")
    return llm


def test_http_404_cause_reaches_the_answer(store):
    ans = Retriever(store, _llm_404()).answer(_Q, k_final=3)
    assert ans.degraded is True
    assert ans.degraded_reason.startswith("HTTPStatusError: HTTP 404")
    assert "not found" in ans.degraded_reason                  # the server's own text survives
    assert len(ans.degraded_reason) <= 300
    assert ans.text.strip()                                     # still answers, extractively


def test_retrieve_returns_a_diag(store):
    hits, diag = Retriever(store, StubLLM())._retrieve(_Q, k_final=3)
    assert hits and diag == RetrievalDiag()
    assert diag.failures == 0
    assert Retriever(store, StubLLM())._retrieve(_Q, k_final=0) == ([], RetrievalDiag())


def test_retrieval_diag_failures_counts_the_reranker_once():
    assert RetrievalDiag(rcs_failures=2, rerank_failed=True).failures == 3
    assert RetrievalDiag(rcs_failures=2).failures == 2


def test_rcs_failure_reason_has_type_and_message(store):
    class _Down(StubLLM):
        def score_relevance(self, q, p):
            raise RuntimeError("relevance model unavailable")

    r = Retriever(store, _Down())
    hits, diag = r._retrieve(_Q, k_final=3)
    assert diag.rcs_failures > 0 and diag.rerank_failed is False
    assert diag.reason == "RuntimeError: relevance model unavailable"
    ans = r.answer(_Q, k_final=3)
    assert ans.degraded and ans.degraded_reason == "RuntimeError: relevance model unavailable"


def test_rcs_map_collects_truncated_errors(store):
    r = Retriever(store, StubLLM())
    hits = r.retrieve(_Q, k_final=2)
    errors: list[str] = []

    def boom(h):
        raise ValueError("x" * 1000)

    assert r._rcs_map(hits, boom, errors) == len(hits)
    assert len(errors) == len(hits)
    assert all(e.startswith("ValueError: x") and len(e) == 300 for e in errors)
    assert r._rcs_map(hits, boom) == len(hits)                  # the list is optional


def test_compose_grounded_returns_the_reason(store):
    class _Raises(StubLLM):
        name = "openai"

        def complete(self, prompt, **k):
            raise RuntimeError("LLM returned no choices")

    r = Retriever(store, _Raises())
    hits = r.retrieve(_Q, k_final=2)
    text, degraded, reason = r._compose_grounded(_Q, hits)
    assert text.strip() and degraded is True
    assert reason == "RuntimeError: LLM returned no choices"
    assert Retriever(store, StubLLM())._compose_grounded(_Q, hits)[1:] == (False, "")
    assert r._compose(_Q, hits) == text                         # back-compat: text only


def test_synthesis_reason_reaches_the_answer(store):
    class _Empty(StubLLM):
        name = "openai"

        def complete(self, prompt, **k):
            return "   "

    ans = Retriever(store, _Empty()).answer(_Q, k_final=3)
    assert ans.degraded and ans.degraded_reason == "empty completion"


# --- No refinement of an answer the verifier could not check ------------------------------
class _FabLLM:
    """A non-stub writer whose answer the verifier cannot ground, so refine would engage."""
    name = "openai"

    def __init__(self):
        self.calls = 0

    def complete(self, prompt, **k):
        self.calls += 1
        return "Zqxwv fabricated unrelated assertion [P1]."

    def score_relevance(self, q, p):
        return 8.0

    def summarize_for_query(self, q, p, max_words=60):
        return p[:80]


class _DeadJudge:
    name = "openai"

    def complete(self, prompt, **k):
        raise ConnectionError("judge endpoint down")


def _dead_verifier():
    from aiscience.models.verifier import LLMVerifier
    return LLMVerifier(_DeadJudge())


def test_refine_skips_an_answer_with_verifier_failures(store):
    llm = _FabLLM()
    r = Retriever(store, llm, verifier=_dead_verifier(), refine_rounds=2)
    seen = []
    orig = r._retrieve

    def _spy(q, **kw):
        seen.append(q)
        return orig(q, **kw)

    r._retrieve = _spy
    ans = r.answer(_Q, k_final=3)
    assert ans.verifier_failures > 0 and ans.degraded
    assert len(seen) == 1 and llm.calls == 1                   # no sub-retrieval, no regeneration


def test_refine_still_runs_with_a_working_verifier(store):
    llm = _FabLLM()
    r = Retriever(store, llm, refine_rounds=1)
    seen = []
    orig = r._retrieve

    def _spy(q, **kw):
        seen.append(q)
        return orig(q, **kw)

    r._retrieve = _spy
    ans = r.answer(_Q, k_final=3)
    assert ans.verifier_failures == 0 and ans.unverified
    assert len(seen) == 2                                       # the refine round ran
