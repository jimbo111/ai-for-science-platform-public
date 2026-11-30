"""Iterative self-feedback / claim-repair loop (architecture 03 §1 OpenScholar, §3 step 3).

For a REAL generator that emits an unverifiable (fabricated) claim, re-retrieve with a
claim-derived query and regenerate, accepting only a strict reduction in unverified claims
that keeps at least as many grounded claims, bounded by AISCI_REFINE_ROUNDS. The extractive stub never fabricates, so it never enters the
loop — keyless behaviour and the 16/16 integrity gate are structurally untouched.
"""
from __future__ import annotations

from aiscience.knowledge.retrieval import RetrievalDiag, Retriever
from aiscience.models.gateway import StubLLM


class _FabThenFixLLM:
    """A real-ish generator: fabricates on the first compose, then (given another attempt) returns
    a grounded sentence. name != 'stub' so the refine loop engages."""
    name = "openai"

    def __init__(self):
        self.calls = 0

    def complete(self, prompt, **k):
        self.calls += 1
        if self.calls == 1:
            return "Zqxwv fabricated unrelated assertion [P1]."           # grounded in nothing
        return "bayesian optimization improves reaction yield [P1]."       # overlaps paper 1 -> grounded

    def score_relevance(self, q, p):
        return 8.0

    def summarize_for_query(self, q, p, max_words=60):
        return p[:80]


def test_refine_repairs_a_fabricated_claim(store):
    llm = _FabThenFixLLM()
    r = Retriever(store, llm, refine_rounds=2)
    ans = r.answer("bayesian optimization for catalyst yield", k_final=4)
    assert llm.calls >= 2                              # the loop regenerated
    assert ans.unverified == []                        # the fabrication was repaired
    assert ans.confidence == 1.0


def test_refine_off_by_default_is_a_single_pass(store):
    # default refine_rounds=0 -> exactly one generation, no self-feedback (opt-in feature)
    llm = _FabThenFixLLM()
    ans = Retriever(store, llm).answer("bayesian optimization for catalyst yield", k_final=4)
    assert llm.calls == 1                              # no repair attempted
    assert ans.unverified                              # the fabrication stays flagged


def test_refine_is_noop_for_the_extractive_stub(store):
    # the stub is extractive (never fabricates) -> the loop must not engage even if enabled.
    ans = Retriever(store, StubLLM(), refine_rounds=3).answer("bayesian optimization", k_final=4)
    assert ans.unverified == []                        # extractive answer is already grounded


# --- _refine must not trade grounded claims for a worse completion --------------------
_GROUNDED = "bayesian optimization improves reaction yield [P1]."
_FIRST = (_GROUNDED + " Zqxwv fabricated unrelated assertion [P1]."
          " Plorbix quantum frobnicator glows brightly [P2].")


class _ScriptLLM:
    """First compose: one grounded and two fabricated sentences. Later composes: `second`."""
    name = "openai"

    def __init__(self, second):
        self.second, self.calls = second, 0

    def complete(self, prompt, **k):
        self.calls += 1
        return _FIRST if self.calls == 1 else self.second

    def score_relevance(self, q, p):
        return 8.0

    def summarize_for_query(self, q, p, max_words=60):
        return p[:80]


def _grounded(ans):
    return [c for c in ans.claims if c.supported]


import pytest  # noqa: E402


@pytest.mark.parametrize("second", ["The context does not answer the question.",
                                    "Zqx frobnicates the moon [P1]."])
def test_refine_rejects_a_less_grounded_completion(store, second):
    llm = _ScriptLLM(second)
    ans = Retriever(store, llm, refine_rounds=1).answer("bayesian optimization for catalyst yield",
                                                        k_final=4)
    assert llm.calls == 2                                  # the loop did try again
    assert "bayesian optimization improves reaction yield" in ans.text
    assert len(_grounded(ans)) == 1                        # the grounded claim survived
    assert len(ans.unverified) == 2                        # the first answer is kept as it was


def test_refine_treats_an_empty_completion_as_a_failure(store):
    llm = _ScriptLLM("")
    ans = Retriever(store, llm, refine_rounds=1).answer("bayesian optimization for catalyst yield",
                                                        k_final=4)
    assert ans.text.strip()                                # never an empty answer
    assert _grounded(ans)
    assert ans.degraded                                    # the generator failed: say so


def test_refine_carries_sub_retrieval_failures(store):
    llm = _FabThenFixLLM()
    r = Retriever(store, llm, refine_rounds=1)
    orig, seen = r._retrieve, []

    def _retrieve(q, **kw):
        hits, diag = orig(q, **kw)
        seen.append(q)
        return hits, (RetrievalDiag(rcs_failures=4) if len(seen) > 1 else diag)   # sub-retrieval lost 4

    r._retrieve = _retrieve
    ans = r.answer("bayesian optimization for catalyst yield", k_final=4)
    assert len(seen) == 2 and ans.unverified == []         # the refinement was accepted
    assert ans.rcs_failures == 4
    assert ans.degraded is True


def test_empty_completion_falls_back_to_extractive(store):
    r = Retriever(store, _ScriptLLM(""))
    r.llm.calls = 1                                        # next completion is the empty one
    text, degraded, reason = r._compose_grounded("q", r.retrieve("bayesian optimization", k_final=2))
    assert text.strip() and degraded is True and reason == "empty completion"
