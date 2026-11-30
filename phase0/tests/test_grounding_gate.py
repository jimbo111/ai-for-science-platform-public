"""Grounding-integrity gate IN PYTEST.

eval/run_grounding_check.py is the full-corpus CI gate, a standalone script that indexes the
whole corpus (191,492 chunks with the stub models on the 67,708-paper corpus with abstracts,
measured 2026-11-26) and is not part of the pytest run. This file
checks the same kind of invariants on the four-paper fixture corpus: cites resolve, provenance
(every passage's tokens come from its own paper), every claim attributed, every claim verified;
and the adversarial guards: gibberish floor, blank-safe, and fabricated, negated and mis-cited
claims flagged through `verify_answer(..., attribute=True)` with the retriever's verifier (the
stub here, since the fixture retriever has none configured). It also runs the script's own
`integrity(..., extractive=True)` and `adversarial_claims` on fixture data, so the gate logic is
tested, not just restated, including the wrong-citation case under a meaning-aware verifier, when
the relevance floor is gated, and that the tie/lead code makes no extra model call under a real LLM.
"""
from __future__ import annotations

import importlib.util
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

import aiscience.models.verifier as verifier_mod
from aiscience.knowledge.citations import verify_answer
from aiscience.knowledge.ingest import build_chunks
from aiscience.knowledge.retrieval import Retriever
from aiscience.knowledge.store import InMemoryVectorStore
from aiscience.models.embeddings import StubEmbedder
from aiscience.models.gateway import StubLLM
from aiscience.types import Answer, Paper

_GATE = Path(__file__).resolve().parents[1] / "eval" / "run_grounding_check.py"
_TOK = re.compile(r"[a-z0-9]+")


def _gate():
    spec = importlib.util.spec_from_file_location("run_grounding_check_under_test", _GATE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _toks(s: str) -> set[str]:
    return set(_TOK.findall((s or "").lower()))


def _integrity_ok(ans: Answer, papers: dict) -> bool:
    cites_resolve = all(h.paper.id in papers and h.paper.cite_key for h in ans.hits)
    provenance = all(_toks(h.chunk.text) <= _toks(h.paper.title + " " + h.paper.abstract)
                     for h in ans.hits)
    all_cited = bool(ans.claims) and all(c.passage_id is not None for c in ans.claims)
    verified = not ans.unverified
    return cites_resolve and provenance and all_cited and verified


def _hit(retriever, query: str, paper_id: str):
    return next(h for h in retriever.retrieve(query, k_final=4) if h.paper.id == paper_id)


def _verify(retriever, hits, text: str) -> Answer:
    return verify_answer(Answer(question="q", text=text, hits=hits), retriever.verifier,
                         attribute=True)


def test_integrity_invariants_hold(retriever, papers):
    pmap = {p.id: p for p in papers}
    for q in ["how to improve catalyst yield",
              "machine learning interatomic potentials for molecular dynamics",
              "retrieval augmented generation for scientific question answering"]:
        ans = retriever.answer(q, k_final=3)
        assert _integrity_ok(ans, pmap), f"integrity failed for {q!r}: unverified={ans.unverified}"


def test_provenance_check_catches_a_cross_contaminated_passage(retriever, papers):
    pmap = {p.id: p for p in papers}
    ans = retriever.answer("how to improve catalyst yield", k_final=3)
    assert _integrity_ok(ans, pmap)
    other = next(p for p in papers if p.id != ans.hits[0].paper.id)
    ans.hits[0].paper = other           # the passage now claims a paper it did not come from
    assert not _integrity_ok(ans, pmap)


def test_adversarial_gibberish_hits_floor(retriever):
    ans = retriever.answer("qwerty zxcvb asdfgh qpwoeiru lkjhgf nonsense")
    assert "No sufficiently relevant" in ans.text
    assert ans.confidence == 0.0


def test_adversarial_blank_does_not_crash(retriever):
    assert retriever.answer("   ").text


def test_adversarial_fabrication_is_flagged(retriever):
    hits = retriever.retrieve("catalyst yield", k_final=2)
    fab = _verify(retriever, hits, "The moon is made of green cheese [P1].")
    assert fab.unverified and fab.claims[0].supported is False


def test_adversarial_negated_copy_is_flagged(retriever):
    hits = [_hit(retriever, "catalyst yield", "arxiv:1")]
    sent = "We use Bayesian optimization to improve reaction yield of a palladium catalyst"
    assert sent in hits[0].chunk.text
    control = _verify(retriever, hits, f"{sent} [P1].")
    assert not control.unverified and control.claims[0].supported is True
    neg = _verify(retriever, hits, f"It is not the case that we use Bayesian optimization to "
                                   f"improve reaction yield of a palladium catalyst [P1].")
    assert neg.unverified and neg.claims[0].supported is False


def test_adversarial_wrong_citation_is_flagged(retriever):
    hits = [_hit(retriever, "catalyst yield", "arxiv:1"),
            _hit(retriever, "interatomic potentials molecular dynamics", "arxiv:2")]
    sent = "MACE provides fast and accurate force fields for molecular dynamics"
    assert sent in hits[1].chunk.text
    control = _verify(retriever, hits, f"{sent} [P2].")
    assert not control.unverified and control.claims[0].cited_precise is True
    bad = _verify(retriever, hits, f"{sent} [P1].")
    # the stub verifier never re-cites across passages: the mis-cited sentence stays unverified
    assert bad.unverified and bad.claims[0].supported is False
    assert bad.claims[0].cited_precise is False and bad.claims[0].passage_id is None


def test_added_words_fail_the_extractive_integrity_gate(retriever, papers):
    """The stub verifier certifies a passage sentence padded with unsupported words; only the
    `grounded` invariant sees it, and the gate counts it only for the extractive stub writer."""
    gate = _gate()
    pmap = {p.id: p for p in papers}
    ans = retriever.answer("how to improve catalyst yield", k_final=3)
    sent = ans.hits[0].chunk.text.split(". ")[0].rstrip(".")
    fab = _verify(retriever, ans.hits, gate.ADDED_WORDS.format(s=sent))
    ig_plain = gate.integrity(fab, pmap)
    ig_extr = gate.integrity(fab, pmap, extractive=True)
    assert ig_plain["verified"] is True and ig_plain["ok"] is True   # what the old gate saw
    assert ig_extr["grounded"] is False and ig_extr["ok"] is False


_ADV_PAPERS = [
    Paper(id="arxiv:a1", title="Palladium catalyst screening for cross coupling yield",
          abstract="Automated screening of palladium catalyst ligands raised the isolated reaction "
                   "yield of the coupling to 68% across twelve substrates. Bayesian optimization "
                   "selected each ligand batch from earlier measurements.",
          year=2024, arxiv_id="a1", categories=("13_chemistry-materials",)),
    Paper(id="arxiv:a2", title="Graph networks for crystal stability",
          abstract="Message passing networks predict formation energies of inorganic crystals "
                   "from their periodic structure graphs.",
          year=2023, arxiv_id="a2", categories=("13_chemistry-materials",)),
    Paper(id="arxiv:a3", title="Catalyst yield prediction from reaction text",
          abstract="Language models read reaction procedures and estimate the expected product "
                   "yield before any experiment is run.",
          year=2025, arxiv_id="a3", categories=("13_chemistry-materials",)),
]


@pytest.fixture
def adv_cop():
    store = InMemoryVectorStore(StubEmbedder(dim=128))
    store.index(_ADV_PAPERS, build_chunks(_ADV_PAPERS))
    llm = StubLLM()
    return SimpleNamespace(retriever=Retriever(store, llm), verifier=verifier_mod.StubVerifier(),
                           llm=llm, store=store)


def test_gate_adversarial_claims_all_pass_on_a_sound_verifier(adv_cop):
    gate = _gate()
    papers = {p.id: p for p in _ADV_PAPERS}
    out = gate.adversarial_claims(adv_cop, papers, extractive=True)
    assert set(out) == {"zero_overlap", "negated_copy", "changed_number", "wrong_citation",
                        "added_words"}
    assert all(ok for ok, _ in out.values()), out
    assert "added_words" not in gate.adversarial_claims(adv_cop, papers, extractive=False)


@pytest.mark.parametrize("guard, case", [("_polarity", "negated_copy"),
                                         ("_num_contradiction", "changed_number")])
def test_gate_adversarial_claims_catch_a_removed_verifier_guard(adv_cop, monkeypatch, guard, case):
    gate = _gate()
    papers = {p.id: p for p in _ADV_PAPERS}
    if guard == "_polarity":
        monkeypatch.setattr(verifier_mod, "_polarity", lambda text, shared: (set(), set()))
    else:
        monkeypatch.setattr(verifier_mod, "_num_contradiction", lambda claim, passage: False)
    out = gate.adversarial_claims(adv_cop, papers, extractive=True)
    assert out[case][0] is False
    assert all(ok for name, (ok, _) in out.items() if name != case), out


class _MeaningAwareStub(verifier_mod.StubVerifier):
    """The stub's scores under a non-stub name: verify_answer then treats it as meaning-aware and
    re-cites a mis-cited sentence to the passage that supports it."""
    name = "nli"


def test_gate_wrong_citation_under_a_meaning_aware_verifier_with_the_stub_writer(adv_cop):
    """The wrong-citation expectation depends on the verifier only: with the stub (extractive)
    writer and a meaning-aware verifier, re-citing the sentence to its own passage passes."""
    gate = _gate()
    papers = {p.id: p for p in _ADV_PAPERS}
    adv_cop.verifier = _MeaningAwareStub()
    for extractive in (True, False):
        out = gate.adversarial_claims(adv_cop, papers, extractive=extractive)
        assert all(ok for ok, _ in out.values()), (extractive, out)
        assert "wrong_citation" in out


def test_floor_gated_only_for_the_stub_writer_without_a_reranker():
    gate = _gate()
    stub, real = SimpleNamespace(name="stub"), SimpleNamespace(name="custom")
    assert gate.floor_gated(SimpleNamespace(llm=stub, reranker=None))
    assert gate.floor_gated(SimpleNamespace(llm=stub, reranker=SimpleNamespace(name="none")))
    assert not gate.floor_gated(SimpleNamespace(llm=stub,
                                                reranker=SimpleNamespace(name="cross-encoder")))
    assert not gate.floor_gated(SimpleNamespace(llm=real, reranker=None))


class _CountingLLM:
    """Wraps an LLM and counts score_relevance calls."""

    def __init__(self, inner, name: str):
        self.inner, self.name, self.calls = inner, name, 0

    def score_relevance(self, query, text):
        self.calls += 1
        return self.inner.score_relevance(query, text)

    def __getattr__(self, attr):
        return getattr(self.inner, attr)


def test_tie_and_lead_make_no_model_call_under_a_real_llm(adv_cop):
    gate = _gate()
    q = "palladium catalyst screening cross coupling yield"
    hits = adv_cop.retriever.retrieve(q, k_final=3)
    assert any(h.promoted for h in hits)        # a promoted hit is what would be re-scored
    stub = _CountingLLM(adv_cop.llm, "stub")
    adv_cop.llm = stub
    tied, lead_ok = gate.tie_and_lead(adv_cop, q, hits, gated=True)
    assert stub.calls > 0 and lead_ok is True and tied[0] is hits[0]
    for gated in (True, False):
        real = _CountingLLM(stub.inner, "custom")
        adv_cop.llm = real
        tied, lead_ok = gate.tie_and_lead(adv_cop, q, hits, gated=gated)
        assert real.calls == 0 and tied and tied[0] is hits[0]
        assert (lead_ok is None) is (not gated)
