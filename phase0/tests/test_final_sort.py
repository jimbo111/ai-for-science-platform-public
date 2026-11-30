"""AISCI_FINAL_SORT: the opt-in 'blend' final order next to the default 'relevance' sort.

'relevance' (default) must stay exactly the shipped sort (selection relevance, rerank, IDF
coverage, fused score). 'blend' orders the k_final survivors by
alpha * min-max(fused or reranker score) + (1 - alpha) * selection relevance / 10; a hit whose
relevance call failed is keyed on the normalised score alone. The relevance floor is a gate in
both modes.
"""
from __future__ import annotations

import math

import pytest

from aiscience.knowledge.ingest import build_chunks
from aiscience.knowledge.retrieval import Retriever, _blend_scores, _minmax
from aiscience.knowledge.store import InMemoryVectorStore
from aiscience.models.embeddings import StubEmbedder
from aiscience.models.gateway import StubLLM
from aiscience.types import Paper


def _store(papers: list[Paper]) -> InMemoryVectorStore:
    s = InMemoryVectorStore(StubEmbedder(dim=128))
    s.index(papers, build_chunks(papers))
    return s


def _corpus() -> list[Paper]:
    # same fixture as test_tiebreak: four 'learning' papers (common term) and one paper carrying
    # the rare term 'spectroscopy', which the fused score ranks last.
    papers = [Paper(id=f"f{i}", title=f"learning study {i}", abstract="learning",
                    year=2020, arxiv_id=str(i)) for i in range(4)]
    papers.append(Paper(id="rare", title="raman analysis of mineral samples from field sites",
                        abstract="we report raman spectroscopy measurements of many mineral samples "
                                 "collected at several field sites over two seasons",
                        year=2021, arxiv_id="9"))
    return papers


Q = "spectroscopy learning"


class _ScoreByTextLLM:
    """Relevance by passage substring (first match wins), else `default`; a rule whose score is
    an Exception instance raises it."""
    name = "stub"

    def __init__(self, rules, default=5.0):
        self.rules, self.default = rules, default

    def score_relevance(self, q, passage):
        for needle, score in self.rules:
            if needle in passage:
                if isinstance(score, Exception):
                    raise score
                return score
        return self.default

    def summarize_for_query(self, q, passage, max_words=60):
        return passage[:60]

    def complete(self, *a, **k):
        return ""


class _FixedReranker:
    """A 'real' reranker (name != 'none') scoring passages by substring."""
    name = "fake-ce"

    def __init__(self, rules, default=0.0, fail=False):
        self.rules, self.default, self.fail = rules, default, fail

    def rerank(self, query, passages):
        if self.fail:
            raise RuntimeError("reranker down")
        out = []
        for p in passages:
            out.append(next((v for needle, v in self.rules if needle in p), self.default))
        return out


def _ids(hits):
    return [h.paper.id for h in hits]


# --- the default is unchanged ------------------------------------------------------------------

def test_default_is_relevance_and_matches_the_explicit_relevance_sort(store):
    r_default = Retriever(store, StubLLM())
    r_explicit = Retriever(store, StubLLM(), final_sort="relevance", sort_alpha=0.5)
    assert (r_default.final_sort, r_default.sort_alpha) == ("relevance", 0.5)
    for q in ("bayesian optimization catalyst", "protein structure", "retrieval citations",
              "molecular dynamics force fields", "deep learning"):
        a = [(h.chunk.id, h.relevance) for h in r_default.retrieve(q, k_final=4)]
        b = [(h.chunk.id, h.relevance) for h in r_explicit.retrieve(q, k_final=4)]
        assert a == b, q


def test_relevance_mode_keeps_the_idf_tiebreak():
    # 'rare' leads under the default sort (all relevances tie at 5.0, the IDF key decides) and does
    # NOT lead under blend, which has no IDF key.
    s = _store(_corpus())
    assert Retriever(s, StubLLM()).retrieve(Q, k_final=5)[0].paper.id == "rare"
    blend = Retriever(s, StubLLM(), final_sort="blend", sort_alpha=0.5).retrieve(Q, k_final=5)
    assert {h.relevance for h in blend} == {5.0}
    assert blend[0].paper.id != "rare"


# --- the blend key -----------------------------------------------------------------------------

def test_minmax_normalises_and_handles_degenerate_and_non_finite():
    assert _minmax([2.0, 4.0, 3.0]) == [0.0, 1.0, 0.5]
    assert _minmax([1.0, 1.0]) == [0.0, 0.0]                 # no spread: no ordering information
    assert _minmax([]) == []
    assert _minmax([float("-inf"), 1.0, 3.0]) == [0.0, 0.0, 1.0]
    assert _minmax([float("-inf")]) == [0.0]


def test_blend_scores_formula_and_none_relevance_uses_the_signal_alone():
    keys = _blend_scores([1.0, 3.0, 2.0], [10.0, 0.0, None], alpha=0.25)
    assert keys[0] == pytest.approx(0.25 * 0.0 + 0.75 * 1.0)
    assert keys[1] == pytest.approx(0.25 * 1.0 + 0.75 * 0.0)
    assert keys[2] == pytest.approx(0.5)                     # relevance None -> normalised signal only
    # relevance is clipped to the 0-10 scale
    assert _blend_scores([0.0, 1.0], [15.0, -3.0], alpha=0.0) == [1.0, 0.0]


def test_blend_alpha_one_is_the_fused_order_of_the_survivors():
    s = _store(_corpus())
    r = Retriever(s, _ScoreByTextLLM([("learning study 3", 9.0)]), final_sort="blend", sort_alpha=1.0)
    hits = r.retrieve(Q, k_final=5)
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
    assert hits[0].paper.id != "f3"                          # relevance has no weight at alpha=1


def test_blend_alpha_zero_orders_by_selection_relevance():
    s = _store(_corpus())
    llm = _ScoreByTextLLM([("learning study 3", 9.0), ("learning study 1", 7.0)])
    hits = Retriever(s, llm, final_sort="blend", sort_alpha=0.0).retrieve(Q, k_final=5)
    assert _ids(hits)[:2] == ["f3", "f1"]
    fused = Retriever(s, llm).retrieve(Q, k_final=5, rcs=False)
    assert _ids(fused)[0] not in ("f3", "f1")                # precondition: not the fused leaders


def test_blend_trades_off_fused_score_against_relevance():
    # With a mid alpha the order is the computed blend key, not relevance-first: check the result
    # against the formula applied to the hits' own selection scores.
    s = _store(_corpus())
    llm = _ScoreByTextLLM([("learning study 3", 6.0), ("spectroscopy", 5.5)])
    hits = Retriever(s, llm, final_sort="blend", sort_alpha=0.6).retrieve(Q, k_final=5)
    keys = _blend_scores([h.score for h in hits], [h.relevance for h in hits], 0.6)
    assert keys == sorted(keys, reverse=True)


def test_blend_failed_relevance_uses_the_fused_term_only():
    # Every passage of f1 fails RCS; the others score 5.0. Fused order f0 > f1 > f2 > f3 > rare,
    # normalised 1.0, 0.68, 0.37, 0.08, 0.0. Blend keys (alpha 0.5): f0 0.75, f1 0.68 (its fused
    # term alone), f2 0.44, f3 0.29, rare 0.25. Treating the failure as relevance 0.0 would key f1
    # at 0.34, below f2 and f3.
    papers = [Paper(id=f"f{i}", title=f"learning study {i}", abstract=f"learning tag{i}",
                    year=2020, arxiv_id=str(i)) for i in range(4)]
    papers.append(_corpus()[-1])
    s = _store(papers)
    assert _ids(Retriever(s, StubLLM()).retrieve(Q, k_final=5, rcs=False)) == \
        ["f0", "f1", "f2", "f3", "rare"]                     # precondition: the fused order
    down = RuntimeError("rcs down")
    r = Retriever(s, _ScoreByTextLLM([("tag1", down), ("study 1", down)]),
                  final_sort="blend", sort_alpha=0.5)
    hits = r.retrieve(Q, k_final=5)
    assert _ids(hits) == ["f0", "f1", "f2", "f3", "rare"]
    assert hits[1].relevance is None and r.last_rcs_failures >= 1


def test_blend_uses_the_reranker_score_when_a_real_reranker_ran():
    # alpha=1: the order is the reranker's, not the fused one. 'rare' is fused-last.
    s = _store(_corpus())
    rr = _FixedReranker([("spectroscopy", 9.0), ("raman", 9.0)], default=0.0)
    hits = Retriever(s, _ScoreByTextLLM([]), reranker=rr, final_sort="blend",
                     sort_alpha=1.0).retrieve(Q, k_final=5)
    assert hits[0].paper.id == "rare"


def test_blend_falls_back_to_the_fused_score_when_the_reranker_failed():
    s = _store(_corpus())
    rr = _FixedReranker([], fail=True)
    r = Retriever(s, _ScoreByTextLLM([]), reranker=rr, final_sort="blend", sort_alpha=1.0)
    hits = r.retrieve(Q, k_final=5)
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
    assert r.last_rcs_failures == 1                          # the failed reranker is still reported


def test_blend_is_membership_preserving():
    s = _store(_corpus())
    for alpha in (0.0, 0.5, 1.0):
        blend = {h.paper.id for h in Retriever(s, StubLLM(), final_sort="blend",
                                               sort_alpha=alpha).retrieve(Q, k_final=3)}
        default = {h.paper.id for h in Retriever(s, StubLLM()).retrieve(Q, k_final=3)}
        assert blend == default


# --- the relevance floor stays a gate ------------------------------------------------------------

class _FloorLLM(_ScoreByTextLLM):
    def __init__(self, beta):
        super().__init__([("alpha", 2.96), ("beta", beta)], default=0.5)


def _floor_store():
    papers = [Paper(id=f"c{i}", title=f"note {i}", abstract="common filler words",
                    year=2020, arxiv_id=str(i)) for i in range(6)]
    papers.append(Paper(id="A", title="alpha", abstract="alpha zzrare", year=2021, arxiv_id="A"))
    papers.append(Paper(id="B", title="beta", abstract="beta common", year=2021, arxiv_id="B"))
    return _store(papers)


@pytest.mark.parametrize("mode", ["relevance", "blend"])
def test_relevance_floor_is_a_gate_in_both_modes(mode):
    s = _floor_store()
    above = Retriever(s, _FloorLLM(3.04), final_sort=mode, sort_alpha=1.0).answer("zzrare common", k_final=5)
    assert "No sufficiently relevant" not in above.text      # B (3.04) clears the floor
    below = Retriever(s, _FloorLLM(2.5), final_sort=mode, sort_alpha=1.0).answer("zzrare common", k_final=5)
    assert "No sufficiently relevant" in below.text          # nothing clears it, whatever the order


# --- selection and validation ------------------------------------------------------------------

def test_env_selects_the_mode_and_explicit_arguments_win(monkeypatch, store):
    monkeypatch.setenv("AISCI_FINAL_SORT", "blend")
    monkeypatch.setenv("AISCI_SORT_ALPHA", "0.25")
    r = Retriever(store, StubLLM())
    assert (r.final_sort, r.sort_alpha) == ("blend", 0.25)
    r = Retriever(store, StubLLM(), final_sort="relevance", sort_alpha=0.9)
    assert (r.final_sort, r.sort_alpha) == ("relevance", 0.9)
    monkeypatch.setenv("AISCI_FINAL_SORT", " ")              # blank = the default
    monkeypatch.setenv("AISCI_SORT_ALPHA", "")
    r = Retriever(store, StubLLM())
    assert (r.final_sort, r.sort_alpha) == ("relevance", 0.5)


@pytest.mark.parametrize("var, bad", [
    ("AISCI_FINAL_SORT", "blnd"), ("AISCI_FINAL_SORT", "Blend"), ("AISCI_SORT_ALPHA", "1.5"),
    ("AISCI_SORT_ALPHA", "-0.1"), ("AISCI_SORT_ALPHA", "nan"), ("AISCI_SORT_ALPHA", "half"),
])
def test_bad_env_values_raise_naming_the_variable(monkeypatch, store, var, bad):
    monkeypatch.setenv(var, bad)
    with pytest.raises(ValueError, match=var):
        Retriever(store, StubLLM())


@pytest.mark.parametrize("kwargs", [{"final_sort": "fused"}, {"sort_alpha": 2.0},
                                    {"sort_alpha": math.nan}, {"sort_alpha": "x"}])
def test_bad_constructor_values_raise(store, kwargs):
    with pytest.raises(ValueError):
        Retriever(store, StubLLM(), **kwargs)


def test_copilot_passes_settings_sort_to_retriever(monkeypatch, tmp_path):
    """Settings built in code (not from the environment) reach the Retriever."""
    import dataclasses
    from aiscience.app import Copilot
    from aiscience.config import load
    monkeypatch.delenv("AISCI_FINAL_SORT", raising=False)
    monkeypatch.delenv("AISCI_SORT_ALPHA", raising=False)
    s = dataclasses.replace(load(), final_sort="blend", sort_alpha=0.3, data_dir=tmp_path)
    r = Copilot(s, auto_index=False).retriever
    assert (r.final_sort, r.sort_alpha) == ("blend", 0.3)
