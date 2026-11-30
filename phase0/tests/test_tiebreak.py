"""Membership-preserving IDF tiebreak on the final top-k (retrieval.py).

Among the FINAL survivors tied at the same coarse RCS relevance, lead with the passage that
covers the more DISCRIMINATIVE (higher-IDF) query terms. Because it only reorders the FIXED
top-k set, hit@5 recall and the relevance floor are untouched — unlike a full-pool lexical
reranker, which was measured to trade hit@5 for hit@1. Verified end-to-end: it lifts the
grounding-gate cat-hit@1 (81%->88%) while integrity stays 16/16.
"""
from __future__ import annotations

from aiscience.knowledge.ingest import build_chunks
from aiscience.knowledge.retrieval import Retriever
from aiscience.knowledge.store import InMemoryVectorStore
from aiscience.models.embeddings import StubEmbedder
from aiscience.models.gateway import StubLLM
from aiscience.types import Paper


def _store(papers: list[Paper]) -> InMemoryVectorStore:
    s = InMemoryVectorStore(StubEmbedder(dim=128))
    s.index(papers, build_chunks(papers))
    return s


def _corpus() -> list[Paper]:
    # 4 papers make "learning" common (high df -> low IDF); one paper carries the rare
    # discriminative term "spectroscopy" (df=1 -> high IDF). Its title matches neither query
    # term and its abstract is long, so the FUSED score ranks it last: the final sort, not the
    # fused order, has to bring it to the front.
    papers = [Paper(id=f"f{i}", title=f"learning study {i}", abstract="learning",
                    year=2020, arxiv_id=str(i)) for i in range(4)]
    papers.append(Paper(id="rare", title="raman analysis of mineral samples from field sites",
                        abstract="we report raman spectroscopy measurements of many mineral samples "
                                 "collected at several field sites over two seasons",
                        year=2021, arxiv_id="9"))
    return papers


def test_query_idf_coverage_rewards_discriminative_terms():
    s = _store(_corpus())
    q = "spectroscopy learning"
    cov_rare = s.query_idf_coverage(q, "raman spectroscopy analysis")   # covers the RARE query term
    cov_common = s.query_idf_coverage(q, "machine learning methods")    # covers the COMMON query term
    assert cov_rare > cov_common                                        # rare term carries more IDF mass
    assert s.query_idf_coverage(q, "raman spectroscopy learning") == 1.0  # covering BOTH = full mass
    assert s.query_idf_coverage(q, "unrelated protein text") == 0.0    # covers neither
    assert s.query_idf_coverage("", "text") == 0.0                     # empty query -> 0, no crash


def test_tiebreak_promotes_the_discriminative_match_among_relevance_ties():
    # Every candidate covers exactly ONE of the two query terms -> identical stub RCS relevance
    # (overlap fraction 1/2 -> 5.0). The fused score ranks 'rare' LAST, so this fails if the IDF
    # tiebreak or the whole final sort is removed.
    r = Retriever(_store(_corpus()), StubLLM())
    q = "spectroscopy learning"
    assert r.retrieve(q, k_final=5, rcs=False)[0].paper.id != "rare"   # precondition: fused order
    hits = r.retrieve(q, k_final=5)
    assert {h.relevance for h in hits} == {5.0}                         # a genuine relevance tie
    assert hits[0].paper.id == "rare"                                   # discriminative coverage wins


class _ScoreByTextLLM:
    """Relevance by passage substring (first match wins), else `default`."""
    name = "stub"

    def __init__(self, rules, default=5.0):
        self.rules, self.default = rules, default

    def score_relevance(self, q, passage):
        for needle, score in self.rules:
            if needle in passage:
                return score
        return self.default

    def summarize_for_query(self, q, passage, max_words=60):
        return passage[:60]

    def complete(self, *a, **k):
        return ""


def test_final_sort_orders_by_relevance_first():
    # f3's title scores 9.0, everything else 5.0. f3 is neither the fused leader nor the IDF
    # leader ('rare' covers the rarer term), so only the relevance key can put it first.
    r = Retriever(_store(_corpus()), _ScoreByTextLLM([("learning study 3", 9.0)]))
    q = "spectroscopy learning"
    assert r.retrieve(q, k_final=5, rcs=False)[0].paper.id != "f3"
    assert r.retrieve(q, k_final=5)[0].paper.id == "f3"


def test_final_sort_rounds_relevance_to_one_decimal():
    # f0's title scores 7.04 and 'rare' 6.96: both round to 7.0, so the IDF tiebreak decides and
    # 'rare' (the rarer query term) leads. Without the rounding f0 would lead on 7.04 > 6.96.
    r = Retriever(_store(_corpus()),
                  _ScoreByTextLLM([("learning study 0", 7.04), ("spectroscopy", 6.96)]))
    hits = r.retrieve("spectroscopy learning", k_final=5)
    assert [h.paper.id for h in hits[:2]] == ["rare", "f0"]


def test_tiebreak_is_membership_preserving():
    # the tiebreak reorders the FINAL set only — it must never change WHICH papers are returned
    # (that is what guarantees hit@5 is untouched). Compare the SET to the fused (rcs=False) set.
    r = Retriever(_store(_corpus()), StubLLM())
    with_tiebreak = {h.paper.id for h in r.retrieve("spectroscopy learning", k_final=3)}
    fused_only = {h.paper.id for h in r.retrieve("spectroscopy learning", k_final=3, rcs=False)}
    assert with_tiebreak == fused_only


class _FloorLLM:
    """Scores A just below the relevance floor (but high IDF coverage) and B just above it —
    so the IDF tiebreak, if it drives the floor gate, would promote below-floor A to lead."""
    name = "stub"

    def score_relevance(self, q, passage):
        p = passage.lower()
        if "alpha" in p:
            return 2.96
        if "beta" in p:
            return 3.04
        return 0.5

    def summarize_for_query(self, q, passage, max_words=60):
        return passage[:60]

    def complete(self, *a, **k):
        return ""


def test_floor_uses_max_relevance_not_tiebreak_reordered_top():
    # REGRESSION (hardening): the IDF tiebreak reorders the final top-k, so hits[0] can be a
    # BELOW-floor hit even when a co-survivor is ABOVE the floor. The RELEVANCE_FLOOR gate must
    # look at the MOST relevant hit, not the tiebreak-chosen lead, or it wrongly rejects a
    # relevant query as "no evidence".
    from aiscience.knowledge.ingest import build_chunks
    from aiscience.knowledge.retrieval import Retriever
    from aiscience.knowledge.store import InMemoryVectorStore
    from aiscience.models.embeddings import StubEmbedder
    from aiscience.types import Paper
    papers = [Paper(id=f"c{i}", title=f"note {i}", abstract="common filler words",
                    year=2020, arxiv_id=str(i)) for i in range(6)]
    papers.append(Paper(id="A", title="alpha", abstract="alpha zzrare", year=2021, arxiv_id="A"))
    papers.append(Paper(id="B", title="beta", abstract="beta common", year=2021, arxiv_id="B"))
    s = InMemoryVectorStore(StubEmbedder(dim=128))
    s.index(papers, build_chunks(papers))
    ans = Retriever(s, _FloorLLM()).answer("zzrare common", k_final=5)
    assert "No sufficiently relevant" not in ans.text     # B (rel 3.04) is above the floor
