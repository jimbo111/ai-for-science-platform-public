"""A title chunk must not become the EVIDENCE for its own paper.

Titles are indexed as their own chunks because they are high-signal for
*finding* a paper. But they are locators, not evidence. BM25 length
normalization (b=0.75) plus a short-passage bias in the dense arm made 64-char
titles crowd out 1000-char abstracts in the candidate pool, and the RCS
relevance -- |query & passage| / |query| -- saturates at 10.0 for any title
containing the query words, so a title always TIES the abstract and wins the
RRF tiebreak. Per-paper dedup then kept the title and dropped the abstract.

Net effect on the real corpus: `ask "graph neural networks for molecular
property prediction"` returned five restated paper titles and zero findings.
"""
from __future__ import annotations

from aiscience.knowledge.ingest import build_chunks
from aiscience.knowledge.retrieval import Retriever
from aiscience.knowledge.store import InMemoryVectorStore
from aiscience.models.embeddings import StubEmbedder
from aiscience.models.gateway import StubLLM
from aiscience.types import Paper

# Every title restates the query; every abstract carries the actual finding.
_PAPERS = [
    Paper(id=f"arxiv:{i}", arxiv_id=str(i),
          title=f"Method {i}: Graph Neural Networks for Molecular Property Prediction",
          abstract=f"We show that message passing over molecular graphs attains "
                   f"{80 + i}% accuracy on property prediction, outperforming "
                   f"descriptor baselines by a wide margin on held-out scaffolds.")
    for i in range(6)
]

QUERY = "graph neural networks for molecular property prediction"


def _retriever():
    s = InMemoryVectorStore(StubEmbedder(dim=128))
    s.index(_PAPERS, build_chunks(_PAPERS))
    return Retriever(s, StubLLM())


def test_evidence_is_the_abstract_not_the_bare_title():
    hits = _retriever().retrieve(QUERY, k_final=5)
    titles = [h for h in hits if h.chunk.section == "title"]
    assert not titles, (
        f"{len(titles)}/{len(hits)} sources are bare titles carrying no findings: "
        f"{[h.chunk.text for h in titles]}")


def test_answer_contains_findings_not_just_restated_titles():
    ans = _retriever().answer(QUERY, k_final=5)
    assert "accuracy" in ans.text, (
        "answer restates titles and reports no finding:\n" + ans.text)


def test_title_only_paper_still_usable():
    """A paper with no abstract has nothing but its title — it must still be
    citable rather than dropped."""
    p = Paper(id="arxiv:x", arxiv_id="x", title="Graph neural networks for molecular property prediction survey", abstract="")
    s = InMemoryVectorStore(StubEmbedder(dim=128))
    s.index([p], build_chunks([p]))
    hits = Retriever(s, StubLLM()).retrieve(QUERY, k_final=5)
    assert hits and hits[0].paper.id == "arxiv:x"


# --- A title-selected paper keeps the slot it won -------------------------------------
# Paper M wins on its title (it restates the query) but its abstract is off-topic. Each other
# paper's abstract matches one query word. M is fused rank 1 and selection rank 1.
_ZQ = "zeolite methanol propylene"
_M = Paper(id="M", arxiv_id="m", title="zeolite methanol propylene",
           abstract="We describe a laboratory safety audit of glassware storage rooms.")
_PARTIAL = [Paper(id=f"p{i}", arxiv_id=f"p{i}", title=f"study number {i} of process chemistry",
                  abstract=a)
            for i, a in enumerate([
                "zeolite catalysts were tested at high temperature",
                "methanol feed rates were varied in a fixed bed",
                "propylene yields depend on reactor design",
                "zeolite pores control product shape",
                "methanol dehydration gives dimethyl ether first",
                "propylene is a valuable olefin product"])]


def _zstore(papers, chunks=None):
    s = InMemoryVectorStore(StubEmbedder(dim=128))
    s.index(papers, chunks if chunks is not None else build_chunks(papers))
    return s


def test_title_selected_paper_keeps_its_selection_rank():
    # The promoted paper keeps its selection rank; re-sorting it on its body passage's score would
    # put it in the last slot, so its rank would depend on k_final (rank 3 at k=3, rank 5 at k=5).
    r = Retriever(_zstore([_M] + _PARTIAL), StubLLM())
    for k in (3, 5):
        hits = r.retrieve(_ZQ, k_final=k)
        assert hits[0].paper.id == "M", [h.paper.id for h in hits]
        assert hits[0].promoted and hits[0].chunk.section != "title"


class _ChunkScoreLLM:
    """Fixed relevance per passage text; counts score_relevance calls per text."""
    name = "stub"

    def __init__(self, scores, default=3.0, raise_on=()):
        self.scores, self.default, self.raise_on = scores, default, set(raise_on)
        self.calls: dict[str, int] = {}

    def score_relevance(self, q, passage):
        self.calls[passage] = self.calls.get(passage, 0) + 1
        if passage in self.raise_on:
            raise RuntimeError("relevance call failed")
        return self.scores.get(passage, self.default)

    def summarize_for_query(self, q, passage, max_words=60):
        return passage[:60]

    def complete(self, *a, **k):
        return ""


def test_promotion_shows_the_best_scored_body_chunk_without_rescoring():
    from aiscience.types import Chunk
    m = Paper(id="M", arxiv_id="m", title=_ZQ, abstract="x")
    chunks = [Chunk(id="M::t", paper_id="M", text=_ZQ, section="title", ordinal=0),
              Chunk(id="M::1", paper_id="M", text="alpha passage about storage rooms",
                    section="abstract", ordinal=1),
              Chunk(id="M::2", paper_id="M", text="gamma passage on zeolite methanol",
                    section="abstract", ordinal=2)]
    chunks += [c for c in build_chunks(_PARTIAL)]
    llm = _ChunkScoreLLM({_ZQ: 10.0, "alpha passage about storage rooms": 0.0,
                          "gamma passage on zeolite methanol": 6.0})
    hits = Retriever(_zstore([m] + _PARTIAL, chunks), llm).retrieve(_ZQ, k_final=3)
    assert hits[0].paper.id == "M"
    assert hits[0].chunk.id == "M::2" and hits[0].relevance == 6.0   # not body[0] at 0.0
    assert hits[0].promoted
    # both body chunks were scored once in the candidate pass; promotion re-used the score
    assert llm.calls["alpha passage about storage rooms"] == 1
    assert llm.calls["gamma passage on zeolite methanol"] == 1


def test_failed_rescore_of_promoted_passage_is_honest():
    # M's body is outside the candidate pool (k_first=4), so promotion must re-score it. That
    # call fails: the shown passage has no relevance (it does not keep the title's 10.0), the
    # summary is still produced, and exactly one failure is counted for the hit.
    body = _M.abstract
    llm = _ChunkScoreLLM({_ZQ: 10.0}, raise_on=[body])
    r = Retriever(_zstore([_M] + _PARTIAL), llm)
    hits, diag = r._retrieve(_ZQ, k_final=1, k_first=4)
    assert hits[0].paper.id == "M" and hits[0].chunk.text == body
    assert hits[0].relevance is None
    assert hits[0].summary
    assert diag.rcs_failures == 1
