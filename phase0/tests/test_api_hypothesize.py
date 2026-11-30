"""POST /hypothesize: supporting papers as objects with titles and links, the
requested count, the writer label, and a hypothesis ranking that does not depend on n."""
from __future__ import annotations

import pytest

from aiscience.knowledge.ingest import build_chunks
from aiscience.knowledge.retrieval import Retriever
from aiscience.knowledge.store import InMemoryVectorStore
from aiscience.models.embeddings import StubEmbedder
from aiscience.models.gateway import StubLLM
from aiscience.reasoning.hypotheses import HypothesisGenerator
from aiscience.types import Hypothesis, Paper


def _post(real_api, goal="Bayesian optimization catalyst yield", n=3):
    r = real_api.post("/hypothesize", json={"goal": goal, "n": n})
    assert r.status_code == 200, r.text
    return r.json()


def test_supporting_items_are_objects_with_title_year_and_url(real_api):
    body = _post(real_api)
    assert body["hypotheses"], body
    for h in body["hypotheses"]:
        assert h["supporting"] and all(isinstance(s, dict) and s["key"] for s in h["supporting"])
    first = body["hypotheses"][0]["supporting"][0]
    assert first == {"key": "2001.00001", "title": "Bayesian optimization for catalyst yield",
                     "year": 2020, "url": "https://arxiv.org/abs/2001.00001"}


def test_a_paper_without_a_url_links_through_its_identifier(real_api):
    from aiscience.routes.hypothesize import _support_item
    from aiscience.routes.library import paper_lookup

    cop = real_api.api._cop()
    item = _support_item(paper_lookup(cop), "10.1/RAG")       # DOIs are case-insensitive
    assert item == {"key": "10.1/RAG", "title": "Retrieval-augmented generation for scientific QA",
                    "year": 2023, "url": "https://doi.org/10.1/rag"}
    assert _support_item(paper_lookup(cop), "unknown-key") == {"key": "unknown-key"}


def test_response_reports_requested_count_and_writer(real_api):
    body = _post(real_api, n=4)
    assert body["requested"] == 4
    assert body["writer"] == "extractive-stub"
    assert body["generator"] == "extractive"


def test_writer_names_the_model_when_one_is_configured(monkeypatch):
    pytest.importorskip("fastapi")
    from aiscience import api

    class _LLM:
        name = "custom"
        model = "qwen2.5:3b-instruct"

    class FakeCop:
        llm = _LLM()
        papers = [Paper(id="arxiv:9", title="T", abstract="", year=2024, arxiv_id="9")]

        def hypothesize(self, goal, n=5):
            return [Hypothesis(statement="s", rationale="r", supporting=["9", "missing"],
                               generator="llm")]

    monkeypatch.setattr(api, "_cop", lambda: FakeCop())
    body = api.hypothesize(api.HypReq(goal="g", n=2))
    assert body["writer"] == "qwen2.5:3b-instruct" and body["requested"] == 2
    assert body["hypotheses"][0]["supporting"] == [
        {"key": "9", "title": "T", "year": 2024, "url": "https://arxiv.org/abs/9"}, {"key": "missing"}]


# ---- the ranking does not depend on n (the retrieval pool is max(2n, 20)) ----

def _many_papers() -> list[Paper]:
    # twelve near-identical papers that the goal retrieves first, and one distinct paper with a
    # specific, measurable finding that it retrieves 13th: the best hypothesis comes from that one
    filler = "Catalyst yield and catalyst yield in catalyst yield screening of catalyst yield."
    out = [Paper(id=f"arxiv:{i}", title=f"Catalyst yield {i}", abstract=filler, year=2020,
                 arxiv_id=str(i)) for i in range(12)]
    out.append(Paper(id="arxiv:99", title="Ligand design", year=2021, arxiv_id="99",
                     abstract="A Buchwald ligand raises palladium catalyst yield by 40 percent "
                              "in cross-coupling."))
    return out


def test_top_hypothesis_is_the_same_for_n_1_and_n_5():
    # Before: the pool was max(2n, 8) passages, so n=1 never saw the 13th paper and ranked a
    # filler hypothesis first while n=10 ranked the ligand paper first.
    papers = _many_papers()
    store = InMemoryVectorStore(StubEmbedder(dim=64))
    store.index(papers, build_chunks(papers))
    r = Retriever(store, StubLLM())
    gen = HypothesisGenerator(r, r.llm)
    tops = {n: gen.generate("catalyst yield", n=n)[0] for n in (1, 5, 10)}
    assert tops[1].supporting[0] == "99"
    assert tops[1].statement == tops[5].statement == tops[10].statement
