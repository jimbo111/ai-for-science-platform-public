"""The API on a titles-only corpus (the public copy, abstracts removed) and the server-side fixes
the UI depends on: /health `corpus.titles_only`, /hypothesize `empty_reason`, a category filter
that finds the category's papers for a broad query, the quoted finding in extractive hypotheses,
and the 1-based round of this run on a promoted row."""
from __future__ import annotations

import json

from conftest import API_CORPUS

from aiscience.knowledge.ingest import build_chunks
from aiscience.knowledge.retrieval import Retriever
from aiscience.knowledge.store import InMemoryVectorStore
from aiscience.models.embeddings import StubEmbedder
from aiscience.models.gateway import StubLLM
from aiscience.reasoning.hypotheses import HypothesisGenerator
from aiscience.reasoning.ledger import LedgerEntry
from aiscience.routes._payload_claims import _promoted_row
from aiscience.types import Paper


def _titles_only(client):
    """Rewrite the fixture corpus (before the first request builds the Copilot) without abstracts."""
    client.corpus.write_text(json.dumps([dict(r, abstract="") for r in API_CORPUS]), encoding="utf-8")


def _health(client) -> dict:
    client.get("/corpus/stats")             # builds the Copilot, so /health answers 200
    return client.get("/health").json()


def test_health_says_whether_the_corpus_has_titles_only(real_api):
    assert _health(real_api)["corpus"]["titles_only"] is False


def test_health_on_a_titles_only_corpus(real_api):
    _titles_only(real_api)
    assert _health(real_api)["corpus"]["titles_only"] is True


def test_hypothesize_on_a_titles_only_corpus_says_why_it_is_empty(real_api):
    _titles_only(real_api)
    body = real_api.post("/hypothesize", json={"goal": "Bayesian optimization catalyst yield", "n": 3}).json()
    assert body["hypotheses"] == [] and body["empty_reason"] == "titles_only"


def test_hypothesize_empty_reason_otherwise(real_api):
    body = real_api.post("/hypothesize", json={"goal": "Bayesian optimization catalyst yield", "n": 3}).json()
    assert body["hypotheses"] and body["empty_reason"] == ""
    body = real_api.post("/hypothesize", json={"goal": "xqzzv flurbonic wuzzlefrim", "n": 3}).json()
    assert body["hypotheses"] == [] and body["empty_reason"] == "no_relevant_passages"


def test_a_category_filter_finds_that_categorys_papers_for_a_broad_query(real_api):
    # 60 strong 'machine learning' papers in one category rank above the 6 weaker ones in another;
    # the filter must still return the other category's papers, not an empty list.
    strong = [{"title": f"Machine learning for machine learning models {i}", "year": 2024, "arxiv_id": f"2401.{i:05d}",
               "abstract": "Machine learning machine learning machine learning.", "categories": ["01_ml"]}
              for i in range(60)]
    weak = [{"title": f"Battery electrolyte screening {i}", "year": 2024, "arxiv_id": f"2402.{i:05d}",
             "abstract": "We screen battery electrolytes; machine learning ranks candidates.", "categories": ["20_energy"]}
            for i in range(6)]
    real_api.corpus.write_text(json.dumps(strong + weak), encoding="utf-8")
    r = real_api.get("/corpus/search", params={"q": "machine learning", "k": 5, "category": "20_energy"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert len(body["hits"]) == 5 and all("20_energy" in h["categories"] for h in body["hits"])
    assert body["filter_exhausted"] is False and body["no_match"] is False
    r = real_api.get("/corpus/search", params={"q": "machine learning", "k": 10, "category": "20_energy"})
    assert len(r.json()["hits"]) == 6 and r.json()["filter_exhausted"] is True


def test_extractive_statement_quotes_the_finding_without_its_section_label():
    papers = [Paper(id="arxiv:1", title="Kinase selectivity", year=2024, arxiv_id="1",
                    abstract="Abstract Generative structure-prediction models predict kinase inhibitor selectivity. More."),
              Paper(id="arxiv:2", title="Kinase potency", year=2024, arxiv_id="2",
                    abstract="Background: Covalent kinase inhibitors improve selectivity at equal potency.")]
    store = InMemoryVectorStore(StubEmbedder(dim=64))
    store.index(papers, build_chunks(papers))
    r = Retriever(store, StubLLM())
    hyps = HypothesisGenerator(r, r.llm).generate("kinase inhibitor selectivity", n=2)
    stmts = {h.supporting[0]: h.statement for h in hyps}
    assert stmts["1"] == ('Test whether the finding "Generative structure-prediction models predict kinase '
                          'inhibitor selectivity" [1] can advance: kinase inhibitor selectivity')
    assert stmts["2"].startswith('Test whether the finding "Covalent kinase inhibitors')
    assert all("abstract" not in s.lower() and "background" not in s.lower() for s in stmts.values())


def test_a_section_label_is_removed_but_a_leading_word_is_kept():
    from aiscience.reasoning.hypotheses import _strip_label
    assert _strip_label("Background: Covalent inhibitors work.") == "Covalent inhibitors work."
    assert _strip_label("SUMMARY. Covalent inhibitors work.") == "Covalent inhibitors work."
    assert _strip_label("Purpose - Covalent inhibitors work.") == "Covalent inhibitors work."
    assert _strip_label("Abstract Covalent inhibitors work.") == "Covalent inhibitors work."
    # The first word of a hyphenated compound is not a label.
    assert _strip_label("Context-dependent regulation of splicing.") == "Context-dependent regulation of splicing."
    assert _strip_label("Purpose-built reactors scale.") == "Purpose-built reactors scale."
    # 'Abstract' used as an adjective, followed by a lower-case word, is kept.
    assert _strip_label("Abstract reasoning in LLMs is weak.") == "Abstract reasoning in LLMs is weak."
    assert _strip_label("abstract Reasoning is weak.") == "abstract Reasoning is weak."


def test_a_promoted_row_carries_the_round_of_this_run():
    e = LedgerEntry(id="h1", statement="X beats Y", status="promoted", p=0.01, round=17)
    assert _promoted_row(e, first_round=16)["run_round"] == 2
    assert _promoted_row(e, first_round=18)["run_round"] is None       # proposed in an earlier run
    assert _promoted_row(e)["run_round"] is None and _promoted_row(e)["round"] == 17
