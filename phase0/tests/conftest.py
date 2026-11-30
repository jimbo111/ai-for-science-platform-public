"""Shared test fixtures: a tiny synthetic corpus so unit tests are fast and
deterministic. The repository corpus has 67,708 papers; the fixture corpus here
is four synthetic papers and is independent of it (and of any model).

Every test also runs hermetically (`_hermetic_env`): the caller's AISCI_* and
AI4SCI_* variables are removed and the data dir points into the test's tmp_path,
so results never depend on the developer's shell and no test writes the
knowledge graph or run log of ./.aiscience.

`real_api` serves the real API (aiscience.api) with a real Copilot over a three-paper corpus in
the test's tmp_path; test files for the API routes and the web UI use it for end-to-end cases."""
from __future__ import annotations

import json
import os
import time

import pytest

from aiscience.knowledge.ingest import build_chunks
from aiscience.knowledge.retrieval import Retriever
from aiscience.knowledge.store import InMemoryVectorStore
from aiscience.models.embeddings import StubEmbedder
from aiscience.models.gateway import StubLLM
from aiscience.types import Paper

_PAPERS = [
    Paper(id="arxiv:1", title="Bayesian optimization for catalyst yield",
          abstract="We use Bayesian optimization to improve reaction yield of a palladium catalyst. "
                   "The method increases yield and reduces the number of experiments.",
          year=2020, arxiv_id="1", categories=("03_experiment-design-automation",)),
    Paper(id="arxiv:2", title="Machine learning interatomic potentials (MACE)",
          abstract="MACE provides fast and accurate force fields for molecular dynamics, "
                   "enabling efficient simulation surrogates.",
          year=2022, arxiv_id="2", categories=("04_simulation-testing-environments",)),
    Paper(id="arxiv:3", title="Retrieval-augmented generation for scientific QA",
          abstract="A retrieval augmented agent answers scientific questions with citations, "
                   "improving faithfulness and reducing hallucination.",
          year=2023, arxiv_id="3", categories=("10_data-knowledge-infra",)),
    Paper(id="arxiv:4", title="Protein structure prediction with deep learning",
          abstract="A deep learning model predicts protein structure with high accuracy from sequence.",
          year=2021, arxiv_id="4", categories=("06_foundation-models-for-science",)),
]


@pytest.fixture(autouse=True)
def _hermetic_env(monkeypatch, tmp_path):
    """Scrub AISCI_*/AI4SCI_* from the environment and redirect AISCI_DATA_DIR.

    Function-scoped and autouse: it runs before each test body, so a test that
    needs a variable sets it itself with monkeypatch.setenv."""
    for name in list(os.environ):
        if name.startswith(("AISCI_", "AI4SCI_")):
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AISCI_DATA_DIR", str(tmp_path / ".aiscience"))


@pytest.fixture
def papers() -> list[Paper]:
    return list(_PAPERS)


@pytest.fixture
def store(papers) -> InMemoryVectorStore:
    s = InMemoryVectorStore(StubEmbedder(dim=128))
    s.index(papers, build_chunks(papers))
    return s


@pytest.fixture
def retriever(store) -> Retriever:
    return Retriever(store, StubLLM())


# The corpus behind `real_api`, as the collector stores records. The third paper has no url (the
# stored corpus has such records), so a payload built from it carries url ''.
API_CORPUS = [
    {"title": "Bayesian optimization for catalyst yield", "year": 2020, "arxiv_id": "2001.00001",
     "url": "https://arxiv.org/abs/2001.00001", "venue": "ICML", "source": "arxiv",
     "abstract": "We use Bayesian optimization to improve reaction yield of a palladium catalyst. "
                 "The method increases yield and reduces the number of experiments.",
     "categories": ["03_experiment-design-automation"]},
    {"title": "Protein structure prediction with deep learning", "year": 2025, "arxiv_id": "2501.00002",
     "url": "https://arxiv.org/abs/2501.00002", "source": "openalex",
     "abstract": "A deep learning model predicts protein structure with high accuracy from sequence.",
     "categories": ["12_biology-genomics"]},
    {"title": "Retrieval-augmented generation for scientific QA", "year": 2023, "doi": "10.1/rag",
     "url": "", "source": "pubmed",
     "abstract": "A retrieval augmented agent answers scientific questions with citations, "
                 "improving faithfulness and reducing hallucination.",
     "categories": ["10_data-knowledge-infra"]},
]


@pytest.fixture
def real_api(tmp_path, monkeypatch):
    """A fastapi TestClient for aiscience.api whose Copilot is the real one, built by the real
    `api._cop()` from the environment on the first request that needs it.

    The environment: AISCI_CORPUS names API_CORPUS written to tmp_path/corpus/papers.json and
    AISCI_DATA_DIR is tmp_path/data, on top of `_hermetic_env` (stub models, nothing else set).
    A test that needs another setting sets it with monkeypatch.setenv before its first request;
    a test that needs to patch a class does so before that request as well. `api._copilot`,
    `api._jobs` and the build state are reset for the test and restored afterwards; on teardown
    the fixture waits (up to 60 s) for a build that /health started and for queued, running or
    cancelling jobs, so no thread outlives the test and writes into a later one.

    The client carries `.corpus` (the corpus path), `.data_dir` and `.api` (the module). Skips
    when fastapi is not installed."""
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from aiscience import api
    from aiscience.jobs import JobRegistry

    corpus = tmp_path / "corpus" / "papers.json"
    corpus.parent.mkdir()
    corpus.write_text(json.dumps(API_CORPUS), encoding="utf-8")
    data_dir = tmp_path / "data"
    monkeypatch.setenv("AISCI_CORPUS", str(corpus))
    monkeypatch.setenv("AISCI_DATA_DIR", str(data_dir))
    monkeypatch.setattr(api, "_copilot", None)
    if hasattr(api, "_build") and hasattr(api, "_BuildState"):
        monkeypatch.setattr(api, "_build", api._BuildState())
    jobs = JobRegistry()
    monkeypatch.setattr(api, "_jobs", jobs)
    client = TestClient(api.app)
    client.corpus, client.data_dir, client.api = corpus, data_dir, api
    yield client
    build = getattr(getattr(api, "_build", None), "thread", None)
    if build is not None:
        build.join(60)
    deadline = time.time() + 60
    unfinished = ("queued", "running", "cancelling")
    while time.time() < deadline and any(j.status in unfinished for j in jobs.list()):
        time.sleep(0.05)
