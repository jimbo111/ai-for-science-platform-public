"""The web-UI API contract: corpus stats/search, domains, research jobs, ledger, kg; plus the
API mechanics: one Copilot per process, liveness/readiness, JSON errors, input bounds and the
security headers."""
from __future__ import annotations

import asyncio
import dataclasses
import inspect
import json
import logging
import sys
import threading
import time

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from aiscience import api  # noqa: E402
from aiscience.app import Copilot  # noqa: E402
from aiscience.config import Settings  # noqa: E402
from aiscience.jobs import JobRegistry  # noqa: E402
from aiscience.knowledge.ingest import build_chunks  # noqa: E402
from aiscience.knowledge.reranker import NoOpReranker  # noqa: E402
from aiscience.knowledge.retrieval import Retriever  # noqa: E402
from aiscience.knowledge.store import InMemoryVectorStore  # noqa: E402
from aiscience.models.embeddings import StubEmbedder  # noqa: E402
from aiscience.models.gateway import StubLLM  # noqa: E402
from aiscience.models.verifier import StubVerifier  # noqa: E402
from aiscience.platform.domains import Domain  # noqa: E402
from aiscience.platform.knowledge_graph import InMemoryKG  # noqa: E402
from aiscience.platform.program import ProgramResult  # noqa: E402
from aiscience.reasoning.ledger import HypothesisLedger, LedgerEntry  # noqa: E402
from aiscience.types import Paper  # noqa: E402

_RECORDS = [
    {"title": "Bayesian optimization for catalyst yield", "year": 2020, "arxiv_id": "1",
     "abstract": "We use Bayesian optimization to improve reaction yield of a palladium catalyst.",
     "venue": "ICML", "source": "arxiv", "categories": ["03_experiment-design-automation"]},
    {"title": "Protein structure prediction with deep learning", "year": 2025, "arxiv_id": "2",
     "abstract": "A deep learning model predicts protein structure from sequence.",
     "source": "openalex", "categories": ["12_biology-genomics"]},
    {"title": "A title-only landmark", "year": 2021, "doi": "10.1/x", "abstract": "",
     "source": "arxiv", "categories": ["12_biology-genomics"]},
]


class _Settings:
    def __init__(self, corpus_path, data_dir):
        self.corpus_path = corpus_path
        self.data_dir = data_dir
        self.external = False
        self.embed_external = False
        self.store_external = False
        self.llm = "stub"
        self.embed = "stub"
        self.verify = "stub"
        self.rerank = "none"
        self.sim = "stub"

    def summary(self):
        return "llm=stub"


class _Sim:
    name = "stub"


class FakeCop:
    def __init__(self, tmp_path):
        corpus = tmp_path / "papers.json"
        corpus.write_text(json.dumps(_RECORDS), encoding="utf-8")
        self.settings = _Settings(corpus, tmp_path / "data")
        papers = [Paper(id=f"p{i}", title=r["title"], abstract=r["abstract"], year=r["year"],
                        arxiv_id=r.get("arxiv_id", ""), doi=r.get("doi", ""),
                        categories=tuple(r["categories"])) for i, r in enumerate(_RECORDS)]
        self.embedder = StubEmbedder(dim=64)
        self.store = InMemoryVectorStore(self.embedder)
        self.store.index(papers, build_chunks(papers))
        self.verifier = StubVerifier()
        self.reranker = NoOpReranker()
        self.retriever = Retriever(self.store, StubLLM(), verifier=None)
        self._domain_registry = {
            "chemistry": Domain("chemistry", _Sim(), ["C", "CC"], ["quality"], "molecules")}
        self.kg = InMemoryKG()
        self.research_calls = []
        self.started = threading.Event()      # set when a research job begins running
        self.release = threading.Event()      # jobs block until this is set
        self.release.set()

    def effective_summary(self, *, show_urls=True):
        return "llm=stub"

    def research(self, goal, **kw):
        self.research_calls.append((goal, kw))
        self.started.set()
        assert self.release.wait(5), "test never released the fake research job"
        if goal == "boom":
            raise RuntimeError("oracle down")
        entry = LedgerEntry(id="h1", statement="X beats Y", claim={"domain": "chemistry"},
                            status="promoted", p=0.01, holdout_p=0.02, effect=0.3, round=1)
        earlier = LedgerEntry(id="h0", statement="W beats V", claim={"domain": "chemistry"},
                              status="promoted", p=0.01, holdout_p=0.03, effect=0.2, round=1)
        return ProgramResult(goal=goal, rounds_run=kw.get("rounds", 3), promoted=[earlier, entry],
                             tested=5, evaluations=40, lessons="4 tested",
                             summary={"total": 7, "duplicate": 1, "untestable": 1, "supported": 1,
                                      "unsupported": 2, "refuted": 0, "promoted": 2, "tested": 5},
                             caveats=["in-silico only"], promoted_new=[entry], tested_new=4)


@pytest.fixture(autouse=True)
def _fresh_api_state(monkeypatch):
    """Every test starts with no Copilot, no build state and an empty job registry."""
    monkeypatch.setattr(api, "_copilot", None)
    monkeypatch.setattr(api, "_build", api._BuildState())
    monkeypatch.setattr(api, "_jobs", JobRegistry())


@pytest.fixture
def client(tmp_path, monkeypatch):
    cop = FakeCop(tmp_path)
    monkeypatch.setattr(api, "_copilot", cop)       # the real _cop() accessor serves it
    c = TestClient(api.app)
    c.cop = cop
    return c


def _fixture_corpus(tmp_path):
    from conftest import _PAPERS
    recs = [{**dataclasses.asdict(p), "categories": list(p.categories), "authors": list(p.authors)}
            for p in _PAPERS]
    path = tmp_path / "corpus" / "papers.json"
    path.parent.mkdir()
    path.write_text(json.dumps(recs), encoding="utf-8")
    return path


@pytest.fixture
def real_client(tmp_path, monkeypatch):
    """A real Copilot over conftest's four-paper corpus (stub models), served through _cop()."""
    cop = Copilot(Settings(corpus_path=_fixture_corpus(tmp_path), data_dir=tmp_path / "data"))
    monkeypatch.setattr(api, "_copilot", cop)
    c = TestClient(api.app)
    c.cop = cop
    return c


def _wait(client, job_id, timeout=5.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        body = client.get(f"/jobs/{job_id}").json()
        if body["status"] in ("done", "error"):
            return body
        time.sleep(0.02)
    raise AssertionError("job did not finish")


def test_health_carries_corpus_and_privacy(client):
    body = client.get("/health").json()
    assert body["ok"] is True and "config" in body and "chunks" in body
    assert body["corpus"] == {"papers": 3, "chunks": client.cop.store.size, "source": "papers.json", "titles_only": False}
    assert body["privacy"] == {"external": False, "llm_external": False, "embed_external": False,
                               "store_external": False, "llm": "stub", "embed": "stub",
                               "verify": "stub", "verify_requested": "stub", "rerank": "none",
                               "rerank_requested": "none", "rerank_error": "", "sim": "stub"}


def test_corpus_stats(client):
    body = client.get("/corpus/stats").json()
    assert body["papers"] == 3 and body["with_abstract"] == 2 and body["recent_2025"] == 1
    assert body["categories"][0] == {"id": "12_biology-genomics", "label": "Biology genomics", "count": 2}
    assert body["years"] == [{"year": 2020, "count": 1}, {"year": 2021, "count": 1},
                             {"year": 2025, "count": 1}]
    assert body["sources"] == [{"source": "arxiv", "count": 2}, {"source": "openalex", "count": 1}]
    assert client.cop._corpus_papers is not None            # cached on the Copilot


def test_corpus_search(client):
    body = client.get("/corpus/search", params={"q": "bayesian optimization catalyst", "k": 2}).json()
    assert body["query"] == "bayesian optimization catalyst"
    assert 1 <= len(body["hits"]) <= 2
    hit = body["hits"][0]
    assert set(hit) == {"title", "year", "venue", "url", "key", "snippet", "score", "categories",
                        "relevance", "authors", "category_labels", "matched", "exact"}
    assert "Bayesian" in hit["title"] and hit["key"] == "1" and len(hit["snippet"]) <= 400
    assert client.get("/corpus/search", params={"q": ""}).status_code == 422
    assert client.get("/corpus/search", params={"q": "x", "k": 0}).status_code == 422


def test_domains(client):
    assert client.get("/domains").json() == [
        {"name": "chemistry", "description": "molecules", "objectives": ["quality"],
         "candidates": 2, "oracle": "stub",
         "oracle_kind": "unknown", "oracle_label": "unknown oracle kind",   # FakeCop's _Sim has no kind
         "objective_info": {"quality": {
             "label": "placeholder score from a hash of the candidate (not a measured property)",
             "higher_is_better": True, "scale": "0-1"}}}]


def test_research_job_lifecycle(client):
    r = client.post("/research", json={"goal": "find a better catalyst", "rounds": 2,
                                       "domains": ["chemistry"], "q": 0.05})
    assert r.status_code == 202
    jid = r.json()["job_id"]
    listed = client.get("/jobs").json()
    assert listed[0]["id"] == jid and listed[0]["kind"] == "research"
    assert listed[0]["params"]["goal"] == "find a better catalyst"
    assert "result" not in listed[0]
    body = _wait(client, jid)
    assert body["status"] == "done" and body["started"] and body["finished"]
    res = body["result"]
    assert res["goal"] == "find a better catalyst" and res["rounds_run"] == 2
    assert res["gate"] == "pending-human-review" and res["caveats"] == ["in-silico only"]
    assert "counts" not in res and res["budget_kind"] == ""
    # this run: one promotion out of four newly tested; the ledger holds an earlier one too
    assert res["tested"] == 4
    assert res["ledger"]["counts"] == {"proposed": 0, "duplicate": 1, "untestable": 1, "designed": 0,
                                       "supported": 1, "unsupported": 2, "refuted": 0, "promoted": 2,
                                       "tested": 5, "total": 7}
    assert res["promoted"] == [{"statement": "X beats Y", "p": 0.01, "holdout_p": 0.02,
                                "effect": 0.3, "round": 1, "run_round": 2, "domain": "chemistry",
                                "claim": {"arms": [], "controls": [], "objective": "",
                                          "domain": "chemistry", "replicates": None,
                                          "arm_labels": [], "control_labels": []},
                                "oracle": {"name": "", "kind": "unknown", "label": "unknown oracle kind",
                                           "assumed": True}}]
    assert res["lessons_items"] == {"supported": [], "provisional": [], "refuted": [], "unsupported": []}
    goal, kw = client.cop.research_calls[0]
    assert callable(kw.pop("should_stop")) and callable(kw.pop("on_progress"))
    assert kw == {"rounds": 2, "domains": ["chemistry"], "budget_evaluations": 2000,
                  "budget_seconds": 600.0, "q": 0.05, "literature": False}


def test_research_job_error_is_reported(client):
    jid = client.post("/research", json={"goal": "boom"}).json()["job_id"]
    body = _wait(client, jid)
    assert body["status"] == "error" and "oracle down" in body["error"]
    assert "result" not in body


def test_research_validation(client):
    assert client.post("/research", json={"goal": ""}).status_code == 422
    assert client.post("/research", json={"goal": "g", "rounds": 0}).status_code == 422
    assert client.post("/research", json={"goal": "g", "rounds": 51}).status_code == 422
    assert client.post("/research", json={"goal": "g", "q": 1.0}).status_code == 422
    assert client.post("/research", json={"goal": "g", "rounds": 21}).status_code == 422
    assert client.post("/research", json={"goal": "g", "budget_evaluations": 200_001}).status_code == 422
    assert client.post("/research", json={"goal": "g", "budget_seconds": 7201}).status_code == 422
    r = client.post("/research", json={"goal": "g", "domains": ["astrology"]})
    assert r.status_code == 400 and "astrology" in r.json()["detail"]
    r = client.post("/research", json={"goal": "g", "domains": []})
    assert r.status_code == 400 and r.json()["detail"].startswith("no domains selected")
    assert client.cop.research_calls == []


def test_research_jobs_run_one_at_a_time(client):
    cop = client.cop
    cop.release.clear()
    a = client.post("/research", json={"goal": "a"}).json()["job_id"]
    b = client.post("/research", json={"goal": "b"}).json()["job_id"]
    assert cop.started.wait(5)
    assert client.get(f"/jobs/{a}").json()["status"] == "running"
    assert client.get(f"/jobs/{b}").json()["status"] == "queued"
    assert [g for g, _ in cop.research_calls] == ["a"]
    cop.release.set()
    ra, rb = _wait(client, a), _wait(client, b)
    assert ra["finished"] <= rb["started"]        # b did not start before a finished


def test_research_queue_cap(client):
    cop = client.cop
    cop.release.clear()
    ids = [client.post("/research", json={"goal": f"g{i}"}).json()["job_id"] for i in range(10)]
    assert cop.started.wait(5)
    r = client.post("/research", json={"goal": "one too many"})
    assert r.status_code == 429 and "10 research runs are already queued" in r.json()["detail"]
    cop.release.set()
    for jid in ids:
        assert _wait(client, jid)["status"] == "done"
    assert client.post("/research", json={"goal": "fits again"}).status_code == 202


def test_job_404(client):
    assert client.get("/jobs/nope").status_code == 404


def test_ledger_empty_when_absent(client):
    body = client.get("/ledger").json()
    assert body["entries"] == [] and body["counts"]["total"] == 0
    assert not any(k.endswith("_statements") for k in body["counts"])


def test_ledger_reads_data_dir(client):
    led = HypothesisLedger()
    led.entries["h1"] = LedgerEntry(id="h1", statement="X beats Y", claim={"domain": "chemistry"},
                                    status="promoted", p=0.01, holdout_p=0.02, effect=0.3, round=1,
                                    op="domain")
    led.entries["h2"] = LedgerEntry(id="h2", statement="Z is better", status="unsupported", p=0.4)
    data_dir = client.cop.settings.data_dir
    data_dir.mkdir(parents=True)
    led.save(data_dir / "ledger.json")
    body = client.get("/ledger").json()
    assert body["counts"]["promoted"] == 1 and body["counts"]["unsupported"] == 1
    assert body["counts"]["tested"] == 2 and body["counts"]["total"] == 2
    assert body["entries"][0] == {"id": "h1", "statement": "X beats Y", "status": "promoted",
                                  "p": 0.01, "holdout_p": 0.02, "effect": 0.3, "round": 1,
                                  "op": "domain", "domain": "chemistry",
                                  "claim": {"arms": [], "controls": [], "objective": "",
                                            "domain": "chemistry", "replicates": None,
                                            "arm_labels": [], "control_labels": []},
                                  "oracle": {"name": "stub", "kind": "unknown",
                                             "label": "unknown oracle kind", "assumed": True},
                                  "n": 0, "design_hash": "", "parent": None, "notes": [],
                                  "supporting": [], "created": led.entries["h1"].created,
                                  "bh_significant": None}
    assert body["entries"][1]["domain"] == "" and body["entries"][1]["claim"] is None


def test_ledger_rows_carry_the_structured_claim_and_lesson_lists(client):
    """The UI renders claims from structure, not by regex over the statement."""
    base = {"kind": "superiority", "arms": ["CCO"], "controls": ["c1ccccc1"], "objective": "qed",
            "domain": "chemistry"}
    led = HypothesisLedger()
    led.entries["h1"] = LedgerEntry(id="h1", statement="CCO > c1ccccc1 on qed in chemistry",
                                    claim=base, status="unsupported", p=0.3)
    led.entries["h2"] = LedgerEntry(id="h2", statement="CCO > c1ccccc1 on qed in chemistry (replicates=8)",
                                    claim={**base, "replicates": 8}, status="refuted", p=0.01,
                                    holdout_p=0.6)
    led.entries["h3"] = LedgerEntry(id="h3", statement="Test whether potency > baseline on assay 3 in "
                                    "kinases can advance: Find inhibitors; then screen", status="supported",
                                    p=0.001)
    data_dir = client.cop.settings.data_dir
    data_dir.mkdir(parents=True)
    led.save(data_dir / "ledger.json")
    body = client.get("/ledger").json()
    rows = {e["id"]: e for e in body["entries"]}
    assert rows["h1"]["claim"] == {"arms": ["CCO"], "controls": ["c1ccccc1"], "objective": "qed",
                                   "domain": "chemistry", "replicates": None,
                                   "arm_labels": ["ethanol"], "control_labels": ["benzene"]}
    assert rows["h2"]["claim"]["replicates"] == 8
    assert rows["h3"]["claim"] is None
    items = body["lessons_items"]
    assert items["supported"] == [led.entries["h3"].statement]           # one item, '; ' and all
    assert items["refuted"] == [led.entries["h2"].statement]
    assert items["unsupported"] == [led.entries["h1"].statement] and items["provisional"] == []


def _promote(g, arm, value, statement=None):
    g.add_claim(statement=statement or f"{arm} beats the pool", domain="chemistry", objective="quality",
                arms=[arm], effect=0.1, p=0.01, status="promoted", arm_mean=value)


def test_kg(client):
    g = client.cop.kg
    _promote(g, "CC", 0.9)
    _promote(g, "C", 0.5)
    g.add_refuted("CCC", domain="chemistry", objective="quality", reason="failed held-out replication")
    body = client.get("/kg").json()
    assert body["stats"]["refuted"] == 1 and body["stats"]["claims"] == 2
    assert body["findings"] == [{"domain": "chemistry", "objective": "quality",
                                 "best": [["CC", 0.9], ["C", 0.5]],
                                 "oracle": {"name": "stub", "kind": "unknown",       # FakeCop's _Sim
                                            "label": "unknown oracle kind", "assumed": True}}]
    assert body["refuted"] == [{"domain": "chemistry", "subject": "CCC", "objective": "quality",
                                "reason": "failed held-out replication"}]


def test_kg_snapshot_is_consistent_while_a_job_writes(client):
    """/kg serves InMemoryKG.snapshot(), read under the graph's lock, and _node publishes each
    node complete; a research job writing on another thread can never show a half-built node."""
    g = client.cop.kg
    errors = []

    def churn():
        for i in range(2000):
            g.add_refuted(f"c{i}", domain="chemistry", objective="quality", reason="r")
            _promote(g, f"c{i}", float(i))

    old = sys.getswitchinterval()
    sys.setswitchinterval(1e-5)
    t = threading.Thread(target=churn, daemon=True)
    t.start()
    try:
        n = 0
        while t.is_alive() or n < 3:
            r = client.get("/kg")
            n += 1
            if r.status_code != 200:
                errors.append(r.text)
    finally:
        t.join(10)
        sys.setswitchinterval(old)
    assert errors == []
    body = client.get("/kg").json()
    assert body["stats"]["refuted"] == len(body["refuted"]) == 2000
    assert body["findings"][0]["best"][0] == ["c1999", 1999.0] and len(body["findings"][0]["best"]) == 5


def test_index_without_web_dir(client, monkeypatch, tmp_path):
    monkeypatch.setattr(api, "_WEB_DIR", tmp_path / "missing")
    r = client.get("/")
    assert r.status_code == 503 and r.json() == {"error": "web UI not built"}


def test_index_serves_web_page(client, monkeypatch, tmp_path):
    (tmp_path / "web").mkdir()
    (tmp_path / "web" / "index.html").write_text("<!doctype html><title>ui</title>", encoding="utf-8")
    monkeypatch.setattr(api, "_WEB_DIR", tmp_path / "web")
    r = client.get("/")
    assert r.status_code == 200 and "<title>ui</title>" in r.text


def test_job_registry_serialises_per_kind():
    reg = JobRegistry()
    order = []
    started, gate = threading.Event(), threading.Event()

    def slow(_job):
        started.set()
        gate.wait(2)
        order.append("slow")
        return {"n": 1}

    def fast(_job):
        order.append("fast")
        return {"n": 2}

    a = reg.submit("research", slow, {})
    b = reg.submit("research", fast, {})
    assert started.wait(2)
    assert reg.get(a).status == "running" and reg.get(b).status == "queued"
    assert reg.pending("research") == 2 and reg.pending("other") == 0
    gate.set()
    t0 = time.time()
    while reg.get(b).status != "done" and time.time() - t0 < 3:
        time.sleep(0.01)
    assert order == ["slow", "fast"]
    assert [j.id for j in reg.list()] == [b, a]      # newest first
    assert reg.get(a).to_dict(full=True)["result"] == {"n": 1}
    assert reg.get("missing") is None
    assert reg.pending("research") == 0


def test_category_labels_prefer_collector_titles(tmp_path):
    from aiscience import api
    (tmp_path / "categories.json").write_text('{"12_biology-genomics": {"title": "Domain — Biology"}}')
    labels = api._category_labels(tmp_path / "papers.json")
    assert labels["12_biology-genomics"] == "Domain — Biology"
    assert api._category_labels(tmp_path / "missing" / "papers.json") == {}
    assert api._humanise("07_llm-reasoning-agents") == "Llm reasoning agents"


def test_health_config_hides_corpus_path(monkeypatch, tmp_path):
    cop = Copilot(Settings(corpus_path=tmp_path / "secret-dir" / "papers.json",
                           data_dir=tmp_path / "data"), auto_index=False)
    monkeypatch.setattr(api, "_copilot", cop)
    monkeypatch.setattr(api, "_corpus_papers", lambda cop: [])
    body = asyncio.run(api.health())
    assert "secret-dir" not in body["config"] and "papers.json" in body["config"]


# ---- /health privacy reflects the wired components and every egress path ----

def _health_of(monkeypatch, tmp_path, **settings):
    cop = Copilot(Settings(corpus_path=tmp_path / "papers.json", data_dir=tmp_path / "data",
                           **settings), auto_index=False)
    monkeypatch.setattr(api, "_copilot", cop)
    monkeypatch.setattr(api, "_corpus_papers", lambda cop: [])
    return TestClient(api.app).get("/health").json()


def test_health_privacy_flags_an_external_embedding_endpoint(monkeypatch, tmp_path):
    body = _health_of(monkeypatch, tmp_path, embed="api", embed_base_url="https://embed.example.com/v1")
    p = body["privacy"]
    assert p["external"] is True and p["embed_external"] is True
    assert p["llm_external"] is False and p["llm"] == "stub" and p["embed"] == "api"
    assert "embed.example.com" not in body["config"]          # no endpoint URL on the HTTP surface


def test_health_privacy_flags_a_remote_vector_store(tmp_path):
    from types import SimpleNamespace
    s = Settings(store="qdrant", qdrant_url="https://abc.cloud.qdrant.io:6333",
                 corpus_path=tmp_path / "papers.json", data_dir=tmp_path / "data")
    cop = SimpleNamespace(settings=s, embedder=StubEmbedder(dim=8), verifier=StubVerifier(),
                          reranker=NoOpReranker())
    p = api._privacy(cop)
    assert p["external"] is True and p["store_external"] is True and p["embed_external"] is False


def test_health_privacy_reports_the_reranker_that_was_built(monkeypatch, tmp_path):
    import importlib.util
    if importlib.util.find_spec("sentence_transformers") is not None:
        pytest.skip("sentence-transformers is installed: the cross-encoder would load")
    p = _health_of(monkeypatch, tmp_path, rerank="cross-encoder")["privacy"]
    assert p["rerank"] == "none" and p["rerank_requested"] == "cross-encoder"
    assert p["rerank_error"].endswith("Error") and ":" not in p["rerank_error"]
    assert p["verify"] == "stub" and p["verify_requested"] == "stub"


@pytest.mark.parametrize("alias", ["ce", "bge", "cross-encoder"])
def test_health_reports_a_reranker_alias_by_its_canonical_name(tmp_path, alias):
    from types import SimpleNamespace
    s = Settings(rerank=alias, corpus_path=tmp_path / "papers.json", data_dir=tmp_path / "data")
    cop = SimpleNamespace(settings=s, embedder=StubEmbedder(dim=8), verifier=StubVerifier(),
                          reranker=NoOpReranker())
    assert api._privacy(cop)["rerank_requested"] == "cross-encoder"   # an alias is not a fallback


def test_health_config_carries_no_url_for_a_local_llm(monkeypatch, tmp_path):
    body = _health_of(monkeypatch, tmp_path, llm="custom", llm_base_url="http://127.0.0.1:8000/v1")
    assert "http" not in body["config"] and "custom" in body["config"]
    assert body["privacy"]["external"] is False and body["privacy"]["llm"] == "custom"


# ---- one Copilot per process; liveness and readiness ----

def _slow_copilot(monkeypatch, tmp_path, delay=0.3, error=None):
    calls = []

    def build():
        calls.append(1)
        time.sleep(delay)
        if error is not None:
            raise error
        return FakeCop(tmp_path)

    monkeypatch.setattr(api, "Copilot", build)
    return calls


def test_concurrent_first_requests_build_one_copilot(monkeypatch, tmp_path):
    calls = _slow_copilot(monkeypatch, tmp_path)
    barrier = threading.Barrier(8)
    results, seen = [], []

    def hit():
        c = TestClient(api.app)
        barrier.wait()
        results.append(c.get("/domains").status_code)
        seen.append(id(api._cop()))

    threads = [threading.Thread(target=hit) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert results == [200] * 8
    assert len(calls) == 1 and len(set(seen)) == 1


def test_livez_never_builds(monkeypatch, tmp_path):
    calls = _slow_copilot(monkeypatch, tmp_path)
    r = TestClient(api.app).get("/livez")
    assert r.status_code == 200 and r.json() == {"ok": True, "ready": False}
    assert calls == [] and api._copilot is None


def test_health_answers_503_while_indexing_then_200(monkeypatch, tmp_path):
    calls = _slow_copilot(monkeypatch, tmp_path, delay=0.5)
    c = TestClient(api.app)
    r = c.get("/health")
    assert r.status_code == 503 and r.json()["ok"] is False and r.json()["status"] == "indexing"
    assert {"stage", "done", "total", "elapsed_s"} <= set(r.json())
    # the 503 came while the build was still running: /health did not wait for it
    assert api._building() and api._copilot is None and len(calls) == 1
    assert c.get("/health").status_code == 503                # still building; no second build
    deadline = time.time() + 5
    while (r := c.get("/health")).status_code == 503 and time.time() < deadline:
        time.sleep(0.05)
    assert r.status_code == 200 and r.json()["ok"] is True
    assert len(calls) == 1
    assert c.get("/livez").json() == {"ok": True, "ready": True}


def test_livez_and_health_run_on_the_event_loop():
    # Requests waiting on _cop_lock can hold every threadpool thread; these two must not need one.
    assert inspect.iscoroutinefunction(api.livez)
    assert inspect.iscoroutinefunction(api.health)


def test_livez_answers_while_a_slow_build_holds_the_lock(monkeypatch, tmp_path):
    calls = _slow_copilot(monkeypatch, tmp_path, delay=2.0)
    builder = threading.Thread(target=lambda: TestClient(api.app).get("/domains"))
    builder.start()
    deadline = time.time() + 2
    while not api._cop_lock.locked() and time.time() < deadline:
        time.sleep(0.01)
    assert api._cop_lock.locked() and len(calls) == 1
    t0 = time.time()
    r = TestClient(api.app).get("/livez")
    assert r.json()["ok"] is True and r.json()["ready"] is False and r.json()["stage"] == "starting"
    assert time.time() - t0 < 1.0 and api._cop_lock.locked()  # answered while the build ran
    builder.join(5)


def _concurrent_first_requests(n, path="/corpus/stats"):
    barrier = threading.Barrier(n)
    results = []

    def hit():
        c = TestClient(api.app)
        barrier.wait()
        r = c.get(path)
        results.append((r.status_code, r.json()))

    threads = [threading.Thread(target=hit) for _ in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(15)
    assert len(results) == n
    return results


def test_waiters_on_a_failed_endpoint_build_do_not_rebuild(monkeypatch, tmp_path):
    calls = _slow_copilot(monkeypatch, tmp_path, delay=0.5,
                          error=RuntimeError("AISCI_EMBED=api: http://embed.local:11434 refused"))
    results = _concurrent_first_requests(6)
    assert len(calls) == 1                                    # one build, not one per waiter
    assert [s for s, _ in results] == [503] * 6
    for _, body in results:
        assert body == {"detail": "a model endpoint is unavailable (RuntimeError)"}
    assert api._copilot is None
    # a request that arrives after the failed build has finished tries again
    assert TestClient(api.app).get("/corpus/stats").status_code == 503
    assert len(calls) == 2


def test_waiters_on_a_failed_configuration_build_do_not_rebuild(monkeypatch, tmp_path):
    calls = _slow_copilot(monkeypatch, tmp_path, delay=0.5,
                          error=ValueError("unknown AISCI_VERIFY='LLM'"))
    results = _concurrent_first_requests(6)
    assert len(calls) == 1
    assert [s for s, _ in results] == [500] * 6
    for _, body in results:
        assert body["detail"].startswith("configuration error:") and "AISCI_VERIFY" in body["detail"]
    assert api._copilot is None
    assert TestClient(api.app).get("/corpus/stats").status_code == 500
    assert len(calls) == 2


def test_waiters_on_another_failed_build_get_a_500_naming_the_type(monkeypatch, tmp_path):
    calls = _slow_copilot(monkeypatch, tmp_path, delay=0.5, error=KeyError("secret-path"))
    c = TestClient(api.app, raise_server_exceptions=False)
    barrier = threading.Barrier(5)
    results = []

    def hit():
        barrier.wait()
        r = c.get("/corpus/stats")
        results.append((r.status_code, r.text))

    threads = [threading.Thread(target=hit) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(15)
    assert len(calls) == 1 and [s for s, _ in results] == [500] * 5
    assert all("KeyError" in text and "secret-path" not in text for _, text in results)


def test_health_reports_a_failed_build(monkeypatch, tmp_path):
    calls = _slow_copilot(monkeypatch, tmp_path, delay=0.0,
                          error=ValueError("unknown AISCI_VERIFY='LLM'"))
    c = TestClient(api.app)
    assert c.get("/health").status_code == 503
    api._build.thread.join(5)
    r = c.get("/health")
    assert r.status_code == 500 and "AISCI_VERIFY" in r.json()["detail"]
    assert len(calls) == 1                                    # /health does not rebuild in a loop
    # a request that needs the Copilot tries again (and fails the same way)
    assert c.get("/domains").status_code == 500 and len(calls) == 2


def test_configuration_error_is_json_and_not_cached(monkeypatch):
    monkeypatch.setenv("AISCI_VERIFY", "LLM")
    c = TestClient(api.app)
    r = c.get("/corpus/stats")
    assert r.status_code == 500 and r.headers["content-type"].startswith("application/json")
    assert "AISCI_VERIFY" in r.json()["detail"] and api._copilot is None
    assert "AISCI_VERIFY" in api._build.error


# ---- JSON errors ----

@pytest.mark.parametrize("content", ['{"entries": [', '{"foo": 1}', '[]'])
def test_malformed_ledger_is_a_json_500_naming_the_file(client, caplog, content):
    data_dir = client.cop.settings.data_dir
    data_dir.mkdir(parents=True)
    (data_dir / "ledger.json").write_text(content, encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="aiscience.api"):
        t0 = time.time()
        r = client.get("/ledger")
    assert r.status_code == 500 and r.headers["content-type"].startswith("application/json")
    detail = r.json()["detail"]
    assert "ledger.json" in detail and "retry" not in detail.replace("retrying", "")
    assert time.time() - t0 < 2
    assert any("ledger.json" in rec.getMessage() for rec in caplog.records)


def test_malformed_kg_is_a_json_500_naming_the_file(tmp_path, monkeypatch):
    cop = Copilot(Settings(data_dir=tmp_path / "data"), auto_index=False)
    cop.kg_path.parent.mkdir(parents=True, exist_ok=True)
    cop.kg_path.write_text('{"nodes": {', encoding="utf-8")
    monkeypatch.setattr(api, "_copilot", cop)
    r = TestClient(api.app).get("/kg")
    assert r.status_code == 500 and "kg.json" in r.json()["detail"]


def test_unreachable_embedding_endpoint_is_a_json_503(real_client, monkeypatch):
    httpx = pytest.importorskip("httpx")

    def down(texts):
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(real_client.cop.store.embedder, "embed_query", down)
    r = real_client.post("/ask", json={"question": "battery"})
    assert r.status_code == 503 and r.headers["content-type"].startswith("application/json")
    assert r.json() == {"detail": "a model endpoint is unavailable (ConnectError)"}


def test_embedder_runtime_error_is_a_json_503(client, monkeypatch):
    def down(texts):
        try:
            raise ConnectionRefusedError(111, "refused")
        except OSError as e:
            raise RuntimeError("AISCI_EMBED=api: embedding request to http://x/embeddings failed") from e

    monkeypatch.setattr(client.cop.store.embedder, "embed_query", down)
    r = client.get("/corpus/search", params={"q": "battery"})
    assert r.status_code == 503 and "RuntimeError" in r.json()["detail"]
    assert "http://x" not in r.text                         # the endpoint URL stays in the server log


def test_other_failures_are_a_json_500_naming_only_the_type(real_client, monkeypatch):
    def bug(texts):
        raise RuntimeError("secret internals")

    monkeypatch.setattr(real_client.cop.store.embedder, "embed_query", bug)
    r = real_client.post("/ask", json={"question": "battery"})
    assert r.status_code == 500 and r.json() == {"detail": "RuntimeError: internal error; see the server log"}

    def other(texts):
        raise ZeroDivisionError("secret internals")

    monkeypatch.setattr(real_client.cop.store.embedder, "embed_query", other)
    r = TestClient(api.app, raise_server_exceptions=False).post("/ask", json={"question": "battery"})
    assert r.status_code == 500
    assert r.json() == {"detail": "ZeroDivisionError: internal error; see the server log"}


# ---- input bounds ----

@pytest.mark.parametrize("body", [{"question": "battery", "k": 0}, {"question": "battery", "k": -3},
                                  {"question": "battery", "k": 51}, {"question": ""},
                                  {"question": "   "}, {"question": "x" * 4001}])
def test_ask_rejects_out_of_range_input(client, body):
    assert client.post("/ask", json=body).status_code == 422


@pytest.mark.parametrize("body", [{"goal": "battery", "n": 0}, {"goal": "battery", "n": -1},
                                  {"goal": "battery", "n": 51}, {"goal": ""}, {"goal": " \n"}])
def test_hypothesize_rejects_out_of_range_input(client, body):
    assert client.post("/hypothesize", json=body).status_code == 422


def test_research_rejects_a_blank_goal(client):
    assert client.post("/research", json={"goal": "   "}).status_code == 422
    assert client.cop.research_calls == []


def test_valid_ask_and_hypothesize_still_answer(real_client):
    r = real_client.post("/ask", json={"question": "Bayesian optimization catalyst yield", "k": 1})
    assert r.status_code == 200 and r.json()["sources"]
    assert real_client.post("/hypothesize", json={"goal": "catalyst yield", "n": 1}).status_code == 200


# ---- library search runs no LLM ----

def _count_llm(monkeypatch, llm):
    counts = {"score_relevance": 0, "summarize_for_query": 0}
    for name in counts:
        real = getattr(llm, name)

        def spy(*a, _real=real, _name=name, **kw):
            counts[_name] += 1
            return _real(*a, **kw)

        monkeypatch.setattr(llm, name, spy)
    return counts


def test_corpus_search_makes_no_llm_calls(real_client, monkeypatch):
    counts = _count_llm(monkeypatch, real_client.cop.retriever.llm)
    body = real_client.get("/corpus/search", params={"q": "bayesian optimization catalyst", "k": 10}).json()
    assert counts == {"score_relevance": 0, "summarize_for_query": 0}
    assert body["hits"] and "Bayesian" in body["hits"][0]["title"]
    assert all(h["relevance"] is None for h in body["hits"])
    assert real_client.get("/corpus/search", params={"q": "x", "k": 31}).status_code == 422
    # /ask still scores and summarises its passages
    real_client.post("/ask", json={"question": "bayesian optimization catalyst"})
    assert counts["score_relevance"] > 0


# ---- literature proposals only when asked ----

def _count_literature(monkeypatch):
    from aiscience.platform import program
    made = []
    real_init = program.LiteratureProposer.__init__

    def init(self, *a, **kw):
        made.append(1)
        real_init(self, *a, **kw)

    monkeypatch.setattr(program.LiteratureProposer, "__init__", init)
    return made


@pytest.mark.parametrize("sent, expected, constructed", [(None, False, 0), (True, True, 1)])
def test_research_runs_literature_only_when_asked(real_client, monkeypatch, sent, expected, constructed):
    made = _count_literature(monkeypatch)
    body = {"goal": "improve catalyst yield", "rounds": 1, "domains": ["chemistry"],
            "budget_evaluations": 300}
    if sent is not None:
        body["literature"] = sent
    jid = real_client.post("/research", json=body).json()["job_id"]
    job = _wait(real_client, jid, timeout=60)
    assert job["status"] == "done", job
    assert job["params"]["literature"] is expected and len(made) == constructed


# ---- a job's result is this run's, the ledger's totals are separate ----

def test_second_research_job_reports_only_its_own_promotions(real_client):
    def run(goal, domain, **extra):
        body = {"goal": goal, "rounds": 1, "domains": [domain], "budget_evaluations": 300, **extra}
        job = _wait(real_client, real_client.post("/research", json=body).json()["job_id"], timeout=60)
        assert job["status"] == "done", job
        return job["result"]

    first = run("improve catalyst yield", "chemistry")
    assert first["promoted"] and {p["domain"] for p in first["promoted"]} == {"chemistry"}
    second = run("a totally different goal", "biology")
    assert second["promoted"] and {p["domain"] for p in second["promoted"]} == {"biology"}
    counts = second["ledger"]["counts"]
    assert counts["promoted"] == len(first["promoted"]) + len(second["promoted"])
    assert counts["tested"] == first["tested"] + second["tested"]
    assert sum(v for k, v in counts.items() if k not in ("tested", "total")) == counts["total"]
    assert second["stopped_reason"] == "rounds" and second["budget_kind"] == ""
    starved = run("a third goal", "chemistry", budget_evaluations=1)
    assert starved["stopped_reason"] == "budget" and starved["budget_kind"] == "evaluations"


# ---- jobs over HTTP ----

def test_unencodable_job_result_is_an_error_not_a_500(client):
    jid = api._jobs.submit("research", lambda _job: {"x": object()}, {"goal": "g"})
    body = _wait(client, jid)
    assert body["status"] == "error" and "JSON" in body["error"]


# ---- /docs gone, headers on every response ----

def test_no_cdn_docs_pages(client):
    assert client.get("/docs").status_code == 404
    assert client.get("/redoc").status_code == 404
    r = client.get("/openapi.json")
    assert r.status_code == 200 and r.json()["info"]["title"] == "AI-for-Science Platform API"


@pytest.mark.parametrize("path", ["/", "/static/app.js", "/livez", "/jobs/nope"])
def test_security_headers_on_every_response(client, path):
    r = client.get(path)
    csp = r.headers.get("content-security-policy", "")
    assert "frame-ancestors 'none'" in csp and "default-src 'self'" in csp
    assert r.headers.get("x-content-type-options") == "nosniff"
    assert r.headers.get("referrer-policy") == "no-referrer"


# ---- the API reads .env at import ----

def _import_api_in(cwd, env_extra=None):
    """Import aiscience.api in a fresh interpreter with `cwd` as the working directory; return
    (AISCI_SIM after import, config.ENV_FILE name, stderr)."""
    import os
    import subprocess
    from pathlib import Path
    root = Path(api.__file__).resolve().parents[1]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("AISCI_", "AI4SCI_"))}
    env.update({"PYTHONPATH": str(root), **(env_extra or {})})
    code = ("import logging, os; logging.basicConfig(level=logging.WARNING)\n"
            "import aiscience.api as a\n"
            "from aiscience import config\n"
            "print(os.environ.get('AISCI_SIM', ''), config.ENV_FILE.name if config.ENV_FILE else '')")
    proc = subprocess.run([sys.executable, "-c", code], cwd=cwd, env=env, capture_output=True,
                          text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    sim, _, name = proc.stdout.strip().partition(" ")
    return sim, name, proc.stderr


def test_api_import_loads_dotenv_from_the_working_directory(tmp_path):
    (tmp_path / ".env").write_text("AISCI_SIM=rdkit # chemistry oracle\n", encoding="utf-8")
    assert _import_api_in(tmp_path)[:2] == ("rdkit", ".env")
    # the real environment wins over the file
    assert _import_api_in(tmp_path, {"AISCI_SIM": "shape"})[:2] == ("shape", ".env")
    (tmp_path / ".env").unlink()
    assert _import_api_in(tmp_path)[:2] == ("", "")


# ---- optional shared-token authentication ----

_WARNING = "AISCI_API_TOKEN is not set: the API is unauthenticated"


def test_token_guards_every_route_but_the_page_and_liveness(client, monkeypatch):
    monkeypatch.setenv("AISCI_API_TOKEN", "secret")
    r = client.get("/ledger")
    assert r.status_code == 401 and r.headers["content-type"].startswith("application/json")
    assert "Authorization: Bearer" in r.json()["detail"] and "secret" not in r.text
    assert r.headers["www-authenticate"] == "Bearer"
    assert "frame-ancestors 'none'" in r.headers["content-security-policy"]    # headers on a 401 too
    assert client.get("/ledger", headers={"Authorization": "Bearer secret"}).status_code == 200
    assert client.get("/ledger", headers={"Authorization": "bearer secret"}).status_code == 200
    for bad in ("Bearer wrong", "Bearer ", "secret", "Basic secret", "Bearer secretX"):
        assert client.get("/ledger", headers={"Authorization": bad}).status_code == 401, bad
    for path in ("/health", "/jobs", "/openapi.json", "/jobs/nope"):
        assert client.get(path).status_code == 401, path
    assert client.post("/ask", json={"question": "q"}).status_code == 401
    assert client.get("/").status_code == 200
    assert client.get("/livez").status_code == 200
    assert client.get("/static/app.js").status_code == 200


def test_a_non_ascii_token_matches_its_utf8_and_latin1_bytes(client, monkeypatch):
    monkeypatch.setenv("AISCI_API_TOKEN", "t\u00f6k")
    utf8 = [(b"authorization", b"Bearer t\xc3\xb6k")]          # curl / httpx send UTF-8
    latin1 = [(b"authorization", b"Bearer t\xf6k")]             # a browser's fetch sends Latin-1
    assert client.get("/health", headers=utf8).status_code == 200
    assert client.get("/health", headers=latin1).status_code == 200
    for bad in (b"Bearer t\xc3\xb6kk", b"Bearer tok", b"Bearer t\xc3\xb6", b"Basic t\xc3\xb6k"):
        assert client.get("/health", headers=[(b"authorization", bad)]).status_code == 401, bad


def test_without_a_token_the_api_is_open(client):
    assert client.get("/ledger").status_code == 200
    assert client.get("/ledger", headers={"Authorization": "Bearer anything"}).status_code == 200


def test_unauthenticated_start_up_logs_one_warning(tmp_path):
    stderr = _import_api_in(tmp_path)[2]
    assert stderr.count(_WARNING) == 1
    assert _WARNING not in _import_api_in(tmp_path, {"AISCI_API_TOKEN": "secret"})[2]
