"""API start-up: the lifespan checks the configuration and the
corpus before the server accepts requests and starts the index build at once; /livez and the 503
body report the build's stage; every response carries X-Server-Started; /health names the
data directory and corpus file and reports whether the local model endpoints answer; the job
registry keeps its records in <data_dir>/jobs.jsonl."""
from __future__ import annotations

import http.server
import logging
import socket
import threading
import time
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from aiscience import api  # noqa: E402
from aiscience.app import Copilot  # noqa: E402
from aiscience.config import Settings  # noqa: E402
from aiscience.knowledge import store as store_mod  # noqa: E402
from aiscience.knowledge.ingest import build_chunks  # noqa: E402
from aiscience.knowledge.store import InMemoryVectorStore  # noqa: E402
from aiscience.models.embeddings import StubEmbedder  # noqa: E402

LOGGER = "uvicorn.error.aiscience"


def _config_errors(caplog) -> list[logging.LogRecord]:
    return [r for r in caplog.records
            if r.name == LOGGER and r.getMessage().startswith("configuration error")]


def _wait_ready(client, timeout=60.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        body = client.get("/livez").json()
        if body["ready"]:
            return body
        time.sleep(0.02)
    raise AssertionError("the build did not finish")


# ---- the configuration is checked at start ----

def test_a_typo_in_a_selector_stops_the_server_at_start(real_api, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)
    monkeypatch.setenv("AISCI_LLM", "olama")
    with pytest.raises(ValueError, match="AISCI_LLM"):
        with real_api:
            pass
    errors = _config_errors(caplog)
    assert len(errors) == 1 and "AISCI_LLM" in errors[0].getMessage()
    assert errors[0].levelno == logging.ERROR
    assert api._build.thread is None and api._copilot is None      # no build was started


def test_a_missing_corpus_stops_the_server_at_start(real_api, caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)
    real_api.corpus.unlink()
    with pytest.raises(OSError):
        with real_api:
            pass
    errors = _config_errors(caplog)
    assert len(errors) == 1 and str(real_api.corpus) in errors[0].getMessage()
    assert api._build.thread is None


def test_the_start_up_is_skipped_when_a_copilot_is_already_set(real_api, monkeypatch):
    sentinel = object()
    monkeypatch.setattr(api, "_copilot", sentinel)
    monkeypatch.setenv("AISCI_LLM", "olama")        # would stop a real start
    with real_api:
        pass
    assert api._build.thread is None and api._copilot is sentinel


# ---- the build starts at start and reports its stages ----

class _SlowEmbedder(StubEmbedder):
    """The stub embedder, 0.15 s per document batch (queries stay fast)."""

    def embed(self, texts):
        time.sleep(0.15)
        return super().embed(texts)

    def embed_query(self, texts):
        return StubEmbedder.embed(self, texts)


def test_the_build_starts_at_start_and_livez_reports_its_progress(real_api, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)
    monkeypatch.setattr("aiscience.app.build_embedder", lambda s: _SlowEmbedder(dim=64))
    monkeypatch.setattr(store_mod, "PROGRESS_BATCH", 2)      # several embedding batches
    seen = []
    with real_api as c:
        # no request has asked for the Copilot: the lifespan started the build
        assert api._build.thread is not None
        deadline = time.time() + 60
        while time.time() < deadline:
            body = c.get("/livez").json()
            if body["ready"]:
                break
            seen.append(body)
            time.sleep(0.02)
        assert body == {"ok": True, "ready": True}          # no progress fields once ready
    embedding = [b for b in seen if b.get("stage") == "embedding"]
    assert embedding, seen
    for b in embedding:
        assert b["total"] > 0 and 0 <= b["done"] <= b["total"] and b["elapsed_s"] >= 0
    assert any(0 < b["done"] < b["total"] for b in embedding)   # a count between batches
    msgs = [r.getMessage() for r in caplog.records if r.name == LOGGER]
    assert any(m.startswith("config: ") and "llm=stub" in m for m in msgs)
    assert any(m.startswith("indexing 3 papers") and str(real_api.data_dir) in m for m in msgs)
    assert any(m.startswith("ready in ") for m in msgs)


def test_the_503_body_carries_the_build_stage(real_api, monkeypatch):
    monkeypatch.setattr("aiscience.app.build_embedder", lambda s: _SlowEmbedder(dim=64))
    r = real_api.get("/health")
    assert r.status_code == 503
    body = r.json()
    assert body["ok"] is False and body["status"] == "indexing"
    assert {"stage", "done", "total", "elapsed_s"} <= set(body)
    assert isinstance(body["stage"], str) and body["stage"]
    _wait_ready(real_api)


def test_livez_carries_no_progress_before_any_build(real_api):
    assert real_api.get("/livez").json() == {"ok": True, "ready": False}


# ---- Copilot.index and the store report their stages ----

def _write_corpus(tmp_path) -> Path:
    from tests.conftest import API_CORPUS
    import json
    p = tmp_path / "c" / "papers.json"
    p.parent.mkdir()
    p.write_text(json.dumps(API_CORPUS), encoding="utf-8")
    return p


def test_copilot_index_reports_its_stages_in_order(tmp_path):
    corpus = _write_corpus(tmp_path)
    s = Settings(corpus_path=corpus, data_dir=tmp_path / "data")
    calls = []
    cop = Copilot(s, auto_index=False)
    assert cop.index(progress=lambda st, d, t: calls.append((st, d, t))) == 3
    stages = [st for st, _, _ in calls]
    assert stages[:3] == ["loading corpus", "chunking", "loading models"]
    assert stages[-1] == "keyword index" and "embedding" in stages
    assert calls[1] == ("chunking", 0, 3)
    emb = [(d, t) for st, d, t in calls if st == "embedding"]
    assert emb[0] == (0, cop.store.size) and emb[-1] == (cop.store.size, cop.store.size)
    # a second build on the same data_dir is served by the embedding cache: one (n, n) report
    calls.clear()
    cop2 = Copilot(Settings(corpus_path=corpus, data_dir=tmp_path / "data"), auto_index=False)
    cop2.index(progress=lambda st, d, t: calls.append((st, d, t)))
    assert [(d, t) for st, d, t in calls if st == "embedding"] == [(cop2.store.size, cop2.store.size)]


def test_copilot_index_without_progress_is_unchanged(tmp_path):
    corpus = _write_corpus(tmp_path)
    cop = Copilot(Settings(corpus_path=corpus, data_dir=tmp_path / "data"), auto_index=False)
    assert cop.index() == 3 and cop.store.size > 0


def test_a_store_without_progress_gets_one_embedding_report(tmp_path):
    corpus = _write_corpus(tmp_path)
    cop = Copilot(Settings(corpus_path=corpus, data_dir=tmp_path / "data"), auto_index=False)

    class NoProgressStore:
        size = 0

        def index(self, papers, chunks):
            self.size = len(chunks)

    cop.store = NoProgressStore()
    calls = []
    cop.index(progress=lambda st, d, t: calls.append((st, d, t)))
    assert ("embedding", 0, cop.store.size) in calls and cop.store.size > 0
    assert "keyword index" not in [st for st, _, _ in calls]


def test_store_progress_batches_give_the_same_matrix(papers, monkeypatch):
    chunks = build_chunks(papers)
    plain = InMemoryVectorStore(StubEmbedder(dim=64))
    plain.index(papers, chunks)
    monkeypatch.setattr(store_mod, "PROGRESS_BATCH", 3)
    calls = []
    batched = InMemoryVectorStore(StubEmbedder(dim=64))
    batched.index(papers, chunks, progress=lambda st, d, t: calls.append((st, d, t)))
    assert np.array_equal(plain._matrix, batched._matrix)
    n = len(chunks)
    emb = [(d, t) for st, d, t in calls if st == "embedding"]
    assert emb == [(0, n)] + [(min(i + 3, n), n) for i in range(0, n, 3)]
    assert calls[-1] == ("keyword index", 0, 0)


def test_store_progress_on_a_cache_hit_is_one_full_report(papers, tmp_path):
    chunks = build_chunks(papers)
    InMemoryVectorStore(StubEmbedder(dim=64), cache_dir=tmp_path).index(papers, chunks)
    calls = []
    InMemoryVectorStore(StubEmbedder(dim=64), cache_dir=tmp_path).index(
        papers, chunks, progress=lambda st, d, t: calls.append((st, d, t)))
    assert calls == [("embedding", len(chunks), len(chunks)), ("keyword index", 0, 0)]


# ---- X-Server-Started ----

def test_every_response_carries_the_same_server_start(real_api, monkeypatch):
    a = real_api.get("/livez")
    b = real_api.get("/jobs")
    c = real_api.get("/static/app.js")
    values = {r.headers.get("x-server-started") for r in (a, b, c)}
    assert values == {api.SERVER_STARTED}
    assert float(api.SERVER_STARTED) <= time.time()
    monkeypatch.setenv("AISCI_API_TOKEN", "s3cret")
    denied = real_api.get("/jobs")
    assert denied.status_code == 401 and denied.headers["x-server-started"] == api.SERVER_STARTED


# ---- /health: data_dir, corpus.source and endpoints ----

def test_health_names_the_data_dir_and_corpus_file_only(real_api):
    real_api.get("/health")
    _wait_ready(real_api)
    body = real_api.get("/health").json()
    assert body["data_dir"] == "data" and body["corpus"]["source"] == "papers.json"
    assert str(real_api.data_dir) not in str(body)
    assert body["endpoints"] == {}                          # stub models: nothing to probe


def _closed_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def fresh_probe_cache(monkeypatch):
    monkeypatch.setattr(api, "_endpoint_cache", {})


def test_an_unreachable_local_llm_is_reported_quickly(real_api, monkeypatch, fresh_probe_cache):
    monkeypatch.setenv("AISCI_LLM", "custom")
    monkeypatch.setenv("AISCI_LLM_BASE_URL", f"http://127.0.0.1:{_closed_port()}/v1")
    real_api.get("/health")
    _wait_ready(real_api)
    t0 = time.time()
    body = real_api.get("/health").json()
    assert time.time() - t0 < 3.0
    llm = body["endpoints"]["llm"]
    assert llm["reachable"] is False and llm["error"] and llm["url"].startswith("http://127.0.0.1:")
    assert "embed" not in body["endpoints"]


class _ModelsHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        code = 200 if self.path == "/v1/models" else 404
        self.send_response(code)
        self.send_header("content-type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"data": []}')

    def log_message(self, *a):
        pass


@pytest.fixture
def models_server():
    srv = http.server.HTTPServer(("127.0.0.1", 0), _ModelsHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/v1"
    srv.shutdown()
    srv.server_close()


def test_a_reachable_local_endpoint_is_probed_once_per_ttl(models_server, monkeypatch, fresh_probe_cache):
    probes = []
    real_probe = api._probe_endpoint

    def counting(url):
        probes.append(url)
        return real_probe(url)

    monkeypatch.setattr(api, "_probe_endpoint", counting)
    s = Settings(llm="custom", llm_base_url=models_server, embed="api", embed_base_url=models_server)
    first = api._endpoints(s)
    assert first == {"llm": {"url": models_server, "reachable": True, "error": ""},
                     "embed": {"url": models_server, "reachable": True, "error": ""}}
    assert probes == [models_server]                      # one URL, probed once for both
    assert api._endpoints(s) == first and probes == [models_server]    # cached
    monkeypatch.setattr(api, "ENDPOINT_TTL", 0.0)
    api._endpoints(s)
    assert len(probes) == 2                                # expired: probed again


def test_external_providers_and_the_stub_are_never_probed(monkeypatch, fresh_probe_cache):
    def no_probe(url):
        raise AssertionError(f"probed {url}")

    monkeypatch.setattr(api, "_probe_endpoint", no_probe)
    assert api._endpoints(Settings()) == {}
    assert api._endpoints(Settings(llm="openai")) == {}
    assert api._endpoints(Settings(embed="api", embed_base_url="https://embed.example.com/v1")) == {}
    assert api._endpoints(Settings(llm="custom", llm_base_url="https://llm.example.com/v1")) == {}


def test_a_probe_never_raises(monkeypatch):
    class Boom:
        @staticmethod
        def get(*a, **kw):
            raise RuntimeError("anything")

    monkeypatch.setattr(api, "_httpx", Boom)
    assert api._probe_endpoint("http://127.0.0.1:1/v1") == {
        "url": "http://127.0.0.1:1/v1", "reachable": False, "error": "RuntimeError"}


def test_endpoint_urls_carry_no_credentials(real_api, monkeypatch, fresh_probe_cache):
    probed = []

    class Recorder:
        @staticmethod
        def get(url, **kw):
            probed.append((url, kw))
            raise ConnectionError("closed")

    monkeypatch.setattr(api, "_httpx", Recorder)
    secret = "http://user:s3cret@127.0.0.1:9/v1?key=abc#frag"
    s = Settings(llm="custom", llm_base_url=secret)
    assert api._endpoints(s)["llm"]["url"] == "http://127.0.0.1:9/v1"
    assert probed == [("http://127.0.0.1:9/v1/models", {"timeout": api.ENDPOINT_TIMEOUT})]
    # a URL without userinfo, query or fragment is reported as it is
    assert api._public_url("http://LocalHost:11434/v1") == "http://LocalHost:11434/v1"
    assert api._public_url("http://[::1]:11434/v1/") == "http://[::1]:11434/v1/"
    assert api._public_url("http://[::1/v1") == ""                       # unparsable: not probed
    # and nothing of the credential reaches /health
    monkeypatch.setenv("AISCI_LLM", "custom")
    monkeypatch.setenv("AISCI_LLM_BASE_URL", "http://user:s3cret@127.0.0.1:9/v1")
    real_api.get("/health")
    _wait_ready(real_api)
    r = real_api.get("/health")
    assert r.json()["endpoints"]["llm"]["url"] == "http://127.0.0.1:9/v1"
    assert "s3cret" not in r.text and "user" not in r.text
    assert all("s3cret" not in u and "user" not in u for u, _ in probed)


def test_a_failed_build_logs_one_error_line_on_the_start_up_logger(real_api, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)

    def broken(s):
        raise RuntimeError("embedder exploded")

    monkeypatch.setattr("aiscience.app.build_embedder", broken)
    with real_api:
        api._build.thread.join(60)
    failed = [r for r in caplog.records
              if r.name == LOGGER and r.getMessage().startswith("index build failed: ")]
    assert len(failed) == 1 and failed[0].levelno == logging.ERROR
    assert "embedder exploded" in failed[0].getMessage()


def test_the_missing_fastapi_message_names_the_api_extra():
    src = Path(api.__file__).read_text(encoding="utf-8")
    assert 'pip install -e ".[api]"' in src and "pip install fastapi uvicorn" not in src


# ---- the job registry keeps its records in <data_dir>/jobs.jsonl ----

def test_the_job_registry_is_built_on_the_data_dir_store(real_api, monkeypatch):
    monkeypatch.setattr(api, "_jobs", None)
    reg = api.jobs_registry()
    store = real_api.data_dir / "jobs.jsonl"
    jid = reg.submit("other", lambda _job: {"n": 1}, {"goal": "g"})
    deadline = time.time() + 10
    while reg.get(jid).status != "done" and time.time() < deadline:
        time.sleep(0.02)
    assert reg.get(jid).status == "done" and store.is_file()
    # a restarted server (a new registry on the same file) lists the job without its result
    monkeypatch.setattr(api, "_jobs", None)
    listed = {j["id"]: j for j in real_api.get("/jobs").json()}
    assert listed[jid]["status"] == "done" and listed[jid]["result_lost"] is True
    assert api._jobs is not reg


def test_the_job_registry_reports_a_configuration_error(real_api, monkeypatch):
    monkeypatch.setattr(api, "_jobs", None)
    monkeypatch.setenv("AISCI_LLM", "olama")
    r = real_api.get("/jobs")
    assert r.status_code == 500 and r.headers["content-type"].startswith("application/json")
    assert r.json()["detail"].startswith("configuration error:") and "AISCI_LLM" in r.json()["detail"]
    assert api._jobs is None
