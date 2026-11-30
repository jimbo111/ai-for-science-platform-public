"""The API end to end with a real Copilot: `real_api` (tests/conftest.py) points AISCI_CORPUS at a
three-paper corpus in tmp_path and lets the real `api._cop()` build the Copilot from the
environment, so these cases cover what a fake Copilot cannot: the settings a deployment sets,
the components that were actually wired, and payloads produced by the real pipeline (stub
models, no network).

Mechanics that a fake Copilot covers well (input bounds, error mapping, job queueing, library
search without LLM calls, literature only when asked) stay in tests/test_api_ui.py."""
from __future__ import annotations

import re
import threading
import time
from pathlib import Path

import pytest

pytest.importorskip("fastapi")

from conftest import API_CORPUS  # noqa: E402

from aiscience.reasoning.ledger import STATUSES  # noqa: E402


def ready_health(client, timeout=60.0):
    """GET /health until it stops answering 503 'indexing' (the first call starts the build)."""
    deadline = time.time() + timeout
    while True:
        r = client.get("/health")
        if r.status_code != 503 or time.time() > deadline:
            return r
        assert r.json()["ok"] is False and r.json()["status"] == "indexing"
        time.sleep(0.05)


def run_job(client, timeout=120.0, **body):
    jid = client.post("/research", json=body).json()["job_id"]
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = client.get(f"/jobs/{jid}").json()
        if job["status"] in ("done", "error"):
            assert job["status"] == "done", job
            return job["result"]
        time.sleep(0.05)
    raise AssertionError(f"research job {jid} did not finish in {timeout} s")


def research(client, goal="improve catalyst yield", domain="chemistry", **extra):
    return run_job(client, **{"goal": goal, "rounds": 1, "domains": [domain], "budget_evaluations": 300,
                              **extra})


# ---- the fixture: a Copilot built from the environment, writing only under tmp_path ----

def test_the_copilot_is_built_from_the_environment(real_api):
    api = real_api.api
    assert api._copilot is None                               # nothing is built before a request
    stats = real_api.get("/corpus/stats").json()
    assert stats["papers"] == len(API_CORPUS) == 3
    assert {s["source"] for s in stats["sources"]} == {"arxiv", "openalex", "pubmed"}
    cop = api._copilot
    assert cop is not None and api._cop() is cop
    assert Path(cop.settings.corpus_path) == real_api.corpus
    assert Path(cop.settings.data_dir) == real_api.data_dir


def test_nothing_is_written_outside_the_data_dir(real_api, tmp_path, monkeypatch):
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    assert real_api.post("/ask", json={"question": "Bayesian optimization catalyst yield"}).status_code == 200
    research(real_api)
    assert not (cwd / ".aiscience").exists() and list(cwd.iterdir()) == []
    assert (real_api.data_dir / "ledger.json").is_file()


def test_concurrent_first_requests_build_one_real_copilot(real_api, monkeypatch):
    api = real_api.api
    built = []
    real_cls = api.Copilot

    def counting(*a, **kw):
        built.append(1)
        time.sleep(0.2)                       # a build long enough for every request to arrive
        return real_cls(*a, **kw)

    monkeypatch.setattr(api, "Copilot", counting)
    barrier = threading.Barrier(6)
    codes, seen = [], []

    def hit():
        barrier.wait()
        codes.append(real_api.get("/domains").status_code)
        seen.append(id(api._cop()))

    threads = [threading.Thread(target=hit) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert codes == [200] * 6 and len(built) == 1 and len(set(seen)) == 1


# ---- /health reports the wired components and every egress path ----

def test_health_on_stub_models(real_api):
    r = ready_health(real_api)
    assert r.status_code == 200
    body = r.json()
    assert body["corpus"]["papers"] == 3 and body["corpus"]["chunks"] == body["chunks"] > 0
    assert body["privacy"] == {"external": False, "llm_external": False, "embed_external": False,
                               "store_external": False, "llm": "stub", "embed": "stub",
                               "verify": "stub", "verify_requested": "stub", "rerank": "none",
                               "rerank_requested": "none", "rerank_error": "", "sim": "stub"}
    # the corpus by file name only: the deployment's directories stay off the HTTP surface
    assert "papers.json" in body["config"] and str(real_api.corpus.parent) not in body["config"]
    assert real_api.get("/livez").json() == {"ok": True, "ready": True}


def test_health_flags_an_external_embedding_endpoint(real_api, monkeypatch):
    """AISCI_EMBED=api on a third-party host: the corpus and every query leave the machine,
    so `external` is true although the LLM is the local stub."""
    from aiscience.models import embeddings

    stub = embeddings.StubEmbedder(dim=64)

    def offline(self, texts, prefix=""):                     # no network: vectors from the stub
        out = stub.embed(list(texts))
        self._dim = out.shape[1]
        return out

    monkeypatch.setattr(embeddings.OpenAICompatEmbedder, "_embed", offline)
    monkeypatch.setenv("AISCI_EMBED", "api")
    monkeypatch.setenv("AISCI_EMBED_BASE_URL", "https://embed.example.com/v1")
    r = ready_health(real_api)
    assert r.status_code == 200, r.text
    body = r.json()
    p = body["privacy"]
    assert p["external"] is True and p["embed_external"] is True
    assert p["llm_external"] is False and p["store_external"] is False
    assert p["embed"] == "api" and p["llm"] == "stub"
    assert "embed.example.com" not in r.text                   # no endpoint URL on the HTTP surface


def test_health_config_carries_no_url_for_a_local_llm(real_api, monkeypatch):
    monkeypatch.setenv("AISCI_LLM", "custom")
    monkeypatch.setenv("AISCI_LLM_BASE_URL", "http://127.0.0.1:9/v1")
    r = ready_health(real_api)
    assert r.status_code == 200, r.text
    body = r.json()
    assert "http" not in body["config"] and "127.0.0.1" not in body["config"]
    # the local endpoint's URL appears only in `endpoints`, with its reachability
    assert set(body["endpoints"]) == {"llm"} and body["endpoints"]["llm"]["url"] == "http://127.0.0.1:9/v1"
    assert "127.0.0.1" not in r.text.replace('"url":"http://127.0.0.1:9/v1"', "")
    assert body["privacy"]["llm"] == "custom" and body["privacy"]["external"] is False


def test_llm_verification_on_the_stub_llm_is_a_named_configuration_error(real_api, monkeypatch):
    """AISCI_VERIFY=llm without a real LLM: /health once answered 200 with verify 'llm' while the
    stub verifier ran. The build now refuses the setting, and /health says which one."""
    monkeypatch.setenv("AISCI_VERIFY", "llm")
    r = ready_health(real_api)
    assert r.status_code == 500 and r.headers["content-type"].startswith("application/json")
    assert "AISCI_VERIFY" in r.json()["detail"]
    r = real_api.get("/corpus/stats")
    assert r.status_code == 500 and r.json()["detail"].startswith("configuration error:")
    assert real_api.api._copilot is None


# ---- /ask: refusals carry no claims and cite nothing ----

def test_a_grounded_answer_reports_its_claims_and_cited_sources(real_api):
    a = real_api.post("/ask", json={"question": "Bayesian optimization catalyst yield", "k": 3}).json()
    assert a["claims"] >= 1 and a["grounding"] > 0
    cited = {s["marker"] for s in a["sources"] if s["cited"]}
    assert cited and cited == set(re.findall(r"P\d+", a["answer"]))
    by_marker = {s["marker"]: s for s in a["sources"]}
    assert by_marker["P1"]["url"] == "https://arxiv.org/abs/2001.00001"


def test_a_refusal_has_no_claims_and_cites_no_source(real_api):
    a = real_api.post("/ask", json={"question": "zebra migration patterns across Antarctic ice", "k": 3}).json()
    assert a["claims"] == 0 and a["unverified"] == []
    assert a["sources"] and not any(s["cited"] for s in a["sources"])
    assert "" in {s["url"] for s in a["sources"]}               # the url-less paper comes back as ''


# ---- research results: this run apart from the ledger, structured claims ----

def test_research_result_rows_carry_structured_claims(real_api):
    res = research(real_api)
    assert res["gate"] == "pending-human-review" and res["stopped_reason"] == "rounds"
    assert res["promoted"], res
    for row in res["promoted"]:
        claim = row["claim"]
        assert set(claim) == {"arms", "controls", "objective", "domain", "replicates",
                              "arm_labels", "control_labels"}
        assert claim["arms"] and claim["controls"] and claim["domain"] == row["domain"] == "chemistry"
        assert all(a in row["statement"] for a in claim["arms"] + claim["controls"])
    counts = res["ledger"]["counts"]
    assert set(counts) == set(STATUSES) | {"tested", "total"}
    # 'tested' counts entries with a p-value; the other status counts partition the ledger
    assert sum(counts[s] for s in STATUSES if s != "tested") == counts["total"]
    assert counts["promoted"] == len(res["promoted"]) and counts["tested"] == res["tested"]


def test_ledger_rows_and_lessons_come_back_structured(real_api):
    research(real_api)
    body = real_api.get("/ledger").json()
    statements = {e["statement"] for e in body["entries"]}
    assert body["entries"] and body["counts"]["total"] == len(body["entries"])
    assert any(e["claim"] is not None for e in body["entries"])
    for e in body["entries"]:
        if e["claim"] is not None:
            assert isinstance(e["claim"]["arms"], list) and isinstance(e["claim"]["controls"], list)
            assert e["claim"]["domain"] == e["domain"]
    items = body["lessons_items"]
    assert set(items) == {"supported", "provisional", "refuted", "unsupported"}
    listed = [s for group in items.values() for s in group]
    assert listed and all(s in statements for s in listed)       # whole statements, never split
    assert all(len(group) <= 5 for group in items.values())


def test_a_starved_run_names_the_budget_that_stopped_it(real_api):
    res = research(real_api, budget_evaluations=1)
    assert res["stopped_reason"] == "budget" and res["budget_kind"] == "evaluations"
    res = run_job(real_api, goal="improve catalyst yield", rounds=1, domains=["chemistry"],
                  budget_seconds=0.001)
    assert res["stopped_reason"] == "budget" and res["budget_kind"] == "seconds"
