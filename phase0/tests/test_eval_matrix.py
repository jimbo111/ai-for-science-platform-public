"""Keyless tests for the evaluation harnesses eval/run_retrieval_matrix.py and eval/config_matrix.py.

run_retrieval_matrix re-implements the platform's candidate step (`fused_hits`) for its eval-only
title+abstract stage; `test_script_rerank_replicates_the_platform` locks that copy to
Retriever._retrieve, so a deliberate change to candidate building fails here until the harness
follows. The guard tests use fake rerankers named 'cross-encoder': the platform's
_apply_reranker ignores a wrong-length score list and demotes non-finite scores, so without the
harness's own check a broken model produced a '+ce' row identical to 'fused'."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from aiscience.knowledge.ingest import build_chunks
from aiscience.knowledge.reranker import NoOpReranker
from aiscience.knowledge.retrieval import Retriever
from aiscience.knowledge.store import InMemoryVectorStore, _embedder_sig
from aiscience.models.embeddings import StubEmbedder
from aiscience.models.gateway import StubLLM
from aiscience.types import Paper

_EVAL = Path(__file__).resolve().parents[1] / "eval"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"_evalmod_{name}", _EVAL / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rrm = _load("run_retrieval_matrix")
cm = _load("config_matrix")

_TOPICS = ["protein structure prediction", "bayesian optimization catalyst", "molecular dynamics force field",
           "retrieval augmented generation", "active learning materials", "graph neural network molecules",
           "single cell transcriptomics", "climate model emulator", "drug toxicity prediction",
           "quantum chemistry density functional"]
_WORDS = ["deep", "learning", "model", "accurate", "fast", "benchmark", "dataset", "uncertainty",
          "simulation", "experiment", "surrogate", "agent", "language", "screening", "kinetics"]


def _papers(n: int = 48) -> list[Paper]:
    out = []
    for i in range(n):
        t = _TOPICS[i % len(_TOPICS)]
        extra = " ".join(_WORDS[(i * 7 + j) % len(_WORDS)] for j in range(5))
        out.append(Paper(id=f"arxiv:{i}", title=f"{t} with {_WORDS[i % len(_WORDS)]} methods {i}",
                         abstract=f"We study {t} using {extra}. The {extra.split()[0]} approach improves "
                                  f"{_TOPICS[(i + 3) % len(_TOPICS)]} results on case {i}.",
                         year=2020 + i % 5, arxiv_id=str(i),
                         categories=(f"{i % 10:02d}_topic",)))
    return out


@pytest.fixture(scope="module")
def cop():
    papers = _papers()
    store = InMemoryVectorStore(StubEmbedder(dim=64))
    store.index(papers, build_chunks(papers))
    return SimpleNamespace(store=store, retriever=Retriever(store, StubLLM()))


class _HashCE:
    """Deterministic fake cross-encoder: a hash score per (query, passage)."""
    name = "cross-encoder"

    def rerank(self, query, passages):
        return [int(hashlib.sha1(f"{query}|{p}".encode()).hexdigest()[:8], 16) / 2**32 for p in passages]


class _ReverseCE:
    """A working fake: prefers later candidates (the opposite of the fused order)."""
    name = "cross-encoder"

    def rerank(self, query, passages):
        return [float(i) for i in range(len(passages))]


class _EmptyCE:
    name = "cross-encoder"

    def rerank(self, query, passages):
        return []


class _NaNCE:
    name = "cross-encoder"

    def rerank(self, query, passages):
        return [float("nan")] * len(passages)


class _ConstCE:
    name = "cross-encoder"

    def rerank(self, query, passages):
        return [0.5] * len(passages)


# ---------------------------------------------------------------- Harness vs platform
def test_measured_embedder_keeps_the_store_signature():
    inner = StubEmbedder(dim=64)
    assert _embedder_sig(rrm.MeasuredEmbedder(inner, vec_cache=None)) == _embedder_sig(inner)

    class _Named:                              # like SentenceTransformerEmbedder: dim set per instance
        name = "sentence"

        def __init__(self):
            self.dim, self._model_id = 8, "org/model"

        def embed(self, texts):
            return np.zeros((len(texts), 8), np.float32)
    assert _embedder_sig(rrm.MeasuredEmbedder(_Named(), vec_cache=None)) == _embedder_sig(_Named())


def test_script_rerank_replicates_the_platform(cop):
    """Regression lock: the harness's candidate step + rerank on chunk text must equal the platform's
    retrieve(rcs=False) with the same reranker (changing k_first or the candidate order in
    retrieval.py must fail this)."""
    fake = _HashCE()
    cop.retriever.reranker = fake
    try:
        queries = [q for q, _, _ in rrm.PROBES] + [q for q, _ in rrm.DOMAIN_PROBES] + _TOPICS
        checked = 0
        for q in queries:
            plat = [h.paper.id for h in cop.retriever.retrieve(q, k_final=rrm.K, rcs=False)]
            mine = [p.id for p in rrm.script_rerank(cop, fake, q, lambda h: h.chunk.text, unique=False)]
            assert plat == mine, q
            checked += bool(plat)
        assert checked >= 10                   # the comparison is not vacuous
    finally:
        cop.retriever.reranker = None


def test_fused_hits_matches_the_platform_candidate_pool(cop):
    """With no reranker the fused candidates' dedup equals the platform's rcs=False ranking."""
    for q in _TOPICS:
        hits = rrm.fused_hits(cop, q)
        assert len(hits) == 30                 # max(3*K, k_first) of the fused union
        hits.sort(key=lambda h: (h.rerank, h.score), reverse=True)
        mine = [h.paper.id for h in Retriever._dedup(hits, rrm.K)]
        assert mine == [h.paper.id for h in cop.retriever.retrieve(q, k_final=rrm.K, rcs=False)]


def test_summarize_counts_rank_zero_as_a_miss():
    probes = [{"difficulty": "easy", "rank": 1, "concept_rank": 1},
              {"difficulty": "easy", "rank": 0, "concept_rank": 3},
              {"difficulty": "hard", "rank": 4, "concept_rank": 0},
              {"difficulty": "hard", "rank": 7, "concept_rank": 6}]
    domain = [{"cat_rank": 1}, {"cat_rank": 0}, {"cat_rank": 5}]
    s = rrm.summarize({"probes": probes, "domain": domain})
    assert s["easy"] == {"n": 2, "exact_hit1": 1, "exact_hit5": 1, "exact_hit10": 1, "mrr": 0.5,
                         "concept_hit1": 1, "concept_hit5": 2}
    assert s["hard"]["exact_hit5"] == 1 and s["hard"]["exact_hit10"] == 2
    assert s["hard"]["mrr"] == round((1 / 4 + 1 / 7) / 2, 3)
    assert s["ALL"]["n"] == 4 and s["ALL"]["exact_hit1"] == 1 and s["ALL"]["concept_hit5"] == 2
    assert s["domain"] == {"n": 3, "cat_hit1": 1, "cat_hit5": 2}


# ---------------------------------------------------------------- print_diff
def _stage(probes, domain, depth=10):
    def top(r):
        return [f"k{i}" for i in range(depth)]
    return {"probes": [{"query": q, "rank": r, "concept_rank": r, "top": top(r)} for q, r in probes],
            "domain": [{"query": q, "cat_rank": r, "top": top(r)} for q, r in domain]}


def _write(tmp_path, name, stages):
    p = tmp_path / name
    p.write_text(json.dumps({"stages": stages}))
    return p


def test_print_diff_rejects_mismatched_query_sets(tmp_path, capsys):
    a = _write(tmp_path, "a.json", {"s": _stage([("q1", 1), ("q2", 2), ("q3", 0)], [("d1", 1)])})
    b = _write(tmp_path, "b.json", {"s": _stage([("q1", 1), ("q2", 2)], [("d1", 1)])})
    with pytest.raises(SystemExit) as e:
        rrm.print_diff(f"{a}:s", f"{b}:s")
    assert "only in A: ['q3']" in str(e.value.code)


def test_print_diff_aligns_by_query_not_position(tmp_path, capsys):
    a = _write(tmp_path, "a.json", {"s": _stage([("q1", 1), ("q2", 3), ("q3", 0)], [("d1", 1)])})
    b = _write(tmp_path, "b.json", {"s": _stage([("q3", 0), ("q2", 1), ("q1", 1)], [("d1", 2)])})
    assert rrm.print_diff(f"{a}:s", f"{b}:s") == 0
    out = capsys.readouterr().out
    assert "exact: 1 better, 0 worse, 2 unchanged; @1 1/3 -> 2/3" in out
    assert "cat: 0 better, 1 worse, 0 unchanged" in out


def test_print_diff_caps_ranks_at_the_shallower_depth(tmp_path, capsys):
    deep = _write(tmp_path, "deep.json", {"full": _stage([("q1", 7), ("q2", 0), ("q3", 2)], [("d1", 9)])})
    shallow = _write(tmp_path, "sh.json", {"shipped5": _stage([("q1", 0), ("q2", 0), ("q3", 2)], [("d1", 0)],
                                                                 depth=5)})
    rrm.print_diff(f"{shallow}:shipped5", f"{deep}:full")
    out = capsys.readouterr().out
    # 7 and 9 in the 10-deep stage are beyond shipped5's top 5: the same outcome as its 0
    assert "exact: 0 better, 0 worse, 3 unchanged" in out
    assert "cat: 0 better, 0 worse, 1 unchanged" in out
    assert "ranks beyond 5 compared as '>5'" in out


def test_print_diff_shows_beyond_depth_marker(tmp_path, capsys):
    deep = _write(tmp_path, "deep.json", {"full": _stage([("q1", 9)], [("d1", 1)])})
    shallow = _write(tmp_path, "sh.json", {"shipped5": _stage([("q1", 3)], [("d1", 1)], depth=5)})
    rrm.print_diff(f"{shallow}:shipped5", f"{deep}:full")
    out = capsys.readouterr().out
    assert "exact: 0 better, 1 worse" in out
    assert "  3 -> >5" in out


# ---------------------------------------------------------------- '+ce' stage guard
def _run_ce_stage(cop, fake):
    ce = rrm.MeasuredReranker(fake)
    fns = rrm.stage_fns(cop, ce, NoOpReranker())
    pf, df = fns["fused+ce"]
    try:
        rrm.run_stage(cop, {}, pf, df)
    finally:
        cop.retriever.reranker = None
    return ce


@pytest.mark.parametrize("fake", [_EmptyCE(), _NaNCE(), _ConstCE()], ids=["empty", "nan", "constant"])
def test_ce_stage_guard_aborts_on_unusable_scores(cop, fake):
    ce = _run_ce_stage(cop, fake)
    n = len(rrm.PROBES) + len(rrm.DOMAIN_PROBES)
    assert len(ce.calls) == n and ce.bad               # every query called it; the scores were unusable
    with pytest.raises(rrm.Abort):
        rrm.check_ce_stage("fused+ce", ce, None, 0, 0, n)
    with pytest.raises(rrm.Abort):
        rrm.check_reranker("the replication check", ce)


def test_ce_stage_guard_passes_a_working_reranker(cop):
    ce = _run_ce_stage(cop, _ReverseCE())
    n = len(rrm.PROBES) + len(rrm.DOMAIN_PROBES)
    assert ce.bad == [] and ce.errors == []
    rrm.check_ce_stage("fused+ce", ce, None, 0, 0, n)
    rrm.check_reranker("the replication check", ce)
    with pytest.raises(rrm.Abort):                      # a call count short of one per query
        rrm.check_ce_stage("fused+ce", ce, None, 1, 0, n)
    rrm.check_ce_stage("fused", ce, None, 5, 0, n)      # non-'+ce' stages check only exceptions


def test_ce_ta_stage_uses_its_own_reranker(cop):
    ce, ta = rrm.MeasuredReranker(_ReverseCE()), rrm.MeasuredReranker(_ConstCE())
    fns = rrm.stage_fns(cop, ce, NoOpReranker(), ta, {})
    pf, df = fns["fused+ce-ta"]
    rrm.run_stage(cop, {}, pf, df)
    n = len(rrm.PROBES) + len(rrm.DOMAIN_PROBES)
    assert len(ta.calls) == n and not ce.calls
    with pytest.raises(rrm.Abort):
        rrm.check_ce_stage("fused+ce-ta", ce, ta, 0, 0, n)


def test_unusable_reasons():
    assert rrm._unusable([1.0, 2.0], 2) == ""
    assert rrm._unusable([], 3) == "returned 0 scores for 3 passages"
    assert "not finite" in rrm._unusable([1.0, float("inf")], 2)
    assert "same score" in rrm._unusable([2.0, 2.0, 2.0], 3)
    assert rrm._unusable([2.0], 1) == ""               # one passage: a constant is fine
    assert "not numbers" in rrm._unusable(["x"], 1)


# ---------------------------------------------------------------- Vector cache
class _FakeST:
    """Two instances share `_model_id` but differ in output (a new revision of the same id)."""
    name = "sentence"
    dim = 8

    def __init__(self, salt: str):
        self._model_id = "org/same-model"
        self._salt = salt

    def embed(self, texts):
        out = np.empty((len(texts), self.dim), np.float32)
        for i, t in enumerate(texts):
            h = hashlib.sha256(f"{self._salt}|{t}".encode()).digest()
            out[i] = np.frombuffer(h[: self.dim], np.uint8) / 255.0
        return out


def test_vec_cache_discards_vectors_of_another_model_revision(tmp_path):
    texts = [f"chunk text number {i}" for i in range(1200)]
    path = tmp_path / "vec-x.npz"
    first = rrm.MeasuredEmbedder(_FakeST("rev1"), vec_cache=path)
    v1 = first.embed(texts)
    assert path.exists() and first.cache_hits == 0
    assert not list(tmp_path.glob("*.tmp.npz"))          # the per-process temp file was renamed
    second_inner = _FakeST("rev2")
    second = rrm.MeasuredEmbedder(second_inner, vec_cache=path)
    v2 = second.embed(texts)
    assert second.cache_hits == 0 and second.cache_discarded == 1
    assert np.array_equal(v2, second_inner.embed(texts)) and not np.array_equal(v1, v2)
    again = rrm.MeasuredEmbedder(_FakeST("rev2"), vec_cache=path)      # same model: served from file
    assert np.array_equal(again.embed(texts), v2) and again.cache_hits == 1200
    assert again.embedded_chunks == 0


def test_vec_cache_without_fingerprint_is_discarded(tmp_path):
    texts = [f"t{i}" for i in range(1000)]
    path = tmp_path / "vec-old.npz"
    inner = _FakeST("rev1")
    keys = [hashlib.sha1(t.encode()).hexdigest() for t in texts]
    np.savez(path, k=np.array(keys), m=np.zeros((1000, 8), np.float32))   # pre-fingerprint layout
    emb = rrm.MeasuredEmbedder(inner, vec_cache=path)
    assert np.array_equal(emb.embed(texts), inner.embed(texts)) and emb.cache_hits == 0


def test_vec_cache_counts_in_call_duplicates_apart(tmp_path):
    texts = [f"text {i}" for i in range(1190)] + [f"text {i}" for i in range(10)]
    emb = rrm.MeasuredEmbedder(_FakeST("rev1"), vec_cache=tmp_path / "vec-d.npz")
    emb.embed(texts)
    assert emb.dedup_in_call == 10 and emb.cache_hits == 0 and emb.embedded_chunks == 1190


def test_vec_cache_temp_file_is_per_process(tmp_path, monkeypatch):
    seen = []
    real = np.savez
    monkeypatch.setattr(rrm.np, "savez", lambda p, **kw: (seen.append(Path(p).name), real(p, **kw)))
    rrm.MeasuredEmbedder(_FakeST("rev1"), vec_cache=tmp_path / "vec-t.npz").embed(
        [f"x{i}" for i in range(1000)])
    assert seen == [f"vec-t.{os.getpid()}.tmp.npz"]


# ---------------------------------------------------------------- config_matrix
def test_config_matrix_child_env_drops_the_callers_aisci_vars(monkeypatch, tmp_path):
    monkeypatch.setenv("AISCI_FIDELITY", "hi")
    monkeypatch.setenv("AISCI_SURROGATE", "gp")
    monkeypatch.setenv("UNRELATED_VAR", "kept")
    env = cm.child_env({"AISCI_SEED_SIZE": "5"}, tmp_path)
    aisci = {k: v for k, v in env.items() if k.startswith("AISCI_")}
    assert aisci == {"AISCI_SEED_SIZE": "5", "AISCI_DATA_DIR": str(tmp_path),
                     "AISCI_ENV_FILE": str(tmp_path / "empty.env")}
    assert (tmp_path / "empty.env").read_text() == ""
    assert env["UNRELATED_VAR"] == "kept" and env["PYTHONPATH"] == "."


def test_config_matrix_checks_expect_and_reject():
    assert cm.check_text("surrogate: gp | x", {"expect": ["surrogate: gp"]}) is None
    assert "missing" in cm.check_text("surrogate: independent", {"expect": ["surrogate: gp"]})
    err = cm.check_text("seed_size=5 did NOT enable pool-based AL", {"reject": ["did NOT enable pool-based AL"]})
    assert err and "did NOT enable" in err
    assert cm.check_text("anything", {}) is None


def test_config_matrix_cases_are_well_formed():
    labels = [c[0] for c in cm.CONFIGS] + [c[0] for c in cm.INVALID]
    assert len(labels) == len(set(labels))
    by = {c[0]: c for c in cm.CONFIGS}
    pool = next(c for c in cm.CONFIGS if "pool-AL" in c[0])
    assert pool[1].get("AISCI_SURROGATE") == "gp" and pool[1].get("AISCI_SEED_SIZE") == "5"
    assert "did NOT enable pool-based AL" in pool[3]["reject"]
    assert "Benjamini-Yekutieli" in by["federated:arbitrary-dep"][3]["expect"]
    assert "Benjamini-Hochberg" in by["federated:default"][3]["expect"]
    for label, env, _args, checks in cm.CONFIGS:
        if env.get("AISCI_SURROGATE") in ("gp", "ensemble"):
            assert f"surrogate: {env['AISCI_SURROGATE']}" in checks["expect"], label
    wants = {c[3] for c in cm.INVALID}
    assert {"unknown AISCI_FIDELITY", "unknown AISCI_SURROGATE", "AISCI_VERIFY=llm needs a real LLM"} <= wants


def test_config_matrix_run_invalid_reports_a_timeout(monkeypatch):
    import subprocess

    def boom(*a, **k):
        raise subprocess.TimeoutExpired(cmd="x", timeout=1)
    monkeypatch.setattr(cm.subprocess, "run", boom)
    assert cm.run_invalid({}, ["ask", "x"], "anything") == "timed out"
