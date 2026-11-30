"""Qdrant adapter test via in-process mode (no server needed). Skipped if
qdrant-client isn't installed (it's an optional `store` extra)."""
from __future__ import annotations

import pytest

pytest.importorskip("qdrant_client")

from aiscience.config import Settings                       # noqa: E402
from aiscience.knowledge.ingest import build_chunks         # noqa: E402
from aiscience.knowledge.store import build_store           # noqa: E402
from aiscience.models.embeddings import StubEmbedder        # noqa: E402
from aiscience.types import Paper                           # noqa: E402

_PAPERS = [
    Paper(id="a1", title="Bayesian optimization for catalyst yield",
          abstract="Bayesian optimization improves reaction yield.", arxiv_id="a1"),
    Paper(id="a2", title="MACE machine learning force fields",
          abstract="Fast accurate molecular dynamics surrogates.", arxiv_id="a2"),
    Paper(id="a3", title="Retrieval augmented generation with citations",
          abstract="Answer scientific questions with citations.", arxiv_id="a3"),
]


def test_qdrant_store_inprocess_dense_and_sparse():
    s = build_store(Settings(store="qdrant", qdrant_url=":memory:"), StubEmbedder(128))
    assert type(s).__name__ == "QdrantVectorStore"
    s.index(_PAPERS, build_chunks(_PAPERS))
    assert s.size == 6
    # dense + sparse return the topically-correct paper
    assert s.chunk_at(s.dense_search("catalyst yield optimization", 1)[0][0]).paper_id == "a1"
    assert s.chunk_at(s.sparse_search("citations questions", 1)[0][0]).paper_id == "a3"
    assert 0.0 <= s.max_similarity("molecular dynamics simulation") <= 1.0


class _CountingEmbedder(StubEmbedder):
    """StubEmbedder that counts *document* embed() calls (queries are uncounted),
    so a test can assert that a restart rehydrates instead of re-embedding."""
    def __init__(self, dim: int = 64):
        super().__init__(dim)
        self.doc_calls = 0

    def embed(self, texts):
        self.doc_calls += 1
        return super().embed(texts)

    def embed_query(self, texts):
        return StubEmbedder.embed(self, texts)   # bypass the counter


def test_qdrant_persists_and_rehydrates_without_reembedding(tmp_path):
    """A persistent Qdrant (path mode) reuses stored vectors on restart —
    the corpus is embedded once, never again for the same corpus."""
    from aiscience.knowledge.qdrant_store import QdrantVectorStore
    path = str(tmp_path / "qd")
    s = Settings(store="qdrant")
    s.qdrant_url = path
    chunks = build_chunks(_PAPERS)

    e1 = _CountingEmbedder()
    st1 = QdrantVectorStore(s, e1, collection="persist")
    st1.index(_PAPERS, chunks)
    assert e1.doc_calls == 1                      # embedded the corpus once
    assert st1.size == len(chunks)
    st1.close()                                   # release the on-disk lock

    # "Restart": brand-new store + embedder on the same path, same corpus.
    e2 = _CountingEmbedder()
    st2 = QdrantVectorStore(s, e2, collection="persist")
    st2.index(_PAPERS, chunks)
    assert e2.doc_calls == 0                       # rehydrated — NO re-embedding
    assert st2.size == len(chunks)
    assert st2.papers["a1"].title.startswith("Bayesian")   # paper metadata survived
    # search still works after rehydration (dense + sparse)
    assert st2.chunk_at(st2.dense_search("catalyst yield optimization", 1)[0][0]).paper_id == "a1"
    assert st2.chunk_at(st2.sparse_search("citations questions", 1)[0][0]).paper_id == "a3"
    st2.close()

    # Changed corpus -> fingerprint changes -> it re-embeds (no stale rehydrate).
    e3 = _CountingEmbedder()
    st3 = QdrantVectorStore(s, e3, collection="persist")
    st3.index(_PAPERS[:2], build_chunks(_PAPERS[:2]))
    assert e3.doc_calls == 1
    st3.close()


# ---- A probe error must not delete the collection; an unreachable store fails before embedding
def _path_store(tmp_path, embedder, name="probe"):
    from aiscience.knowledge.qdrant_store import QdrantVectorStore
    s = Settings(store="qdrant")
    s.qdrant_url = str(tmp_path / "qd")
    return QdrantVectorStore(s, embedder, collection=name)


def _spy_delete(monkeypatch, st):
    calls = []
    real = st._client.delete_collection
    monkeypatch.setattr(st._client, "delete_collection",
                        lambda *a, **kw: (calls.append(a), real(*a, **kw))[1])
    return calls


def test_qdrant_transient_probe_error_keeps_collection(tmp_path, monkeypatch):
    from aiscience.knowledge.qdrant_store import QdrantVectorStore
    monkeypatch.setattr(QdrantVectorStore, "_PROBE_BACKOFF", (0.0, 0.0))
    chunks = build_chunks(_PAPERS)
    st1 = _path_store(tmp_path, _CountingEmbedder())
    st1.index(_PAPERS, chunks)
    st1.close()

    e = _CountingEmbedder()
    st = _path_store(tmp_path, e)
    deletes = _spy_delete(monkeypatch, st)
    real_count = st._client.count
    failed = []

    def flaky_count(*a, **kw):
        if not failed:
            failed.append(1)
            raise TimeoutError("transient")
        return real_count(*a, **kw)
    monkeypatch.setattr(st._client, "count", flaky_count)
    st.index(_PAPERS, chunks)
    assert failed and deletes == [] and e.doc_calls == 0
    assert st.size == len(chunks)
    st.close()


def test_qdrant_persistent_probe_error_raises_and_keeps_collection(tmp_path, monkeypatch):
    from aiscience.knowledge.qdrant_store import QdrantVectorStore
    monkeypatch.setattr(QdrantVectorStore, "_PROBE_BACKOFF", (0.0, 0.0))
    chunks = build_chunks(_PAPERS)
    st1 = _path_store(tmp_path, _CountingEmbedder())
    st1.index(_PAPERS, chunks)
    st1.close()

    e = _CountingEmbedder()
    st = _path_store(tmp_path, e)
    deletes = _spy_delete(monkeypatch, st)

    def broken(*a, **kw):
        raise TimeoutError("down")
    monkeypatch.setattr(st._client, "count", broken)
    with pytest.raises(RuntimeError, match="left untouched"):
        st.index(_PAPERS, chunks)
    assert deletes == [] and e.doc_calls == 0
    monkeypatch.undo()
    assert st._client.count(st.collection, exact=True).count == len(chunks)
    st.close()


def test_qdrant_unreachable_server_fails_before_embedding(monkeypatch):
    import socket

    from aiscience.knowledge.qdrant_store import QdrantVectorStore
    monkeypatch.setattr(QdrantVectorStore, "_PROBE_BACKOFF", (0.0, 0.0))
    for var in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(var, raising=False)
    with socket.socket() as sock:               # a port with nothing listening
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    s = Settings(store="qdrant")
    s.qdrant_url = f"http://127.0.0.1:{port}"
    e = _CountingEmbedder()
    st = QdrantVectorStore(s, e, collection="gone")
    with pytest.raises(RuntimeError, match="left untouched"):
        st.index(_PAPERS, build_chunks(_PAPERS))
    assert e.doc_calls == 0


# ---- Shared embedder signature, metadata not hashed, vectors validated first
class _EndpointEmbedder(_CountingEmbedder):
    def __init__(self, base_url: str, dim: int = 64):
        super().__init__(dim)
        self._base_url = base_url


def test_qdrant_fingerprint_uses_shared_embedder_signature(tmp_path):
    chunks = build_chunks(_PAPERS)
    a = _path_store(tmp_path, _EndpointEmbedder("http://a:11434/v1"))
    fa = a._fingerprint(chunks)
    a.close()
    b = QdrantVectorStore_for(Settings(store="qdrant", qdrant_url=":memory:"),
                              _EndpointEmbedder("http://b:11434/v1"))
    assert fa != b._fingerprint(chunks)

    st1 = _path_store(tmp_path, _EndpointEmbedder("http://a:11434/v1"), name="ep")
    st1.index(_PAPERS, chunks)
    st1.close()
    e = _EndpointEmbedder("http://b:11434/v1")
    st2 = _path_store(tmp_path, e, name="ep")
    st2.index(_PAPERS, chunks)
    assert e.doc_calls == 1                     # another endpoint's vectors are not reused
    st2.close()


def QdrantVectorStore_for(settings, embedder):
    from aiscience.knowledge.qdrant_store import QdrantVectorStore
    return QdrantVectorStore(settings, embedder)


def test_qdrant_metadata_edit_does_not_reembed(tmp_path):
    import dataclasses
    chunks = build_chunks(_PAPERS)
    st1 = _path_store(tmp_path, _CountingEmbedder(), name="meta")
    st1.index(_PAPERS, chunks)
    st1.close()
    edited = [dataclasses.replace(p, citations=(p.citations or 0) + 1) if p.id == "a2" else p
              for p in _PAPERS]
    e = _CountingEmbedder()
    st2 = _path_store(tmp_path, e, name="meta")
    st2.index(edited, chunks)
    assert e.doc_calls == 0
    assert st2.papers["a2"].citations == (_PAPERS[1].citations or 0) + 1
    assert st2.chunk_at(st2.dense_search("catalyst yield optimization", 1)[0][0]).paper_id == "a1"
    st2.close()


def test_qdrant_payload_is_row_fp_chunk_id_and_ids_are_deterministic():
    from aiscience.knowledge.qdrant_store import _point_id
    st = QdrantVectorStore_for(Settings(store="qdrant", qdrant_url=":memory:"), StubEmbedder(64))
    st.index(_PAPERS, build_chunks(_PAPERS))
    pts, _ = st._client.scroll(st.collection, limit=100, with_payload=True)
    assert len(pts) == 6
    for p in pts:
        row = p.payload["row"]
        assert str(p.id) == _point_id(row)
        assert set(p.payload) - {"canary"} == {"row", "fp", "chunk_id"}
        assert ("canary" in p.payload) == (row == 0)


class _ShortEmbedder(_CountingEmbedder):
    def embed(self, texts):
        self.doc_calls += 1
        return StubEmbedder.embed(self, texts)[: max(1, len(texts) // 2)]


def test_qdrant_short_vector_matrix_keeps_old_collection(tmp_path):
    chunks = build_chunks(_PAPERS)
    st1 = _path_store(tmp_path, _CountingEmbedder(), name="short")
    st1.index(_PAPERS, chunks)
    st1.close()
    st2 = _path_store(tmp_path, _ShortEmbedder(), name="short")
    with pytest.raises(RuntimeError, match="shape"):
        st2.index(_PAPERS[:2], build_chunks(_PAPERS[:2]))
    assert st2._client.count("short", exact=True).count == len(chunks)
    st2.close()


class _DriftEmbedder(_CountingEmbedder):
    """Same signature as _CountingEmbedder, different vectors (a model swapped behind one name)."""
    def embed(self, texts):
        self.doc_calls += 1
        return StubEmbedder.embed(self, [t[::-1] for t in texts])

    def embed_query(self, texts):
        return StubEmbedder.embed(self, [t[::-1] for t in texts])


def test_qdrant_canary_mismatch_reembeds(tmp_path):
    chunks = build_chunks(_PAPERS)
    st1 = _path_store(tmp_path, _CountingEmbedder(), name="canary")
    st1.index(_PAPERS, chunks)
    st1.close()
    e = _DriftEmbedder()
    st2 = _path_store(tmp_path, e, name="canary")
    same_sig = QdrantVectorStore_for(Settings(store="qdrant", qdrant_url=":memory:"), _CountingEmbedder())
    assert st2._fingerprint(chunks) == same_sig._fingerprint(chunks)    # only the canary can tell
    st2.index(_PAPERS, chunks)
    assert e.doc_calls == 1
    st2.close()


# ---- AISCI_QDRANT_URL classified through config.qdrant_target
@pytest.mark.parametrize("value", ["qdrant_data", "data/qdrant", "../qd"])
def test_qdrant_relative_path_is_a_local_path(tmp_path, monkeypatch, value):
    from aiscience.knowledge.qdrant_store import QdrantVectorStore
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    s = Settings(store="qdrant")
    s.qdrant_url = value
    st = QdrantVectorStore(s, StubEmbedder(64), collection="rel")
    st.index(_PAPERS, build_chunks(_PAPERS))      # a URL would fail with a DNS/connection error
    assert st.size == 6
    st.close()
    assert (work / value).exists()


# ---- Zero query, k <= 0, tie order equal to the in-memory store
def test_qdrant_dense_search_zero_query_and_nonpositive_k():
    st = QdrantVectorStore_for(Settings(store="qdrant", qdrant_url=":memory:"), StubEmbedder(64))
    st.index(_PAPERS, build_chunks(_PAPERS))
    assert st.dense_search("???", 3) == []
    assert st.dense_search("量子化学", 3) == []
    assert st.dense_search("catalyst yield", 0) == []
    assert st.dense_search("catalyst yield", -2) == []
    assert len(st.dense_search("catalyst yield", 100)) == 6


def _tie_corpus(n=1500):
    import random
    rnd = random.Random(7)
    vocab = ["catalyst", "yield", "protein", "folding", "graph", "neural", "molecule", "docking",
             "quantum", "chemistry", "battery", "electrolyte", "surrogate", "bayesian", "retrieval",
             "diffusion", "crystal", "lattice", "enzyme", "kinetics"]
    titles = [" ".join(rnd.sample(vocab, 3)) for _ in range(60)]      # few distinct titles: many ties
    return [Paper(id=f"p{i}", title=rnd.choice(titles),
                  abstract=" ".join(rnd.choice(vocab) for _ in range(rnd.choice([0, 0, 4, 8]))))
            for i in range(n)]


def test_qdrant_dense_order_matches_in_memory_under_ties():
    from aiscience.knowledge.retrieval import Retriever
    from aiscience.knowledge.store import InMemoryVectorStore
    from aiscience.models.gateway import StubLLM
    papers = _tie_corpus()
    chunks = build_chunks(papers)
    mem = InMemoryVectorStore(StubEmbedder(64))
    mem.index(papers, chunks)
    qd = QdrantVectorStore_for(Settings(store="qdrant", qdrant_url=":memory:"), StubEmbedder(64))
    qd.index(papers, chunks)
    queries = ["catalyst yield", "protein folding", "graph neural molecule", "quantum chemistry",
               "battery electrolyte", "bayesian surrogate", "crystal lattice enzyme", "docking"]
    for q in queries:
        assert [r for r, _ in qd.dense_search(q, 30)] == [r for r, _ in mem.dense_search(q, 30)], q
        a = [h.paper.id for h in Retriever(mem, StubLLM()).retrieve(q, rcs=False)]
        b = [h.paper.id for h in Retriever(qd, StubLLM()).retrieve(q, rcs=False)]
        assert a == b, q


# ---- The sparse arm is the in-memory store's BM25Index
def test_qdrant_sparse_search_equals_in_memory_exactly():
    from aiscience.knowledge.store import InMemoryVectorStore
    papers = _tie_corpus(400)                     # few distinct titles: many duplicate texts, exact ties
    chunks = build_chunks(papers)
    mem = InMemoryVectorStore(StubEmbedder(64))
    mem.index(papers, chunks)
    qd = QdrantVectorStore_for(Settings(store="qdrant", qdrant_url=":memory:"), StubEmbedder(64))
    qd.index(papers, chunks)
    queries = ["catalyst yield", "graph neural", "protein folding enzyme kinetics", "docking",
               "quantum chemistry battery electrolyte", "zzz", "???"]
    for q in queries:
        for k in (1, 10, 50, 10_000):
            assert qd.sparse_search(q, k) == mem.sparse_search(q, k), (q, k)   # rows AND scores
        for c in chunks[:20]:
            assert qd.query_idf_coverage(q, c.text) == mem.query_idf_coverage(q, c.text)
    for k in (0, -1):                             # k = -1 must not return every scored row
        assert qd.sparse_search("graph neural", k) == []
    tied = qd.sparse_search("docking", 10_000)
    for (r1, s1), (r2, s2) in zip(tied, tied[1:]):
        assert s1 > s2 or (s1 == s2 and r1 < r2)  # equal scores in ascending row order


# ---- The BM25 index is the in-memory store's persisted file, loaded on a warm start
def _data_store(tmp_path, embedder=None, name="bm25"):
    """A path-mode Qdrant store whose data_dir (the BM25 cache) is tmp_path/data."""
    from aiscience.knowledge.qdrant_store import QdrantVectorStore
    s = Settings(store="qdrant", qdrant_url=str(tmp_path / "qd"), data_dir=tmp_path / "data")
    return QdrantVectorStore(s, embedder or StubEmbedder(64), collection=name)


def _count_chunk_tokenizing(monkeypatch, chunks):
    from aiscience.knowledge import bm25
    calls, real, texts = [], bm25.tokenize, {c.text for c in chunks}

    def counting(s):
        if s in texts:
            calls.append(s)
        return real(s)
    monkeypatch.setattr(bm25, "tokenize", counting)
    return calls


_BM25_QUERIES = ("catalyst yield", "graph neural", "protein folding enzyme kinetics", "docking",
                 "quantum chemistry battery electrolyte", "zzz")


def _sparse_answers(st, chunks):
    return [(st.sparse_search(q, k), [st.query_idf_coverage(q, c.text) for c in chunks[:20]])
            for q in _BM25_QUERIES for k in (1, 10, 50)]


def test_qdrant_warm_start_loads_the_shared_bm25_file(tmp_path, monkeypatch):
    import hashlib

    from aiscience.knowledge import bm25
    from aiscience.knowledge.store import InMemoryVectorStore
    papers = _tie_corpus(300)
    chunks = build_chunks(papers)
    st1 = _data_store(tmp_path)
    st1.index(papers, chunks)                                 # first start: build and save
    content = b"".join(c.id.encode() + b"\x00" + c.text.encode() + b"\x00" for c in chunks)
    name = f"bm25-{bm25.TOKENIZER_VERSION}-{hashlib.sha256(content).hexdigest()[:16]}.npz"
    assert sorted(p.name for p in (tmp_path / "data").glob("bm25-*.npz")) == [name]
    assert st1._bm25_path == tmp_path / "data" / name
    built = _sparse_answers(st1, chunks)
    st1.close()

    calls = _count_chunk_tokenizing(monkeypatch, chunks)
    st2 = _data_store(tmp_path)
    st2.index(papers, chunks)                                 # warm start: load, no tokenizing
    assert calls == [] and st2._bm25_path == tmp_path / "data" / name
    assert _sparse_answers(st2, chunks) == built              # rows, scores, idf coverage
    st2.close()

    # the in-memory store reads the same file and ranks the same
    calls.clear()                                             # idf_coverage tokenized chunk texts
    mem = InMemoryVectorStore(StubEmbedder(64), cache_dir=tmp_path / "data")
    mem.index(papers, chunks)
    assert calls == [] and mem._bm25_path == tmp_path / "data" / name
    assert _sparse_answers(mem, chunks) == built


def test_qdrant_loads_a_bm25_file_the_in_memory_store_wrote(tmp_path, monkeypatch):
    from aiscience.knowledge.store import InMemoryVectorStore
    papers = _tie_corpus(200)
    chunks = build_chunks(papers)
    mem = InMemoryVectorStore(StubEmbedder(64), cache_dir=tmp_path / "data")
    mem.index(papers, chunks)
    calls = _count_chunk_tokenizing(monkeypatch, chunks)
    st = _data_store(tmp_path)
    st.index(papers, chunks)                                  # cold Qdrant start, warm BM25
    assert calls == [] and st._bm25_path == mem._bm25_path
    assert _sparse_answers(st, chunks) == _sparse_answers(mem, chunks)
    st.close()


def test_qdrant_damaged_or_unwritable_bm25_cache_falls_back_to_build(tmp_path, monkeypatch):
    from aiscience.knowledge import bm25
    papers = _tie_corpus(200)
    chunks = build_chunks(papers)
    st1 = _data_store(tmp_path)
    st1.index(papers, chunks)
    built = _sparse_answers(st1, chunks)
    path = st1._bm25_path
    st1.close()
    path.write_bytes(b"not an npz")                           # corrupt -> a miss, rebuilt
    st2 = _data_store(tmp_path)
    st2.index(papers, chunks)
    assert _sparse_answers(st2, chunks) == built and st2._bm25_path == path
    assert bm25.BM25Index.load(path, len(chunks)) is not None
    st2.close()
    path.unlink()

    def boom(*a, **kw):
        raise OSError("disk full")
    monkeypatch.setattr(bm25.np, "savez", boom)               # unwritable -> built, start succeeds
    st3 = _data_store(tmp_path)
    st3.index(papers, chunks)
    assert st3._bm25_path is None and not list((tmp_path / "data").glob("bm25-*"))
    assert _sparse_answers(st3, chunks) == built
    st3.close()


def test_qdrant_fingerprint_is_unchanged():
    # index() now hashes store._content_bytes; the fp must equal the per-chunk streaming hash it
    # replaced, so existing collections still match and are not re-embedded.
    import hashlib

    from aiscience.knowledge.qdrant_store import _FP_VERSION
    from aiscience.knowledge.store import _content_bytes, _embedder_sig
    chunks = build_chunks(_tie_corpus(50))
    st = QdrantVectorStore_for(Settings(store="qdrant", qdrant_url=":memory:"), StubEmbedder(64))
    h = hashlib.sha256(_FP_VERSION)
    h.update(_embedder_sig(st.embedder).encode("utf-8")); h.update(b"\0")
    for c in chunks:
        h.update(c.id.encode("utf-8")); h.update(b"\0")
        h.update((c.text or "").encode("utf-8")); h.update(b"\0")
    assert st._fingerprint(chunks) == h.hexdigest()
    assert st._fingerprint(chunks, _content_bytes(chunks)) == h.hexdigest()
