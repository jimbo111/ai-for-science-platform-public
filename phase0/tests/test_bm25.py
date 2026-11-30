"""The shared BM25 index (knowledge/bm25.py): scoring, deterministic summation, edge cases, and the
persisted index both stores load on a warm restart (store.load_or_build_bm25)."""
from __future__ import annotations

import hashlib
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from aiscience.knowledge import bm25
from aiscience.knowledge.bm25 import BM25Index, tokenize
from aiscience.knowledge.store import InMemoryVectorStore, _embedder_sig
from aiscience.models.embeddings import StubEmbedder
from aiscience.types import Chunk, Paper

PHASE0 = Path(__file__).resolve().parents[1]

_TEXTS = [
    "Bayesian optimization for catalyst yield",
    "Bayesian optimization improves reaction yield. Catalyst catalyst.",
    "MACE machine learning force fields",
    "",                                                   # an empty chunk: length 0, scored as 1
    "Retrieval augmented generation with citations",
    "graph neural networks for molecule property prediction graph",
    "Fast accurate molecular dynamics surrogates.",
    "Bayesian optimization for catalyst yield",           # duplicate of row 0: exact score ties
]


def _reference(texts, query, k1=1.5, b=0.75):
    """Pure-Python Okapi BM25 (Lucene idf), ordered by (-score, row)."""
    toks = [re.findall(r"[a-z0-9]+", t.lower()) for t in texts]
    n, avg = len(toks), (sum(map(len, toks)) / len(toks)) or 1.0
    out = {}
    for t in dict.fromkeys(re.findall(r"[a-z0-9]+", query.lower())):
        df = sum(t in d for d in toks)
        if not df:
            continue
        idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
        for row, d in enumerate(toks):
            tf = d.count(t)
            if tf:
                out[row] = out.get(row, 0.0) + idf * tf * (k1 + 1) / (
                    tf + k1 * (1 - b + b * (len(d) or 1) / avg))
    return sorted(out.items(), key=lambda rs: (-rs[1], rs[0]))


def _store(texts, cache_dir=None, dim=16):
    papers = [Paper(id=f"p{i}", title=t or "untitled", abstract="") for i, t in enumerate(texts)]
    chunks = [Chunk(id=f"p{i}::1", paper_id=f"p{i}", text=t) for i, t in enumerate(texts)]
    s = InMemoryVectorStore(StubEmbedder(dim=dim), cache_dir=cache_dir)
    s.index(papers, chunks)
    return s, papers, chunks


# ---- One index, flat arrays, deterministic order ----

def test_tokenize():
    assert tokenize("Graph-Neural NETWORKS, 3D!") == ["graph", "neural", "networks", "3d"]
    assert tokenize(None) == [] and tokenize("量子 ???") == []


def test_search_matches_reference_bm25():
    ix = BM25Index.build(_TEXTS)
    for q in ("catalyst yield", "bayesian optimization catalyst", "graph graph neural", "zzz",
              "molecular dynamics fast", "the with for"):
        for k in (1, 2, 3, 50):
            got, ref = ix.search(q, k), _reference(_TEXTS, q)[:k]
            assert [r for r, _ in got] == [r for r, _ in ref], (q, k)
            assert all(abs(x - y) < 1e-12 for (_, x), (_, y) in zip(got, ref)), (q, k)
    # rows 0 and 7 hold the same text: an exact tie, broken by ascending row
    rows = [r for r, _ in ix.search("optimization for", 3)]
    assert rows.index(0) < rows.index(7)


def test_postings_are_flat_arrays_grouped_by_term():
    ix = BM25Index.build(_TEXTS)
    assert ix._offsets.dtype == np.int64 and ix._offsets.shape == (len(ix._vocab) + 1,)
    assert ix._rows.dtype == np.int32 and ix._tf.dtype == np.float64
    t = ix._vocab["catalyst"]
    lo, hi = ix._offsets[t], ix._offsets[t + 1]
    assert ix._rows[lo:hi].tolist() == [0, 1, 7] and ix._tf[lo:hi].tolist() == [1.0, 2.0, 1.0]
    assert ix.df("catalyst") == 3 and ix.df("nope") == 0


def test_edge_cases_return_empty():
    ix = BM25Index.build(_TEXTS)
    for k in (0, -1):
        assert ix.search("catalyst", k) == []
    assert ix.search("???", 3) == [] and ix.search("", 3) == []
    empty = BM25Index.build([])
    assert empty.search("catalyst", 3) == [] and empty.idf_coverage("catalyst", "catalyst") == 0.0
    assert BM25Index.empty().search("catalyst", 3) == []


def test_idf_coverage_reference_values():
    ix = BM25Index.build(_TEXTS)
    n = len(_TEXTS)
    idf = lambda df: math.log(1 + (n - df + 0.5) / (df + 0.5))   # noqa: E731
    assert ix.idf_coverage("catalyst zzz", "a catalyst here") == pytest.approx(idf(3) / (idf(3) + idf(0)))
    assert ix.idf_coverage("catalyst", "Catalyst!") == 1.0
    assert ix.idf_coverage("catalyst", "none") == 0.0
    assert ix.idf_coverage("???", "anything") == 0.0


_SEED_SCRIPT = r"""
import sys
from aiscience.knowledge.store import InMemoryVectorStore
from aiscience.models.embeddings import StubEmbedder
from aiscience.types import Chunk, Paper
words = "alpha beta gamma delta epsilon zeta eta theta iota kappa".split()
texts = [" ".join(words[(i * j) % 10] for j in range(1, 4 + i % 7)) for i in range(80)]
s = InMemoryVectorStore(StubEmbedder(dim=8))
s.index([Paper(id=f"p{i}", title=t, abstract="") for i, t in enumerate(texts)],
        [Chunk(id=f"p{i}::1", paper_id=f"p{i}", text=t) for i, t in enumerate(texts)])
q = "alpha beta gamma delta epsilon zeta eta theta iota kappa"
print(repr([(r, v.hex()) for r, v in s.sparse_search(q, 80)]))
"""


def test_scores_are_bit_identical_across_hash_seeds():
    # Query terms are summed in a fixed order, not set() order (which depends on PYTHONHASHSEED),
    # so the same query gives bit-identical scores in every process.
    outs = set()
    for seed in range(8):
        env = dict(os.environ, PYTHONHASHSEED=str(seed), PYTHONPATH=str(PHASE0))
        r = subprocess.run([sys.executable, "-c", _SEED_SCRIPT], env=env, cwd=PHASE0,
                           capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, r.stderr
        outs.add(r.stdout)
    assert len(outs) == 1


def test_store_delegates_to_one_index():
    s, _, chunks = _store(_TEXTS)
    ix = BM25Index.build(_TEXTS)
    for q in ("catalyst yield", "graph neural", "zzz"):
        assert s.sparse_search(q, 5) == ix.search(q, 5)
        assert s.query_idf_coverage(q, chunks[0].text) == ix.idf_coverage(q, chunks[0].text)


# ---- The persisted index ----

def _bm25_files(d):
    return sorted(p.name for p in Path(d).glob("bm25-*.npz"))


def _count_chunk_tokenizing(monkeypatch, texts):
    calls = []
    real = bm25.tokenize
    chunk_texts = set(texts)

    def counting(s):
        if s in chunk_texts:
            calls.append(s)
        return real(s)
    monkeypatch.setattr(bm25, "tokenize", counting)
    return calls


_QUERIES = ("catalyst yield", "bayesian optimization", "graph neural molecule", "zzz", "fast")


def _answers(s, chunks):
    return [(s.sparse_search(q, 5), [s.query_idf_coverage(q, c.text) for c in chunks]) for q in _QUERIES]


def test_warm_restart_loads_the_index_without_tokenizing_chunks(tmp_path, monkeypatch):
    texts = [t for t in _TEXTS if t] + ["a chunk unique to this corpus"]
    s1, papers, chunks = _store(texts, tmp_path)
    [name] = _bm25_files(tmp_path)
    content = b"".join(c.id.encode() + b"\x00" + c.text.encode() + b"\x00" for c in chunks)
    assert name == f"bm25-{bm25.TOKENIZER_VERSION}-{hashlib.sha256(content).hexdigest()[:16]}.npz"
    expected = _answers(s1, chunks)
    calls = _count_chunk_tokenizing(monkeypatch, texts)
    s2 = InMemoryVectorStore(StubEmbedder(dim=16), cache_dir=tmp_path)
    s2.index(papers, chunks)
    assert calls == []                                    # loaded, not rebuilt
    assert s2._bm25_path == tmp_path / name
    assert _answers(s2, chunks) == expected
    assert not list(tmp_path.glob("*.tmp"))


def test_index_file_is_plain_arrays_loaded_without_pickle(tmp_path):
    _, _, chunks = _store(_TEXTS, tmp_path)
    [name] = _bm25_files(tmp_path)
    with np.load(tmp_path / name, allow_pickle=False) as z:
        assert set(z.files) == {"version", "vocab", "offsets", "rows", "tf", "doc_len"}
        assert all(z[k].dtype != object for k in z.files)
        assert z["tf"].dtype == np.int32
    # an object array in the file is refused (allow_pickle=False), not unpickled: a miss
    with open(tmp_path / name, "wb") as f:
        np.savez(f, version=np.array([object()], dtype=object))
    assert BM25Index.load(tmp_path / name, len(chunks)) is None


@pytest.mark.parametrize("damage", ["garbage", "truncated", "wrong_length", "bad_rows"])
def test_damaged_index_file_is_a_miss_and_is_rebuilt(tmp_path, monkeypatch, damage):
    s1, papers, chunks = _store(_TEXTS, tmp_path)
    expected = _answers(s1, chunks)
    [name] = _bm25_files(tmp_path)
    path = tmp_path / name
    raw = path.read_bytes()
    if damage == "garbage":
        path.write_bytes(b"not an npz")
    elif damage == "truncated":
        path.write_bytes(raw[: len(raw) // 2])
    elif damage == "wrong_length":                        # another corpus's index under this name
        BM25Index.build(_TEXTS[:3]).save(path)
    else:                                                 # a posting row outside the corpus
        ix = BM25Index.build(_TEXTS)
        ix._rows = ix._rows.copy()
        ix._rows[0] = 10_000
        ix.save(path)
    assert BM25Index.load(path, len(chunks)) is None
    calls = _count_chunk_tokenizing(monkeypatch, _TEXTS)
    s2 = InMemoryVectorStore(StubEmbedder(dim=16), cache_dir=tmp_path)
    s2.index(papers, chunks)
    assert calls                                          # rebuilt
    assert _answers(s2, chunks) == expected
    assert BM25Index.load(path, len(chunks)) is not None  # and rewritten whole


def test_tokenizer_version_is_part_of_the_key(tmp_path, monkeypatch):
    from aiscience.knowledge import store as store_mod
    _, papers, chunks = _store(_TEXTS, tmp_path)
    [old] = _bm25_files(tmp_path)
    monkeypatch.setattr(bm25, "TOKENIZER_VERSION", "2")
    monkeypatch.setattr(store_mod, "TOKENIZER_VERSION", "2")
    assert BM25Index.load(tmp_path / old, len(chunks)) is None   # a version-1 file is not reused
    calls = _count_chunk_tokenizing(monkeypatch, _TEXTS)
    InMemoryVectorStore(StubEmbedder(dim=16), cache_dir=tmp_path).index(papers, chunks)
    assert calls
    [new] = _bm25_files(tmp_path)
    assert new.startswith("bm25-2-") and new != old           # the superseded file was removed


def test_superseded_index_files_are_removed(tmp_path):
    unrelated = tmp_path / "bm25-notes.npz"
    unrelated.write_bytes(b"x")
    _store(_TEXTS, tmp_path)
    _store(_TEXTS[:4], tmp_path)                              # another corpus replaces it
    files = [f for f in _bm25_files(tmp_path) if f != unrelated.name]
    assert len(files) == 1 and unrelated.exists()
    assert not list(tmp_path.glob("*.tmp"))


def test_failed_index_write_leaves_no_file_and_the_store_works(tmp_path, monkeypatch):
    def boom(*a, **kw):
        raise OSError("disk full")
    monkeypatch.setattr(bm25.np, "savez", boom)
    s, _, chunks = _store(_TEXTS, tmp_path)
    assert _bm25_files(tmp_path) == [] and not list(tmp_path.glob("*.tmp"))
    assert s._bm25_path is None
    assert s.sparse_search("catalyst", 3) == BM25Index.build(_TEXTS).search("catalyst", 3)


def test_no_cache_dir_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _store(_TEXTS)
    assert list(tmp_path.iterdir()) == []


def test_embedding_cache_key_is_unchanged(tmp_path):
    # index() serialises the corpus once for both keys; the embedding file name must still be
    # sha256(signature, then every chunk id and text each followed by NUL), so old caches stay valid.
    s, _, chunks = _store(_TEXTS, tmp_path)
    sig = _embedder_sig(s.embedder).encode("utf-8")
    h = hashlib.sha256(sig)
    for c in chunks:
        h.update(c.id.encode("utf-8")); h.update(b"\x00")
        h.update(c.text.encode("utf-8")); h.update(b"\x00")
    want = f"emb-{hashlib.sha256(sig).hexdigest()[:8]}-{h.hexdigest()[:16]}.npz"
    assert sorted(p.name for p in tmp_path.glob("emb-*.npz")) == [want]
