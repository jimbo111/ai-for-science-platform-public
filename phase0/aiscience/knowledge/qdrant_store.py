"""Qdrant-backed vector store (the production/scale path for the Knowledge plane).

Dense vectors live in Qdrant; papers, chunks and the sparse (BM25) arm stay local. On restart
`index()` reuses the stored vectors when the collection still matches the corpus (no
re-embedding) and loads the BM25 index from settings.data_dir through store.load_or_build_bm25:
the same bm25-*.npz file, under the same content key, as InMemoryVectorStore, so the two stores
share it and only a new corpus (or tokenizer version) is re-tokenized. The sparse arm is the same
bm25.BM25Index as InMemoryVectorStore's, so sparse_search and query_idf_coverage return exactly
what the in-memory store returns. Interface-compatible with InMemoryVectorStore, so
`AISCI_STORE=qdrant` is a drop-in. qdrant-client is imported lazily.

Persistence model: each chunk is one point with id uuid5(row) and payload `{row, fp, chunk_id}`;
the row-0 point also carries the embedder canary (its vector for a fixed probe text, rounded to 4
decimals). `fp` hashes the shared embedder signature (store._embedder_sig: name, dim, model id,
endpoint, document prefix) plus every chunk id and text, the same content as the in-memory
store's cache key (store._content_bytes, serialised once per index() and also the BM25 file's
key). Paper metadata is NOT hashed: `index()` takes papers and chunks from its
arguments, so a citation or venue edit is picked up without re-embedding.

`index()` probes the collection first, before any embedding. The collection is re-embedded (and
only then deleted and recreated) when the probe CONFIRMS a mismatch: the collection is missing,
its point count differs, its `fp` differs, or a fresh canary can be computed and differs from the
stored one (or none is stored). A probe that raises (transport error, timeout) is retried, and if
it still fails `index()` raises RuntimeError and leaves the collection untouched. The vector
matrix is checked (one row per chunk) before anything is deleted.

AISCI_QDRANT_URL is classified by config.qdrant_target: ':memory:' / 'memory' runs in-process and
ephemeral (always rebuilds); a value with '://' or of the form host:port is a server; anything
else ('./qdrant_data', 'qdrant_data', '~/q') is a local path that persists across runs.

Run a persistent local store:  AISCI_STORE=qdrant AISCI_QDRANT_URL=./qdrant_data
Or a server:                    docker run -p 6333:6333 qdrant/qdrant
                                AISCI_STORE=qdrant AISCI_QDRANT_URL=http://localhost:6333
"""
from __future__ import annotations

import hashlib
import time
import uuid

import numpy as np

from ..config import Settings, qdrant_target
from ..models.embeddings import Embedder
from ..types import Chunk, Paper
from .bm25 import BM25Index
from .store import (InMemoryVectorStore, _content_bytes, _embedder_sig, _index_by_paper,
                    load_or_build_bm25)

_FP_VERSION = b"aiscience qdrant fp v2\n"     # payload layout {row, fp, chunk_id} + row-0 canary
_UPSERT_BATCH = 256
_ID_NS = uuid.UUID("6f1c3b52-2d43-5a3e-9b8e-6a1f0d7c4e21")   # namespace for deterministic point ids


def _point_id(row: int) -> str:
    """Deterministic point id of a row, so the row-0 point (which holds the canary) can be fetched
    by id and a re-index overwrites points instead of adding new ones."""
    return str(uuid.uuid5(_ID_NS, str(int(row))))


def _rank_key(score: float) -> float:
    """The primary ordering key of a dense score: rounded to 6 decimals, as InMemoryVectorStore
    does (np.round of the float64 score), so ties are judged the same way in both stores."""
    return float(np.round(np.float64(score), 6))


class QdrantVectorStore:
    # Seconds to wait before the 2nd and 3rd probe attempts (3 attempts in all). A class attribute so
    # tests can set it to zeros.
    _PROBE_BACKOFF: tuple[float, ...] = (0.5, 2.0)

    def __init__(self, settings: Settings, embedder: Embedder, collection: str = "aiscience"):
        from qdrant_client import QdrantClient  # lazy
        self.embedder = embedder
        self.collection = collection
        self._cache_dir = settings.data_dir             # where the shared BM25 cache file lives
        kind, target = qdrant_target(settings.qdrant_url)
        if kind == "memory":                    # in-process & ephemeral (dev/test)
            self._client = QdrantClient(location=":memory:")
        elif kind == "path":                    # local on-disk store (absolute, '~' expanded)
            self._client = QdrantClient(path=target)
        else:                                   # a server: a scheme or host:port
            self._client = QdrantClient(url=target)
        self.chunks: list[Chunk] = []
        self.papers: dict[str, Paper] = {}
        self._by_paper: dict[str, list[Chunk]] = {}
        self._bm25: BM25Index = BM25Index.empty()      # local sparse index over self.chunks
        self._bm25_path = None                          # the file it was loaded from / saved to

    @property
    def size(self) -> int:
        return len(self.chunks)

    # ---- persistence helpers ----
    def _fingerprint(self, chunks: list[Chunk], content: bytes | None = None) -> str:
        """Identity of (embedder + chunk content): store._embedder_sig (name, explicit dim, model id,
        endpoint, document prefix; no live call, so an offline restart can still match) plus every
        chunk id and text, the same content as the in-memory store's cache key. Paper metadata is
        not hashed: it is taken from index()'s arguments on every start, so an edit to it needs no
        re-embed. A model swapped behind the same signature is caught by the canary, not here.
        `content` is _content_bytes(chunks) when the caller has already computed it."""
        h = hashlib.sha256(_FP_VERSION)
        h.update(_embedder_sig(self.embedder).encode("utf-8")); h.update(b"\0")
        h.update(_content_bytes(chunks) if content is None else content)
        return h.hexdigest()

    def _canary(self):
        """The embedder's vector for the fixed canary probe, rounded to 4 decimals, or None when it
        cannot be computed (endpoint offline). The same function as InMemoryVectorStore._canary,
        which reads only `self.embedder`."""
        return InMemoryVectorStore._canary(self)

    def _exists(self) -> bool:
        try:
            return self._client.collection_exists(self.collection)
        except AttributeError:  # very old client
            names = {c.name for c in self._client.get_collections().collections}
            return self.collection in names

    def _probe_once(self, n_chunks: int, fp: str) -> tuple[bool, object]:
        """One look at the collection: (True, fresh canary or None) when it already holds exactly
        this corpus, (False, fresh canary or None) on a CONFIRMED mismatch. Client and transport
        errors propagate (the caller retries); they are never read as 'stale'."""
        if not self._exists():
            return False, None
        if self._client.count(self.collection, exact=True).count != n_chunks:
            return False, None
        if n_chunks == 0:
            return True, None
        # Every point of a completed index() carries the same corpus-wide fp, so the row-0 point
        # settles it; the count check above rules out a partial write.
        pts = self._client.retrieve(self.collection, [_point_id(0)], with_payload=True)
        if not pts or (pts[0].payload or {}).get("fp") != fp:
            return False, None
        stored = (pts[0].payload or {}).get("canary")
        fresh = self._canary()
        if fresh is None:                        # offline: cannot check, trust the fp match
            return True, None
        if stored is None:                       # a fresh canary is available but none was stored
            return False, fresh
        stored = np.asarray(stored, dtype=float)
        same = stored.shape == fresh.shape and bool(np.allclose(fresh, stored, atol=1e-4))
        return same, fresh

    def _probe(self, n_chunks: int, fp: str) -> tuple[bool, object]:
        """_probe_once with retries (len(_PROBE_BACKOFF) + 1 attempts). When every attempt raises,
        raise RuntimeError: the collection is left untouched and nothing has been embedded."""
        delays = (0.0,) + tuple(self._PROBE_BACKOFF)
        last: Exception | None = None
        for delay in delays:
            if delay:
                time.sleep(delay)
            try:
                return self._probe_once(n_chunks, fp)
            except Exception as e:   # noqa: BLE001 - any client/transport error: retry, never 'stale'
                last = e
        raise RuntimeError(
            f"could not check Qdrant collection {self.collection!r} after {len(delays)} attempts "
            f"({type(last).__name__}: {last}); the collection was left untouched and nothing was "
            f"embedded. Check that the Qdrant store (AISCI_QDRANT_URL) is reachable.") from last

    def _load_or_build_bm25(self, content: bytes) -> None:
        self._by_paper = _index_by_paper(self.chunks)      # same contract as InMemoryVectorStore
        # the in-memory store's cache file: same name, same key, so the two stores share it
        self._bm25, self._bm25_path = load_or_build_bm25(
            self._cache_dir, self.chunks, content if self.chunks else None)

    def index(self, papers: list[Paper], chunks: list[Chunk]) -> None:
        from qdrant_client.models import Distance, PointStruct, VectorParams
        content = _content_bytes(chunks)                # serialised once: the fp and the BM25 key
        fp = self._fingerprint(chunks, content)
        ready, fresh = self._probe(len(chunks), fp)     # raises before any embedding or delete
        self.papers = {p.id: p for p in papers}
        self.chunks = chunks
        if ready:                                       # corpus unchanged -> reuse stored vectors
            self._load_or_build_bm25(content)
            return

        # embed first so a lazy-dim embedder learns its dim here (no extra probe call)
        if chunks:
            vectors = np.asarray(self.embedder.embed([c.text for c in chunks]))
            if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
                raise RuntimeError(
                    f"embedder {getattr(self.embedder, 'name', type(self.embedder).__name__)!r} "
                    f"returned an array of shape {vectors.shape} for {len(chunks)} chunks; the "
                    f"Qdrant collection {self.collection!r} was left as it was.")
            dim = int(vectors.shape[1])
        else:
            vectors = np.zeros((0, self.embedder.dim))
            dim = int(self.embedder.dim)
        canary = fresh if fresh is not None else (self._canary() if chunks else None)
        if canary is not None and canary.shape != (dim,):   # not this model's width: store none
            canary = None
        if self._exists():
            self._client.delete_collection(self.collection)
        self._client.create_collection(
            self.collection, vectors_config=VectorParams(size=dim, distance=Distance.COSINE))
        # Build and upsert one batch at a time from the matrix, so the whole point list is never
        # held in memory at once.
        for i in range(0, len(chunks), _UPSERT_BATCH):
            points = []
            for row in range(i, min(i + _UPSERT_BATCH, len(chunks))):
                payload = {"row": row, "fp": fp, "chunk_id": chunks[row].id}
                if row == 0 and canary is not None:
                    payload["canary"] = [float(x) for x in canary]
                points.append(PointStruct(id=_point_id(row), vector=vectors[row].tolist(),
                                          payload=payload))
            self._client.upsert(self.collection, points)
        self._load_or_build_bm25(content)

    def dense_search(self, query: str, k: int) -> list[tuple[int, float]]:
        """Top-k rows by cosine score -> [(row, raw score)], best first; [] for k <= 0 and for a
        query vector with no non-zero component (the stub embedder's vector for '???' or Chinese).

        Order is (-round(score, 6), row), as in InMemoryVectorStore. Qdrant re-normalises the
        vectors and computes its own dot product, so scores that tie exactly in memory differ here
        in about the 8th digit; rounding to 6 decimals makes the row tie-break fire in both stores.
        Qdrant also cuts at `limit` before this sort, so the search over-fetches (k + max(k, 32))
        and doubles the limit while the last fetched score still ties the k-th, up to the
        collection size. Parity with the in-memory store is near, not exact (two scores within
        ~1e-7 can straddle a rounding boundary), and holds only for exact search; a server-side
        HNSW index is approximate."""
        n = len(self.chunks)
        if n == 0 or k <= 0:
            return []
        q = np.asarray(self.embedder.embed_query([query])[0], dtype=float)
        if not np.any(q):
            return []
        q = q.tolist()
        k = min(k, n)
        limit = min(n, k + max(k, 32))
        while True:
            res = self._client.query_points(self.collection, query=q, limit=limit,
                                            with_payload=["row"]).points
            pairs = [(int(p.payload["row"]), float(p.score)) for p in res]
            pairs.sort(key=lambda rp: (-_rank_key(rp[1]), rp[0]))
            if (len(res) < limit or limit >= n or len(pairs) <= k
                    or _rank_key(min(s for _, s in pairs)) != _rank_key(pairs[k - 1][1])):
                break
            limit = min(n, limit * 2)              # the k-th score's tie group may go on: fetch more
        return pairs[:k]

    def sparse_search(self, query: str, k: int, k1: float = 1.5, b: float = 0.75) -> list[tuple[int, float]]:
        """Top-k rows by BM25 score, ordered by (-score, row); [] for k <= 0. The same BM25Index as
        InMemoryVectorStore, so the result equals the in-memory store's exactly."""
        return self._bm25.search(query, k, k1, b)

    def vectors_for(self, chunk_ids: list[str]):
        """Parity with InMemoryVectorStore: Qdrant holds the vectors server-side and no
        caller needs them back yet, so return None — callers fall back to embedding."""
        return None

    def max_similarity(self, text: str) -> float:
        if not self.chunks:
            return 0.0
        q = self.embedder.embed_query([text])[0].tolist()
        res = self._client.query_points(self.collection, query=q, limit=1).points
        return float(res[0].score) if res else 0.0

    def max_similarity_batch(self, texts: list[str]) -> list[float]:
        """Interface parity with InMemoryVectorStore (batched novelty). Qdrant has no local matrix,
        so this calls max_similarity per text: N separate embed_query calls and N Qdrant queries,
        where the in-memory store makes one embed_query call and one matmul."""
        return [self.max_similarity(t) for t in texts]

    def query_idf_coverage(self, query: str, text: str) -> float:
        """IDF-weighted query-term coverage, so the retrieval tiebreak works under
        AISCI_STORE=qdrant: the same BM25Index.idf_coverage as InMemoryVectorStore."""
        return self._bm25.idf_coverage(query, text)

    def chunk_at(self, row: int) -> Chunk:
        return self.chunks[row]

    def paper_of(self, chunk: Chunk) -> Paper:
        return self.papers[chunk.paper_id]

    def chunks_of(self, paper_id: str) -> list[Chunk]:
        return self._by_paper.get(paper_id, [])

    def close(self) -> None:
        """Release the client (frees the on-disk lock in `path=` mode)."""
        try:
            self._client.close()
        except Exception:
            pass
