"""Vector store. Default in-memory (numpy) with both a dense index and a sparse
keyword index (Okapi BM25, knowledge/bm25.py) so the Retriever can do hybrid search.

The Qdrant adapter (qdrant_store.py, selected by AISCI_STORE=qdrant, imported lazily)
has the same public method names (tests/test_store_interface.py checks only the
names). Its sparse arm is the same BM25Index, loaded from or saved to the same
data_dir/bm25-*.npz file through load_or_build_bm25, so sparse_search and
query_idf_coverage match exactly and either store's warm start skips the BM25 build.
It computes its own dense scores, so dense order matches only to 6 decimals and only
under exact search; vectors_for returns None there.
"""
from __future__ import annotations

import hashlib
import inspect
import os
import re
import threading
from pathlib import Path

import numpy as np

from ..config import Settings
from ..models.embeddings import Embedder
from ..types import Chunk, Paper
from .bm25 import TOKENIZER_VERSION, BM25Index

_CANARY_PROBE = "aiscience cache canary v1"   # fixed probe whose embedding fingerprints model behavior
# Texts per embed call when index() reports progress: a multiple of OpenAICompatEmbedder's default
# batch (64), so the API embedder sends the same request batches with or without progress.
PROGRESS_BATCH = 4096


def _content_bytes(chunks: list[Chunk]) -> bytes:
    """Every chunk's id and text, each followed by a NUL byte, in row order: the corpus content that
    both cache keys (embedding matrix and BM25 index) hash."""
    return b"".join(c.id.encode("utf-8") + b"\x00" + (c.text or "").encode("utf-8") + b"\x00"
                    for c in chunks)


def _emb_model_id(emb) -> str:
    """A STABLE string identity for the embedder's model. Prefer an explicit `_model_id` (the HF
    id/path); else a string `_model` (the api model name). NEVER repr an opaque model object — a
    SentenceTransformer's repr is architecture-only, so two same-arch/same-dim checkpoints would
    collide and the cache would serve stale vectors."""
    mid = getattr(emb, "_model_id", None)
    if mid is not None:
        return str(mid)
    m = getattr(emb, "_model", "")
    return m if isinstance(m, str) else repr(m)


def _embedder_sig(emb) -> str:
    """A stable identity for an embedder, WITHOUT triggering its lazy dim probe
    (read __dict__ so the OpenAICompat `dim` property makes no network call)."""
    return repr((
        getattr(emb, "name", type(emb).__name__),
        emb.__dict__.get("dim"),                 # stub's explicit dim; None for lazy-dim api
        _emb_model_id(emb),                      # STABLE model id (not an opaque object's repr)
        getattr(emb, "_base_url", ""),           # api endpoint
        getattr(emb, "_doc_prefix", ""),         # api doc prefix (changes the vectors)
    ))


_BM25_FILE = re.compile(r"bm25-[0-9A-Za-z.]+-[0-9a-f]{16}\.npz")


def load_or_build_bm25(cache_dir: Path | None, chunks: list[Chunk],
                       content: bytes | None) -> tuple[BM25Index, Path | None]:
    """The BM25 index of `chunks`, and the cache file it was loaded from or saved to (None when
    nothing was cached). Both stores call this with their data_dir, so they share one file.

    `content` is _content_bytes(chunks); with no cache_dir, or content None, the index is built and
    nothing is written. Otherwise it is read from
    cache_dir/bm25-<tokenizer version>-<sha256(content)[:16]>.npz when that file holds a valid index
    of len(chunks) rows (a missing, corrupt or wrong-length file is a miss). On a miss it is built
    and written atomically (best effort: a failed write still returns the built index), and the
    other bm25-*-<16 hex>.npz files in cache_dir (other corpora, other tokenizer versions) are
    removed."""
    if cache_dir is None or content is None:
        return BM25Index.build([c.text for c in chunks]), None
    cache_dir = Path(cache_dir)
    path = cache_dir / f"bm25-{TOKENIZER_VERSION}-{hashlib.sha256(content).hexdigest()[:16]}.npz"
    if path.exists():
        ix = BM25Index.load(path, len(chunks))
        if ix is not None:
            return ix, path
    ix = BM25Index.build([c.text for c in chunks])
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        ix.save(path)
    except Exception:                                    # noqa: BLE001 - the cache is best-effort
        return ix, None
    for f in cache_dir.glob("bm25-*.npz"):
        if f != path and _BM25_FILE.fullmatch(f.name):
            try:
                f.unlink()
            except OSError:
                pass
    return ix, path


def _index_by_paper(chunks: list[Chunk]) -> dict[str, list[Chunk]]:
    """paper_id -> its chunks in ordinal order. Lets a retriever reach a paper's
    OTHER passages once one of them has been retrieved (Retriever._promote_titles
    swaps a title hit for the paper's first non-title chunk via chunks_of)."""
    out: dict[str, list[Chunk]] = {}
    for c in chunks:
        out.setdefault(c.paper_id, []).append(c)
    for v in out.values():
        v.sort(key=lambda c: c.ordinal)
    return out


class InMemoryVectorStore:
    """Dense (dot product over the embedder's L2-normalized vectors, i.e. cosine) + sparse
    (bm25.BM25Index: Okapi BM25 with k1, b and the Lucene-style idf log(1 + (n - df + 0.5) / (df + 0.5)))."""

    def __init__(self, embedder: Embedder, *, cache_dir=None):
        self.embedder = embedder
        # content-keyed caches of the dense matrix (emb-*.npz) and the BM25 index (bm25-*.npz): a
        # restart / eval-rerun skips re-embedding and re-tokenizing the corpus. None -> no caching
        # (direct construction / tests).
        self._cache_dir = Path(cache_dir) if cache_dir else None
        self.chunks: list[Chunk] = []
        self.papers: dict[str, Paper] = {}
        self._by_paper: dict[str, list[Chunk]] = {}
        self._matrix: np.ndarray | None = None
        self._id_to_row: dict[str, int] = {}
        # embedding-cache state, reset by each _embed_chunks: the file the matrix came from or was
        # written to; a stored canary still to be checked (cache accepted offline; a 1-tuple, whose
        # item is None for a file without a canary); and the error a failed check left, so a store
        # found stale keeps refusing queries.
        self._cache_path: Path | None = None
        self._unverified_canary: tuple | None = None
        self._stale_cache_error: str | None = None
        self._verify_lock = threading.Lock()
        self._bm25: BM25Index = BM25Index.empty()                  # sparse index over self.chunks
        self._bm25_path: Path | None = None                         # the file it was loaded from / saved to

    @property
    def size(self) -> int:
        return len(self.chunks)

    def _canary(self):
        """The embedder's vector for a fixed probe text, rounded to 4 decimals: a fingerprint of the
        model's behaviour, stored inside each cache file. None if it cannot be computed.

        Uses `embedder.probe(_CANARY_PROBE)` when the embedder has it (OpenAICompatEmbedder: one
        attempt, 10 s timeout, the same query-prefixed vector embed_query returns), else
        `embed_query`, which for an embedder without probe may retry and wait as long as its own
        request policy allows."""
        probe = getattr(self.embedder, "probe", None)
        try:
            v = probe(_CANARY_PROBE) if callable(probe) else self.embedder.embed_query([_CANARY_PROBE])[0]
            v = np.asarray(v, dtype=float).ravel()
        except Exception:   # noqa: BLE001 - offline / endpoint down: no fingerprint available
            return None
        if v.size == 0 or not np.isfinite(v).all():
            return None
        return np.round(v, 4)

    def _known_dim(self) -> int | None:
        """The embedder's vector width if it is known WITHOUT a live call (a plain `dim` attribute,
        or OpenAICompatEmbedder's learned `_dim`); None when only a lazy network probe could tell."""
        d = inspect.getattr_static(self.embedder, "dim", None)
        if not isinstance(d, (int, np.integer)) or isinstance(d, bool):
            d = getattr(self.embedder, "__dict__", {}).get("_dim")
        if isinstance(d, (int, np.integer)) and not isinstance(d, bool) and d > 0:
            return int(d)
        return None

    def _checked_rows(self, m, n: int) -> np.ndarray:
        """The embedder must return one row per chunk; anything else would misalign rows and chunks."""
        m = np.asarray(m)
        if m.ndim != 2 or m.shape[0] != n:
            raise RuntimeError(f"embedder {getattr(self.embedder, 'name', type(self.embedder).__name__)!r} "
                               f"returned an array of shape {m.shape} for {n} chunks; dense rows would "
                               f"not match their chunks.")
        return m

    def _embed_texts(self, texts: list[str], progress=None) -> np.ndarray:
        """embedder.embed(texts), checked to give one row per text. With `progress(done, total)`
        the texts go to the embedder in slices of PROGRESS_BATCH and progress is called before the
        first slice and after each one; the rows are the same as one call gives for an embedder
        that embeds each text on its own (all embedders here do)."""
        n = len(texts)
        if progress is None:
            return self._checked_rows(self.embedder.embed(texts), n)
        progress(0, n)
        parts = []
        for i in range(0, n, PROGRESS_BATCH):
            part = texts[i:i + PROGRESS_BATCH]
            parts.append(self._checked_rows(self.embedder.embed(part), len(part)))
            progress(min(i + PROGRESS_BATCH, n), n)
        return self._checked_rows(np.concatenate(parts, axis=0), n)

    def _embed_chunks(self, chunks: list[Chunk], content: bytes | None = None,
                      progress=None) -> np.ndarray:
        """The dense matrix for `chunks`, from the embedding cache when it is usable. `content` is
        _content_bytes(chunks) when the caller has already computed it. `progress(done, total)`,
        when given, is called per embedding batch (see _embed_texts), and once with
        (total, total) when the cache serves the matrix."""
        self._cache_path = None
        self._unverified_canary = None
        self._stale_cache_error = None
        if not chunks:
            return np.zeros((0, self.embedder.dim))
        texts = [c.text for c in chunks]
        if self._cache_dir is None:
            return self._embed_texts(texts, progress)
        # The cache KEY is the static signature plus the chunk content (no live call), so an offline
        # restart can find its cache. Model drift is detected by the canary stored INSIDE the file:
        #   - a cache is written only when a canary is available (one retry), so every new file can be
        #     verified later;
        #   - on read, a fresh canary that differs from the stored one, a missing stored canary while
        #     a fresh one is available, a width that differs from the embedder's, or a non-finite value
        #     makes the cache a miss (re-embed);
        #   - when no fresh canary can be computed (endpoint offline) the cache is still used, and the
        #     canary is checked once on the first successful query embed; a mismatch, or a file with
        #     no stored canary, then raises an error naming the file (see _check_unverified_cache)
        #     instead of ranking with old vectors.
        # File name: emb-<sig8>-<content16>.npz, sig8 from the embedder signature alone, so writing
        # one file can remove the superseded files of the same embedder.
        sig = _embedder_sig(self.embedder).encode("utf-8")
        sig8 = hashlib.sha256(sig).hexdigest()[:8]
        h = hashlib.sha256(sig)
        h.update(_content_bytes(chunks) if content is None else content)
        path = self._cache_dir / f"emb-{sig8}-{h.hexdigest()[:16]}.npz"
        fresh = None
        if path.exists():
            try:
                with np.load(path) as z:
                    m = z["m"]
                    cached_canary = z["canary"] if "canary" in z.files else None
            except Exception:                            # corrupt cache -> re-embed
                m = None
            if m is not None:
                fresh = self._canary()
                if self._cache_usable(m, len(chunks), cached_canary, fresh):
                    self._cache_path = path
                    if fresh is None:                    # offline: verify on the first live query
                        self._unverified_canary = (cached_canary,)
                    if progress is not None:
                        progress(len(chunks), len(chunks))
                    return m
        m = self._embed_texts(texts, progress)
        canary = fresh if fresh is not None else self._canary()
        if canary is None:
            canary = self._canary()                      # one retry; still none -> do not cache
        if canary is None or canary.shape[0] != m.shape[1]:   # no fingerprint, or not this model's width
            return m
        self._write_cache(path, m, canary, sig8)
        return m

    def _write_cache(self, path: Path, m: np.ndarray, canary: np.ndarray, sig8: str) -> None:
        # ATOMIC write: a partial np.savez at the final path (a crash mid-write, or two writers sharing
        # data_dir) would leave a torn .npz. Write to a temp file unique per process AND thread, then
        # os.replace() (atomic rename), so the cache path only ever holds a complete file.
        tmp = path.parent / (path.name + f".{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            self._cache_dir.mkdir(parents=True, exist_ok=True)
            with open(tmp, "wb") as f:                   # file object -> np.savez won't append .npz
                np.savez_compressed(f, m=m, canary=canary)
            os.replace(tmp, path)
        except Exception:                                # cache write is best-effort
            try:
                tmp.unlink()                             # don't leak a temp file on failure
            except Exception:
                pass
            return
        self._cache_path = path
        # Remove files this one supersedes: the same embedder's caches of other corpora, and
        # legacy emb-<16 hex>.npz files, which no current code can reach.
        mine = re.compile(rf"emb-{sig8}-[0-9a-f]{{16}}\.npz")
        legacy = re.compile(r"emb-[0-9a-f]{16}\.npz")
        for f in self._cache_dir.glob("emb-*.npz"):
            if f != path and (mine.fullmatch(f.name) or legacy.fullmatch(f.name)):
                try:
                    f.unlink()
                except OSError:
                    pass

    def _cache_usable(self, m: np.ndarray, n: int, cached_canary, fresh) -> bool:
        """May a cached matrix `m` serve n chunks? `fresh` is the live canary (None when the
        embedder is unreachable). A changed model, a cache that cannot be verified although a
        canary is available, a wrong shape or width, or a non-finite value is a miss."""
        if m.ndim != 2 or m.shape[0] != n or not np.isfinite(m).all():
            return False
        known = self._known_dim()
        if known is not None and m.shape[1] != known:
            return False
        if cached_canary is not None and cached_canary.shape != (m.shape[1],):
            return False
        if fresh is None:                                # offline: use it, verify on the first query
            return True
        return (cached_canary is not None and fresh.shape == cached_canary.shape
                and bool(np.allclose(fresh, cached_canary, atol=1e-4)))

    def _check_unverified_cache(self) -> None:
        """Called after a query embed succeeded. If the dense matrix came from a cache accepted while
        no canary could be computed, compute it now (once) and refuse a cache that fails the check:
        raise a RuntimeError naming the cache file, delete that file so a restart re-embeds, and keep
        refusing queries on this store.

        Concurrency: the pending state stays set until the probe has returned, so a second caller
        takes the lock and waits for the verdict instead of ranking with the unverified matrix. The
        refusal is recorded before the pending state is cleared, and the lock-free fast path reads
        the pending state first, so it can never see "nothing pending, nothing refused" for a cache
        that is being refused."""
        if self._unverified_canary is None:
            if self._stale_cache_error:
                raise RuntimeError(self._stale_cache_error)
            return
        with self._verify_lock:
            pending = self._unverified_canary
            if pending is None:                          # another caller finished the check
                if self._stale_cache_error:
                    raise RuntimeError(self._stale_cache_error)
                return
            try:
                fresh = self._canary()
            except BaseException:                        # one check only: never re-probe per query
                self._unverified_canary = None
                raise
            (cached_canary,) = pending
            path = self._cache_path
            if fresh is None:                            # still no canary: keep trusting the cache
                pass
            elif cached_canary is None:                  # a fingerprint-less file loaded offline
                self._stale_cache_error = (
                    f"the embedding cache {path} has no stored fingerprint and was loaded while the "
                    f"embedding endpoint was unreachable, so it could not be verified against the model "
                    f"now answering. The file has been deleted; restart to re-embed the corpus.")
            elif not (fresh.shape == cached_canary.shape
                      and bool(np.allclose(fresh, cached_canary, atol=1e-4))):
                self._stale_cache_error = (
                    f"the embedding cache {path} was loaded while the embedding endpoint was "
                    f"unreachable, and the model now answering produces different vectors: the cached "
                    f"dense index is stale. The file has been deleted; restart to re-embed the corpus.")
            if self._stale_cache_error:                  # record the refusal BEFORE clearing pending
                try:
                    path.unlink()
                except OSError:
                    pass
            self._unverified_canary = None
            if self._stale_cache_error:
                raise RuntimeError(self._stale_cache_error)

    def _query_vectors(self, texts: list[str]) -> np.ndarray:
        """embed_query(texts) -> (t, dim), checked against the dense matrix it will be scored on."""
        q = np.asarray(self.embedder.embed_query(texts))
        self._check_unverified_cache()
        if q.ndim != 2 or q.shape[1] != self._matrix.shape[1]:
            src = (f"loaded from the embedding cache {self._cache_path}" if self._cache_path
                   else "built at index time")
            raise RuntimeError(
                f"the dense index ({src}) holds {self._matrix.shape[1]}-dim vectors but the embedder "
                f"now returns query vectors of shape {q.shape}: the model behind the embedder changed. "
                f"Re-index (delete the cache file if there is one).")
        return q

    def index(self, papers: list[Paper], chunks: list[Chunk], progress=None) -> None:
        """Index `chunks` (dense matrix, then BM25). `progress(stage, done, total)`, when given,
        receives ('embedding', done, len(chunks)) as the dense matrix is built or loaded and
        ('keyword index', 0, 0) before the BM25 index is loaded or built."""
        self.papers = {p.id: p for p in papers}
        self.chunks = chunks
        self._id_to_row = {c.id: i for i, c in enumerate(chunks)}
        self._by_paper = _index_by_paper(chunks)
        # the corpus content is serialised once and hashed into both cache keys
        content = _content_bytes(chunks) if self._cache_dir is not None and chunks else None
        # dense (fingerprint-cached so a restart/eval-rerun rehydrates without re-embedding)
        embed_progress = None
        if progress is not None:
            def embed_progress(done, total):
                progress("embedding", done, total)
        self._matrix = self._embed_chunks(chunks, content, embed_progress)
        # sparse (BM25), loaded from its cache file when one matches this content
        if progress is not None:
            progress("keyword index", 0, 0)
        self._bm25, self._bm25_path = load_or_build_bm25(self._cache_dir, chunks, content)

    def vectors_for(self, chunk_ids: list[str]):
        """Indexed dense vectors for these chunk ids (rows of the dense matrix), or None
        if any id is not indexed — callers then fall back to embedding."""
        if self._matrix is None or any(c not in self._id_to_row for c in chunk_ids):
            return None
        return self._matrix[[self._id_to_row[c] for c in chunk_ids]]

    # ---- dense ----
    def dense_search(self, query: str, k: int) -> list[tuple[int, float]]:
        """Top-k rows by cosine score -> [(row, raw score)], best first.

        A query vector with no non-zero component (the stub embedder's vector for a query with no
        [a-z0-9] token, e.g. '???' or Chinese text) returns [] rather than k arbitrary rows at 0.0."""
        if self._matrix is None or self._matrix.shape[0] == 0:
            return []
        q = self._query_vectors([query])[0]
        if not np.any(q):
            return []
        scores = self._matrix @ q
        n = scores.shape[0]
        k = min(k, n)
        if k <= 0:
            return []
        # Ordering key: (-round(score, 6), row). Scores equal to 6 decimals are ties broken by
        # ascending row. Rounding makes the tie-break robust to float noise: a store that recomputes
        # the dot product (Qdrant re-normalises the vectors) differs in about the 8th digit, so an
        # exact-equality key left near-ties to noise, and RRF turned that into different cited papers.
        # Parity with another store is therefore near, not exact (two scores within ~1e-7 can still
        # straddle a rounding boundary), and only for exact search. The raw scores are returned.
        #
        # Only k of n rows are kept (n is the chunk count, 191,492 for the 67,708-paper corpus with
        # abstracts and the stub models), so the top-k comes from an O(n) argpartition. The stub
        # embedder produces large exact-score tie groups (identical vectors for title-only papers,
        # hash collisions), and a plain argpartition would
        # keep an arbitrary subset of the group straddling the cut. So: partition to the k-th largest
        # key, gather EVERY row whose key is at or above it (>= k rows under ties), and lexsort only
        # those. The result equals a full lexsort over all rows (tests/test_knowledge.py checks it).
        key = np.round(scores.astype(np.float64), 6)
        if k >= n:
            order = np.lexsort((np.arange(n), -key))[:k]
        else:
            part = np.argpartition(key, n - k)
            cutoff = key[part[n - k]]                          # the k-th largest key value
            cand = np.nonzero(key >= cutoff)[0]                # every row >= cutoff (ties included)
            order = cand[np.lexsort((cand, -key[cand]))][:k]
        return [(int(i), float(scores[i])) for i in order]

    # ---- sparse (BM25) ----
    def sparse_search(self, query: str, k: int, k1: float = 1.5, b: float = 0.75) -> list[tuple[int, float]]:
        """Top-k rows by BM25 score -> [(row, score)], ordered by (-score, row); [] for k <= 0 or a
        query sharing no term with the corpus. See bm25.BM25Index.search."""
        return self._bm25.search(query, k, k1, b)

    def query_idf_coverage(self, query: str, text: str) -> float:
        """IDF-weighted query-term coverage of `text`: (sum of BM25 IDF of query terms
        present in text) / (sum of IDF of ALL query terms), from the sparse index's df. A
        discriminative (rare) query term missing from `text` costs more than a common one, so it
        breaks RCS-relevance ties toward the candidate that covers the query's most distinctive
        terms. See bm25.BM25Index.idf_coverage."""
        return self._bm25.idf_coverage(query, text)

    def max_similarity(self, text: str) -> float:
        """Max cosine similarity of `text` to any indexed chunk — the novelty
        signal (novelty = 1 - max_similarity), per architecture 03 §4."""
        if self._matrix is None or self._matrix.shape[0] == 0:
            return 0.0
        v = self._query_vectors([text])[0]
        return float(np.max(self._matrix @ v))

    def max_similarity_batch(self, texts: list[str]) -> list[float]:
        """Batched novelty: max cosine similarity of EACH text to any indexed chunk in
        one embed + one matrix product (avoids N embed calls/scans when
        scoring many hypotheses; each embed is a network call on the real path)."""
        if not texts:
            return []
        if self._matrix is None or self._matrix.shape[0] == 0:
            return [0.0] * len(texts)
        q = self._query_vectors(texts)                     # (t, dim)
        sims = self._matrix @ q.T                           # (n, t)
        return [float(np.max(sims[:, j])) for j in range(sims.shape[1])]

    def chunk_at(self, row: int) -> Chunk:
        return self.chunks[row]

    def paper_of(self, chunk: Chunk) -> Paper:
        return self.papers[chunk.paper_id]

    def chunks_of(self, paper_id: str) -> list[Chunk]:
        """All indexed chunks of one paper, in ordinal order (see `_index_by_paper`)."""
        return self._by_paper.get(paper_id, [])


def build_store(s: Settings, embedder: Embedder):
    if s.store == "qdrant":
        from .qdrant_store import QdrantVectorStore  # lazy; optional dependency
        return QdrantVectorStore(s, embedder)
    # cache the dense matrix and the BM25 index under data_dir so the keyless/CLI/eval loop
    # neither re-embeds nor re-tokenizes the corpus
    return InMemoryVectorStore(embedder, cache_dir=s.data_dir)
