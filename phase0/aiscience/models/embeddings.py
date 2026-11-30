"""Embedder — swappable behind one interface.

Default `StubEmbedder` is a deterministic hashed bag-of-words vector (numpy):
zero downloads, good enough to exercise retrieval mechanics + tests. The verified
real configuration (phase0/.env.example) is `AISCI_EMBED=api` with Ollama's
`nomic-embed-text` through `OpenAICompatEmbedder`. `SentenceTransformerEmbedder`
(`AISCI_EMBED=sentence`) is an untested alternative whose `embed_query` is identical
to `embed`.
"""
from __future__ import annotations

import re
from typing import Protocol

import numpy as np

from ..config import Settings, _host_is_external

_TOK = re.compile(r"[a-z0-9]+")


class Embedder(Protocol):
    dim: int
    def embed(self, texts: list[str]) -> np.ndarray: ...        # documents -> (n, dim), L2-normalized; n may be 0
    def embed_query(self, texts: list[str]) -> np.ndarray: ...  # queries (some models need a different prefix)


def _normalize(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.clip(n, 1e-12, None)


class StubEmbedder:
    """Hashed bag-of-words → fixed-dim vector. Deterministic & dependency-light.

    NOT semantically strong (it's a stand-in); it exists so the pipeline and
    tests run with no model download. Swap in SPECTER2/BGE for real quality."""

    name = "stub"

    def __init__(self, dim: int = 256):
        self.dim = dim

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        bucket: dict[str, int] = {}        # token -> column, memoised for this call only
        for i, t in enumerate(texts):
            row = out[i]
            for tok in _TOK.findall((t or "").lower()):
                b = bucket.get(tok)
                if b is None:
                    # stable hash (not Python's salted hash) so vectors are reproducible
                    h = 0
                    for ch in tok:
                        h = (h * 131 + ord(ch)) & 0xFFFFFFFF
                    b = bucket[tok] = h % self.dim
                row[b] += 1.0
        return _normalize(out)

    def embed_query(self, texts: list[str]) -> np.ndarray:
        return self.embed(texts)


class SentenceTransformerEmbedder:
    """Embedder for a local sentence-transformers model (e.g. SPECTER2/BGE), imported lazily.
    Not covered by tests; `embed_query` is identical to `embed` (no query prefix). Needs
    torch >= 2.4. The verified real path is OpenAICompatEmbedder against Ollama."""

    name = "sentence"

    def __init__(self, model: str):
        from sentence_transformers import SentenceTransformer  # lazy
        self._model_id = model            # the HF id/path — a STABLE cache identity (the model
                                          # object's repr is architecture-only, so two same-arch
                                          # checkpoints would collide in the embedding cache)
        self._model = SentenceTransformer(model)
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def embed(self, texts: list[str]) -> np.ndarray:
        v = self._model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        return v.astype(np.float32)

    def embed_query(self, texts: list[str]) -> np.ndarray:
        return self.embed(texts)


class OpenAICompatEmbedder:
    """Real semantic embeddings via any OpenAI-compatible /v1/embeddings endpoint:
    a self-hosted local model (Ollama `nomic-embed-text`, no key/GPU) OR an external
    API (OpenAI/Jina/Voyage with a key). Batched; httpx imported lazily (without it the
    constructor raises ImportError naming the serve extra).

    The response is validated: exactly one finite vector per input, of one common length,
    mapped back to input order by `index` when the server gives one. Anything else raises
    RuntimeError rather than returning rows that no longer match their texts."""

    name = "api"

    def __init__(self, base_url: str, model: str, api_key: str = "", batch: int = 64,
                 doc_prefix: str | None = None, query_prefix: str | None = None):
        try:
            import httpx  # lazy
        except ImportError as e:
            raise ImportError('AISCI_EMBED=api needs the serve extra: pip install -e ".[serve]" '
                              '(httpx is not installed)') from e
        self._model = model
        self._batch = batch
        # nomic-embed-text REQUIRES task prefixes for good retrieval; auto-set unless overridden.
        is_nomic = "nomic" in model.lower()
        self._doc_prefix = ("search_document: " if is_nomic else "") if doc_prefix is None else doc_prefix
        self._query_prefix = ("search_query: " if is_nomic else "") if query_prefix is None else query_prefix
        self._base_url = base_url.rstrip("/")
        self._client = httpx.Client(
            base_url=self._base_url,
            headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
            timeout=httpx.Timeout(120.0, connect=10.0),
        )
        # Discover dim lazily — construction makes NO network call, so building a
        # Copilot doesn't hard-fail just because the embedding endpoint is down.
        self._dim: int | None = None

    @property
    def dim(self) -> int:
        if self._dim is None:
            self._dim = len(self._embed_batch(["dimension probe"])[0])
        return self._dim

    def _request(self, texts: list[str], *, max_attempts: int = 4, timeout=None) -> list[list[float]]:
        """One /embeddings POST -> one vector per input, in input order (validated)."""
        from ._http import post_json  # lazy: keeps the stub path import-light
        import httpx
        try:
            r = post_json(self._client, "/embeddings", {"model": self._model, "input": texts},
                          max_attempts=max_attempts, timeout=timeout)
        except httpx.HTTPError as e:   # after retries: surface an actionable error, not a raw trace
            raise RuntimeError(self._failure_message(e)) from e
        try:
            return _parse_embeddings(r.json(), len(texts))
        except (KeyError, TypeError, ValueError, AttributeError) as e:   # JSONDecodeError is a ValueError
            raise RuntimeError(
                f"AISCI_EMBED=api: endpoint returned a malformed response: {e}") from e

    def _failure_message(self, e) -> str:
        import httpx
        url = f"{self._base_url}/embeddings"
        local = not _host_is_external(self._base_url)
        ollama = (f" For local Ollama: `ollama serve` and `ollama pull {self._model}`." if local else "")
        if isinstance(e, httpx.HTTPStatusError):
            code = e.response.status_code
            try:
                body = (e.response.text or "")[:200]
            except Exception:  # noqa: BLE001 - undecodable body
                body = ""
            if code in (401, 403):
                hint = " Check AISCI_EMBED_API_KEY."
            elif code == 404:
                hint = f" Model {self._model!r} not found at the endpoint (or wrong base URL)."
            else:
                hint = ""
            return (f"AISCI_EMBED=api: embedding request to {url} failed with HTTP {code}: "
                    f"{body!r}.{hint}{ollama}")
        return (f"AISCI_EMBED=api: embedding request to {url} failed ({type(e).__name__}: {e}). "
                f"Check the endpoint is reachable.{ollama}")

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        return self._request(texts)

    def probe(self, text: str) -> np.ndarray:
        """Embed one query-prefixed `text` with a single attempt and a 10 s per-request timeout ->
        its L2-normalized vector (1-D). A cheap liveness/behaviour check (the store's cache
        canary): a hung endpoint costs one 10 s timeout, not a full retry cycle."""
        import httpx
        vec = self._request([self._query_prefix + (text or " ")], max_attempts=1,
                            timeout=httpx.Timeout(10.0))
        return self._finish(vec, 1)[0]

    def _embed(self, texts: list[str], prefix: str) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim or 0), dtype=np.float32)   # (0, dim), not shape (0,)
        batches = [[prefix + (t or " ") for t in texts[i:i + self._batch]]
                   for i in range(0, len(texts), self._batch)]
        if len(batches) == 1:
            out = self._embed_batch(batches[0])
        else:
            out = self._embed_parallel(batches)
        return self._finish(out, len(texts))

    def _embed_parallel(self, batches: list[list[str]]) -> list[list[float]]:
        """Run the batch POSTs in parallel (httpx.Client is thread-safe) so cold corpus indexing
        isn't hundreds of serial round-trips. Results are collected by batch position, so row i
        matches text i (each batch is validated to return exactly len(batch) rows in input order).
        On the first failure the queued batches are cancelled and the error is raised at once;
        batches already running are abandoned to finish (or time out) in their threads."""
        import concurrent.futures as cf
        ex = cf.ThreadPoolExecutor(max_workers=min(8, len(batches)))
        try:
            futs = [ex.submit(self._embed_batch, b) for b in batches]
            done, _ = cf.wait(futs, return_when=cf.FIRST_EXCEPTION)
            failed = [f for f in futs if f in done and f.exception() is not None]
            if failed:
                ex.shutdown(wait=False, cancel_futures=True)
                raise failed[0].exception()
            return [v for f in futs for v in f.result()]
        finally:
            ex.shutdown(wait=False, cancel_futures=True)

    def _finish(self, out: list[list[float]], n: int) -> np.ndarray:
        try:
            arr = np.asarray(out, dtype=np.float32)
        except ValueError as e:                      # ragged across batches
            raise RuntimeError(f"AISCI_EMBED=api: endpoint returned vectors of differing lengths: {e}") from e
        if arr.ndim != 2 or arr.shape[0] != n:
            raise RuntimeError(f"AISCI_EMBED=api: endpoint returned {arr.shape[0] if arr.ndim else 0} "
                               f"vectors for {n} inputs (shape {arr.shape}); rows would not match texts.")
        if self._dim is not None and arr.shape[1] != self._dim:
            raise RuntimeError(f"AISCI_EMBED=api: endpoint returned {arr.shape[1]}-dim vectors after "
                               f"{self._dim}-dim ones — the model behind the endpoint changed.")
        arr = _normalize(arr)
        # A NaN/Inf from a misbehaving endpoint survives normalization (norm is NaN, v/NaN is NaN) and
        # then silently corrupts dense ranking (NaN scores have undefined argsort). Fail loud at the
        # untrusted boundary rather than serve a poisoned index.
        if arr.size and not np.isfinite(arr).all():
            raise RuntimeError("AISCI_EMBED=api: embedding endpoint returned non-finite vectors "
                               "(NaN/Inf) — the model/endpoint is misbehaving.")
        if self._dim is None and arr.shape[0]:
            self._dim = arr.shape[1]   # learn dim from the first real batch (avoids a separate probe)
        return arr

    def embed(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts, self._doc_prefix)

    def embed_query(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts, self._query_prefix)


def _parse_embeddings(body, n: int) -> list[list[float]]:
    """Validate an OpenAI-style embeddings body for `n` inputs -> n vectors in input order.

    Requires `data` to be a list of exactly n items. If every item has an int `index`, the
    indices must be exactly 0..n-1 and set the order; if none has one, server order is kept;
    a mix raises. Every embedding must be a non-empty list of numbers of one common length.
    Raises KeyError/TypeError/ValueError, which the caller turns into one RuntimeError."""
    data = body["data"]
    if not isinstance(data, list):
        raise TypeError(f"'data' is {type(data).__name__}, not a list")
    if len(data) != n:
        raise ValueError(f"{len(data)} vectors for {n} inputs")
    has_idx = [isinstance(d.get("index"), int) and not isinstance(d.get("index"), bool) for d in data]
    if all(has_idx):
        if sorted(d["index"] for d in data) != list(range(n)):
            raise ValueError(f"indices {[d['index'] for d in data][:10]} are not 0..{n - 1}")
        data = sorted(data, key=lambda d: d["index"])
    elif any(has_idx):
        raise ValueError("some items carry an 'index' and some do not")
    vecs = [d["embedding"] for d in data]
    for v in vecs:
        if not isinstance(v, list) or not v or not all(
                isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
            raise TypeError("an embedding is not a non-empty list of numbers")
    if len({len(v) for v in vecs}) > 1:
        raise ValueError(f"vectors of differing lengths {sorted({len(v) for v in vecs})}")
    return vecs


def build_embedder(s: Settings) -> Embedder:
    # s.embed_model and s.embed_model_api both read AISCI_EMBED_MODEL; they differ only in their
    # defaults (sentence -> the HF id allenai/specter2_base, api -> the Ollama tag nomic-embed-text).
    if s.embed == "sentence":
        return SentenceTransformerEmbedder(s.embed_model)
    if s.embed == "api":
        return OpenAICompatEmbedder(s.embed_base_url, s.embed_model_api, s.embed_api_key)
    return StubEmbedder(s.embed_dim)
