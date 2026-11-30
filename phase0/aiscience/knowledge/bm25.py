"""The sparse keyword index (Okapi BM25) shared by both vector stores.

InMemoryVectorStore and QdrantVectorStore each hold one BM25Index and delegate sparse_search and
query_idf_coverage to it, so the two stores rank keyword hits identically. Both get it from
store.load_or_build_bm25, which loads it from (or builds and saves it to) one file in data_dir,
bm25-<TOKENIZER_VERSION>-<content hash>.npz, so either store's warm start skips the build.

Scoring: Okapi BM25 with k1, b and the Lucene-style idf log(1 + (n - df + 0.5) / (df + 0.5)).
A document of length 0 is scored as length 1. Each query term counts once, and terms are summed
in the order they first appear in the query, so a score is the same in every process (iterating a
set would make the summation order, and so the last bit, depend on PYTHONHASHSEED).

Ordering: (-score, row). Exactly equal scores break by ascending row; scores are not rounded.

Layout: postings are flat arrays, not one array pair per term. Term ids are assigned in order of
first appearance in the corpus; the postings of term t are rows[offsets[t]:offsets[t + 1]] (int32,
ascending) with term frequencies tf[...] (float64). save() and load() write and read these arrays
(the vocabulary as one newline-joined UTF-8 byte array, tf as int32) with an uncompressed np.savez
and np.load(allow_pickle=False), so a store can skip the build on a warm restart. On the full corpus
(191,492 chunks, 138,047 terms, 12.1M postings) the build takes 9 to 10 s on 4 CPU cores, the file
is about 101 MB and loading it takes 0.1 to 0.5 s; compressing would cut the file to about 26 MB but
add about 5 s to each write and about 0.25 s to each load.
"""
from __future__ import annotations

import math
import os
import re
import threading
from array import array
from collections import Counter
from pathlib import Path

import numpy as np

_TOK = re.compile(r"[a-z0-9]+")

# Bump whenever tokenize() or the stored layout changes: it is part of the persisted file's name
# and is checked on load, so an index built by another tokenizer is never reused.
TOKENIZER_VERSION = "1"


def tokenize(s: str) -> list[str]:
    """Lower-cased runs of [a-z0-9]; everything else (punctuation, non-ASCII letters) separates."""
    return _TOK.findall((s or "").lower())


def _idf(n: int, df: int) -> float:
    return math.log(1 + (n - df + 0.5) / (df + 0.5))


class BM25Index:
    """An immutable BM25 index over n texts (rows 0..n-1). Build with BM25Index.build(texts)."""

    def __init__(self, vocab: dict[str, int], offsets: np.ndarray, rows: np.ndarray,
                 tf: np.ndarray, doc_len: np.ndarray):
        self._vocab = vocab                                  # term -> term id
        self._offsets = offsets                              # int64, len(vocab) + 1
        self._rows = rows                                    # int32 postings, ascending within a term
        self._tf = tf                                        # float64, parallel to _rows
        self._doc_len = doc_len                              # float64 token count per row
        self.n = int(doc_len.size)
        self._avg_len = float(doc_len.mean()) if self.n else 0.0
        self._dl = np.where(doc_len > 0, doc_len, 1.0)       # length 0 is scored as length 1

    @classmethod
    def empty(cls) -> "BM25Index":
        return cls({}, np.zeros(1, dtype=np.int64), np.zeros(0, dtype=np.int32),
                   np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64))

    @classmethod
    def build(cls, texts: list[str]) -> "BM25Index":
        n = len(texts)
        vocab: dict[str, int] = {}
        tids = array("i")                                    # term id per posting, in row order
        tfs = array("i")                                     # term frequency per posting
        n_terms = np.empty(n, dtype=np.int64)                # distinct terms per row
        doc_len = np.empty(n, dtype=np.float64)
        for row, text in enumerate(texts):
            counts = Counter(tokenize(text))
            n_terms[row] = len(counts)
            doc_len[row] = sum(counts.values())
            tids.extend([vocab.setdefault(t, len(vocab)) for t in counts])
            tfs.extend(counts.values())
        tid = np.frombuffer(tids, dtype=np.intc) if tids else np.zeros(0, dtype=np.intc)
        tf = np.frombuffer(tfs, dtype=np.intc) if tfs else np.zeros(0, dtype=np.intc)
        rows = np.repeat(np.arange(n, dtype=np.int32), n_terms)
        order = np.argsort(tid, kind="stable")               # group by term, rows stay ascending
        df = np.bincount(tid, minlength=len(vocab))
        offsets = np.zeros(len(vocab) + 1, dtype=np.int64)
        np.cumsum(df, out=offsets[1:])
        return cls(vocab, offsets, rows[order], tf[order].astype(np.float64), doc_len)

    # ---- queries ----
    def df(self, term: str) -> int:
        """Number of rows containing `term` (0 if it is not in the corpus)."""
        t = self._vocab.get(term)
        return 0 if t is None else int(self._offsets[t + 1] - self._offsets[t])

    def search(self, query: str, k: int, k1: float = 1.5, b: float = 0.75) -> list[tuple[int, float]]:
        """Top-k rows by BM25 score -> [(row, score)], best first. Only rows sharing a term with the
        query are ranked; [] for k <= 0, an empty corpus, or a query with no corpus term."""
        n = self.n
        if n == 0 or k <= 0:
            return []
        # Each query term scatter-adds its whole posting list into a dense score vector in one numpy
        # expression (rows are unique within a term, so `+=` is a safe scatter).
        avg = self._avg_len or 1.0
        scores = np.zeros(n, dtype=np.float64)
        touched = False
        for term in dict.fromkeys(tokenize(query)):          # unique, in first-appearance order
            t = self._vocab.get(term)
            if t is None:                                    # term not in corpus (df == 0)
                continue
            lo, hi = int(self._offsets[t]), int(self._offsets[t + 1])
            rows = self._rows[lo:hi]
            tf = self._tf[lo:hi]
            denom = tf + k1 * (1 - b + b * self._dl[rows] / avg)
            scores[rows] += _idf(n, hi - lo) * (tf * (k1 + 1)) / denom
            touched = True
        if not touched:
            return []
        nz = np.nonzero(scores)[0]                           # every term contribution is > 0
        if nz.size == 0:
            return []
        sub = scores[nz]
        kk = min(k, nz.size)
        # Tie-safe top-k ordered by (-score, row). Only kk of the scored rows are kept, so partition
        # to the kk-th largest score, gather EVERY row at or above it (more than kk under ties), and
        # lexsort only those: the result equals a full lexsort of the scored rows.
        if kk >= nz.size:
            order = nz[np.lexsort((nz, -sub))][:kk]
        else:
            part = np.argpartition(sub, nz.size - kk)
            cutoff = sub[part[nz.size - kk]]
            cand = nz[sub >= cutoff]
            order = cand[np.lexsort((cand, -scores[cand]))][:kk]
        return [(int(r), float(scores[r])) for r in order]

    def idf_coverage(self, query: str, text: str) -> float:
        """IDF-weighted query-term coverage of `text`: (sum of the BM25 idf of the query terms present
        in `text`) / (sum of the idf of all query terms). A term absent from the corpus has df 0 and
        so the largest idf. 0.0 for an empty corpus or a query with no token."""
        n = self.n
        if n == 0:
            return 0.0
        qterms = dict.fromkeys(tokenize(query))
        if not qterms:
            return 0.0
        ttoks = set(tokenize(text))
        total = covered = 0.0
        for term in qterms:
            idf = _idf(n, self.df(term))
            total += idf
            if term in ttoks:
                covered += idf
        return covered / total if total else 0.0

    # ---- persistence ----
    def save(self, path: Path) -> None:
        """Write the index to `path` atomically (a temp file unique per process and thread, then
        os.replace), so `path` only ever holds a complete file. Raises on failure; the temp file is
        removed."""
        path = Path(path)
        tmp = path.parent / (path.name + f".{os.getpid()}.{threading.get_ident()}.tmp")
        vocab = "\n".join(self._vocab).encode("utf-8")      # dict order == term id order
        try:
            with open(tmp, "wb") as f:                       # file object: np.savez adds no suffix
                np.savez(f, version=np.frombuffer(TOKENIZER_VERSION.encode("ascii"), dtype=np.uint8),
                         vocab=np.frombuffer(vocab, dtype=np.uint8), offsets=self._offsets,
                         rows=self._rows, tf=self._tf.astype(np.int32), doc_len=self._doc_len)
            os.replace(tmp, path)
        except BaseException:
            try:
                tmp.unlink()
            except OSError:
                pass
            raise

    @classmethod
    def load(cls, path: Path, n: int) -> "BM25Index | None":
        """The index saved at `path` if it is a complete, consistent index of `n` rows written by this
        tokenizer version; None for a missing, corrupt, foreign or wrong-length file."""
        try:
            with np.load(path, allow_pickle=False) as z:
                version = bytes(z["version"]).decode("ascii")
                vocab_b = bytes(z["vocab"])
                offsets, rows, tf, doc_len = z["offsets"], z["rows"], z["tf"], z["doc_len"]
        except Exception:                                    # noqa: BLE001 - unreadable -> a miss
            return None
        if version != TOKENIZER_VERSION or doc_len.shape != (n,):
            return None
        try:
            terms = vocab_b.decode("utf-8").split("\n") if vocab_b else []
        except UnicodeDecodeError:                           # foreign or hand-edited file -> a miss
            return None
        if not (offsets.dtype == np.int64 and rows.dtype == np.int32 and tf.dtype == np.int32
                and doc_len.dtype == np.float64 and offsets.ndim == rows.ndim == tf.ndim == 1
                and offsets.shape == (len(terms) + 1,) and rows.shape == tf.shape
                and offsets[0] == 0 and offsets[-1] == rows.size
                and bool(np.all(np.diff(offsets) > 0))
                and (rows.size == 0 or (int(rows.min()) >= 0 and int(rows.max()) < n))
                and (tf.size == 0 or int(tf.min()) >= 1) and bool(np.isfinite(doc_len).all())):
            return None
        vocab = {t: i for i, t in enumerate(terms)}
        if len(vocab) != len(terms):                         # a repeated term: not our file
            return None
        return cls(vocab, offsets, rows, tf.astype(np.float64), doc_len)
