"""Full-text ingestion — the *depth* lever (architecture 11: abstracts-only is a
real limitation). Phase 0 indexes title+abstract by default; with AISCI_FULLTEXT=1,
Copilot.index calls `build_fulltext_chunks` inline after `build_chunks` and appends
paper BODY chunks (arXiv PDF -> pypdf text -> chunk_text).

This is the lightweight path: pypdf (the optional `phase0[fulltext]` extra), no layout or
section awareness. Guard rails, because arXiv locks out addresses that fetch too fast:
  * pypdf is checked before any download (FulltextUnavailable otherwise, never swallowed);
  * `limit` counts papers ATTEMPTED (cache hits, successes and failures alike);
    Copilot.index passes AISCI_FULLTEXT_LIMIT (default 50; 0 = all, about 94 hours at 8 s);
  * network requests are paced at least `sleep` seconds apart (AISCI_FULLTEXT_SLEEP, default 8);
    cache hits never wait;
  * the run stops after MAX_CONSECUTIVE_FAILURES fetch/parse failures in a row;
  * only well-formed arXiv ids are fetched, and a body over MAX_PDF_BYTES is rejected.
Extracted text is cached per paper under <data dir>/pdfcache.
"""
from __future__ import annotations

import io
import logging
import math
import os
import re
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

from ..types import Chunk, Paper
from .chunking import chunk_text

log = logging.getLogger(__name__)

DEFAULT_SLEEP = 8.0                    # seconds between arXiv PDF requests (AISCI_FULLTEXT_SLEEP)
MAX_CONSECUTIVE_FAILURES = 5
MAX_PDF_BYTES = 100 * 1024 * 1024      # read at most this much of one PDF

# arXiv identifiers: new style 2101.00001(v2) and old style hep-th/9901001(v2), math.GT/0309136
_NEW_ID = re.compile(r"\d{4}\.\d{4,5}(?:v\d+)?")
_OLD_ID = re.compile(r"[a-z]+(?:-[a-z]+)*(?:\.[A-Z]{2})?/\d{7}(?:v\d+)?")

_pace_lock = threading.Lock()
_last_request: float | None = None     # time.monotonic() of the last network request in this process


class FulltextUnavailable(RuntimeError):
    """Full-text ingestion cannot run here (pypdf is not installed)."""


class InvalidArxivId(ValueError):
    """The id is not a well-formed arXiv identifier, so nothing is requested for it."""


def valid_arxiv_id(arxiv_id: str) -> bool:
    return bool(_NEW_ID.fullmatch(arxiv_id) or _OLD_ID.fullmatch(arxiv_id))


def _cache_dir() -> Path:
    # honor AISCI_DATA_DIR like the runlog + embedding cache do: the PDF
    # cache must not be stranded CWD-relative when the data dir is relocated.
    return Path(os.environ.get("AISCI_DATA_DIR", ".aiscience")) / "pdfcache"


def _cache_file(cdir: Path, arxiv_id: str) -> Path:
    return cdir / f"{arxiv_id.replace('/', '_')}.txt"


def _resolve_sleep(sleep: float | None) -> float:
    """`sleep` as given, or AISCI_FULLTEXT_SLEEP (default 8) when None. A negative or non-finite
    value raises ValueError (nan would otherwise disable pacing: every `wait > 0` test is False)."""
    if sleep is None:
        from ..config import _env_float
        sleep = _env_float("AISCI_FULLTEXT_SLEEP", DEFAULT_SLEEP)
    if not math.isfinite(sleep) or sleep < 0:
        raise ValueError(f"full-text sleep must be a finite number >= 0 seconds, got {sleep}")
    return float(sleep)


def _pace(sleep: float) -> None:
    """Wait until at least `sleep` seconds have passed since the previous network request."""
    global _last_request
    with _pace_lock:
        if _last_request is not None:
            wait = sleep - (time.monotonic() - _last_request)
            if wait > 0:
                time.sleep(wait)
        _last_request = time.monotonic()


def fetch_pdf_text(arxiv_id: str, *, timeout: int = 60, cache_dir: str | Path | None = None,
                   sleep: float | None = None, max_bytes: int = MAX_PDF_BYTES) -> str:
    """Text of an arXiv paper's PDF, from the cache or downloaded and parsed with pypdf.

    Raises InvalidArxivId for a malformed id (no request is made), FulltextUnavailable when the
    text is not cached and pypdf is missing (checked before downloading), and ValueError when the
    PDF is larger than `max_bytes`. Network requests are paced `sleep` seconds apart (None reads
    AISCI_FULLTEXT_SLEEP). Only a non-empty extraction is cached."""
    if not valid_arxiv_id(arxiv_id):
        raise InvalidArxivId(f"not an arXiv identifier: {arxiv_id!r}")
    cdir = Path(cache_dir) if cache_dir is not None else _cache_dir()
    cache = _cache_file(cdir, arxiv_id)
    if cache.exists():
        return cache.read_text(encoding="utf-8")
    try:
        import pypdf
    except ImportError:
        raise FulltextUnavailable(
            "AISCI_FULLTEXT=1 needs pypdf: pip install 'phase0[fulltext]' "
            "(or pip install -e '.[fulltext]' in phase0/)") from None
    _pace(_resolve_sleep(sleep))
    url = f"https://arxiv.org/pdf/{arxiv_id}"
    req = urllib.request.Request(url, headers={"User-Agent": "aiscience-fulltext/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError(f"PDF for {arxiv_id} is larger than {max_bytes} bytes; not parsed")
    reader = pypdf.PdfReader(io.BytesIO(data))
    text = "\n".join((page.extract_text() or "") for page in reader.pages)
    # Only cache a NON-EMPTY extraction: a scanned/image-only PDF extracts to "" per page, so `text`
    # is whitespace-only; caching that poisons every future call permanently (the paper yields zero
    # chunks forever, with no invalidation path). Write through a uniquely named temp file then
    # os.replace, so concurrent or interrupted ingests never share or leave a torn cache file.
    if text.strip():
        cdir.mkdir(parents=True, exist_ok=True)
        tmp: Path | None = None
        try:
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=cdir, prefix=cache.name + ".",
                                             suffix=".tmp", delete=False) as fh:
                tmp = Path(fh.name)
                fh.write(text)
            os.replace(tmp, cache)
        except BaseException:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
            raise
    return text


def build_fulltext_chunks(papers: list[Paper], *, limit: int | None = None, max_chars: int = 1500,
                          cache_dir: str | Path | None = None, sleep: float | None = None,
                          stats: dict | None = None,
                          max_failures: int = MAX_CONSECUTIVE_FAILURES) -> list[Chunk]:
    """Fetch + chunk the bodies of papers that have an arXiv id, in corpus order.

    `limit` caps the papers ATTEMPTED (cache hits, successes and failures; None = all). Papers
    without an arXiv id or with a malformed one are skipped without counting. A fetch or parse
    failure is skipped, but `max_failures` in a row stop the run with one warning. A missing pypdf
    (FulltextUnavailable) propagates. When `stats` is given it is filled with the counts:
    fetched, cached, failed, invalid, not_attempted, and stopped ("", "limit" or "failures")."""
    cdir = Path(cache_dir) if cache_dir is not None else _cache_dir()
    sleep = _resolve_sleep(sleep)
    todo = [p for p in papers if p.arxiv_id]
    counts = {"fetched": 0, "cached": 0, "failed": 0, "invalid": 0, "not_attempted": 0}
    stopped = ""
    chunks: list[Chunk] = []
    attempts = consecutive = 0
    for idx, p in enumerate(todo):
        if limit is not None and attempts >= limit:
            stopped, counts["not_attempted"] = "limit", len(todo) - idx
            break
        cached = valid_arxiv_id(p.arxiv_id) and _cache_file(cdir, p.arxiv_id).exists()
        try:
            text = fetch_pdf_text(p.arxiv_id, cache_dir=cdir, sleep=sleep)
        except FulltextUnavailable:
            raise
        except InvalidArxivId:
            counts["invalid"] += 1
            continue
        except Exception as e:                 # network, HTTP, size or parse failure: skip this paper
            attempts += 1
            consecutive += 1
            counts["failed"] += 1
            log.debug("full text for %s failed: %s", p.arxiv_id, e)
            if consecutive >= max_failures:
                stopped, counts["not_attempted"] = "failures", len(todo) - idx - 1
                break
            continue
        attempts += 1
        consecutive = 0
        counts["cached" if cached else "fetched"] += 1
        for i, piece in enumerate(chunk_text(text, max_chars=max_chars), start=1):
            # ordinal 1000+i sorts body chunks AFTER this paper's title(0)/abstract(1..N)
            # chunks, so provenance order stays stable when body+abstract are indexed together.
            chunks.append(Chunk(id=f"{p.id}::ft{i}", paper_id=p.id, text=piece,
                                section="fulltext", ordinal=1000 + i))
    summary = ", ".join(f"{n} {k.replace('_', ' ')}" for k, n in counts.items())
    if stopped == "failures":
        log.warning("full text: stopped after %d consecutive failures (%s)", consecutive, summary)
    elif counts["failed"]:
        log.warning("full text: some fetches failed (%s)", summary)
    if stats is not None:
        stats.update(counts, stopped=stopped)
    return chunks
