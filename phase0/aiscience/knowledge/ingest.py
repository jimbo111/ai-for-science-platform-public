"""Ingestion: corpus JSON -> Paper objects -> Chunks.

The corpus path (`papers/papers.json` by default) normally stands for its numbered shards
`papers-0001.json`, `papers-0002.json`, ... beside it (the collector shards the corpus because GitHub
refuses files over 100 MB); a single file at that path is used as is. `count_corpus` counts the
papers `load_corpus` would return without building them. `build_chunks` makes the title + abstract
chunks. Paper bodies are not parsed here: with AISCI_FULLTEXT=1, Copilot.index appends body chunks
from `fulltext.py` (arXiv PDFs parsed with pypdf) after `build_chunks`.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import warnings
from collections import Counter
from pathlib import Path
from typing import Iterator

from ..types import Chunk, Paper
from .chunking import chunk_text

log = logging.getLogger(__name__)

_WRAPPER_KEYS = ("papers", "records", "data", "results")


def _s(v) -> str:
    """Coerce a possibly-mistyped record field to a stripped string. A non-str (a list/number from a
    malformed scraper row) -> "" so one bad row is skipped/coerced, never `.strip()`-aborts the load."""
    return v.strip() if isinstance(v, str) else ""


def _strs(v) -> tuple[str, ...]:
    """The non-empty string entries of a list/tuple field (stripped). A scalar string must NOT
    explode into characters, and a dict/list entry would make the Paper unhashable."""
    if not isinstance(v, (list, tuple)):
        return ()
    return tuple(x.strip() for x in v if isinstance(x, str) and x.strip())


def _year(v) -> int | None:
    """A publication year: int as is, an integral float as int, a numeric string via int();
    bool, non-integral floats and unparseable strings give None (one bad row never aborts the load)."""
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, float):
        return int(v) if v.is_integer() else None
    if isinstance(v, str):
        try:
            return int(v.strip())
        except ValueError:
            return None
    return None


def _paper_id(rec: dict) -> str:
    """Stable id: arXiv id first (any trailing version suffix vN stripped), then the DOI (lower-cased:
    DOIs are case-insensitive), then a hash of the normalised title."""
    aid = re.sub(r"v\d+$", "", _s(rec.get("arxiv_id")))
    doi = _s(rec.get("doi")).lower()
    if aid:
        return f"arxiv:{aid}"
    if doi:
        return f"doi:{doi}"
    title = re.sub(r"\s+", " ", _s(rec.get("title")).lower())
    return "ttl:" + hashlib.sha1(title.encode("utf-8")).hexdigest()[:16]


def _shards(path: Path) -> list[tuple[int, Path]]:
    """Numbered shards beside `path` (`<stem>-NNNN<suffix>`, four or more digits), sorted by number.
    Copies and backups such as `papers-0002 (copy).json` or `papers-2026-backup.json` do not match."""
    if not path.parent.is_dir():
        return []
    pat = re.compile(rf"{re.escape(path.stem)}-(\d{{4,}}){re.escape(path.suffix)}")
    found = []
    for f in path.parent.iterdir():
        m = pat.fullmatch(f.name)
        if m and f.is_file():
            found.append((int(m.group(1)), f))
    return sorted(found)


def corpus_files(path: str | Path) -> list[Path]:
    """The file(s) a corpus path stands for. A directory stands for `papers.json` inside it. The
    file itself is used when it exists (with a warning when numbered shards sit beside it, since
    they are then ignored); otherwise its numbered shards `<stem>-0001<suffix>`, ... in number
    order, which must be exactly 1..N (a missing shard raises ValueError rather than loading a
    silently smaller corpus)."""
    path = Path(path)
    if path.is_dir():
        path = path / "papers.json"
    shards = _shards(path)
    if path.is_file():
        if shards:
            warnings.warn(f"corpus: using {path} and ignoring {len(shards)} numbered shard(s) "
                          f"beside it; remove one or the other", stacklevel=2)
        return [path]
    nums = [n for n, _ in shards]
    if nums and nums != list(range(1, len(nums) + 1)):
        missing = sorted(set(range(1, max(nums) + 1)) - set(nums))
        detail = (f"shard {missing[0]:04d} is missing" if missing
                  else f"shard numbers {nums} are not 1..{len(nums)}")
        raise ValueError(f"corpus shards beside {path} are not numbered 1..N: {detail}")
    return [f for _, f in shards]


_FORMAT_HINT = ('AISCI_CORPUS must be a JSON array of {"title", "abstract", …} records '
                '(see README, "Use your own papers").')


def _not_json(f: Path, detail: str) -> ValueError:
    """The error for a corpus file that cannot be parsed as JSON: what the file is, then what a
    corpus file must be. A .csv gets its own first sentence (CSV is not read)."""
    if f.suffix.lower() == ".csv":
        first = f"corpus file {f} is a CSV file; CSV corpora are not supported, convert it to JSON."
    else:
        first = f"corpus file {f} is not JSON ({detail})."
    return ValueError(f"{first} {_FORMAT_HINT}")


def _read_records(f: Path) -> list:
    """The records of one corpus file: a JSON array, or a {'papers'|'records'|'data'|'results': [...]}
    wrapper (UTF-8, with or without a BOM). A file that is not JSON (a .csv gets its own message) or
    not UTF-8 raises ValueError naming the file and saying what a corpus file must be; any other
    shape raises ValueError naming the file; a read failure raises OSError naming the file."""
    try:
        # read_bytes + decode is about 3x faster than read_text on the corpus shards; read_text's
        # universal newlines are applied by hand only when there is a '\r', so the text (and the
        # position in any JSON error) is exactly what read_text gave
        text = f.read_bytes().decode("utf-8-sig")               # -sig: a leading BOM is allowed
        if "\r" in text:
            text = text.replace("\r\n", "\n").replace("\r", "\n")
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise _not_json(f, str(e)) from None
    except UnicodeDecodeError as e:
        raise _not_json(f, f"not valid UTF-8: {e}") from None
    except OSError as e:
        raise OSError(f"corpus file {f} could not be read ({e})") from e
    if isinstance(data, dict):
        for key in _WRAPPER_KEYS:
            if isinstance(data.get(key), list):
                return data[key]
    if not isinstance(data, list):
        raise ValueError(
            f"corpus file {f} must be a JSON array of paper objects (or a {{'papers': [...]}} "
            f"wrapper); got {type(data).__name__}")
    return data


def _files_or_raise(path: Path) -> list[Path]:
    """corpus_files(path), or FileNotFoundError saying what was looked for when it is empty."""
    files = corpus_files(path)
    if not files:
        if path.is_dir():
            raise FileNotFoundError(
                f"no corpus in directory {path}: neither {path / 'papers.json'} nor papers-NNNN.json "
                f"shards inside it")
        raise FileNotFoundError(f"no corpus at {path} (and no {path.stem}-NNNN{path.suffix} shards beside it)")
    return files


def _accepted(path: Path, files: list[Path]) -> Iterator[tuple[str, str, dict]]:
    """(id, title, record) for each record of `files` that becomes a Paper, file by file in order.
    Rows that are not objects, have no title, or repeat an earlier id are skipped and counted; once
    the files are exhausted the counts are logged once, naming `path`."""
    seen: set[str] = set()
    skipped: Counter[str] = Counter()
    for f in files:
        for rec in _read_records(f):
            if not isinstance(rec, dict):      # skip a null / scalar / garbage row, don't abort the load
                skipped["not an object"] += 1
                continue
            title = _s(rec.get("title"))
            if not title:
                skipped["no title"] += 1
                continue
            pid = _paper_id(rec)
            # The collector dedups DOI-first while these ids are arXiv-first, and its merge() can
            # leave two stored records with the same arxiv_id; the first one read wins here.
            if pid in seen:
                skipped["duplicate id"] += 1
                continue
            seen.add(pid)
            yield pid, title, rec
    if skipped:
        log.warning("corpus %s: loaded %d papers, skipped %s", path, len(seen),
                    ", ".join(f"{n} {why}" for why, n in sorted(skipped.items())))


def load_corpus(path: str | Path) -> list[Paper]:
    """Read the corpus at `path` (see corpus_files) into Papers, file by file in shard order.
    Rows that are not objects, have no title, or repeat an earlier id are skipped and counted;
    the counts are logged once."""
    path = Path(path)
    papers: list[Paper] = []
    for pid, title, rec in _accepted(path, _files_or_raise(path)):
        cit = rec.get("citations")
        papers.append(Paper(
            id=pid,
            title=title,
            abstract=_s(rec.get("abstract")),
            year=_year(rec.get("year")),
            venue=_s(rec.get("venue")),
            authors=_strs(rec.get("authors"))[:12],
            doi=_s(rec.get("doi")),
            arxiv_id=_s(rec.get("arxiv_id")),
            url=_s(rec.get("url")),
            citations=cit if isinstance(cit, int) and not isinstance(cit, bool) else None,
            categories=_strs(rec.get("categories")),
            source=_s(rec.get("source")),
        ))
    return papers


def count_corpus(path: str | Path) -> tuple[int, list[Path]]:
    """(len(load_corpus(path)), corpus_files(path)) without building the Papers: the same records are
    accepted and skipped, the same errors raised and the same skipped-record warning logged."""
    path = Path(path)
    files = _files_or_raise(path)
    return sum(1 for _ in _accepted(path, files)), files


def build_chunks(papers: list[Paper]) -> list[Chunk]:
    chunks: list[Chunk] = []
    for p in papers:
        # Title is its own chunk (high-signal); abstract is chunked.
        chunks.append(Chunk(id=f"{p.id}::t", paper_id=p.id, text=p.title, section="title", ordinal=0))
        for i, piece in enumerate(chunk_text(p.abstract), start=1):
            chunks.append(Chunk(id=f"{p.id}::{i}", paper_id=p.id, text=piece,
                                section="abstract", ordinal=i))
    return chunks
