"""The library screen: GET /corpus/stats and GET /corpus/search, and the corpus helpers
(cached on the Copilot instance, computed on first use). `_corpus_stats` caches its `chunks`
for the life of the Copilot while /health reads store.size live, so the two can disagree
after a re-index.

`paper_lookup(cop)` is the identifier dict (lower-cased DOI, arXiv id with and without its
version suffix, cite key -> Paper) that /corpus/search uses for an exact identifier hit and
/hypothesize uses to give each supporting key a title and a link."""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException, Query

from ..knowledge.ingest import load_corpus
from ..models.gateway import _STOPWORDS

router = APIRouter()


def _corpus_papers(cop) -> list:
    # Copilot.index keeps the loaded papers; fall back to one load for a Copilot built without indexing.
    papers = getattr(cop, "papers", None)
    if not papers:
        papers = getattr(cop, "_corpus_papers", None)
    if not papers:
        papers = load_corpus(cop.settings.corpus_path)
        cop._corpus_papers = papers
    return papers


def _category_labels(corpus_path: Path) -> dict:
    """Collector-written titles (papers/categories.json) when present; else a humanised id."""
    path = Path(corpus_path).with_name("categories.json")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return {k: (v.get("title") if isinstance(v, dict) else v) for k, v in data.items()}
    except (OSError, ValueError, AttributeError):
        return {}


def _humanise(category_id: str) -> str:
    # "12_biology-genomics" -> "Biology genomics"
    body = category_id.split("_", 1)[1] if "_" in category_id else category_id
    return body.replace("-", " ").replace("_", " ").strip().capitalize()


def _corpus_stats(cop) -> dict:
    stats = getattr(cop, "_corpus_stats", None)
    if stats is not None:
        return stats
    papers = _corpus_papers(cop)
    cats: Counter = Counter()
    years: Counter = Counter()
    sources: Counter = Counter()
    with_abstract = recent = 0
    for p in papers:
        cats.update(p.categories)
        if p.year:
            years[p.year] += 1
            recent += p.year >= 2025
        with_abstract += bool(p.abstract.strip())
        sources[getattr(p, "source", "") or "unknown"] += 1
    labels = _category_labels(cop.settings.corpus_path)
    stats = {
        "papers": len(papers),
        "chunks": cop.store.size,
        "with_abstract": with_abstract,
        "recent_2025": recent,
        "categories": [{"id": c, "label": labels.get(c) or _humanise(c), "count": n}
                       for c, n in sorted(cats.items(), key=lambda kv: (-kv[1], kv[0]))],
        "years": [{"year": y, "count": n} for y, n in sorted(years.items())],
        "sources": [{"source": s, "count": n}
                    for s, n in sorted(sources.items(), key=lambda kv: (-kv[1], kv[0]))],
    }
    cop._corpus_stats = stats
    return stats


def titles_only(cop) -> bool | None:
    """True when no corpus paper has an abstract and the index holds no more passages than
    papers (the public copy of the corpus: every passage is a title); None when the corpus
    cannot be read."""
    try:
        stats = _corpus_stats(cop)
    except (AttributeError, OSError, ValueError, TypeError):
        return None
    return bool(stats["papers"]) and stats["with_abstract"] == 0 and stats["chunks"] <= stats["papers"]


_VERSION = re.compile(r"v\d+$")
_PDF = re.compile(r"\.pdf$", re.I)
# What a user pastes around an identifier: a doi.org / arxiv.org link or a 'doi:' / 'arXiv:' tag.
_ID_PREFIX = re.compile(
    r"^(?:https?://(?:dx\.)?doi\.org/|https?://(?:www\.)?arxiv\.org/(?:abs|pdf)/|doi:\s*|arxiv:\s*)",
    re.I)


def paper_lookup(cop) -> dict:
    """Lower-cased identifier -> Paper for every corpus paper: its DOI, its arXiv id (as stored
    and without a trailing vN) and its cite key. The first paper read wins an identifier two
    papers share. Built once per Copilot and rebuilt when the Copilot's paper list is replaced
    (a re-index)."""
    papers = _corpus_papers(cop)
    cached = getattr(cop, "_paper_lookup", None)
    if cached is not None and cached[0] is papers:
        return cached[1]
    out: dict = {}
    for p in papers:
        aid = (p.arxiv_id or "").strip().lower()
        for ident in (p.doi, aid, _VERSION.sub("", aid), p.cite_key):
            ident = (ident or "").strip().lower()
            if ident:
                out.setdefault(ident, p)
    cop._paper_lookup = (papers, out)
    return out


def find_paper(lookup: dict, text: str):
    """The paper `text` names by identifier (a DOI, an arXiv id with or without its version, a
    cite key, optionally behind a doi.org / arxiv.org abs or pdf link, with or without a trailing
    '.pdf', or a 'doi:' / 'arXiv:' tag), or None."""
    q = _ID_PREFIX.sub("", (text or "").strip()).strip()
    q = _PDF.sub("", q).rstrip(".").lower()
    if not q:
        return None
    return lookup.get(q) or lookup.get(_VERSION.sub("", q))


def paper_url(p) -> str:
    """The paper's stored url, else a doi.org or arxiv.org link built from its identifier, else ''."""
    if p.url:
        return p.url
    if p.doi:
        return "https://doi.org/" + p.doi.strip().lower()
    if p.arxiv_id:
        return "https://arxiv.org/abs/" + p.arxiv_id.strip()
    return ""


def _authors(p) -> str:
    names = [a for a in p.authors if a]
    return ", ".join(names[:3]) + (" et al." if len(names) > 3 else "")


def content_tokens(text: str) -> set:
    """The query words the no-match check looks for: lower-case alphanumeric runs of length >= 3,
    minus the stop-word set the stub relevance scorer uses (gateway._STOPWORDS)."""
    return {t for t in re.findall(r"[a-z0-9]+", (text or "").lower())
            if len(t) >= 3 and t not in _STOPWORDS}


@router.get("/corpus/stats")
def corpus_stats() -> dict:
    from .. import api
    return _corpus_stats(api._cop())


def _hit_row(p, *, snippet: str, score, relevance, labels: dict, matched: bool,
             exact: bool = False) -> dict:
    return {"title": p.title, "year": p.year, "venue": p.venue, "url": paper_url(p),
            "key": p.cite_key,
            "authors": _authors(p), "snippet": snippet[:400], "score": score,
            "categories": list(p.categories),
            "category_labels": [labels.get(c) or _humanise(c) for c in p.categories],
            "relevance": relevance, "matched": matched, "exact": exact}


def _keep(p, category: Optional[str], year_from: Optional[int], year_to: Optional[int]) -> bool:
    if category and category not in p.categories:
        return False
    if year_from is not None and (p.year is None or p.year < year_from):
        return False
    if year_to is not None and (p.year is None or p.year > year_to):
        return False
    return True


# Candidate-pool multipliers for a filtered search (see corpus_search).
FILTER_POOLS = (1, 8, 64, 512)


@router.get("/corpus/search")
def corpus_search(q: str = Query(min_length=1), k: int = Query(default=10, ge=1, le=30),
                  category: Optional[str] = Query(default=None, min_length=1, max_length=200),
                  year_from: Optional[int] = Query(default=None, ge=0, le=9999),
                  year_to: Optional[int] = Query(default=None, ge=0, le=9999)) -> dict:
    # A browse screen: fused (and reranked, when configured) order with no LLM relevance scoring
    # or summaries, so `relevance` is null. k is capped at 30 because the candidate pool holds
    # about 2 * k_first (30) passages before dedup to papers.
    #
    # - A query that names a corpus paper by identifier (see `find_paper`) puts that paper first
    #   with `exact: true` (score null); the filters do not hide it.
    # - `matched` per hit: one of the query's content words (`content_tokens`) occurs in the
    #   paper's title or the hit's passage (a substring test). `no_match` is true when the query has
    #   content words, there is no exact hit and no retrieved paper matched, judged over the hits
    #   BEFORE the filters are applied: a filter that empties or shortens the list does not make
    #   the query a no-match. When `no_match` is true the hits are only the nearest papers by
    #   embedding.
    # - `category` (a category id) and `year_from` / `year_to` (inclusive) filter the hits. With a
    #   filter set the candidate pool is widened (FILTER_POOLS: 3k, then 8x, 64x and 512x that,
    #   at most the index size; only the first two steps when a reranker is configured, since it
    #   scores every candidate) until k papers pass the filter or the pool is exhausted, so a
    #   broad query in a small category still finds that category's matching papers; the list is
    #   cut to k, and fewer than k come back only when the widest pool holds fewer.
    #   `filter_exhausted` is true when the filter left fewer than k papers from the widest pool.
    #   An unknown category id or year_from > year_to is a 422, not an empty result.
    # - `url` is `paper_url`: the stored url, else a doi.org / arxiv.org link (as /hypothesize).
    from .. import api
    cop = api._cop()
    if year_from is not None and year_to is not None and year_from > year_to:
        raise HTTPException(422, f"year_from ({year_from}) is after year_to ({year_to})")
    # category id -> label, from the cached corpus stats (collector titles, else humanised ids)
    labels = {c["id"]: c["label"] for c in _corpus_stats(cop)["categories"]}
    if category and category not in labels:
        raise HTTPException(422, f"unknown category {category!r}: not a category of this corpus")
    tokens = content_tokens(q)

    def _matches(h) -> bool:
        text = f"{h.paper.title}\n{h.chunk.text}".lower()
        return any(t in text for t in tokens)

    filtered = bool(category) or year_from is not None or year_to is not None
    exhausted = False
    if filtered:
        size = max(1, int(getattr(cop.store, "size", 0) or 0))
        hits, kept = [], []
        # a configured cross-encoder scores every candidate, so its pool stops at the second step
        reranker = getattr(getattr(cop, "retriever", None), "reranker", None)
        pools = FILTER_POOLS if getattr(reranker, "name", "none") in (None, "none") else FILTER_POOLS[:2]
        for factor in pools:
            pool = min(size, max(30, 3 * k) * factor)
            hits = cop.retriever.retrieve(q, k_final=pool, k_first=pool, rcs=False)
            kept = [h for h in hits if _keep(h.paper, category, year_from, year_to)]
            if len(kept) >= k or pool >= size:
                break
        exhausted = len(kept) < k
        # the lexical no-match check runs over the unfiltered hits (see above), the top k_first
        any_retrieved_match = any(_matches(h) for h in hits[:max(30, 3 * k)])
        hits = kept
    else:
        hits = cop.retriever.retrieve(q, k_final=k, rcs=False)
        any_retrieved_match = any(_matches(h) for h in hits)
    exact = find_paper(paper_lookup(cop), q)
    rows = []
    if exact is not None:
        rows.append(_hit_row(exact, snippet=exact.abstract or exact.title, score=None,
                             relevance=None, labels=labels, matched=True, exact=True))
        hits = [h for h in hits if h.paper.cite_key != exact.cite_key]
    for h in hits[: k - len(rows)]:
        rows.append(_hit_row(h.paper, snippet=h.chunk.text, score=h.score, relevance=h.relevance,
                             labels=labels, matched=_matches(h)))
    no_match = bool(tokens) and exact is None and not any_retrieved_match
    return {"query": q, "no_match": no_match, "filter_exhausted": exhausted, "hits": rows}
