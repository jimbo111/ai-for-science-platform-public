"""GET /corpus/search: a real no-match state, exact identifier lookup, authors, category
labels and the category / year filters, on the real API over the `real_api` corpus."""
from __future__ import annotations

import json

import pytest

from conftest import API_CORPUS


def _search(client, **params):
    r = client.get("/corpus/search", params=params)
    assert r.status_code == 200, r.text
    return r.json()


def _with_authors(client):
    """Rewrite the fixture corpus (before the first request builds the Copilot) with authors."""
    recs = [dict(r) for r in API_CORPUS]
    recs[0]["authors"] = ["Ada Lovelace", "Alan Turing", "Grace Hopper", "Edsger Dijkstra"]
    recs[2]["authors"] = ["Rosalind Franklin"]
    client.corpus.write_text(json.dumps(recs), encoding="utf-8")


def test_nonsense_query_is_no_match(real_api):
    body = _search(real_api, q="xqzzv flurbonic")
    assert body["no_match"] is True
    assert body["hits"] and not any(h["matched"] for h in body["hits"])
    assert not any(h["exact"] for h in body["hits"])


def test_query_sharing_a_title_word_matches(real_api):
    body = _search(real_api, q="catalyst")
    assert body["no_match"] is False
    top = body["hits"][0]
    assert "catalyst" in top["title"].lower() and top["matched"] is True


def test_stopword_only_query_is_not_flagged(real_api):
    # no content words: nothing to check, so the nearest papers are not called a no-match
    assert _search(real_api, q="what are the")["no_match"] is False


@pytest.mark.parametrize("q", ["10.1/rag", "10.1/RAG", "doi:10.1/rag", "https://doi.org/10.1/rag",
                               "2001.00001", "2001.00001v3", "arXiv:2001.00001",
                               "https://arxiv.org/abs/2001.00001v2",
                               "https://arxiv.org/pdf/2001.00001v2.pdf",
                               "https://arxiv.org/pdf/2001.00001.PDF"])
def test_identifier_query_returns_that_paper_first_as_exact(real_api, q):
    body = _search(real_api, q=q)
    first = body["hits"][0]
    assert first["exact"] is True and first["score"] is None and first["relevance"] is None
    assert first["key"] in {"10.1/rag", "2001.00001"}
    assert ("10.1" in q.lower()) == (first["key"] == "10.1/rag")
    assert body["no_match"] is False
    assert [h["key"] for h in body["hits"]].count(first["key"]) == 1      # not listed twice
    assert not any(h["exact"] for h in body["hits"][1:])


def test_exact_doi_hit_carries_the_fallback_link(real_api):
    # the fixture's DOI paper stores no url: the hit gets the same doi.org link /hypothesize gives
    first = _search(real_api, q="10.1/rag")["hits"][0]
    assert first["exact"] is True and first["key"] == "10.1/rag"
    assert first["url"] == "https://doi.org/10.1/rag"
    body = _search(real_api, q="retrieval augmented generation", k=5)
    hits = {h["key"]: h for h in body["hits"]}
    assert hits["10.1/rag"]["exact"] is False
    assert hits["10.1/rag"]["url"] == "https://doi.org/10.1/rag"
    assert hits["2001.00001"]["url"] == "https://arxiv.org/abs/2001.00001"   # stored url kept


def test_hits_carry_authors_and_category_labels(real_api):
    _with_authors(real_api)
    hits = {h["key"]: h for h in _search(real_api, q="catalyst yield retrieval", k=5)["hits"]}
    assert hits["2001.00001"]["authors"] == "Ada Lovelace, Alan Turing, Grace Hopper et al."
    assert hits["10.1/rag"]["authors"] == "Rosalind Franklin"
    assert hits["2001.00001"]["category_labels"] == ["Experiment design automation"]


def test_category_filter_returns_only_that_category(real_api):
    body = _search(real_api, q="deep learning catalyst retrieval", k=5,
                   category="12_biology-genomics")
    assert body["hits"]
    assert all("12_biology-genomics" in h["categories"] for h in body["hits"])


def test_year_filters_are_inclusive(real_api):
    body = _search(real_api, q="deep learning catalyst retrieval", k=5, year_from=2021, year_to=2023)
    assert [h["year"] for h in body["hits"]] == [2023]
    body = _search(real_api, q="deep learning catalyst retrieval", k=5, year_from=2023)
    assert sorted(h["year"] for h in body["hits"]) == [2023, 2025]


@pytest.mark.parametrize("params", [{"year_from": 2030},
                                    {"category": "12_biology-genomics", "k": 1}])
def test_filter_that_excludes_the_matches_is_not_a_no_match(real_api, params):
    # "catalyst" matches the 2020 experiment-design paper; a filter that drops it (or every
    # paper) leaves no matching hit, but the query itself matched: no_match stays false
    body = _search(real_api, q="catalyst", **params)
    assert body["no_match"] is False
    assert not any(h["matched"] for h in body["hits"])
    if "year_from" in params:
        assert body["hits"] == []


@pytest.mark.parametrize("params", [{"year_from": 2021}, {"category": "12_biology-genomics"},
                                    {"year_from": 2030}])
def test_nonsense_query_with_a_filter_is_still_no_match(real_api, params):
    assert _search(real_api, q="xqzzv flurbonic", **params)["no_match"] is True


def test_invalid_filters_are_rejected(real_api):
    assert real_api.get("/corpus/search", params={"q": "x", "category": "99_nope"}).status_code == 422
    assert real_api.get("/corpus/search",
                        params={"q": "x", "year_from": 2024, "year_to": 2020}).status_code == 422


def test_paper_lookup_is_cached_per_copilot_and_rebuilt_on_reindex(real_api):
    from aiscience.routes.library import paper_lookup

    _search(real_api, q="catalyst")
    cop = real_api.api._cop()
    first = paper_lookup(cop)
    assert paper_lookup(cop) is first
    assert first["2001.00001"].title == "Bayesian optimization for catalyst yield"
    cop.papers = list(cop.papers)            # a re-index replaces the paper list
    assert paper_lookup(cop) is not first


# ---- browse: no query, a category or year filter -------------------------------------------

def _browse_corpus(client):
    """Rewrite the fixture corpus with five papers in one category: two years tie (ordered by
    title), one paper has no year (last)."""
    recs = [dict(r) for r in API_CORPUS]
    cat = "12_biology-genomics"
    recs += [
        {"title": "beta sheets in membranes", "year": 2024, "arxiv_id": "2401.00003", "categories": [cat]},
        {"title": "Alpha helices revisited", "year": 2024, "arxiv_id": "2401.00004", "categories": [cat]},
        {"title": "An undated protein note", "arxiv_id": "9999.00005", "categories": [cat]},
        {"title": "Old genome survey", "year": 1999, "doi": "10.1/old", "categories": [cat]},
    ]
    client.corpus.write_text(json.dumps(recs), encoding="utf-8")


def test_browse_lists_a_category_newest_first_then_by_title(real_api):
    _browse_corpus(real_api)
    body = _search(real_api, category="12_biology-genomics")
    assert body["browse"] is True and body["query"] == ""
    assert body["total"] == 5
    assert body["no_match"] is False and body["filter_exhausted"] is False
    assert [h["title"] for h in body["hits"]] == [
        "Protein structure prediction with deep learning", "Alpha helices revisited",
        "beta sheets in membranes", "Old genome survey", "An undated protein note"]
    for h in body["hits"]:
        assert h["score"] is None and h["relevance"] is None
        assert h["matched"] is True and h["exact"] is False
    first = body["hits"][0]
    assert first["snippet"].startswith("A deep learning model")      # the abstract
    assert body["hits"][1]["snippet"] == "Alpha helices revisited"     # no abstract: the title


def test_browse_pages_by_offset_and_total_stays(real_api):
    _browse_corpus(real_api)
    pages = [_search(real_api, category="12_biology-genomics", k=2, offset=o) for o in (0, 2, 4, 6)]
    assert [p["total"] for p in pages] == [5, 5, 5, 5]
    keys = [h["key"] for p in pages for h in p["hits"]]
    assert [len(p["hits"]) for p in pages] == [2, 2, 1, 0]
    assert len(set(keys)) == 5
    whole = [h["key"] for h in _search(real_api, category="12_biology-genomics")["hits"]]
    assert keys == whole


def test_browse_by_year_and_blank_query(real_api):
    body = _search(real_api, q="   ", year_from=2023)
    assert body["browse"] is True and body["total"] == 2
    assert [h["year"] for h in body["hits"]] == [2025, 2023]


def test_browse_needs_a_filter_and_a_known_category(real_api):
    from aiscience.routes.library import BROWSE_NEEDS_FILTER

    for params in ({}, {"q": ""}, {"q": "  "}, {"k": 5}):
        r = real_api.get("/corpus/search", params=params)
        assert r.status_code == 422 and r.json()["detail"] == BROWSE_NEEDS_FILTER
    assert real_api.get("/corpus/search", params={"category": "99_nope"}).status_code == 422
    assert real_api.get("/corpus/search", params={"category": "12_biology-genomics",
                                                  "offset": -1}).status_code == 422
    assert real_api.get("/corpus/search", params={"category": "12_biology-genomics",
                                                  "k": 31}).status_code == 422


def test_search_mode_says_so_and_refuses_an_offset(real_api):
    body = _search(real_api, q="catalyst")
    assert body["browse"] is False and "total" not in body
    assert real_api.get("/corpus/search", params={"q": "catalyst", "offset": 10}).status_code == 422
    assert _search(real_api, q="catalyst", offset=0)["browse"] is False
