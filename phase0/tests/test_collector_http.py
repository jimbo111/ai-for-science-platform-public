"""Offline checks for the collector's Crossref enrichment (fetch is patched; no network)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

COLLECTOR = Path(__file__).resolve().parents[2] / "collect_papers.py"


def _load(monkeypatch, **env):
    monkeypatch.delenv("AI4SCI_CONTACT", raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    spec = importlib.util.spec_from_file_location("collect_papers_under_test", COLLECTOR)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod.time, "sleep", lambda s: None)
    return mod


def _rows(*items):
    return json.dumps({"message": {"items": list(items)}})


DEEP_LEARNING = {"title": ["Deep learning"], "DOI": "10.1038/nature14539", "is-referenced-by-count": 70000,
                 "issued": {"date-parts": [[2015, 5, 28]]}}


def _symbolic():
    return {"title": "Deep learning for symbolic mathematics", "year": 2019, "arxiv_id": "1912.01412",
            "doi": "", "citations": None}


def test_title_sim_has_no_substring_shortcut(monkeypatch):
    m = _load(monkeypatch)
    assert m.title_sim("Deep learning", "Deep learning for symbolic mathematics") < 0.82
    assert m.title_sim("An introduction to machine learning for chemistry", "Introduction") < 0.82
    assert m.title_sim("Deep learning", "Deep Learning.") == 1.0


def test_a_generic_crossref_title_stamps_nothing(monkeypatch):
    # A short Crossref title 'Deep learning' gave an arXiv paper the Nature review's DOI and 70,000
    # citations; the next run then merged the two papers by that DOI.
    m = _load(monkeypatch)
    monkeypatch.setattr(m, "fetch", lambda url, **kw: (_rows(DEEP_LEARNING), "ok"))
    r = _symbolic()
    assert m.enrich_crossref([r], m.time.monotonic() + 60) == 0
    assert r["doi"] == "" and r["citations"] is None


def test_an_exact_title_match_sets_citations_but_never_a_doi(monkeypatch):
    m = _load(monkeypatch)
    row = {"title": ["Deep learning for symbolic mathematics"], "DOI": "10.9999/iclr.2020",
           "is-referenced-by-count": 321, "issued": {"date-parts": [[2019]]}}
    urls = []
    monkeypatch.setattr(m, "fetch", lambda url, **kw: (urls.append(url) or _rows(DEEP_LEARNING, row), "ok"))
    r = _symbolic()
    assert m.enrich_crossref([r], m.time.monotonic() + 60) == 1
    assert r["citations"] == 321 and r["doi"] == ""
    assert "rows=3" in urls[0] and "issued" in urls[0]
    # the same title but years apart is not the same work
    r = dict(_symbolic(), year=2023)
    assert m.enrich_crossref([r], m.time.monotonic() + 60) == 0 and r["citations"] is None


def test_doi_lookup_returns_count_and_status(monkeypatch):
    m = _load(monkeypatch)
    monkeypatch.setattr(m, "fetch", lambda url, **kw: (json.dumps({"message": {"is-referenced-by-count": 9}}), "ok"))
    assert m.crossref_by_doi("10.1/x") == (9, "ok")
    monkeypatch.setattr(m, "fetch", lambda url, **kw: (None, "ratelimit"))
    assert m.crossref_by_doi("10.1/x") == (None, "ratelimit")
    assert m.crossref_by_title("Some title") == (None, "ratelimit")


def test_rate_limits_stop_enrichment(monkeypatch, capsys):
    # With fetch always rate-limited, 200 targets made 200 requests from 8 unpaced threads.
    m = _load(monkeypatch)
    calls, pauses = [], []
    monkeypatch.setattr(m, "fetch", lambda url, **kw: (calls.append(url), (None, "ratelimit"))[1])
    monkeypatch.setattr(m.time, "sleep", lambda s: pauses.append(s))
    targets = [{"title": f"Paper number {i} on machine learning", "doi": "", "citations": None}
               for i in range(100)] + [{"title": f"P{i}", "doi": f"10.1/{i}"} for i in range(100)]
    assert m.enrich_crossref(targets, m.time.monotonic() + 600) == 0
    assert len(calls) <= 5
    assert pauses and min(pauses) >= 1.0                      # no contact address: 1 s per request
    assert "skipped" in capsys.readouterr().out


def test_contact_address_uses_the_faster_polite_pace(monkeypatch):
    m = _load(monkeypatch, AI4SCI_CONTACT="lab@example.org")
    pauses = []
    monkeypatch.setattr(m.time, "sleep", lambda s: pauses.append(s))
    monkeypatch.setattr(m, "fetch", lambda url, **kw: (json.dumps({"message": {"is-referenced-by-count": 1}}), "ok"))
    recs = [{"title": f"P{i}", "doi": f"10.1/{i}"} for i in range(4)]
    assert m.enrich_crossref(recs, m.time.monotonic() + 60) == 4
    assert pauses == [0.1] * 4


# ---------------------------------------------------------------------------
# Transport: fetch() statuses, phase reporting, failure-safe writes
# ---------------------------------------------------------------------------
import urllib.error  # noqa: E402

import pytest  # noqa: E402


def _http_error(code, headers=None):
    return urllib.error.HTTPError("https://api.example.org/x", code, "err", headers or {}, None)


def _failing_urlopen(monkeypatch, m, make_exc):
    calls = []

    def fake(req, timeout=None):
        calls.append(timeout)
        raise make_exc()

    monkeypatch.setattr(m.urllib.request, "urlopen", fake)
    return calls


def _sleeps(monkeypatch, m):
    pauses = []
    monkeypatch.setattr(m.time, "sleep", lambda s: pauses.append(s))
    return pauses


@pytest.mark.parametrize("code", [401, 403, 407])
def test_access_refused_is_blocked_at_once(monkeypatch, code):
    # A proxy-blocked source used to be asked 3 times, sleeping after each, and reported as 'error'.
    m = _load(monkeypatch)
    calls = _failing_urlopen(monkeypatch, m, lambda: _http_error(code))
    pauses = _sleeps(monkeypatch, m)
    assert m.fetch("https://api.example.org/x") == (None, "blocked")
    assert len(calls) == 1 and pauses == []


def test_client_error_is_not_retried(monkeypatch):
    m = _load(monkeypatch)
    calls = _failing_urlopen(monkeypatch, m, lambda: _http_error(404))
    pauses = _sleeps(monkeypatch, m)
    assert m.fetch("https://api.example.org/x") == (None, "error")
    assert len(calls) == 1 and pauses == []


def test_timeouts_are_retried_without_a_sleep_after_the_last_attempt(monkeypatch):
    m = _load(monkeypatch)
    calls = _failing_urlopen(monkeypatch, m, lambda: TimeoutError("timed out"))
    pauses = _sleeps(monkeypatch, m)
    assert m.fetch("https://api.example.org/x") == (None, "error")
    assert len(calls) == 3 and pauses == [1.5, 3.0]
    calls.clear(), pauses.clear()
    _failing_urlopen(monkeypatch, m, lambda: _http_error(500))
    assert m.fetch("https://api.example.org/x", retries=2) == (None, "error") and pauses == [1.5]


def test_503_honours_retry_after_and_ends_as_a_rate_limit(monkeypatch):
    m = _load(monkeypatch)
    calls = _failing_urlopen(monkeypatch, m, lambda: _http_error(503, {"Retry-After": "7"}))
    pauses = _sleeps(monkeypatch, m)
    assert m.fetch("https://api.example.org/x") == (None, "ratelimit")
    assert len(calls) == 3 and pauses == [7.0, 7.0]
    pauses.clear()
    _failing_urlopen(monkeypatch, m, lambda: _http_error(503, {"Retry-After": "600"}))
    assert m.fetch("https://api.example.org/x", retries=2) == (None, "ratelimit") and pauses == [30.0]


def test_openalex_reports_the_worst_status_of_its_passes(monkeypatch):
    m = _load(monkeypatch)
    rec = {"title": "Machine learning for X", "abstract": "", "source": "openalex"}
    answers = iter([([], "error"), ([rec], "ok")])
    monkeypatch.setattr(m, "_openalex_page", lambda url: next(answers))
    recs, status = m.search_openalex("machine learning")
    assert status == "error" and recs == [rec]
    urls = []
    monkeypatch.setattr(m, "_openalex_page", lambda url: (urls.append(url) or [], "blocked"))
    assert m.search_openalex("machine learning") == ([], "blocked") and len(urls) == 1


def test_openalex_page_survives_bad_payloads(monkeypatch):
    m = _load(monkeypatch)
    monkeypatch.setattr(m, "fetch", lambda url, **kw: ("[]", "ok"))
    assert m._openalex_page("u") == ([], "error")
    work = {"title": "A paper", "authorships": [{"author": None}, {"author": {"display_name": "Ada L"}}],
            "doi": "https://doi.org/10.1000/ABC.Def", "publication_year": 2024}
    bad = {"title": "Broken", "authorships": "not a list of dicts"}
    monkeypatch.setattr(m, "fetch", lambda url, **kw: (json.dumps({"results": [bad, work]}), "ok"))
    recs, status = m._openalex_page("u")
    assert status == "ok" and [r["title"] for r in recs] == ["A paper"]
    assert recs[0]["authors"] == ["Ada L"] and recs[0]["doi"] == "10.1000/abc.def"


def test_semantic_scholar_survives_bad_payloads_and_reports_the_worst_status(monkeypatch):
    m = _load(monkeypatch)
    monkeypatch.setattr(m, "fetch", lambda url, **kw: ("[]", "ok"))
    assert m.search_semantic_scholar("q", recent_pass=False) == ([], "error")
    good = {"data": [{"title": "T", "authors": [None, {"name": "B"}], "year": 2024}, {"title": None}]}
    answers = iter([(None, "error"), (json.dumps(good), "ok")])
    monkeypatch.setattr(m, "fetch", lambda url, **kw: next(answers))
    recs, status = m.search_semantic_scholar("q")
    assert status == "error" and [r["title"] for r in recs] == ["T"] and recs[0]["authors"] == ["B"]
    urls = []
    monkeypatch.setattr(m, "fetch", lambda url, **kw: (urls.append(url), (None, "blocked"))[1])
    assert m.search_semantic_scholar("q") == ([], "blocked") and len(urls) == 1


def _items(n):
    return [("11_overview-position", f"query number {i}") for i in range(n)]


def test_a_blocked_phase_stops_at_once_and_reports_every_query_lost(monkeypatch, capsys):
    m = _load(monkeypatch)
    calls = []
    lost = m.run_phase({}, "Phase X", _items(6), lambda q: (calls.append(q), ([], "blocked"))[1], 0)
    out = capsys.readouterr().out
    assert len(calls) == 1 and "BLOCKED" in out and "->" not in out
    assert lost == _items(6) and "6 queries not completed in Phase X" in out


def test_failing_requests_are_never_printed_as_empty_successes(monkeypatch, capsys):
    m = _load(monkeypatch)
    calls = []
    lost = m.run_phase({}, "Phase X", _items(9), lambda q: (calls.append(q), ([], "error"))[1], 0)
    out = capsys.readouterr().out
    assert len(calls) == 5 and "FAILED" in out and "->" not in out
    assert lost == _items(9)


def test_failed_queries_are_retried_once(monkeypatch, capsys):
    m = _load(monkeypatch)
    rec = {"title": "Recovered paper", "abstract": "", "source": "arxiv"}
    answers = {"query number 1": iter([([], "error"), ([rec], "ok")]),
               "query number 2": iter([([], "error"), ([], "error")])}

    def search(q):
        return next(answers[q]) if q in answers else ([], "ok")

    index = {}
    lost = m.run_phase(index, "Phase X", _items(4), search, 0)
    out = capsys.readouterr().out
    assert lost == [("11_overview-position", "query number 2")]
    assert any(r.get("title") == "Recovered paper" for r in index.values())
    assert "1 queries not completed in Phase X" in out and "query number 2" in out.split("not completed")[1]


def _collector(monkeypatch, tmp_path, **env):
    for k in ("AI4SCI_OFFLINE", "AI4SCI_QUERIES_ONLY", "AI4SCI_CROSSREF", "AI4SCI_REPAIR_PUBMED",
              "AI4SCI_PRUNE_OFFTOPIC", "AI4SCI_REFILE_RXIV", "AI4SCI_SOURCE", "AI4SCI_DEADLINE",
              "AI4SCI_ARXIV_PAGES", "AI4SCI_BIORXIV_PAGES", "AI4SCI_BIORXIV_DAYS", "AI4SCI_PUBMED_RETMAX",
              "AI4SCI_PRESLEEP", "AI4SCI_ARXIV_SLEEP", "AI4SCI_OPENALEX_SLEEP", "AI4SCI_S2_SLEEP",
              "AI4SCI_QUERIES", "AI4SCI_ONLY_CATS"):
        monkeypatch.delenv(k, raising=False)
    m = _load(monkeypatch, **env)
    out = tmp_path / "papers"
    monkeypatch.setattr(m, "OUT", out)
    monkeypatch.setattr(m, "CAT_DIR", out / "categories")
    return m, out


def test_an_exception_mid_run_still_writes_what_was_collected(monkeypatch, tmp_path, capsys):
    m, out = _collector(monkeypatch, tmp_path, AI4SCI_SOURCE="arxiv")
    _failing_urlopen(monkeypatch, m, lambda: AssertionError("network request made"))
    rec = {"title": "The first query's paper", "authors": [], "year": 2025, "abstract": "x", "venue": "arXiv",
           "url": "", "doi": "", "arxiv_id": "2601.00001", "citations": None, "source": "arxiv"}
    answers = iter([([rec], "ok")])

    def deep(q, pages, sleep_s):
        try:
            return next(answers)
        except StopIteration:
            raise RuntimeError("unexpected payload") from None

    monkeypatch.setattr(m, "search_arxiv_deep", deep)
    with pytest.raises(SystemExit) as ei:
        m.main()
    assert ei.value.code == 1
    stored = json.loads((out / "papers-0001.json").read_text())
    assert any(r["title"] == rec["title"] for r in stored)
    assert "unexpected payload" in capsys.readouterr().out


def test_backfill_stops_on_a_refused_request(monkeypatch, capsys):
    m = _load(monkeypatch)
    calls = _failing_urlopen(monkeypatch, m, lambda: _http_error(403))
    recs = [{"title": f"P{i}", "abstract": "", "doi": f"10.1/{i}"} for i in range(3)]
    assert m.backfill_abstracts(recs, m.time.monotonic() + 600, batch=1) == 0
    assert len(calls) == 1 and "skipped 3" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# The deadline holds: request time is capped by the time left
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("source", ["arxiv", "openalex", "s2"])
def test_collection_ends_by_the_deadline(monkeypatch, tmp_path, source):
    # Every request times out; a fake clock advances by each request's timeout and each sleep.
    # With AI4SCI_DEADLINE=600 the run ended at 666 s (arXiv, OpenAlex) and 697.5 s (S2).
    m, out = _collector(monkeypatch, tmp_path, AI4SCI_SOURCE=source, AI4SCI_DEADLINE="620")
    clock = [0.0]
    monkeypatch.setattr(m.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(m.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    monkeypatch.setattr(m, "START", 0.0)

    def slow(req, timeout=None):
        clock[0] += timeout
        raise TimeoutError("timed out")

    monkeypatch.setattr(m.urllib.request, "urlopen", slow)
    written = []
    monkeypatch.setattr(m, "write_outputs", lambda recs: written.append(clock[0]))
    m.main()
    assert written and written[0] <= 620.0


def test_no_request_starts_without_time_left(monkeypatch):
    m = _load(monkeypatch)
    monkeypatch.setattr(m, "time_left", lambda: 4.0)
    calls = _failing_urlopen(monkeypatch, m, lambda: TimeoutError("x"))
    assert m.fetch("https://api.example.org/x") == (None, "error") and calls == []
    monkeypatch.setattr(m, "time_left", lambda: 20.0)
    m.fetch("https://api.example.org/x", timeout=60)
    assert calls and max(calls) <= 15.0


# ---------------------------------------------------------------------------
# Adapter parsing: years, ids and error entries
# ---------------------------------------------------------------------------
_ARXIV_ERROR_FEED = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"><entry>
  <id>http://arxiv.org/api/errors#start_must_be_an_integer</id><title>Error</title>
  <summary>start must be an integer</summary><author><name>arXiv api core</name></author>
</entry></feed>"""

_ARXIV_OLD_ID_FEED = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"><entry>
  <id>http://arxiv.org/abs/solv-int/9901001v1</id><title>An old paper</title>
  <summary>Solitons.</summary><published>1999-01-04T00:00:00Z</published>
  <author><name>A Author</name></author>
</entry><entry>
  <id>http://arxiv.org/abs/2503.08979v2</id><title>A new paper</title>
  <summary>Agents.</summary><published>2099-03-01T00:00:00Z</published>
</entry></feed>"""


def test_arxiv_error_feed_is_an_error_not_a_paper(monkeypatch):
    m = _load(monkeypatch)
    monkeypatch.setattr(m, "fetch", lambda url, **kw: (_ARXIV_ERROR_FEED, "ok"))
    assert m.search_arxiv("protein structure prediction") == ([], "error")


def test_arxiv_ids_keep_their_archive_and_lose_the_version(monkeypatch):
    m = _load(monkeypatch)
    monkeypatch.setattr(m, "fetch", lambda url, **kw: (_ARXIV_OLD_ID_FEED, "ok"))
    recs, status = m.search_arxiv("protein structure prediction")
    assert status == "ok"
    assert [r["arxiv_id"] for r in recs] == ["solv-int/9901001", "2503.08979"]
    assert recs[0]["year"] == 1999 and recs[1]["year"] is None          # a future year is not a year


def test_openalex_implausible_year_and_arxiv_id(monkeypatch):
    m = _load(monkeypatch)
    # 2099, like the arXiv fixture above: a year that stays implausible as the ceiling moves up.
    work = {"title": "A paper", "publication_year": 2099,
            "ids": {"openalex": "https://openalex.org/W1", "arxiv": "https://arxiv.org/abs/solv-int/9901001v3"}}
    monkeypatch.setattr(m, "fetch", lambda url, **kw: (json.dumps({"results": [work]}), "ok"))
    (rec,), _ = m._openalex_page("u")
    assert rec["year"] is None and rec["arxiv_id"] == "solv-int/9901001"


def _rxiv(monkeypatch, m, pages, total=None):
    """fetch answers bioRxiv pages by cursor: pages[i] entries on page i."""
    urls = []
    monkeypatch.setattr(m, "_match_categories", lambda text, cats, limit=2: ["12_bio"])

    def fake(url, **kw):
        urls.append(url)
        cursor = int(url.rsplit("/", 1)[1])
        sizes = [sum(pages[:i]) for i in range(len(pages) + 1)]
        i = sizes.index(cursor) if cursor in sizes else len(pages)
        n = pages[i] if i < len(pages) else 0
        coll = [{"title": f"Paper {cursor + j}", "abstract": "", "category": "bioinformatics",
                 "doi": f"10.1101/2025.07.29.{cursor + j:06d}", "date": "2026-03-01", "authors": "A; B"}
                for j in range(n)]
        body = {"collection": coll}
        if total is not None:
            body["messages"] = [{"total": total}]
        return json.dumps(body), "ok"

    monkeypatch.setattr(m, "fetch", fake)
    return urls


def test_rxiv_year_comes_from_the_doi_posting_date(monkeypatch):
    m = _load(monkeypatch)
    _rxiv(monkeypatch, m, [3], total=3)
    out = m.fetch_rxiv_recent("biorxiv", days=45, max_pages=5, cats=["12_bio"])
    assert len(out) == 3 and {rec["year"] for rec, _ in out} == {2025}
    assert m._rxiv_year("10.1101/2025.07.29.667369", "2026-03-01") == 2025
    assert m._rxiv_year("10.64898/2024.01.02.1", "2026-03-01") == 2024
    assert m._rxiv_year("10.1101/123456", "2026-03-01") == 2026
    assert m._rxiv_year("", "n/a") is None


def test_rxiv_bad_date_does_not_abort_the_walk(monkeypatch):
    m = _load(monkeypatch)
    monkeypatch.setattr(m, "_match_categories", lambda text, cats, limit=2: ["12_bio"])
    body = {"messages": [{"total": 1}], "collection": [
        {"title": "Paper", "abstract": "", "category": "bioinformatics", "doi": "", "date": "n/a"}]}
    monkeypatch.setattr(m, "fetch", lambda url, **kw: (json.dumps(body), "ok"))
    (rec, cats), = m.fetch_rxiv_recent("biorxiv", days=45, max_pages=5, cats=["12_bio"])
    assert rec["year"] is None and cats == ["12_bio"]


def test_rxiv_walk_without_a_total_follows_full_pages(monkeypatch, capsys):
    m = _load(monkeypatch)
    urls = _rxiv(monkeypatch, m, [100, 100, 40])
    out = m.fetch_rxiv_recent("biorxiv", days=45, max_pages=9, cats=["12_bio"])
    assert len(urls) == 3 and len(out) == 240
    assert "complete" in capsys.readouterr().out


def test_rxiv_walk_reports_the_page_cap(monkeypatch, capsys):
    m = _load(monkeypatch)
    urls = _rxiv(monkeypatch, m, [100, 100, 100, 100], total=400)
    out = m.fetch_rxiv_recent("biorxiv", days=45, max_pages=2, cats=["12_bio"])
    assert len(urls) == 2 and len(out) == 200
    printed = capsys.readouterr().out
    assert "page cap" in printed and "200" in printed


def test_refile_corrects_the_stored_rxiv_year(monkeypatch):
    m = _load(monkeypatch)
    recs = [{"source": "biorxiv", "title": "No AI words here", "abstract": "", "categories": ["12_bio"],
             "doi": "10.1101/2025.07.29.667369", "year": 2026},
            {"source": "biorxiv", "title": "Old style id", "abstract": "", "categories": ["12_bio"],
             "doi": "10.1101/123456", "year": 2026},
            {"source": "arxiv", "title": "Not a preprint server record", "abstract": "", "categories": ["12_bio"],
             "doi": "10.1101/2025.07.29.667370", "year": 2026}]
    assert m.refile_rxiv(recs) == 1
    assert [r["year"] for r in recs] == [2025, 2026, 2026]
