"""Offline checks for the collector's re-fetch of abstracts by identifier (AI4SCI_REFETCH_ABSTRACTS),
abstract_source / license bookkeeping and the public-copy marker. fetch is patched; no network."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

COLLECTOR = Path(__file__).resolve().parents[2] / "collect_papers.py"
CAT = "11_overview-position"
KNOBS = ("AI4SCI_OFFLINE", "AI4SCI_QUERIES_ONLY", "AI4SCI_CROSSREF", "AI4SCI_REPAIR_PUBMED",
         "AI4SCI_PRUNE_OFFTOPIC", "AI4SCI_REFILE_RXIV", "AI4SCI_REFETCH_ABSTRACTS", "AI4SCI_SOURCE",
         "AI4SCI_DEADLINE", "AI4SCI_ARXIV_PAGES", "AI4SCI_BIORXIV_PAGES", "AI4SCI_BIORXIV_DAYS",
         "AI4SCI_PUBMED_RETMAX", "AI4SCI_PRESLEEP", "AI4SCI_ARXIV_SLEEP", "AI4SCI_OPENALEX_SLEEP",
         "AI4SCI_S2_SLEEP", "AI4SCI_QUERIES", "AI4SCI_ONLY_CATS", "AI4SCI_CONTACT")


def _load(monkeypatch, tmp_path=None, **env):
    for k in KNOBS:
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    spec = importlib.util.spec_from_file_location("collect_papers_under_test", COLLECTOR)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    monkeypatch.setattr(m.time, "sleep", lambda s: None)
    if tmp_path is not None:
        out = tmp_path / "papers"
        out.mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr(m, "OUT", out)
        monkeypatch.setattr(m, "CAT_DIR", out / "categories")
    return m


def _router(monkeypatch, m, routes):
    """Patch fetch: the first route whose prefix starts the URL answers (a callable gets the URL)."""
    urls = []

    def fake(url, **kw):
        urls.append(url)
        for prefix, answer in routes:
            if url.startswith(prefix):
                return answer(url) if callable(answer) else answer
        raise AssertionError(f"unexpected request {url}")

    monkeypatch.setattr(m, "fetch", fake)
    return urls


ARXIV = "https://export.arxiv.org/api/query?id_list="
PUBMED = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
BIORXIV = "https://api.biorxiv.org/details/"
OPENALEX = "https://api.openalex.org/works?filter=doi:"


def _atom(*entries):
    body = "".join(
        f"""<entry><id>http://arxiv.org/abs/{aid}v2</id><published>2025-01-02T00:00:00Z</published>
<title>{title}</title><summary>  {summary}
</summary><author><name>A. Author</name></author>
<arxiv:primary_category xmlns:arxiv="http://arxiv.org/schemas/atom" term="cs.LG"/></entry>"""
        for aid, title, summary in entries)
    return f'<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom">{body}</feed>'


def _pubmed_xml(*arts):
    body = "".join(
        f"""<PubmedArticle><MedlineCitation><PMID>{pmid}</PMID><Article><Journal><Title>J Test</Title></Journal>
<ArticleTitle>{title}</ArticleTitle><Abstract><AbstractText>{abstract}</AbstractText></Abstract></Article>
</MedlineCitation><PubmedData><ArticleIdList><ArticleId IdType="pubmed">{pmid}</ArticleId>
</ArticleIdList></PubmedData></PubmedArticle>""" for pmid, title, abstract in arts)
    return f"<PubmedArticleSet>{body}</PubmedArticleSet>"


def _rxiv_json(*versions):
    return json.dumps({"messages": [{"status": "ok"}], "collection": [
        {"doi": "10.1101/2025.07.29.667369", "title": title, "authors": "Cell, C.; Gene, G.",
         "date": "2025-07-30", "version": str(v), "type": "new results", "license": lic,
         "category": "bioinformatics", "abstract": abstract, "server": "bioRxiv"}
        for v, title, abstract, lic in versions]})


def _openalex_json(*works):
    return json.dumps({"results": [
        {"id": f"https://openalex.org/W{i}", "doi": f"https://doi.org/{doi}", "title": title,
         "publication_year": 2024, "authorships": [], "cited_by_count": 3,
         "abstract_inverted_index": {w: [n] for n, w in enumerate(abstract.split())}}
        for i, (doi, title, abstract) in enumerate(works)]})


def _rec(title, **kw):
    r = {"title": title, "authors": [], "year": 2025, "abstract": "", "venue": "", "url": "", "doi": "",
         "arxiv_id": "", "citations": None, "source": "arxiv", "landmark": False, "categories": [CAT]}
    r.update(kw)
    return r


# ---------------------------------------------------------------------------
# Each by-id fetcher parses a recorded response
# ---------------------------------------------------------------------------
def test_arxiv_id_list_fetcher(monkeypatch):
    m = _load(monkeypatch)
    urls = _router(monkeypatch, m, [(ARXIV, (_atom(("2501.00001", "Graph nets", "Message passing."),
                                                   ("cs/0308032", "Old style", "Older text.")), "ok"))])
    recs, status = m.fetch_arxiv_ids(["2501.00001", "cs/0308032"])
    assert status == "ok" and [r["arxiv_id"] for r in recs] == ["2501.00001", "cs/0308032"]
    assert recs[0]["abstract"] == "Message passing." and recs[0]["abstract_source"] == "arxiv"
    # max_results must cover the list: arXiv's default of 10 would cut a longer one
    assert "id_list=2501.00001,cs/0308032" in urls[0] and "max_results=2" in urls[0]


def test_pubmed_by_pmid_goes_through_pubmed_fetch(monkeypatch):
    m = _load(monkeypatch)
    _router(monkeypatch, m, [(PUBMED, (_pubmed_xml(("40000001", "A PubMed paper", "Clinical text.")), "ok"))])
    got, status = m._ask_pubmed(["40000001"])
    assert status == "ok" and got["40000001"]["abstract"] == "Clinical text."
    assert got["40000001"]["abstract_source"] == "pubmed"


def test_rxiv_details_by_doi_takes_the_latest_version_and_its_licence(monkeypatch):
    m = _load(monkeypatch)
    urls = _router(monkeypatch, m, [(BIORXIV, (_rxiv_json((1, "Old title", "First text.", "cc_no"),
                                                         (2, "Deep chromatin model", "Second text.", "cc_by")),
                                               "ok"))])
    recs, status = m.fetch_rxiv_doi("biorxiv", "10.1101/2025.07.29.667369")
    assert urls == ["https://api.biorxiv.org/details/biorxiv/10.1101/2025.07.29.667369/na/json"]
    assert status == "ok" and len(recs) == 1
    r = recs[0]
    assert (r["title"], r["abstract"], r["license"], r["abstract_source"]) == \
        ("Deep chromatin model", "Second text.", "cc_by", "biorxiv")
    _router(monkeypatch, m, [(BIORXIV, (json.dumps({"messages": [{"status": "no posts found"}],
                                                    "collection": []}), "ok"))])
    assert m.fetch_rxiv_doi("medrxiv", "10.1101/x") == ([], "ok")
    _router(monkeypatch, m, [(BIORXIV, ("[]", "ok"))])
    assert m.fetch_rxiv_doi("medrxiv", "10.1101/x") == ([], "error")


def test_openalex_by_doi_or_batch(monkeypatch):
    m = _load(monkeypatch)
    urls = _router(monkeypatch, m, [(OPENALEX, (_openalex_json(("10.1000/a", "Paper A", "alpha beta gamma"),
                                                              ("10.1000/b", "Paper B", "delta")), "ok"))])
    recs, status = m.fetch_openalex_dois(["10.1000/a", "10.1000/b"])
    assert status == "ok" and "filter=doi:10.1000/a|10.1000/b" in urls[0]
    assert {r["doi"]: r["abstract"] for r in recs} == {"10.1000/a": "alpha beta gamma", "10.1000/b": "delta"}
    assert {r["abstract_source"] for r in recs} == {"openalex"}


# ---------------------------------------------------------------------------
# refetch_abstracts: identity guard, untouched-on-failure, mode, source order
# ---------------------------------------------------------------------------
def test_a_title_mismatch_is_refused_and_listed(monkeypatch, capsys):
    m = _load(monkeypatch)
    _router(monkeypatch, m, [(ARXIV, (_atom(("2501.00001", "A completely different paper", "Wrong text.")),
                                      "ok"))])
    r = _rec("Graph neural networks for crystal property prediction", arxiv_id="2501.00001")
    before = dict(r)
    stats = m.refetch_abstracts([r], "empty", {"arxiv"})
    assert r == before and "abstract_source" not in r
    assert stats["mismatch"] == 1 and stats["filled"] == 0
    assert "A completely different paper" in capsys.readouterr().out


def test_a_rate_limited_source_leaves_records_untouched_and_unsearched(monkeypatch):
    m = _load(monkeypatch)
    urls = _router(monkeypatch, m, [(ARXIV, (None, "ratelimit")), (OPENALEX, lambda u: pytest.fail(u))])
    recs = [_rec(f"Paper number {i} on crystals", arxiv_id=f"2501.0000{i}", doi=f"10.1000/{i}")
            for i in range(3)]
    before = [dict(r) for r in recs]
    writes = []
    stats = m.refetch_abstracts(recs, "empty", set(m.REFETCH_ORDER), write=writes.append)
    assert recs == before and stats["unsearched"] == 3 and stats["filled"] == 0
    assert writes == [] and len(urls) == 1          # one batch; OpenAlex is never asked instead


def test_breaker_ends_a_pass_and_counts_the_rest_unsearched(monkeypatch):
    m = _load(monkeypatch)
    urls = _router(monkeypatch, m, [(BIORXIV, (None, "ratelimit"))])
    recs = [_rec(f"Preprint {i}", source="biorxiv", doi=f"10.1101/2025.01.0{i}.00000{i}") for i in range(6)]
    stats = m.refetch_abstracts(recs, "empty", {"biorxiv"})
    assert len(urls) == m.REFETCH_BREAKER and stats["unsearched"] == 6


def test_deadline_leaves_records_unsearched(monkeypatch):
    m = _load(monkeypatch)
    _router(monkeypatch, m, [])
    monkeypatch.setattr(m, "time_left", lambda: 10.0)
    recs = [_rec("Paper on crystals", arxiv_id="2501.00001")]
    stats = m.refetch_abstracts(recs, "all", {"arxiv"})
    assert stats["unsearched"] == 1 and recs[0]["abstract"] == ""


def test_empty_mode_skips_non_empty_abstracts_and_all_mode_replaces_them(monkeypatch):
    m = _load(monkeypatch)
    urls = _router(monkeypatch, m, [(ARXIV, lambda u: (_atom(("2501.00001", "Paper on crystals", "Fresh text."),
                                                             ("2501.00002", "Blank paper", "Filled.")), "ok"))])
    kept = _rec("Paper on crystals", arxiv_id="2501.00001", abstract="Stored text.")
    blank = _rec("Blank paper", arxiv_id="2501.00002")
    stats = m.refetch_abstracts([kept, blank], "empty", {"arxiv"})
    assert kept["abstract"] == "Stored text." and "abstract_source" not in kept
    assert blank["abstract"] == "Filled." and blank["abstract_source"] == "arxiv"
    assert stats["targets"] == 1 and stats["filled"] == 1 and "2501.00001" not in urls[0]
    stats = m.refetch_abstracts([kept, blank], "all", {"arxiv"})
    assert kept["abstract"] == "Fresh text." and kept["abstract_source"] == "arxiv"
    assert stats["replaced"] == 1 and stats["confirmed"] == 1


def test_own_source_first_openalex_only_when_it_had_nothing(monkeypatch):
    m = _load(monkeypatch)
    urls = _router(monkeypatch, m, [
        (PUBMED, (_pubmed_xml(("40000001", "PubMed has it", "From PubMed."),
                              ("40000002", "PubMed lacks it", "")), "ok")),
        (OPENALEX, (_openalex_json(("10.1000/b", "PubMed lacks it", "from openalex")), "ok")),
    ])
    a = _rec("PubMed has it", source="pubmed", pmid="40000001", doi="10.1000/a")
    b = _rec("PubMed lacks it", source="pubmed", pmid="40000002", doi="10.1000/b")
    stats = m.refetch_abstracts([a, b], "empty", set(m.REFETCH_ORDER))
    assert (a["abstract_source"], b["abstract_source"]) == ("pubmed", "openalex")
    assert "10.1000/a" not in urls[-1] and "10.1000/b" in urls[-1]
    assert stats["from_pubmed"] == 1 and stats["from_openalex"] == 1 and stats["not_found"] == 0


def test_rxiv_refetch_stores_the_licence(monkeypatch):
    m = _load(monkeypatch)
    _router(monkeypatch, m, [(BIORXIV, (_rxiv_json((1, "Deep chromatin model", "Text.", "cc_by_nc")), "ok"))])
    r = _rec("Deep chromatin model", source="medrxiv", doi="10.1101/2025.07.29.667369")
    m.refetch_abstracts([r], "empty", {"biorxiv"})
    assert r["abstract"] == "Text." and r["license"] == "cc_by_nc"
    assert r["abstract_source"] == "medrxiv"     # the server it was recorded on was asked
    assert list(r).index("abstract_source") == list(r).index("abstract") + 1


def test_all_blank_corpus_is_filled_and_each_shard_written_once(monkeypatch, tmp_path):
    m = _load(monkeypatch, tmp_path)
    monkeypatch.setattr(m, "SHARD_SIZE", 2)
    recs = [_rec(f"Crystal paper {i}", arxiv_id=f"2501.0000{i}") for i in range(5)]
    m.write_corpus(recs)
    feed = _atom(*[(f"2501.0000{i}", f"Crystal paper {i}", f"Abstract {i}.") for i in range(5)])
    _router(monkeypatch, m, [(ARXIV, (feed, "ok"))])
    written = []
    real = m._write_durable
    monkeypatch.setattr(m, "_write_durable", lambda p, b: written.append(p.name) or real(p, b))
    stored = m.read_corpus()
    stats = m.refetch_abstracts(stored, "empty", set(m.REFETCH_ORDER), write=m.write_corpus)
    assert stats["filled"] == 5 and stats["unsearched"] == 0
    assert sorted(written) == ["papers-0001.json.tmp", "papers-0002.json.tmp", "papers-0003.json.tmp"]
    assert [r["abstract"] for r in m.read_corpus()] == [f"Abstract {i}." for i in range(5)]


# ---------------------------------------------------------------------------
# abstract_source and license through search results, merge and the corpus files
# ---------------------------------------------------------------------------
def test_fresh_search_results_name_their_abstract_source(monkeypatch):
    m = _load(monkeypatch)
    assert m._s2_record({"title": "T", "abstract": "S2 text"})["abstract_source"] == "s2"
    assert "abstract_source" not in m._s2_record({"title": "T", "abstract": ""})
    assert m._pm_record("T", "pm", 2025, "J", [], "", "1")["abstract_source"] == "pubmed"
    w = json.loads(_openalex_json(("10.1/x", "T", "oa text")))["results"][0]
    assert m._openalex_work(w)["abstract_source"] == "openalex"
    calls = []

    class Resp:
        def __init__(self, body):
            self.body = body

        def read(self):
            return self.body

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=None):
        calls.append(req.full_url)
        return Resp(json.dumps([{"abstract": "backfilled"}]).encode())

    monkeypatch.setattr(m.urllib.request, "urlopen", fake_urlopen)
    r = _rec("T", doi="10.1/x")
    assert m.backfill_abstracts([r], m.time.monotonic() + 600) == 1
    assert r["abstract"] == "backfilled" and r["abstract_source"] == "s2" and len(calls) == 1


def test_rxiv_walk_stores_the_licence(monkeypatch):
    m = _load(monkeypatch)
    p = {"doi": "10.1101/2025.07.29.667369", "title": "Deep learning single cell gene expression model",
         "abstract": "A deep learning model for single cell genomics gene expression prediction.",
         "category": "bioinformatics", "authors": "A, B.", "date": "2025-07-30", "license": "cc_by"}
    rec, cats = m._rxiv_record("biorxiv", p, ["12_biology-genomics"])
    assert rec["license"] == "cc_by" and rec["abstract_source"] == "biorxiv" and cats


def test_merge_moves_abstract_source_with_the_abstract(monkeypatch):
    m = _load(monkeypatch)
    index = {}
    landmark = _rec("Graph networks for crystals", arxiv_id="2501.00001", source="curated")
    m.merge(index, dict(landmark), CAT)
    fresh = _rec("Graph networks for crystals", arxiv_id="2501.00001", abstract="Arxiv text.",
                 abstract_source="arxiv")
    m.merge(index, dict(fresh), CAT)
    r = index["arx:2501.00001"]
    assert r["abstract"] == "Arxiv text." and r["abstract_source"] == "arxiv"
    # a longer abstract on a hard match replaces it, and its source (or the lack of one) goes with it
    m.merge(index, _rec("Graph networks for crystals", arxiv_id="2501.00001",
                        abstract="A longer stored text of unknown origin."), CAT)
    assert r["abstract"].startswith("A longer") and "abstract_source" not in r
    # a licence fills an empty one and is not overwritten
    m.merge(index, _rec("Graph networks for crystals", arxiv_id="2501.00001", license="cc_by"), CAT)
    m.merge(index, _rec("Graph networks for crystals", arxiv_id="2501.00001", license="cc_no"), CAT)
    assert r["license"] == "cc_by"


def test_corpus_round_trip_keeps_new_and_unknown_keys_in_order(monkeypatch, tmp_path):
    m = _load(monkeypatch, tmp_path)
    recs = [dict(_rec("Kept as is", abstract="x", abstract_source="openalex", license="cc_by"),
                 zz_unknown={"nested": [1, 2]}),
            {"title": "Odd order", "abstract": "", "year": 2020, "my_field": "keep me", "categories": [CAT]}]
    m.write_corpus(recs)
    before = (m.OUT / "papers-0001.json").read_bytes()
    back = m.read_corpus()
    assert back == recs and [list(r) for r in back] == [list(r) for r in recs]
    m.write_corpus(back)
    assert (m.OUT / "papers-0001.json").read_bytes() == before
    # the offline pass (load_existing -> merge -> collapse -> write) carries them too
    monkeypatch.setenv("AI4SCI_OFFLINE", "1")
    m.main()
    by_title = {r["title"]: r for r in m.read_corpus()}
    assert by_title["Kept as is"]["zz_unknown"] == {"nested": [1, 2]}
    assert by_title["Kept as is"]["abstract_source"] == "openalex"
    assert by_title["Kept as is"]["license"] == "cc_by"
    assert by_title["Odd order"]["my_field"] == "keep me"


# ---------------------------------------------------------------------------
# The knob is validated, and the public-copy marker guards prune / re-file
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("value", ["blank", "1", "true", "empty,all"])
def test_refetch_knob_rejects_typos(monkeypatch, value):
    m = _load(monkeypatch, AI4SCI_REFETCH_ABSTRACTS=value)
    with pytest.raises(SystemExit, match="AI4SCI_REFETCH_ABSTRACTS"):
        m.read_config()


def test_refetch_knob_values_and_conflicts(monkeypatch):
    m = _load(monkeypatch, AI4SCI_REFETCH_ABSTRACTS="ALL")
    assert m.read_config().refetch_abstracts == "all"
    monkeypatch.delenv("AI4SCI_REFETCH_ABSTRACTS")
    assert m.read_config().refetch_abstracts == ""
    monkeypatch.setenv("AI4SCI_REFETCH_ABSTRACTS", "empty")
    monkeypatch.setenv("AI4SCI_OFFLINE", "1")
    with pytest.raises(SystemExit, match="AI4SCI_OFFLINE"):
        m.read_config()
    monkeypatch.delenv("AI4SCI_OFFLINE")
    monkeypatch.setenv("AI4SCI_SOURCE", "s2")
    with pytest.raises(SystemExit, match="re-fetched"):
        m.read_config()


@pytest.mark.parametrize("flag", ["AI4SCI_PRUNE_OFFTOPIC", "AI4SCI_REFILE_RXIV"])
def test_prune_and_refile_refuse_a_public_copy(monkeypatch, tmp_path, flag):
    m = _load(monkeypatch, tmp_path, **{flag: "1"})
    m.write_corpus([_rec("A blank public record", source="openalex", doi="10.1/x")])
    (m.OUT / m.PUBLIC_MARKER).write_text("{}")
    before = {p.name: p.read_bytes() for p in m.OUT.iterdir() if p.is_file()}
    with pytest.raises(SystemExit, match="re-fetch|Re-fetch"):
        m.main()
    assert {p.name: p.read_bytes() for p in m.OUT.iterdir() if p.is_file()} == before


def test_refetch_run_on_a_public_copy_fills_it_and_lifts_the_marker(monkeypatch, tmp_path, capsys):
    m = _load(monkeypatch, tmp_path, AI4SCI_REFETCH_ABSTRACTS="all")
    recs = [_rec("Crystal paper one", arxiv_id="2501.00001", source="arxiv"),
            _rec("Journal paper", doi="10.1000/j", source="openalex", categories=["12_biology-genomics"]),
            _rec("No identifier at all", source="openalex")]
    m.write_corpus(recs)
    (m.OUT / m.PUBLIC_MARKER).write_text("{}")
    _router(monkeypatch, m, [(ARXIV, (_atom(("2501.00001", "Crystal paper one", "Arxiv text.")), "ok")),
                             (OPENALEX, (_openalex_json(("10.1000/j", "Journal paper", "oa text")), "ok"))])
    writes = []
    real = m.write_corpus
    monkeypatch.setattr(m, "write_corpus", lambda r: writes.append(len(r)) or real(r))
    m.main()
    by_title = {r["title"]: r for r in m.read_corpus()}
    assert by_title["Crystal paper one"]["abstract_source"] == "arxiv"
    assert by_title["Journal paper"]["abstract"] == "oa text"
    assert by_title["No identifier at all"]["abstract"] == ""          # kept, not dropped
    assert len(writes) == 3                    # once per source that changed something, then the outputs
    assert not (m.OUT / m.PUBLIC_MARKER).exists()
    assert "re-fetch stats" in capsys.readouterr().out
