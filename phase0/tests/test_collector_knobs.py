"""Offline checks for the corpus collector's run-time knobs (no network: import-only)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

COLLECTOR = Path(__file__).resolve().parents[2] / "collect_papers.py"


def _load(monkeypatch, **env):
    monkeypatch.delenv("AI4SCI_CONTACT", raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    spec = importlib.util.spec_from_file_location("collect_papers_under_test", COLLECTOR)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_empty_contact_sends_no_address_anywhere(monkeypatch):
    # AI4SCI_CONTACT="" must strip the address from EVERY place it is sent: the client name and
    # each API's contact parameter. A partial strip would still leak it to some services.
    m = _load(monkeypatch, AI4SCI_CONTACT="")
    assert m.MAILTO == ""
    assert "@" not in m.USER_AGENT and "mailto" not in m.USER_AGENT
    assert m._contact() == "" and m._contact("email") == ""
    assert "email=" not in m.PM_COMMON


def test_contact_default_and_override(monkeypatch):
    # No address is stored in the collector: none is sent unless the person running it sets one.
    m = _load(monkeypatch)
    assert m.MAILTO == "" and m._contact() == "" and "@" not in m.USER_AGENT
    assert "@" not in COLLECTOR.read_text(encoding="utf-8").split("def _contact")[0]
    m = _load(monkeypatch, AI4SCI_CONTACT="lab@example.org")
    assert m._contact() == "&mailto=lab%40example.org"
    assert m.PM_COMMON.endswith("&email=lab%40example.org")


def test_extra_queries_dedup_and_reject_unknown_category(monkeypatch, tmp_path):
    m = _load(monkeypatch, AI4SCI_CONTACT="")
    cat = next(iter(m.CATEGORIES))
    f = tmp_path / "q.json"
    f.write_text(json.dumps([{"category": cat, "query": "a  b"},
                             {"category": cat, "query": "A b"},          # case/space duplicate
                             {"category": cat, "query": "c", "landmark": True}]))
    assert m.load_extra_queries(str(f)) == [(cat, "a b"), (cat, "c")]
    assert m.load_extra_queries("") == []
    # a typo'd category must fail loudly, not silently spend a rate-limited run on nothing
    f.write_text(json.dumps([{"category": "99_nope", "query": "x"}]))
    with pytest.raises(SystemExit, match="unknown category"):
        m.load_extra_queries(str(f))


def test_shipped_query_files_only_name_known_categories(monkeypatch):
    m = _load(monkeypatch, AI4SCI_CONTACT="")
    for f in sorted((COLLECTOR.parent / "papers").glob("branch-queries*.json")):
        assert m.load_extra_queries(str(f)), f.name                      # parses, non-empty, all known
        for i, it in enumerate(json.loads(f.read_text(encoding="utf-8"))):
            where = f"{f.name} item {i}"
            assert isinstance(it.get("query"), str) and it["query"].strip(), where
            assert "landmark" not in it or isinstance(it["landmark"], bool), where
            assert len(m._gate_terms(it["query"])) >= 2, where           # the gate can tie a record to it


_PUBMED_XML = """<PubmedArticleSet><PubmedArticle>
  <MedlineCitation><PMID>40000001</PMID><Article>
    <Journal><Title>J Test</Title><JournalIssue><PubDate><Year>2026</Year></PubDate></JournalIssue></Journal>
    <ArticleTitle>A foundation model for yeast biology.</ArticleTitle>
    <Abstract><AbstractText>We present a model.</AbstractText></Abstract>
  </Article></MedlineCitation>
  <PubmedData>
    <ArticleIdList><ArticleId IdType="pubmed">40000001</ArticleId>
                   <ArticleId IdType="doi">10.1000/own.2026</ArticleId></ArticleIdList>
    <ReferenceList><Reference><Citation>Old paper.</Citation>
      <ArticleIdList><ArticleId IdType="doi">10.1000/cited.1995</ArticleId>
                     <ArticleId IdType="pubmed">7569664</ArticleId></ArticleIdList></Reference></ReferenceList>
  </PubmedData></PubmedArticle></PubmedArticleSet>"""


def test_pubmed_parser_takes_the_articles_own_ids_not_a_references(monkeypatch):
    # The parser matched ".//ArticleIdList" and kept the LAST id, so an article with a reference
    # list was filed under a CITED paper's DOI/PMID (a 2026 paper cited by a 1995 DOI).
    m = _load(monkeypatch, AI4SCI_CONTACT="")
    monkeypatch.setattr(m, "fetch", lambda url, **kw: (_PUBMED_XML, "ok"))
    (rec,), status = m._pubmed_fetch(["40000001"])
    assert status == "ok"
    assert rec["pmid"] == "40000001" and rec["doi"] == "10.1000/own.2026"
    assert rec["url"] == "https://pubmed.ncbi.nlm.nih.gov/40000001/"


def test_pubmed_doi_falls_back_to_elocation_never_to_a_reference(monkeypatch):
    m = _load(monkeypatch, AI4SCI_CONTACT="")
    own = '<ArticleId IdType="doi">10.1000/own.2026</ArticleId>'
    no_doi = _PUBMED_XML.replace(own, "")
    assert own in _PUBMED_XML
    monkeypatch.setattr(m, "fetch", lambda url, **kw: (no_doi, "ok"))
    assert m._pubmed_fetch(["40000001"])[0][0]["doi"] == ""     # none of its own: borrow nothing
    eloc = no_doi.replace("<Abstract>", '<ELocationID EIdType="doi">10.1000/ELOC</ELocationID><Abstract>')
    monkeypatch.setattr(m, "fetch", lambda url, **kw: (eloc, "ok"))
    assert m._pubmed_fetch(["40000001"])[0][0]["doi"] == "10.1000/eloc"


def test_repair_confirms_fixes_or_clears_stored_pubmed_ids(monkeypatch):
    m = _load(monkeypatch, AI4SCI_CONTACT="")
    monkeypatch.setattr(m.time, "sleep", lambda s: None)
    truth = {   # what PubMed says each PMID is
        "111": {"pmid": "111", "doi": "10.1/own-a", "title": "Paper A about protein design models"},
        "7": {"pmid": "7", "doi": "10.1/cited-old", "title": "An old cited classic from the nineties"},
        "222": {"pmid": "222", "doi": "10.1/own-b", "title": "Paper B on single-cell perturbation models"},
    }
    monkeypatch.setattr(m, "_pubmed_fetch", lambda ids, books=False: ([truth[i] for i in ids if i in truth], "ok"))
    monkeypatch.setattr(m, "_pubmed_ids", lambda term, **kw: (
        (["222"], "ok") if term.startswith("Paper B") else ([], "ok")))
    recs = [
        # own PMID, but the DOI came from a reference -> DOI corrected
        {"title": "Paper A about protein design models", "source": "pubmed", "pmid": "111",
         "doi": "10.1/cited-x", "url": "https://pubmed.ncbi.nlm.nih.gov/111/"},
        # a reference's PMID+DOI; the real article is findable by title -> both repaired
        {"title": "Paper B on single-cell perturbation models", "source": "pubmed", "pmid": "7",
         "doi": "10.1/cited-old", "url": "https://pubmed.ncbi.nlm.nih.gov/7/"},
        # a reference's ids; the real article is NOT findable -> cleared, never left wrong
        {"title": "Paper C nobody indexed under this title", "source": "pubmed", "pmid": "7",
         "doi": "10.1/cited-old", "url": "https://pubmed.ncbi.nlm.nih.gov/7/"},
        # an arXiv record that inherited a reference's PMID by merge keeps its own DOI
        {"title": "Paper D an arxiv preprint with its own identifier", "source": "arxiv", "pmid": "7",
         "doi": "10.48550/arxiv.2601.00001", "arxiv_id": "2601.00001", "url": "https://arxiv.org/abs/2601.00001"},
        # PubMed returned nothing for this PMID -> no evidence, left untouched
        {"title": "Paper E", "source": "pubmed", "pmid": "999", "doi": "10.1/e", "url": "u"},
        {"title": "No pmid at all", "source": "arxiv", "pmid": "", "doi": "", "url": "x"},
    ]
    stats = m.repair_pubmed_ids(recs, m.time.monotonic() + 3600)
    assert stats == {"with_pmid": 5, "confirmed": 1, "repaired": 1, "cleared": 2, "unchecked": 1,
                     "unsearched": 0, "abstract_fixed": 0, "abstract_cleared": 0}
    a, b, c, d, e, _ = recs
    assert (a["pmid"], a["doi"]) == ("111", "10.1/own-a")
    assert (b["pmid"], b["doi"], b["url"]) == ("222", "10.1/own-b", "https://pubmed.ncbi.nlm.nih.gov/222/")
    assert (c["pmid"], c["doi"], c["url"]) == ("", "", "")
    assert (d["pmid"], d["doi"], d["url"]) == ("", "10.48550/arxiv.2601.00001", "https://arxiv.org/abs/2601.00001")
    assert (e["pmid"], e["doi"], e["url"]) == ("999", "10.1/e", "u")


_PHAGE = ("Antibiotic-resistant bacterial infections remain a major public health challenge and "
          "bacteriophage therapy is being revisited as an alternative; here we review how machine "
          "learning models annotate phage genomes, predict host range and design phage cocktails, "
          "and we discuss the data sets, benchmarks and open problems in the field.")
_AF2 = ("Proteins are essential to life, and understanding their structure can facilitate a "
        "mechanistic understanding of their function; we present a neural network that predicts "
        "protein structures with atomic accuracy even where no similar structure is known.")


def test_repair_fixes_a_borrowed_abstract_and_clears_its_copies(monkeypatch):
    # AlphaFold's record (own PMID, confirmed) carried a phage-therapy abstract that arrived by a
    # merge on a borrowed id. Its PMID was fixed, its abstract was not.
    m = _load(monkeypatch, AI4SCI_CONTACT="")
    monkeypatch.setattr(m.time, "sleep", lambda s: None)
    truth = {
        "34265844": {"pmid": "34265844", "doi": "10.1038/s41586-021-03819-2", "abstract": _AF2,
                     "title": "Highly accurate protein structure prediction with AlphaFold"},
        "42681003": {"pmid": "42681003", "doi": "10.1/phage", "abstract": _PHAGE,
                     "title": "Artificial Intelligence Applications in Bacteriophage Genomics"},
    }
    monkeypatch.setattr(m, "_pubmed_fetch", lambda ids, books=False: ([truth[i] for i in ids if i in truth], "ok"))
    monkeypatch.setattr(m, "_pubmed_ids", lambda term, **kw: ([], "ok"))
    af = {"title": "Highly accurate protein structure prediction with AlphaFold", "source": "curated",
          "pmid": "34265844", "doi": "10.1038/s41586-021-03819-2", "abstract": _PHAGE, "url": "x"}
    phage = {"title": "Artificial Intelligence Applications in Bacteriophage Genomics", "source": "pubmed",
             "pmid": "42681003", "doi": "10.1/phage", "abstract": _PHAGE, "url": ""}
    copy = {"title": "An unrelated arXiv preprint on lattice models", "source": "arxiv", "pmid": "",
            "abstract": _PHAGE, "url": "y"}
    twin = {"title": "Artificial intelligence applications in bacteriophage genomics.", "source": "openalex",
            "abstract": _PHAGE, "url": "z"}                   # same paper, unmerged: keeps its text
    stats = m.repair_pubmed_ids([af, phage, copy, twin], m.time.monotonic() + 3600)
    assert af["abstract"] == _AF2 and phage["abstract"] == _PHAGE
    assert copy["abstract"] == "" and twin["abstract"] == _PHAGE
    assert stats["abstract_fixed"] == 1 and stats["abstract_cleared"] == 1 and stats["confirmed"] == 2


def _wrong_record():
    return {"title": "Paper B on single-cell perturbation models", "source": "pubmed", "pmid": "7",
            "doi": "10.1/cited-old", "url": "https://pubmed.ncbi.nlm.nih.gov/7/"}


_CITED = {"7": {"pmid": "7", "doi": "10.1/cited-old", "title": "An old cited classic from the nineties"}}


@pytest.mark.parametrize("case", ["ratelimit", "search_error", "fetch_error", "deadline"])
def test_repair_never_clears_an_id_it_could_not_search(monkeypatch, case):
    # A rate-limited or failed search, a failed candidate fetch, or the deadline was read as "the
    # real article does not exist" and the ids were cleared.
    m = _load(monkeypatch, AI4SCI_CONTACT="")
    clock = {"t": 0.0}

    class FakeTime:
        @staticmethod
        def monotonic():
            return clock["t"]

        @staticmethod
        def sleep(s):
            pass

    monkeypatch.setattr(m, "time", FakeTime)

    def fake_fetch(ids, books=False):
        if ids == ["7"]:
            if case == "deadline":
                clock["t"] = 100.0                       # verification used up the run's time
            return [_CITED["7"]], "ok"
        return ([], "error") if case == "fetch_error" else ([], "ok")

    monkeypatch.setattr(m, "_pubmed_fetch", fake_fetch)
    monkeypatch.setattr(m, "_pubmed_ids", lambda term, **kw: {
        "ratelimit": ([], "ratelimit"), "search_error": ([], "error"),
        "fetch_error": (["555"], "ok"), "deadline": (["555"], "ok")}[case])
    r = _wrong_record()
    before = dict(r)
    stats = m.repair_pubmed_ids([r], 80.0)
    assert r == before
    assert stats["unsearched"] == 1 and stats["cleared"] == 0


def test_repair_skips_a_correction_notice_for_the_paper(monkeypatch):
    m = _load(monkeypatch, AI4SCI_CONTACT="")
    monkeypatch.setattr(m.time, "sleep", lambda s: None)
    t = "Paper B on single-cell perturbation models"
    assert not m._same_title("Correction: " + t, t) and not m._same_title(t, "Retraction Note: " + t)
    assert m._same_title("Correction of motion artifacts in MRI scans", "Correction of motion artifacts in MRI scans.")
    cands = {"901": {"pmid": "901", "doi": "10.1/notice", "title": "Correction: " + t},
             "902": {"pmid": "902", "doi": "10.1/own-b", "title": t}}

    def fake_fetch(ids, books=False):
        return ([_CITED[i] for i in ids if i in _CITED] + [cands[i] for i in ids if i in cands]), "ok"

    monkeypatch.setattr(m, "_pubmed_fetch", fake_fetch)
    monkeypatch.setattr(m, "_pubmed_ids", lambda term, **kw: (["901", "902"], "ok"))
    r = _wrong_record()
    stats = m.repair_pubmed_ids([r], m.time.monotonic() + 3600)
    assert stats["repaired"] == 1 and (r["pmid"], r["doi"]) == ("902", "10.1/own-b")


_BOOK_XML = """<PubmedArticleSet><PubmedBookArticle>
  <BookDocument><PMID Version="1">20301295</PMID>
    <Book><Publisher><PublisherName>University of Washington</PublisherName></Publisher>
      <BookTitle book="gene">GeneReviews</BookTitle><PubDate><Year>1993</Year></PubDate></Book>
    <ArticleTitle>Cystic Fibrosis</ArticleTitle>
    <Abstract><AbstractText>A chapter.</AbstractText></Abstract></BookDocument>
  <PubmedBookData><ArticleIdList><ArticleId IdType="pubmed">20301295</ArticleId></ArticleIdList></PubmedBookData>
</PubmedBookArticle></PubmedArticleSet>"""


def test_book_entries_are_verified_not_left_unchecked(monkeypatch):
    m = _load(monkeypatch, AI4SCI_CONTACT="")
    monkeypatch.setattr(m.time, "sleep", lambda s: None)

    def fake(url, **kw):
        if "efetch" in url:
            return _BOOK_XML, "ok"
        return json.dumps({"esearchresult": {"idlist": []}}), "ok"

    monkeypatch.setattr(m, "fetch", fake)
    assert m._pubmed_fetch(["20301295"]) == ([], "ok")
    (book,), status = m._pubmed_fetch(["20301295"], books=True)
    assert status == "ok" and book["book"] is True and book["pmid"] == "20301295"
    assert book["title"] == "Cystic Fibrosis" and book["year"] == 1993
    r = {"title": "A deep learning model of protein folding", "source": "pubmed", "pmid": "20301295",
         "doi": "", "url": "https://pubmed.ncbi.nlm.nih.gov/20301295/"}
    stats = m.repair_pubmed_ids([r], m.time.monotonic() + 3600)
    assert stats["unchecked"] == 0 and stats["cleared"] == 1 and r["pmid"] == ""


def test_search_pubmed_reports_the_worst_status(monkeypatch):
    m = _load(monkeypatch, AI4SCI_CONTACT="")
    monkeypatch.setattr(m.time, "sleep", lambda s: None)
    ids = json.dumps({"esearchresult": {"idlist": ["40000001", "40000002"]}})

    def efetch_limited(url, **kw):
        return (None, "ratelimit") if "efetch" in url else (ids, "ok")

    monkeypatch.setattr(m, "fetch", efetch_limited)
    assert m.search_pubmed("protein design", retmax=5) == ([], "ratelimit")
    calls = []

    def first_search_fails(url, **kw):
        calls.append(url)
        if "esearch" in url and len(calls) == 1:
            return None, "error"
        return ((ids, "ok") if "esearch" in url else (_PUBMED_XML, "ok"))

    monkeypatch.setattr(m, "fetch", first_search_fails)
    recs, status = m.search_pubmed("protein design", retmax=5)
    assert status == "error" and [r["pmid"] for r in recs] == ["40000001"]   # partial records kept


_ESEARCH_ERROR = json.dumps({"esearchresult": {"ERROR": "Search Backend failed: read timeout"}})
_EFETCH_ERROR = "<eFetchResult><ERROR>Unable to obtain query #1</ERROR></eFetchResult>"


def test_esearch_error_body_is_not_an_empty_result(monkeypatch):
    # PubMed answers a failed search with HTTP 200 and an ERROR object. Read as "no match", it
    # cleared a known-wrong PMID on no evidence at all.
    m = _load(monkeypatch, AI4SCI_CONTACT="")
    monkeypatch.setattr(m.time, "sleep", lambda s: None)

    def fake(url, **kw):
        if "efetch" in url:
            return _PUBMED_XML, "ok"                     # the stored PMID belongs to another paper
        return _ESEARCH_ERROR, "ok"

    monkeypatch.setattr(m, "fetch", fake)
    assert m._pubmed_ids("anything") == ([], "error")
    monkeypatch.setattr(m, "fetch", lambda url, **kw: (json.dumps({"esearchresult": "oops"}), "ok"))
    assert m._pubmed_ids("anything") == ([], "error")
    monkeypatch.setattr(m, "fetch", fake)
    r = {"title": "Paper B on single-cell perturbation models", "source": "pubmed", "pmid": "40000001",
         "doi": "10.1000/own.2026", "url": "https://pubmed.ncbi.nlm.nih.gov/40000001/"}
    before = dict(r)
    stats = m.repair_pubmed_ids([r], m.time.monotonic() + 3600)
    assert r == before
    assert stats["cleared"] == 0 and stats["unsearched"] == 1


def test_efetch_error_body_is_never_evidence(monkeypatch):
    # The same for efetch: <eFetchResult><ERROR> with HTTP 200 parsed as "no candidate matched".
    m = _load(monkeypatch, AI4SCI_CONTACT="")
    monkeypatch.setattr(m.time, "sleep", lambda s: None)
    monkeypatch.setattr(m, "fetch", lambda url, **kw: (_EFETCH_ERROR, "ok"))
    assert m._pubmed_fetch(["1"]) == ([], "error")
    assert m._pubmed_fetch(["1"], books=True) == ([], "error")
    monkeypatch.setattr(m, "fetch", lambda url, **kw: ("<PubmedArticleSet></PubmedArticleSet>", "ok"))
    assert m._pubmed_fetch(["1"]) == ([], "error")             # ids asked, no article answered

    def candidate_fetch_fails(url, **kw):
        if "esearch" in url:
            return json.dumps({"esearchresult": {"idlist": ["555"]}}), "ok"
        if "id=40000001" in url:
            return _PUBMED_XML, "ok"                     # verify pass: the PMID is someone else's
        return _EFETCH_ERROR, "ok"                       # candidate fetch: an error page

    monkeypatch.setattr(m, "fetch", candidate_fetch_fails)
    r = {"title": "Paper B on single-cell perturbation models", "source": "pubmed", "pmid": "40000001",
         "doi": "10.1000/own.2026", "url": "https://pubmed.ncbi.nlm.nih.gov/40000001/"}
    before = dict(r)
    stats = m.repair_pubmed_ids([r], m.time.monotonic() + 3600)
    assert r == before
    assert stats["cleared"] == 0 and stats["unsearched"] == 1


def test_efetch_error_body_in_the_verify_pass_leaves_records_unchecked(monkeypatch):
    m = _load(monkeypatch, AI4SCI_CONTACT="")
    monkeypatch.setattr(m.time, "sleep", lambda s: None)
    calls = []
    monkeypatch.setattr(m, "fetch", lambda url, **kw: (calls.append(url) or (_EFETCH_ERROR, "ok")))
    recs = [{"title": f"Paper {i} on protein design", "source": "pubmed", "pmid": str(40000001 + i),
             "doi": f"10.1/p{i}", "url": f"https://pubmed.ncbi.nlm.nih.gov/{40000001 + i}/",
             "abstract": "kept"} for i in range(3)]
    before = [dict(r) for r in recs]
    stats = m.repair_pubmed_ids(recs, m.time.monotonic() + 3600)
    assert recs == before
    assert stats["unchecked"] == 3 and stats["confirmed"] == stats["cleared"] == stats["unsearched"] == 0
    assert all("efetch" in u for u in calls)                   # nothing searched on no evidence


def test_search_pubmed_stops_requesting_once_rate_limited(monkeypatch):
    m = _load(monkeypatch, AI4SCI_CONTACT="")
    monkeypatch.setattr(m.time, "sleep", lambda s: None)
    ids = json.dumps({"esearchresult": {"idlist": [str(40000001 + i) for i in range(400)]}})
    calls = {"esearch": 0, "efetch": 0}

    def fake(url, **kw):
        kind = "efetch" if "efetch" in url else "esearch"
        calls[kind] += 1
        return (None, "ratelimit") if kind == "efetch" else (ids, "ok")

    monkeypatch.setattr(m, "fetch", fake)
    assert m.search_pubmed("protein design", retmax=400) == ([], "ratelimit")
    assert calls == {"esearch": 2, "efetch": 1}                # 3 batches were due; 1 was sent
    calls.update(esearch=0, efetch=0)

    def recent_limited(url, **kw):
        kind = "efetch" if "efetch" in url else "esearch"
        calls[kind] += 1
        if kind == "esearch" and "reldate" in url:
            return None, "blocked"
        return (ids, "ok") if kind == "esearch" else (_PUBMED_XML, "ok")

    monkeypatch.setattr(m, "fetch", recent_limited)
    assert m.search_pubmed("protein design", retmax=400) == ([], "blocked")
    assert calls == {"esearch": 2, "efetch": 0}


def test_pubmed_parser_dates_and_invalid_elocation(monkeypatch):
    m = _load(monkeypatch, AI4SCI_CONTACT="")

    def parse(xml):
        monkeypatch.setattr(m, "fetch", lambda url, **kw: (xml, "ok"))
        (rec,), _ = m._pubmed_fetch(["40000001"])
        return rec

    ahead = _PUBMED_XML.replace("<Year>2026</Year>", "<Year>2027</Year>").replace(
        "<ArticleTitle>", '<ArticleDate DateType="Electronic"><Year>2025</Year></ArticleDate><ArticleTitle>')
    assert parse(ahead)["year"] == 2025
    winter = _PUBMED_XML.replace("<Year>2026</Year>", "<MedlineDate>Winter 2025</MedlineDate>")
    assert parse(winter)["year"] == 2025
    own = '<ArticleId IdType="doi">10.1000/own.2026</ArticleId>'
    bad = _PUBMED_XML.replace(own, "").replace(
        "<Abstract>", '<ELocationID EIdType="doi" ValidYN="N">10.1000/BAD</ELocationID><Abstract>')
    assert parse(bad)["doi"] == ""
    two = _PUBMED_XML.replace(own, own + '<ArticleId IdType="doi">10.1000/second</ArticleId>')
    assert parse(two)["doi"] == "10.1000/own.2026"                   # the first DOI, not the last
    monkeypatch.setattr(m, "fetch", lambda url, **kw: ("<not xml", "ok"))
    assert m._pubmed_fetch(["1"]) == ([], "error")
    monkeypatch.setattr(m, "fetch", lambda url, **kw: (None, "ratelimit"))
    assert m._pubmed_fetch(["1"]) == ([], "ratelimit")


def test_openalex_recent_pass_is_relevance_ordered_and_gated(monkeypatch):
    # OpenAlex `search` matches full text. Sorted newest-first, the 2025+ request returned whatever
    # was published last (a food-chemistry review filed under research integrity). The recent request
    # must keep relevance order, and results nothing ties to the query must not reach the corpus.
    m = _load(monkeypatch, AI4SCI_CONTACT="")
    monkeypatch.setattr(m.time, "sleep", lambda s: None)
    urls = []
    on = {"title": "Detecting paper mills in the scientific literature", "abstract": "", "source": "openalex"}
    ai = {"title": "An unrelated title", "abstract": "We train a large language model.", "source": "openalex"}
    off = {"title": "Lentil and chickpea proteins in plant-based foods", "abstract": "A food chemistry view.",
           "source": "openalex"}

    def page(url):
        urls.append(url)
        return ([on, off] if len(urls) == 1 else [ai, off]), "ok"

    monkeypatch.setattr(m, "_openalex_page", page)
    recs, status = m.search_openalex("paper mills detection scientific literature")
    assert status == "ok" and recs == [on, ai]                 # topical match or AI signal; junk dropped
    assert m.GATE_DROPPED["openalex"] == 2
    assert "from_publication_date:2025-01-01" in urls[1] and "sort=" not in urls[1]
    # a rate-limited first request still reports the rate limit and makes no second request
    urls.clear()
    monkeypatch.setattr(m, "_openalex_page", lambda url: (urls.append(url) or [], "ratelimit"))
    assert m.search_openalex("anything at all here") == ([], "ratelimit") and len(urls) == 1


def test_prune_only_drops_records_openalex_alone_vouches_for(monkeypatch):
    m = _load(monkeypatch, AI4SCI_CONTACT="")
    cat = "30_research-integrity-governance"
    junk = {"title": "Lentil and chickpea proteins in plant-based foods", "abstract": "Food chemistry.",
            "source": "openalex", "categories": [cat]}
    recs = [
        junk,
        dict(junk, title="Junk but curated", landmark=True),             # a landmark is never dropped
        dict(junk, title="Junk but also on arXiv", arxiv_id="2601.00002"),  # another source returned it
        dict(junk, title="Junk but in PubMed", pmid="40000002"),
        dict(junk, title="Same text from arXiv", source="arxiv"),        # only OpenAlex records are judged
        dict(junk, title="A benchmark of LLM peer review", abstract=""),  # AI signal
        dict(junk, title="Matches an extra query", abstract="retraction cascades in citation networks"),
    ]
    kept, dropped = m.prune_off_topic(recs, {cat: ["retraction cascades citation networks"]})
    assert dropped == [junk] and len(kept) == 6
    # without the extra query file the last record has nothing tying it to its category
    kept, dropped = m.prune_off_topic(recs)
    assert [r["title"] for r in dropped] == [junk["title"], "Matches an extra query"]


def test_corpus_is_written_as_shards_and_read_back_in_order(monkeypatch, tmp_path):
    # GitHub refuses files over 100 MB and the single papers.json had reached 79 MB. The corpus is
    # stored as numbered shards; reading them back must give the same list in the same order.
    m = _load(monkeypatch)
    monkeypatch.setattr(m, "OUT", tmp_path)
    monkeypatch.setattr(m, "SHARD_SIZE", 3)
    recs = [{"title": f"Paper {i}", "abstract": "line one\nline two", "categories": ["x"]} for i in range(8)]
    (tmp_path / "papers.json").write_text(json.dumps(recs))          # the old single-file layout
    assert m.read_corpus() == recs                                   # ...is still read
    m.write_corpus(recs)
    names = sorted(f.name for f in tmp_path.glob("papers*.json"))
    assert names == ["papers-0001.json", "papers-0002.json", "papers-0003.json"]   # old file removed
    assert m.read_corpus() == recs
    assert all(len(json.loads(f.read_text())) <= 3 for f in tmp_path.glob("papers-*.json"))
    assert (tmp_path / "papers-0001.json").read_text().count("\n") == 5   # "[", three records, "]"
    m.write_corpus(recs[:2])                                         # a smaller corpus drops stale shards
    assert sorted(f.name for f in tmp_path.glob("papers*.json")) == ["papers-0001.json"]
    assert m.read_corpus() == recs[:2]


def test_arxiv_deep_pass_only_pages_while_results_are_full(monkeypatch):
    m = _load(monkeypatch)
    monkeypatch.setattr(m.time, "sleep", lambda s: None)
    calls = []

    def fake(query, start=0, **kw):
        calls.append(start)
        return [{"title": f"t{start}-{i}"} for i in range(100 if start < 100 else 40)], "ok"

    monkeypatch.setattr(m, "search_arxiv", fake)
    recs, status = m.search_arxiv_deep("q", pages=5)
    assert calls == [0, 100] and len(recs) == 140 and status == "ok"   # stops after a short page
    calls.clear()
    m.search_arxiv_deep("q", pages=1)
    assert calls == [0]                                                 # default: one request, as before
    monkeypatch.setattr(m, "search_arxiv", lambda q, start=0, **kw: ([], "ratelimit"))
    assert m.search_arxiv_deep("q", pages=3) == ([], "ratelimit")       # the breaker still sees it
    monkeypatch.undo()
    assert _load(monkeypatch).search_arxiv("of the") == ([], "ok")      # no usable terms: no request


def test_pubmed_retmax_knob_fetches_in_short_batches(monkeypatch):
    m = _load(monkeypatch, AI4SCI_PUBMED_RETMAX="200")
    monkeypatch.setattr(m.time, "sleep", lambda s: None)
    seen = {"retmax": [], "batches": []}
    monkeypatch.setattr(m, "_pubmed_ids", lambda term, extra="", retmax=50: (
        seen["retmax"].append(retmax) or [str(i) for i in range(200)], "ok"))
    monkeypatch.setattr(m, "_pubmed_fetch", lambda ids: (seen["batches"].append(len(ids)) or [{"pmid": i} for i in ids], "ok"))
    recs, status = m.search_pubmed("protein design")
    assert seen["retmax"] == [200, 200] and seen["batches"] == [150, 50] and len(recs) == 200


def test_rxiv_preprints_are_filed_under_their_best_two_categories(monkeypatch):
    # Generic ML words ("deep learning ... prediction") satisfied half of many queries' terms, so a
    # bioRxiv preprint was filed under 4.2 biomedical categories on average. The match now ranks
    # categories by field-specific terms and keeps at most two; what gets collected is unchanged.
    m = _load(monkeypatch)
    cats = {
        "12_bio": {"title": "t", "why": "w", "queries": ["deep learning protein structure prediction"]},
        "22_imm": {"title": "t", "why": "w", "queries": ["deep learning antibody epitope prediction"]},
        "24_prot": {"title": "t", "why": "w", "queries": ["machine learning enzyme design"]},
        "25_epi": {"title": "t", "why": "w", "queries": ["deep learning outbreak prediction"]},
    }
    monkeypatch.setattr(m, "CATEGORIES", cats)
    monkeypatch.setattr(m, "BIOMED_CATS", ("12_", "22_", "24_", "25_"))
    text = "Deep learning prediction of antibody epitope binding with a neural network; protein models."
    assert m._match_categories(text, list(cats)) == ["22_imm", "12_bio"]     # best first, capped at 2
    assert m._match_categories(text, list(cats), limit=9) == ["22_imm", "12_bio", "25_epi"]  # old reach
    assert m._match_categories("antibody epitope binding assay", list(cats)) == []   # AI gate unchanged
    recs = [
        {"source": "biorxiv", "title": text, "abstract": "", "categories": ["12_bio", "22_imm", "25_epi", "07_x"]},
        {"source": "arxiv", "title": text, "abstract": "", "categories": ["12_bio", "22_imm", "25_epi"]},
        {"source": "medrxiv", "title": "No AI words here", "abstract": "", "categories": ["25_epi"]},
    ]
    assert m.refile_rxiv(recs) == 1
    assert recs[0]["categories"] == ["07_x", "12_bio", "22_imm"]    # non-biomedical category kept
    assert recs[1]["categories"] == ["12_bio", "22_imm", "25_epi"]  # only rxiv records are re-filed
    assert recs[2]["categories"] == ["25_epi"]                      # nothing matches: left alone


# ---------------------------------------------------------------------------
# Corpus reads fail loud; corpus writes are atomic (a defect in the stored shard set must stop the
# run, never be read as "a smaller corpus" and then written back over the real one).
# ---------------------------------------------------------------------------
def _shard_env(monkeypatch, tmp_path, n=50, size=10):
    """A collector whose OUT is tmp_path, holding `n` records in shards of `size`."""
    m = _load(monkeypatch)
    monkeypatch.setattr(m, "OUT", tmp_path)
    monkeypatch.setattr(m, "CAT_DIR", tmp_path / "categories")
    monkeypatch.setattr(m, "SHARD_SIZE", size)
    recs = [{"title": f"Stored paper number {i}", "abstract": "a", "categories": ["11_overview-position"]}
            for i in range(n)]
    m.write_corpus(recs)
    return m, recs


def _snapshot(path):
    return {f.name: f.read_bytes() for f in sorted(path.rglob("*")) if f.is_file()}


def _no_network(monkeypatch, m):
    calls = []

    def boom(*a, **kw):
        calls.append(a)
        raise AssertionError("network request made")

    monkeypatch.setattr(m.urllib.request, "urlopen", boom)
    monkeypatch.setattr(m.time, "sleep", lambda s: None)
    return calls


def test_truncated_shard_stops_an_offline_run_and_touches_nothing(monkeypatch, tmp_path):
    m, _ = _shard_env(monkeypatch, tmp_path)
    shard = tmp_path / "papers-0003.json"
    shard.write_bytes(shard.read_bytes()[:200])
    before = _snapshot(tmp_path)
    monkeypatch.setenv("AI4SCI_OFFLINE", "1")
    with pytest.raises(SystemExit, match="papers-0003.json"):
        m.main()
    with pytest.raises(SystemExit, match="unreadable corpus shard"):
        m.load_existing({})
    assert _snapshot(tmp_path) == before


def test_backup_copy_beside_the_shards_is_ignored_and_never_costs_a_shard(monkeypatch, tmp_path):
    # '-' sorts before '.', so papers-0001-backup.json used to be read as a shard (duplicating 10
    # records) and the positional cleanup then deleted the freshly written papers-0005.json.
    m, recs = _shard_env(monkeypatch, tmp_path)
    (tmp_path / "papers-0001-backup.json").write_bytes((tmp_path / "papers-0001.json").read_bytes())
    assert [f.name for f in m.corpus_files()] == [f"papers-{i:04d}.json" for i in range(1, 6)]
    m.write_corpus(recs)
    assert (tmp_path / "papers-0005.json").exists() and (tmp_path / "papers-0001-backup.json").exists()
    got = m.read_corpus()
    assert got == recs and len({r["title"] for r in got}) == 50


def test_shards_are_ordered_by_number_not_by_name(monkeypatch, tmp_path):
    m, recs = _shard_env(monkeypatch, tmp_path, n=5, size=1)
    # a five-digit shard number sorts by name before papers-00002 would; integer order is what counts
    (tmp_path / "papers-0005.json").rename(tmp_path / "papers-00005.json")
    assert [f.name for f in m.corpus_files()][-1] == "papers-00005.json"
    assert m.read_corpus() == recs


def test_missing_middle_shard_stops_the_run(monkeypatch, tmp_path):
    m, _ = _shard_env(monkeypatch, tmp_path)
    (tmp_path / "papers-0003.json").unlink()
    before = _snapshot(tmp_path)
    with pytest.raises(SystemExit, match="papers-0003.json"):
        m.read_corpus()
    monkeypatch.setenv("AI4SCI_OFFLINE", "1")
    with pytest.raises(SystemExit):
        m.main()
    assert _snapshot(tmp_path) == before


def test_single_file_beside_shards_is_refused(monkeypatch, tmp_path):
    # corpus_files() used to return [papers.json] whenever it existed; the write then deleted the shards.
    m, _ = _shard_env(monkeypatch, tmp_path)
    (tmp_path / "papers.json").write_text("[]")
    before = _snapshot(tmp_path)
    with pytest.raises(SystemExit, match="papers.json"):
        m.corpus_files()
    with pytest.raises(SystemExit):
        m.read_corpus()
    monkeypatch.setenv("AI4SCI_REFILE_RXIV", "1")
    with pytest.raises(SystemExit):
        m.main()
    assert _snapshot(tmp_path) == before


def test_lone_legacy_single_file_still_loads(monkeypatch, tmp_path):
    m = _load(monkeypatch)
    monkeypatch.setattr(m, "OUT", tmp_path)
    recs = [{"title": "Legacy paper", "categories": ["11_overview-position"]}]
    (tmp_path / "papers.json").write_text(json.dumps(recs))
    assert m.read_corpus() == recs and m.load_existing({}) == 1


def test_shard_that_is_not_a_list_of_records_stops_the_run(monkeypatch, tmp_path):
    m, _ = _shard_env(monkeypatch, tmp_path)
    (tmp_path / "papers-0002.json").write_text(json.dumps({"title": "a dict, not a list"}))
    with pytest.raises(SystemExit, match="papers-0002.json"):
        m.read_corpus()
    (tmp_path / "papers-0002.json").write_text(json.dumps(["a string, not a record"]))
    with pytest.raises(SystemExit, match="papers-0002.json"):
        m.read_corpus()


def test_interrupted_write_leaves_the_stored_corpus_intact(monkeypatch, tmp_path):
    import pathlib

    m, recs = _shard_env(monkeypatch, tmp_path)
    new = [{"title": f"New paper {i}", "categories": ["11_overview-position"]} for i in range(60)]
    opened, real_open = [], pathlib.Path.open

    def flaky_open(self, mode="r", *a, **kw):
        if "w" in mode and self.name.startswith("papers-"):
            opened.append(self.name)
            if len(opened) == 3:
                raise KeyboardInterrupt        # the shell timeout kills the run mid-write
        return real_open(self, mode, *a, **kw)

    monkeypatch.setattr(pathlib.Path, "open", flaky_open)
    with pytest.raises(KeyboardInterrupt):
        m.write_corpus(new)
    monkeypatch.setattr(pathlib.Path, "open", real_open)
    assert m.read_corpus() == recs
    m.write_corpus(new)                         # the next run cleans up the half-written temp files
    assert m.read_corpus() == new
    assert not list(tmp_path.glob("*.tmp"))


# ---------------------------------------------------------------------------
# Every knob is validated before any work: a typo must never silently change what runs.
# ---------------------------------------------------------------------------
_KNOBS = ("AI4SCI_OFFLINE", "AI4SCI_QUERIES_ONLY", "AI4SCI_CROSSREF", "AI4SCI_REPAIR_PUBMED",
          "AI4SCI_PRUNE_OFFTOPIC", "AI4SCI_REFILE_RXIV", "AI4SCI_SOURCE", "AI4SCI_DEADLINE",
          "AI4SCI_ARXIV_PAGES", "AI4SCI_BIORXIV_PAGES", "AI4SCI_BIORXIV_DAYS", "AI4SCI_PUBMED_RETMAX",
          "AI4SCI_PRESLEEP", "AI4SCI_ARXIV_SLEEP", "AI4SCI_OPENALEX_SLEEP", "AI4SCI_S2_SLEEP",
          "AI4SCI_QUERIES", "AI4SCI_ONLY_CATS")


def _clean_collector(monkeypatch, tmp_path):
    for k in _KNOBS:
        monkeypatch.delenv(k, raising=False)
    m = _load(monkeypatch)
    out = tmp_path / "papers"
    monkeypatch.setattr(m, "OUT", out)
    monkeypatch.setattr(m, "CAT_DIR", out / "categories")
    return m, out, _no_network(monkeypatch, m)


@pytest.mark.parametrize("name,value", [
    ("AI4SCI_OFFLINE", "true"),
    ("AI4SCI_SOURCE", "arxv"),
    ("AI4SCI_SOURCE", ""),
    ("AI4SCI_QUERIES_ONLY", "1"),            # no AI4SCI_QUERIES: would run all built-in queries
    ("AI4SCI_ONLY_CATS", "99"),              # no category: would make only bioRxiv requests
    ("AI4SCI_ONLY_CATS", ","),               # names no prefix: would widen to every category
    ("AI4SCI_ONLY_CATS", " , "),
    ("AI4SCI_ARXIV_PAGES", "0"),
    ("AI4SCI_BIORXIV_PAGES", "-3"),
    ("AI4SCI_DEADLINE", "-5"),
    ("AI4SCI_ARXIV_SLEEP", "-1"),
    ("AI4SCI_OPENALEX_SLEEP", "nan"),
    ("AI4SCI_CROSSREF", "yes"),
    ("AI4SCI_QUERIES", "/nonexistent/queries.json"),
])
def test_bad_knob_stops_before_any_work(monkeypatch, tmp_path, name, value):
    m, out, calls = _clean_collector(monkeypatch, tmp_path)
    monkeypatch.setenv(name, value)
    with pytest.raises(SystemExit, match=name):
        m.main()
    assert calls == [] and not out.exists()


def test_knob_defaults_and_accepted_spellings(monkeypatch, tmp_path):
    m, _, _ = _clean_collector(monkeypatch, tmp_path)
    cfg = m.read_config()
    assert cfg.sources == {"arxiv", "openalex", "s2", "pubmed", "biorxiv"} and not cfg.offline
    assert cfg.arxiv_sleep == 8.0                      # 5 s locked the address out for 78 minutes
    assert (cfg.deadline, cfg.arxiv_pages, cfg.biorxiv_pages, cfg.biorxiv_days, cfg.pubmed_retmax) == \
        (540, 1, 120, 45, 50)
    monkeypatch.setenv("AI4SCI_SOURCE", "ALL")
    assert m.read_config().sources == cfg.sources
    monkeypatch.setenv("AI4SCI_SOURCE", " ArXiv , pubmed ")
    assert m.read_config().sources == {"arxiv", "pubmed"}
    monkeypatch.setenv("AI4SCI_DEADLINE", "")
    monkeypatch.setenv("AI4SCI_BIORXIV_PAGES", "")
    cfg = m.read_config()
    assert cfg.deadline == 540 and cfg.biorxiv_pages == 120
    monkeypatch.setenv("AI4SCI_ONLY_CATS", "12,16_")
    assert m.read_config().only == ["12", "16_"]


def test_offline_flag_still_rewrites_outputs_only(monkeypatch, tmp_path, capsys):
    m, out, calls = _clean_collector(monkeypatch, tmp_path)
    monkeypatch.setenv("AI4SCI_OFFLINE", "1")
    m.main()
    assert "OFFLINE mode" in capsys.readouterr().out and calls == []
    assert (out / "papers-0001.json").exists()


def test_repair_run_hints_at_a_longer_deadline_when_work_is_left(monkeypatch, tmp_path, capsys):
    m, out, calls = _clean_collector(monkeypatch, tmp_path)
    out.mkdir(parents=True)
    m.write_corpus([{"title": "Stored paper with a PMID", "authors": [], "year": 2025, "abstract": "", "venue": "",
                     "url": "", "doi": "", "pmid": "1", "categories": ["11_overview-position"]}])
    monkeypatch.setenv("AI4SCI_REPAIR_PUBMED", "1")
    monkeypatch.setattr(m, "repair_pubmed_ids", lambda recs, deadline_at: {
        "with_pmid": 1, "confirmed": 0, "repaired": 0, "cleared": 0, "unchecked": 0, "unsearched": 1,
        "abstract_fixed": 0, "abstract_cleared": 0})
    m.main()
    assert "larger AI4SCI_DEADLINE" in capsys.readouterr().out and calls == []


def test_pubmed_retmax_is_validated_on_direct_calls(monkeypatch):
    m = _load(monkeypatch, AI4SCI_PUBMED_RETMAX="0")
    monkeypatch.setattr(m.time, "sleep", lambda s: None)
    monkeypatch.setattr(m, "_pubmed_ids", lambda *a, **kw: ([], "ok"))
    with pytest.raises(SystemExit, match="AI4SCI_PUBMED_RETMAX"):
        m.search_pubmed("protein design")


def test_no_biomedical_category_skips_the_rxiv_phase(monkeypatch, tmp_path):
    m, out, calls = _clean_collector(monkeypatch, tmp_path)
    seen = []
    monkeypatch.setattr(m, "fetch_rxiv_recent", lambda *a, **kw: seen.append(a) or iter(()))
    monkeypatch.setattr(m, "search_arxiv", lambda *a, **kw: ([], "ok"))
    monkeypatch.setenv("AI4SCI_SOURCE", "biorxiv,arxiv")
    monkeypatch.setenv("AI4SCI_ONLY_CATS", "01")
    m.main()
    assert seen == [] and calls == []


def test_only_cats_unset_or_empty_means_no_filter(monkeypatch, tmp_path):
    m, _, _ = _clean_collector(monkeypatch, tmp_path)
    assert m.read_config().only == []
    monkeypatch.setenv("AI4SCI_ONLY_CATS", "")
    assert m.read_config().only == []
    monkeypatch.setenv("AI4SCI_ONLY_CATS", ",")
    with pytest.raises(SystemExit, match="AI4SCI_ONLY_CATS"):
        m.read_config()


def test_presleep_does_not_eat_the_deadline_and_config_is_printed(monkeypatch, tmp_path, capsys):
    # A fake clock that only moves when the collector sleeps: a 1000 s cool-down before a 100 s
    # deadline must leave the whole 100 s for requests (START restarts after the presleep).
    m, out, calls = _clean_collector(monkeypatch, tmp_path)
    clock = [0.0]
    monkeypatch.setattr(m.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(m.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    monkeypatch.setattr(m, "START", 0.0)
    left = []

    def deep(q, pages, sleep_s):
        left.append(m.time_left())
        return [], "ok"

    monkeypatch.setattr(m, "search_arxiv_deep", deep)
    monkeypatch.setattr(m, "search_arxiv", lambda *a, **kw: ([], "ok"))
    monkeypatch.setenv("AI4SCI_SOURCE", "arxiv")
    monkeypatch.setenv("AI4SCI_ONLY_CATS", "11_")
    monkeypatch.setenv("AI4SCI_DEADLINE", "100")
    monkeypatch.setenv("AI4SCI_PRESLEEP", "1000")
    m.main()
    printed = capsys.readouterr().out
    assert calls == [] and "Pre-sleep 1000s" in printed
    assert left and left[0] == pytest.approx(100.0)       # nothing spent yet when the first query runs
    assert "Effective config:" in printed and "deadline=100s" in printed


# ---------------------------------------------------------------------------
# Query terms and the on-topic gate
# ---------------------------------------------------------------------------
def test_arxiv_terms_keep_the_words_that_distinguish_a_query(monkeypatch):
    m = _load(monkeypatch)
    assert "ai" in m._arxiv_terms("Towards an AI co-scientist")
    assert "ai" in m._arxiv_terms("A Survey of AI Scientists")
    terms = m._arxiv_terms("AlphaEvolve: A coding agent for scientific and algorithmic discovery")
    assert "alphaevolve" in terms and not any(":" in t for t in terms)
    terms = m._arxiv_terms("machine learning data assimilation observations weather initial state")
    assert len(terms) <= 6 and {"data", "assimilation", "state"} <= set(terms)
    assert m._arxiv_terms("3D protein structure ML") == ["3d", "protein", "structure", "ml"]
    assert "co" not in m._arxiv_terms("Towards an AI co-scientist")   # lower-case 2-letter: noise
    assert m._arxiv_terms("end-to-end autonomous lab")[0] == "end"


def test_search_arxiv_sends_the_cleaned_terms(monkeypatch):
    m = _load(monkeypatch)
    urls = []
    monkeypatch.setattr(m, "fetch", lambda url, **kw: (urls.append(url) or None, "error"))
    m.search_arxiv("AlphaEvolve: A coding agent")
    q = m.urllib.parse.unquote(urls[0].split("search_query=")[1].split("&")[0])
    assert q == "all:alphaevolve AND all:coding AND all:agent"


@pytest.mark.parametrize("title,expected", [
    ("Hallmark of enrollment fulfillment", False),      # 'llm' inside words
    ("Hawai-i volcano monitoring", False),              # 'ai-' inside a word
    ("LLMs for chemistry", True),
    ("ChatGPT in the clinic", True),
    ("An AI-driven lab", True),
    ("Random forest crop yield xgboost", True),
    ("Foundational and world models in SciML", True),
])
def test_on_topic_signals_are_whole_words(monkeypatch, title, expected):
    m = _load(monkeypatch)
    assert m.on_topic({"title": title, "abstract": ""}, []) is expected


def test_terms_hit_counts_whole_words_and_needs_a_field_term(monkeypatch):
    m = _load(monkeypatch)
    q = "human behavior cognition modeling"
    assert not m._terms_hit(" a study of human behavioral ecology ", q)   # 'behavior' in 'behavioral'
    assert m._terms_hit(" human behaviors and cognition ", q)               # a plural still counts
    # a text sharing only the generic words of a query is not tied to it
    assert not m._terms_hit(" a machine learning model for traffic ",
                            "machine learning model protein folding")
    assert m._terms_hit(" machine learning for protein folding ", "machine learning protein folding")


def test_main_runs_each_query_once_however_it_is_spelled(monkeypatch, tmp_path):
    m, out, calls = _clean_collector(monkeypatch, tmp_path)
    f = tmp_path / "q.json"
    f.write_text(json.dumps([
        {"category": "01_autonomous-ai-scientists", "query": "end-to-end autonomous research agent"},
        {"category": "01_autonomous-ai-scientists", "query": "End to end autonomous research agent"},
        {"category": "02_hypothesis-generation", "query": "end to end autonomous research agent"},
    ]))
    seen = []
    monkeypatch.setattr(m, "search_arxiv_deep", lambda q, pages, sleep_s: (seen.append(q) or [], "ok"))
    monkeypatch.setattr(m, "search_arxiv", lambda *a, **kw: ([], "ok"))
    for k, v in {"AI4SCI_SOURCE": "arxiv", "AI4SCI_QUERIES": str(f), "AI4SCI_QUERIES_ONLY": "1"}.items():
        monkeypatch.setenv(k, v)
    m.main()
    assert seen == ["end-to-end autonomous research agent", "end to end autonomous research agent"]
    assert calls == []


# ---------------------------------------------------------------------------
# Query files: validation and named papers as exact-title lookups
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad", [
    {"category": "12_biology-genomics", "query": None},
    {"category": "12_biology-genomics", "query": ["a", "b"]},
    {"category": "12_biology-genomics"},
    {"category": "12_biology-genomics", "query": "   "},
    {"category": "12_biology-genomics", "query": "protein folding", "landmark": "yes"},
    "12_biology-genomics: protein folding",
])
def test_query_file_items_are_validated(monkeypatch, tmp_path, bad):
    m = _load(monkeypatch)
    f = tmp_path / "q.json"
    f.write_text(json.dumps([{"category": "12_biology-genomics", "query": "protein folding"}, bad]))
    with pytest.raises(SystemExit, match="item 1"):
        m.load_extra_queries(str(f))


def test_named_papers_are_split_from_keyword_queries(monkeypatch, tmp_path):
    m = _load(monkeypatch)
    f = tmp_path / "q.json"
    f.write_text(json.dumps([
        {"category": "01_autonomous-ai-scientists", "query": "autonomous lab agents", "landmark": False},
        {"category": "01_autonomous-ai-scientists", "query": "Towards an AI co-scientist", "landmark": True},
        {"category": "12_biology-genomics", "query": "protein language model design"},
    ]))
    every = m.load_extra_queries(str(f))
    assert len(every) == 3                                   # the default keeps today's shape
    assert m.load_extra_queries(str(f), include_titles=False) == [
        ("01_autonomous-ai-scientists", "autonomous lab agents"),
        ("12_biology-genomics", "protein language model design")]
    assert m.load_title_queries(str(f)) == [("01_autonomous-ai-scientists", "Towards an AI co-scientist")]
    monkeypatch.setenv("AI4SCI_QUERIES", str(f))
    cfg = m.read_config()
    assert len(cfg.extra) == 2 and cfg.titles == [("01_autonomous-ai-scientists", "Towards an AI co-scientist")]


def _title_cfg(m):
    return m.Config(arxiv_sleep=0.0, openalex_sleep=0.0)


def test_title_phase_merges_only_the_exact_title(monkeypatch):
    m = _load(monkeypatch)
    monkeypatch.setattr(m.time, "sleep", lambda s: None)
    title = "AlphaEvolve: A coding agent for scientific and algorithmic discovery"

    def rec(t, src, **kw):
        return dict({"title": t, "authors": [], "year": 2025, "abstract": "", "venue": "", "url": "",
                     "doi": "", "arxiv_id": "", "citations": None, "source": src}, **kw)

    asked = []
    monkeypatch.setattr(m, "search_arxiv_title", lambda t: (asked.append(("arxiv", t)) or [
        rec("A coding agent for algorithmic discovery", "arxiv", arxiv_id="2506.00001"),
        rec("AlphaEvolve: a coding agent for scientific and algorithmic discovery.", "arxiv",
            arxiv_id="2506.13131"),
        rec("Correction: AlphaEvolve: A coding agent for scientific and algorithmic discovery", "arxiv",
            arxiv_id="2506.00002")], "ok"))
    monkeypatch.setattr(m, "search_openalex_title", lambda t: (asked.append(("openalex", t)) or [], "ok"))
    index = {}
    counts = m.run_title_phase(index, [("01_autonomous-ai-scientists", title)], {"arxiv", "openalex"},
                               _title_cfg(m))
    recs = {id(r): r for r in index.values()}.values()
    assert [r["arxiv_id"] for r in recs] == ["2506.13131"]
    assert next(iter(recs))["categories"] == {"01_autonomous-ai-scientists"}
    assert counts == {"found": 1, "present": 0, "not_found": 0, "unanswered": 0}
    assert [a for a, _ in asked] == ["arxiv", "openalex"]


def test_title_phase_makes_no_request_for_a_stored_title(monkeypatch):
    m = _load(monkeypatch)
    asked = []
    monkeypatch.setattr(m, "search_arxiv_title", lambda t: (asked.append(t) or [], "ok"))
    monkeypatch.setattr(m, "search_openalex_title", lambda t: (asked.append(t) or [], "ok"))
    index = {}
    m.merge(index, {"title": "Towards an AI co-scientist", "source": "arxiv", "arxiv_id": "2502.18864"},
            "01_autonomous-ai-scientists")
    counts = m.run_title_phase(index, [("02_hypothesis-generation", "Towards an AI Co-Scientist")],
                               {"arxiv", "openalex"}, _title_cfg(m))
    assert asked == [] and counts["present"] == 1


def test_title_phase_counts_unanswered_and_stops_asking_a_refusing_source(monkeypatch):
    m = _load(monkeypatch)
    monkeypatch.setattr(m.time, "sleep", lambda s: None)
    asked = []
    monkeypatch.setattr(m, "search_arxiv_title", lambda t: (asked.append(t) or [], "blocked"))
    titles = [("01_autonomous-ai-scientists", f"A named paper about topic number {i}") for i in range(3)]
    counts = m.run_title_phase({}, titles, {"arxiv"}, _title_cfg(m))
    assert len(asked) == 1 and counts == {"found": 0, "present": 0, "not_found": 0, "unanswered": 3}


def test_main_runs_named_papers_as_title_lookups_not_keyword_searches(monkeypatch, tmp_path, capsys):
    m, out, calls = _clean_collector(monkeypatch, tmp_path)
    f = tmp_path / "q.json"
    f.write_text(json.dumps([
        {"category": "01_autonomous-ai-scientists", "query": "autonomous lab agents chemistry"},
        {"category": "01_autonomous-ai-scientists", "query": "A wholly hypothetical named paper title",
         "landmark": True},
    ]))
    keyword, titled = [], []
    monkeypatch.setattr(m, "search_arxiv_deep", lambda q, pages, sleep_s: (keyword.append(q) or [], "ok"))
    monkeypatch.setattr(m, "search_arxiv", lambda q, **kw: (keyword.append(q) or [], "ok"))
    monkeypatch.setattr(m, "search_arxiv_title", lambda t: (titled.append(t) or [], "ok"))
    for k, v in {"AI4SCI_SOURCE": "arxiv", "AI4SCI_QUERIES": str(f), "AI4SCI_QUERIES_ONLY": "1"}.items():
        monkeypatch.setenv(k, v)
    m.main()
    assert titled == ["A wholly hypothetical named paper title"]
    assert keyword == ["autonomous lab agents chemistry"] * 2           # relevance + newest-first
    assert "1 not found" in capsys.readouterr().out and calls == []


# ---------------------------------------------------------------------------
# Maintenance modes read and write the corpus once
# ---------------------------------------------------------------------------
def _maintenance_corpus(m):
    bio = [c for c in m.CATEGORIES if c.startswith(m.BIOMED_CATS)]
    return [
        {"title": "Lentil and chickpea proteins in plant-based foods", "authors": ["A. Cook"], "year": 2024,
         "abstract": "Food chemistry of legumes.", "venue": "Food Chem", "url": "https://doi.org/10.1000/lentil",
         "doi": "10.1000/lentil", "arxiv_id": "", "citations": 3, "source": "openalex", "landmark": False,
         "categories": ["30_research-integrity-governance"]},
        _LLM_REVIEW,
        dict(_RXIV, year=2026, categories=bio),
        _GNN,
    ]


_LLM_REVIEW = {
    "title": "A benchmark of LLM peer review", "authors": ["B. Reviewer"], "year": 2025,
    "abstract": "We test large language models as reviewers.", "venue": "J Integrity",
    "url": "https://doi.org/10.1000/llmreview", "doi": "10.1000/llmreview", "arxiv_id": "", "citations": 10,
    "source": "openalex", "landmark": False, "categories": ["30_research-integrity-governance"]}
_RXIV = {
    "title": "Deep learning predicts single-cell gene expression from chromatin accessibility",
    "authors": ["C. Cell"], "year": 2025,
    "abstract": "A deep learning model trained on single-cell multiome data predicts gene expression and "
                "regulatory elements from chromatin accessibility, aiding genomics and drug discovery.",
    "venue": "biorxiv (bioinformatics)", "url": "https://doi.org/10.1101/2025.07.29.667369",
    "doi": "10.1101/2025.07.29.667369", "arxiv_id": "", "pmid": "", "citations": None, "source": "biorxiv",
    "landmark": False, "categories": ["12_biology-genomics", "22_immunology-infectious-disease"]}
_GNN = {
    "title": "Graph neural networks for crystal property prediction", "authors": ["D. Crystal"], "year": 2025,
    "abstract": "Message passing on crystal graphs.", "venue": "arXiv (cond-mat)",
    "url": "https://arxiv.org/abs/2501.00001", "doi": "", "arxiv_id": "2501.00001", "citations": None,
    "source": "arxiv", "landmark": False, "categories": ["13_chemistry-materials"]}


def test_prune_and_refile_read_once_and_write_once_before_the_outputs(monkeypatch, tmp_path, capsys):
    m, out, calls = _clean_collector(monkeypatch, tmp_path)
    out.mkdir(parents=True)
    m.write_corpus(_maintenance_corpus(m))
    reads, writes = [], []
    real_read, real_write = m.read_corpus, m.write_corpus
    monkeypatch.setattr(m, "read_corpus", lambda: reads.append(1) or real_read())
    monkeypatch.setattr(m, "write_corpus", lambda recs: writes.append(len(recs)) or real_write(recs))
    monkeypatch.setenv("AI4SCI_PRUNE_OFFTOPIC", "1")
    monkeypatch.setenv("AI4SCI_REFILE_RXIV", "1")
    m.main()
    printed = capsys.readouterr().out
    assert "dropped 1 OpenAlex-only" in printed and "Re-filed 1 bioRxiv/medRxiv" in printed
    assert len(reads) == 1 and len(writes) == 2 and calls == []
    # Snapshot of what the code before this change wrote (three writes, three reads) for this corpus:
    # the off-topic record pruned, the preprint re-filed to two categories with its DOI's year.
    final = [r for r in real_read() if r.get("source") != "curated"]
    assert final == [_LLM_REVIEW, _RXIV, _GNN]
    assert len(real_read()) == 3 + len(m.LANDMARKS)


# ---------------------------------------------------------------------------
# Generated reading lists and README
# ---------------------------------------------------------------------------
def test_write_outputs_labels_and_generated_readme(monkeypatch, tmp_path):
    m, out, _ = _clean_collector(monkeypatch, tmp_path)
    (out / "categories").mkdir(parents=True)
    cat = "12_biology-genomics"
    recs = [
        {"title": "A cited *star* paper with k_B T", "authors": ["E. Cited"], "year": 2024, "abstract": "x",
         "venue": "Nature", "url": "", "doi": "10.1000/cited", "arxiv_id": "", "citations": 1234,
         "source": "openalex", "categories": [cat]},
        {"title": "An arXiv preprint without citations", "authors": ["F. Pre"], "year": 2025, "abstract": "",
         "venue": "arXiv (q-bio)", "url": "", "doi": "", "arxiv_id": "2501.00002", "citations": None,
         "source": "arxiv", "categories": [cat]},
        {"title": "A PubMed journal article without citations", "year": 2025, "abstract": "",
         "venue": "J Biol", "url": "", "doi": "10.1000/pm", "pmid": "40000009", "citations": None,
         "source": "pubmed", "categories": [cat]},                       # no 'authors' key at all
    ]
    m.write_outputs(recs)
    assert (out / "papers-0001.json").exists() and (out / "papers.csv").exists()
    assert set(json.loads((out / "categories.json").read_text(encoding="utf-8"))) == set(m.CATEGORIES)
    assert (out / "papers.csv").read_text(encoding="utf-8").splitlines()[0] == \
        "title,year,citations,venue,categories,url,doi,arxiv_id,authors"
    lines = (out / "categories" / f"{cat}.md").read_text(encoding="utf-8").splitlines()

    def meta_line(title):
        return lines[next(i for i, ln in enumerate(lines) if ln.startswith("### ") and title in ln) + 1]

    assert "preprint" not in meta_line("A PubMed journal article") and "citations n/a" in meta_line(
        "A PubMed journal article")
    assert "preprint" in meta_line("An arXiv preprint")
    assert "1,234 citations" in meta_line("A cited")
    assert any(ln.startswith("### ") and r"\*star\*" in ln and r"k\_B" in ln for ln in lines)
    readme = (out / "README.md").read_text(encoding="utf-8")
    assert "AI4SCI_OFFLINE=1" in readme and "Crossref" in readme
    rows = [ln for ln in readme.splitlines() if ln.startswith("| ") and "categories/" in ln]
    assert len(rows) == len(m.CATEGORIES)
    assert not any(ln.split("|")[1].strip() == "" for ln in rows)        # every row names a group
    # plain text: no symbol markers or arrows; the README names the data notice and the provenance keys
    for text in (readme, "\n".join(lines)):
        assert not set("\u2b50\u2605\u2192\u00b7") & set(text)
    assert f"]({m.DATA_NOTICE})" in readme and "`abstract_source`" in readme and "`license`" in readme
    assert "AISCI_CORPUS=../papers/papers.json" in readme


def test_reading_list_links_skip_a_url_that_repeats_the_doi(monkeypatch, tmp_path):
    """The record's url is printed as [link] only when it differs from the DOI and arXiv links."""
    m, out, _ = _clean_collector(monkeypatch, tmp_path)
    (out / "categories").mkdir(parents=True)
    cat = "12_biology-genomics"
    recs = [
        {"title": "Url equals doi", "year": 2020, "abstract": "", "venue": "Nature",
         "url": "https://doi.org/10.1000/Same", "doi": "10.1000/same", "arxiv_id": "", "citations": 5,
         "source": "openalex", "categories": [cat]},
        {"title": "Url differs", "year": 2021, "abstract": "", "venue": "J",
         "url": "https://pubmed.ncbi.nlm.nih.gov/1/", "doi": "10.1000/other", "arxiv_id": "",
         "citations": 4, "source": "pubmed", "categories": [cat],
         "authors": [f"A{i}" for i in range(14)]},
    ]
    m.write_outputs(recs)
    lines = (out / "categories" / f"{cat}.md").read_text(encoding="utf-8").splitlines()

    def link_line(title):
        return lines[next(i for i, ln in enumerate(lines) if ln.startswith("### ") and title in ln) + 2]

    assert link_line("Url equals doi") == "[doi](https://doi.org/10.1000/same)"
    assert link_line("Url differs") == ("[link](https://pubmed.ncbi.nlm.nih.gov/1/), "
                                         "[doi](https://doi.org/10.1000/other)")
    readme = (out / "README.md").read_text(encoding="utf-8")
    assert "parsers keep at most 12 names; 1 record lists more" in readme
