"""Offline checks for the collector's dedup identity (merge, norm_title, landmarks, reload)."""
from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

COLLECTOR = Path(__file__).resolve().parents[2] / "collect_papers.py"
CAT = "11_overview-position"


def _load(monkeypatch, **env):
    monkeypatch.delenv("AI4SCI_CONTACT", raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    spec = importlib.util.spec_from_file_location("collect_papers_under_test", COLLECTOR)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rec(title, **kw):
    r = {"title": title, "authors": [], "year": None, "abstract": "", "venue": "", "url": "",
         "doi": "", "arxiv_id": "", "citations": None, "source": "arxiv"}
    r.update(kw)
    return r


def _run(m, *recs, cat=CAT):
    index = {}
    for r in recs:
        m.merge(index, dict(r), cat)
    return index


def _uniq(index):
    seen, out = set(), []
    for r in index.values():
        if id(r) not in seen:
            seen.add(id(r))
            out.append(r)
    return out


def test_non_latin_titles_keep_their_letters(monkeypatch):
    # norm_title kept only [a-z0-9]: every Chinese title normalised to '' and two different papers
    # merged into one record carrying the second one's abstract.
    m = _load(monkeypatch)
    assert m.norm_title("机器学习用于材料发现") != ""
    assert m.norm_title("Ψ-Net") != m.norm_title("Net")
    assert m.norm_title("L2R²") == m.norm_title("L2R2")              # NFKC folds compatibility forms
    a = _rec("机器学习用于材料发现", doi="10.1/zh-a", abstract="first", source="openalex")
    b = _rec("深度学习用于蛋白质结构预测", doi="10.1/zh-b", abstract="second", source="openalex")
    recs = _uniq(_run(m, a, b))
    assert len(recs) == 2 and {r["abstract"] for r in recs} == {"first", "second"}


def test_short_generic_title_needs_matching_ids(monkeypatch):
    m = _load(monkeypatch)
    ed_a = _rec("Editorial", doi="10.1/a", source="openalex")
    ed_b = _rec("Editorial", doi="10.1/b", source="openalex")
    index = _run(m, ed_a, ed_b, dict(ed_b, abstract="the second editorial again"))
    recs = _uniq(index)
    assert len(recs) == 2
    assert index["doi:10.1/b"]["abstract"] == "the second editorial again"
    assert index["doi:10.1/a"]["abstract"] == ""


def test_same_title_years_apart_is_not_the_same_paper(monkeypatch):
    # The FNO landmark (arXiv 2020) absorbed an SSRN notebook of 2024 with the same title: its
    # abstract, DOI and citation count.
    m = _load(monkeypatch)
    t = "Fourier Neural Operator for Parametric Partial Differential Equations"
    fno = _rec(t, arxiv_id="2010.08895", year=2020, abstract="The classical development of neural networks",
               citations=None)
    ssrn = _rec(t, doi="10.2139/ssrn.4944664", year=2024, citations=1, source="openalex",
                abstract="A notebook-first data science project asking a deliberately narrow question " * 3)
    index = _run(m, fno, ssrn)
    assert len(_uniq(index)) == 2
    got = index["arx:2010.08895"]
    assert got["abstract"].startswith("The classical") and got["doi"] == "" and got["citations"] is None


def test_preprint_and_journal_version_merge_and_keep_the_preprint_abstract(monkeypatch):
    m = _load(monkeypatch)
    t = "MatterGen: a generative model for inorganic materials design"
    pre = _rec(t, arxiv_id="2312.03687", doi="10.48550/arxiv.2312.03687", year=2023,
               abstract="A preprint abstract.")
    pub = _rec(t, doi="10.1038/s41586-025-08628-5", year=2025, citations=300, source="openalex",
               abstract="A much longer journal abstract that a title match must not adopt over the other.")
    recs = _uniq(_run(m, pre, pub))
    assert len(recs) == 1
    r = recs[0]
    assert r["abstract"] == "A preprint abstract." and r["citations"] == 300
    assert r["sources"] == {"arxiv", "openalex"}


def test_datacite_arxiv_doi_is_the_arxiv_id(monkeypatch):
    m = _load(monkeypatch)
    a = _rec("SciBench: Evaluating College-Level Scientific Problem-Solving Abilities", arxiv_id="2307.10635")
    b = _rec("SciBench: college level scientific problem solving (DataCite title)",
             doi="10.48550/arXiv.2307.10635", source="openalex")
    assert len(_uniq(_run(m, a, b))) == 1
    # ...and a DataCite-only record gets its arxiv_id filled
    (r,) = _uniq(_run(m, b))
    assert r["arxiv_id"] == "2307.10635"
    assert m._ids({"doi": "10.48550/ARXIV.2307.10635V2"})[1] == "2307.10635"


def test_a_bridge_record_never_puts_one_id_on_two_records(monkeypatch, tmp_path):
    from aiscience.knowledge import ingest

    m = _load(monkeypatch)
    monkeypatch.setattr(m, "OUT", tmp_path)
    a = _rec("Paper one on graph networks for materials", doi="10.1/one", source="openalex")
    b = _rec("Paper two on equivariant force fields", arxiv_id="2401.00001")
    bridge = _rec("Paper one on graph networks for materials", doi="10.1/one", arxiv_id="2401.00001")
    p = _rec("Paper three on single cell perturbation", pmid="40000001", source="pubmed")
    pbridge = _rec("Paper one on graph networks for materials", doi="10.1/one", pmid="40000001")
    recs = _uniq(_run(m, a, b, bridge, p, pbridge))
    assert len(recs) == 3
    for key in ("arxiv_id", "doi", "pmid"):
        vals = [r[key] for r in recs if r.get(key)]
        assert len(vals) == len(set(vals)), key
    out = []
    for r in recs:
        r = dict(r, categories=sorted(r["categories"]))
        r.pop("sources")
        out.append(r)
    m.write_corpus(out)
    assert len(ingest.load_corpus(tmp_path / "papers.json")) == len(out)


def test_citations_take_the_larger_count(monkeypatch):
    m = _load(monkeypatch)
    t = "Highly accurate protein structure prediction with AlphaFold"
    (r,) = _uniq(_run(m, _rec(t, doi="10.1038/x", citations=0), _rec(t, doi="10.1038/x", citations=5000)))
    assert r["citations"] == 5000
    (r,) = _uniq(_run(m, _rec(t, doi="10.1038/x", citations=5000), _rec(t, doi="10.1038/x", citations=0)))
    assert r["citations"] == 5000


def test_id_less_title_twins_years_apart_take_separate_slots(monkeypatch):
    m = _load(monkeypatch)
    t = "A long and specific title about protein language models"
    index = _run(m, _rec(t, year=2018, abstract="old"), _rec(t, year=2025, abstract="new"),
                 _rec(t, year=2025, citations=7))
    recs = _uniq(index)
    assert len(recs) == 2
    new = next(r for r in recs if r["year"] == 2025)
    assert new["citations"] == 7 and new["abstract"] == "new"
    assert {"ttl:" + m.norm_title(t), "ttl:" + m.norm_title(t) + "#2"} <= set(index)


def test_record_another_source_returned_is_not_pruned(monkeypatch, tmp_path):
    m = _load(monkeypatch)
    cat = "30_research-integrity-governance"
    junk = dict(title="Lentil and chickpea proteins in plant-based foods", abstract="Food chemistry.")
    index = _run(m, _rec(source="openalex", doi="10.1101/2025.01.01.000001", **junk),
                 _rec(source="biorxiv", doi="10.1101/2025.01.01.000001", **junk), cat=cat)
    (r,) = _uniq(index)
    r = dict(r, categories=sorted(r["categories"]), sources=sorted(r["sources"]))
    kept, dropped = m.prune_off_topic([r])
    assert dropped == [] and kept == [r]


def test_landmarks_are_real_records(monkeypatch):
    m = _load(monkeypatch)
    index = {}
    m.seed_landmarks(index)
    recs = _uniq(index)
    assert len(recs) == len(m.LANDMARKS)
    assert not any("Various" in r["authors"] for r in recs)
    for r in recs:
        mm = re.match(r"(\d\d)(\d\d)\.", r["arxiv_id"] or "")
        if mm:
            assert abs(2000 + int(mm.group(1)) - r["year"]) <= 2, r["title"]


def _main_offline(monkeypatch, m):
    for k in list(__import__("os").environ):
        if k.startswith("AI4SCI_"):
            monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("AI4SCI_OFFLINE", "1")
    m.main()
    return m.read_corpus()


def test_reload_is_stable(monkeypatch, tmp_path):
    m = _load(monkeypatch)
    out = tmp_path / "papers"
    out.mkdir()
    monkeypatch.setattr(m, "OUT", out)
    monkeypatch.setattr(m, "CAT_DIR", out / "categories")
    t = "A long and specific title about protein language models"
    stored = [
        _rec(t, year=2018, abstract="old", categories=[CAT]),
        _rec(t, year=2025, abstract="new", categories=[CAT, "12_biology-genomics"]),
        _rec("Editorial", doi="10.1/a", source="openalex", categories=[CAT]),
        _rec("Editorial", doi="10.1/b", source="openalex", categories=[CAT]),
        _rec("Paper two on equivariant force fields", arxiv_id="2401.00001", doi="10.48550/arxiv.2401.00001",
             categories=[CAT]),
        _rec("Lentil and chickpea proteins", doi="10.1101/x", source="openalex",
             sources=["biorxiv", "openalex"], categories=[CAT]),
    ]
    m.write_corpus(stored)
    first = _main_offline(monkeypatch, m)
    second = _main_offline(monkeypatch, m)
    assert first == second
    assert len(first) == len(stored) + len(m.LANDMARKS)
    lentil = next(r for r in first if r["title"].startswith("Lentil"))
    assert lentil["sources"] == ["biorxiv", "openalex"]
    assert all("_keys" not in r for r in first)
    assert all("sources" not in r or len(r["sources"]) > 1 for r in first)
    assert json.loads(json.dumps(first)) == first
