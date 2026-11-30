"""Offline checks for the public corpus export (tools/export_public_corpus.py) and for the collector
writers it reuses (write_corpus / write_outputs / write_readme with an output directory and
abstracts=False). Everything is written under tmp directories; no network."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
COLLECTOR = ROOT / "collect_papers.py"
EXPORTER = ROOT / "tools" / "export_public_corpus.py"
CATS = ("01_autonomous-ai-scientists", "13_chemistry-materials")
LONG = "Long abstract sentence about catalysts and molecules. " * 15        # > 600 chars: truncated excerpt


def _fixture_records():
    """A small corpus touching every writer branch: a landmark, a long and a short abstract, a blank
    one, a missing 'authors' key, non-ASCII text, markdown characters, the per-record provenance keys
    (abstract_source, license) and an unknown key."""
    a, b = CATS
    return [
        {"title": "A landmark *agent* paper", "authors": ["A. One", "B. Two"], "year": 2024,
         "abstract": "An autonomous agent forms hypotheses.", "venue": "Nature", "url": "https://x.org/1",
         "doi": "10.1000/lm", "arxiv_id": "", "citations": 1500, "source": "openalex", "landmark": True,
         "categories": [a]},
        {"title": "Catalyst screening with k_B T priors", "authors": [f"Author {i}" for i in range(9)],
         "year": 2025, "abstract": LONG, "venue": "arXiv (physics)", "url": "", "doi": "",
         "arxiv_id": "2501.00001", "citations": None, "source": "arxiv", "landmark": False,
         "categories": [a, b], "abstract_source": "arxiv"},
        {"title": "Résumé of molecular dynamics — a survey", "year": 2023, "abstract": "Short.",
         "venue": "J Chem", "url": "", "doi": "10.1000/md", "pmid": "40000001", "citations": 12,
         "source": "pubmed", "landmark": False, "categories": [b], "abstract_source": "pubmed"},
        {"title": "A bioRxiv preprint without an abstract", "authors": ["C. Three"], "year": 2026,
         "abstract": "", "venue": "bioRxiv", "url": "", "doi": "10.1101/2026.01.01.000001", "arxiv_id": "",
         "citations": None, "source": "biorxiv", "landmark": False, "categories": [b],
         "license": "cc_by", "unknown_key": {"kept": 1}},
    ]


def _collector(monkeypatch, out=None):
    spec = importlib.util.spec_from_file_location("collect_papers_public_export", COLLECTOR)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    monkeypatch.setattr(m, "CATEGORIES", {c: m.CATEGORIES[c] for c in CATS})
    monkeypatch.setattr(m, "SHARD_SIZE", 2)
    if out is not None:
        monkeypatch.setattr(m, "OUT", out)
        monkeypatch.setattr(m, "CAT_DIR", out / "categories")
    return m


def _tree(d: Path):
    """{relative path: sha256} of every file under d."""
    return {str(p.relative_to(d)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(d.rglob("*")) if p.is_file()}


def _exporter():
    spec = importlib.util.spec_from_file_location("export_public_corpus_under_test", EXPORTER)
    ex = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ex)
    return ex


# sha256 of every file the collector's default writers produce from _fixture_records() (CATEGORIES
# narrowed to CATS, SHARD_SIZE 2). The default call and the call with an explicit output directory
# must both write exactly these bytes. A deliberate change to the generated text (README, reading
# lists, category scopes) changes them: regenerate by writing the fixture with write_outputs and
# hashing. The shards and papers.csv hold no template text and should not change with it.
PRE_CHANGE = {
    "README.md": "334c3e40df0092dd9c233f48b2b7043655e88a3d73cfb65b52e9f20d4cb90983",
    "categories/01_autonomous-ai-scientists.md": "77604744c598d29c91c4099c99c6e5a204fabbf830b50027a6634f8e167cc0e3",
    "categories/13_chemistry-materials.md": "b36ed73534b0e6e85142685fcf3b1f04cb75a92b33597bc77dbb7d35d09bbdb3",
    "categories.json": "9b57e87334922f90fb4acbc2c817d6c4b6210ff9a5bab20e3e53fb01ef2ba7ef",
    "papers-0001.json": "0d268986225d11f3c59b2d572209c6f1e5f0d8b563bd4945f64610698b2f13c2",
    "papers-0002.json": "9a114a6de4c287f36d1ac169a2cac45bdfd25b06b9cf52b373cfd5f4e6b12c60",
    "papers.csv": "286159b6a8d6002aee88db3f94f54243b77dbf723156d4c07ecacd13fe89720f",
}


def _source(monkeypatch, tmp_path):
    """A private corpus directory written by the collector's default writers, with two collections,
    their README and a query list; returns (collector, src)."""
    src = tmp_path / "private" / "papers"
    (src / "categories").mkdir(parents=True)
    m = _collector(monkeypatch, src)
    m.write_outputs(_fixture_records())
    coll = src / "collections"
    coll.mkdir()
    rows = [{"title": "Collected paper one", "abstract": "Collected abstract text.", "year": 2024,
             "authors": ["Y. C."], "collection": "group-a", "topics": ["nlp"]},
            {"title": "Collected paper two", "abstract": "", "year": 2023, "collection": "group-a"}]
    (coll / "group-a.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    (coll / "group-b.json").write_text(json.dumps([{"title": "Ünïcode", "abstract": "Texte."}], indent=1,
                                                  ensure_ascii=False), encoding="utf-8")
    (coll / "README.md").write_text("# Author collections\n", encoding="utf-8")
    (src / m.DATA_NOTICE).write_text("# Data notice\n\nCC0 for the compilation.\n", encoding="utf-8")
    (src / "branch-queries.json").write_text(json.dumps([{"category": CATS[0], "query": "agents"}]),
                                             encoding="utf-8")
    return m, src


# ---------------------------------------------------------------------------
# Collector writers: unchanged defaults, an output directory, abstracts=False
# ---------------------------------------------------------------------------
def test_default_writers_are_byte_identical_to_the_pre_change_writer(monkeypatch, tmp_path):
    out = tmp_path / "papers"
    (out / "categories").mkdir(parents=True)
    m = _collector(monkeypatch, out)
    m.write_outputs(_fixture_records())
    assert _tree(out) == PRE_CHANGE
    # the same files through the explicit directory argument (and its categories/ is created)
    other = tmp_path / "other"
    m.write_outputs(_fixture_records(), out=other)
    assert _tree(other) == PRE_CHANGE


def test_read_and_write_corpus_take_a_directory(monkeypatch, tmp_path):
    m = _collector(monkeypatch, tmp_path / "unused")
    recs = _fixture_records()
    d = tmp_path / "elsewhere"
    d.mkdir()
    m.write_corpus(recs, out=d)
    assert sorted(p.name for p in d.iterdir()) == ["papers-0001.json", "papers-0002.json"]
    assert m.read_corpus(d) == recs                         # unknown keys and key order survive
    assert not (tmp_path / "unused").exists()               # OUT was not touched
    m.write_corpus(recs[:1], out=d)                         # a smaller corpus drops the stale shard
    assert sorted(p.name for p in d.iterdir()) == ["papers-0001.json"]


def test_abstracts_false_omits_excerpts_and_abstract_counts(monkeypatch, tmp_path):
    m = _collector(monkeypatch, tmp_path / "unused")
    out = tmp_path / "public"
    m.write_outputs(_fixture_records(), out=out, abstracts=False)
    for cat in CATS:
        lines = (out / "categories" / f"{cat}.md").read_text(encoding="utf-8").splitlines()
        assert not [ln for ln in lines if ln.startswith("> ")]           # no excerpt, no other quote
        assert lines[2] == f"{m.CATEGORY_SCOPE_LABEL} {m.CATEGORIES[cat]['why']}"
        assert sum(ln.startswith("### ") for ln in lines) >= 2
    readme = (out / "README.md").read_text(encoding="utf-8")
    assert "have an abstract" not in readme and m.DATA_NOTICE in readme
    assert "Abstracts withheld" in readme and "AI4SCI_REFETCH_ABSTRACTS=all" in readme
    assert m.PUBLIC_MARKER in readme and ".aiscience/" in readme
    # the default README still carries the count and no withheld section
    m.write_outputs(_fixture_records(), out=tmp_path / "private")
    private = (tmp_path / "private" / "README.md").read_text(encoding="utf-8")
    assert "- 3 records have an abstract" in private and "Abstracts withheld" not in private
    assert f"]({m.DATA_NOTICE})" in private


# ---------------------------------------------------------------------------
# tools/export_public_corpus.py
# ---------------------------------------------------------------------------
def test_export_writes_a_complete_abstract_free_copy(monkeypatch, tmp_path, capsys):
    m, src = _source(monkeypatch, tmp_path)
    before = _tree(src)
    out = tmp_path / "public"
    info = _exporter().export(src, out, today="2026-11-26", collector=m)

    assert _tree(src) == before                             # the source is only read
    assert info == {"source_records": 4, "abstracts_removed": 3, "exported": "2026-11-26",
                    "collections": {"group-a.json": {"records": 2, "abstracts_removed": 1},
                                    "group-b.json": {"records": 1, "abstracts_removed": 1}}}
    assert json.loads((out / m.PUBLIC_MARKER).read_text(encoding="utf-8")) == info

    # shards: every abstract blank, every other key and the key order kept
    stored, public = m.read_corpus(src), m.read_corpus(out)
    assert [r["abstract"] for r in public] == [""] * 4
    for a, b in zip(stored, public):
        assert list(a) == list(b) and {k: v for k, v in a.items() if k != "abstract"} == \
            {k: v for k, v in b.items() if k != "abstract"}
    assert public[1]["abstract_source"] == "arxiv" and public[3]["license"] == "cc_by"
    assert public[3]["unknown_key"] == {"kept": 1}

    # collections: blanked the same way, same layout; README and query list copied byte for byte
    rows = json.loads((out / "collections" / "group-a.json").read_text(encoding="utf-8"))
    assert [r["abstract"] for r in rows] == ["", ""] and rows[0]["topics"] == ["nlp"]
    assert (out / "collections" / "group-a.json").read_text(encoding="utf-8").startswith('[\n {\n  "title"')
    assert json.loads((out / "collections" / "group-b.json").read_text(encoding="utf-8"))[0] == \
        {"title": "Ünïcode", "abstract": ""}
    for name in ("collections/README.md", "branch-queries.json", "papers.csv", "categories.json",
                 m.DATA_NOTICE):
        assert (out / name).read_bytes() == (src / name).read_bytes(), name

    # reading lists: the private ones minus each excerpt (a blank line and the '> ' quote)
    for cat in CATS:
        priv = (src / "categories" / f"{cat}.md").read_text(encoding="utf-8").splitlines()
        pub = (out / "categories" / f"{cat}.md").read_text(encoding="utf-8").splitlines()
        stripped = [ln for i, ln in enumerate(priv)
                    if not ln.startswith("> ")
                    and not (ln == "" and i + 1 < len(priv) and priv[i + 1].startswith("> "))]
        assert pub == stripped
    assert "Abstracts withheld" in (out / "README.md").read_text(encoding="utf-8")
    printed = capsys.readouterr().out
    assert "4 records" in printed and "3 abstracts removed" in printed and m.DATA_NOTICE in printed

    # the collector, pointed at the copy, sees the abstract-free marker its guard reads
    monkeypatch.setattr(m, "OUT", out)
    assert m.public_marker().exists()


def test_export_refuses_unsafe_directories(monkeypatch, tmp_path):
    m, src = _source(monkeypatch, tmp_path)
    ex = _exporter()
    before = _tree(src)
    with pytest.raises(SystemExit, match="must not be, contain or lie inside"):
        ex.export(src, src, collector=m)
    with pytest.raises(SystemExit, match="must not be, contain or lie inside"):
        ex.export(src, src / "public", collector=m)
    with pytest.raises(SystemExit, match="must not be, contain or lie inside"):
        ex.export(src, src.parent, collector=m)
    busy = tmp_path / "busy"
    busy.mkdir()
    (busy / "notes.txt").write_text("x")
    with pytest.raises(SystemExit, match="not empty; pass --force"):
        ex.export(src, busy, collector=m)
    # --force never writes over a private corpus (shards without the marker)
    other_private = tmp_path / "other-private"
    m.write_corpus(_fixture_records(), out=other_private.mkdir() or other_private)
    with pytest.raises(SystemExit, match="not a public export"):
        ex.export(src, other_private, force=True, collector=m)
    assert m.read_corpus(other_private)[0]["abstract"]
    with pytest.raises(SystemExit, match="source corpus directory not found"):
        ex.export(tmp_path / "missing", tmp_path / "fresh", collector=m)
    assert not (tmp_path / "fresh").exists()
    # a source without the data notice is refused before anything is written
    notice = (src / m.DATA_NOTICE).read_bytes()
    (src / m.DATA_NOTICE).unlink()
    with pytest.raises(SystemExit, match=f"{m.DATA_NOTICE} not found"):
        ex.export(src, tmp_path / "fresh", collector=m)
    assert not (tmp_path / "fresh").exists()
    (src / m.DATA_NOTICE).write_bytes(notice)
    assert _tree(src) == before

    # a public export is not a source
    public = tmp_path / "public"
    ex.export(src, public, collector=m)
    with pytest.raises(SystemExit, match="itself a public export"):
        ex.export(public, tmp_path / "again", collector=m)


def test_export_force_rewrites_a_previous_export(monkeypatch, tmp_path):
    m, src = _source(monkeypatch, tmp_path)
    ex = _exporter()
    out = tmp_path / "public"
    ex.export(src, out, today="2026-01-01", collector=m)
    (out / "papers-0003.json").write_text("[\n]\n")         # a stale shard past the end goes
    info = ex.export(src, out, force=True, today="2026-11-26", collector=m)
    assert info["exported"] == "2026-11-26" and not (out / "papers-0003.json").exists()


def test_export_check_fails_when_abstract_text_is_left(monkeypatch, tmp_path):
    m, src = _source(monkeypatch, tmp_path)
    ex = _exporter()
    out = tmp_path / "public"
    ex.export(src, out, collector=m)
    # a stale collection file holding abstract text in the target is caught by the read-back
    (out / "collections" / "stale.json").write_text(json.dumps([{"title": "t", "abstract": "secret"}]))
    with pytest.raises(SystemExit, match=r"FAILED[\s\S]*collections/stale.json: 1 record"):
        ex.export(src, out, force=True, collector=m)
    (out / "collections" / "stale.json").unlink()
    # a copy that lost its data notice fails the read-back
    ex.export(src, out, force=True, collector=m)
    (out / m.DATA_NOTICE).unlink()
    with pytest.raises(SystemExit, match=rf"FAILED[\s\S]*{m.DATA_NOTICE} is missing"):
        ex.verify(out, m, 4, m.PUBLIC_MARKER)
    # a writer that kept the excerpts is caught too
    real = m.write_outputs
    monkeypatch.setattr(m, "write_outputs", lambda recs, out=None, abstracts=True, collections=True: real(
        [dict(r, abstract="leaked") for r in recs], out=out, abstracts=True))
    with pytest.raises(SystemExit, match=r"FAILED[\s\S]*abstract excerpt line"):
        ex.export(src, out, force=True, collector=m)


def test_export_command_line(tmp_path):
    import subprocess
    import sys

    src = tmp_path / "papers"
    src.mkdir()
    rec = dict(_fixture_records()[0], categories=["11_overview-position"])
    (src / "papers-0001.json").write_text(json.dumps([rec]), encoding="utf-8")
    (src / "DATA-NOTICE.md").write_text("# Data notice\n", encoding="utf-8")
    out = tmp_path / "public"
    run = subprocess.run([sys.executable, str(EXPORTER), "--src", str(src), "--out", str(out)],
                         capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr
    assert "1 abstracts removed" in run.stdout
    assert json.loads((out / "papers-0001.json").read_text(encoding="utf-8"))[0]["abstract"] == ""
    assert (out / "DATA-NOTICE.md").read_text(encoding="utf-8") == "# Data notice\n"
    again = subprocess.run([sys.executable, str(EXPORTER), "--src", str(src), "--out", str(out)],
                           capture_output=True, text=True, timeout=120)
    assert again.returncode != 0 and "pass --force" in again.stderr


def test_export_without_collections_leaves_them_out(monkeypatch, tmp_path):
    m, src = _source(monkeypatch, tmp_path)
    out = tmp_path / "public"
    info = _exporter().export(src, out, today="2026-11-26", collector=m, collections=False)

    assert info["collections"] == {} and info["source_records"] == 4
    assert not (out / "collections").exists()
    readme = (out / "README.md").read_text(encoding="utf-8")
    assert "Abstracts withheld" in readme and "collections" not in readme
    assert [r["abstract"] for r in m.read_corpus(out)] == [""] * 4
    assert (src / "collections" / "group-a.json").exists()      # the source is untouched
