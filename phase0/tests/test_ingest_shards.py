"""The corpus path may stand for numbered shards (GitHub refuses files over 100 MB)."""
from __future__ import annotations

import json
import logging
import warnings

import pytest

from aiscience.knowledge.ingest import corpus_files, count_corpus, load_corpus


def _recs(a, b):
    return [{"title": f"Paper number {i}", "abstract": f"Abstract {i}.", "year": 2026} for i in range(a, b)]


def test_named_file_wins_and_shards_are_used_when_it_is_absent(tmp_path):
    path = tmp_path / "papers.json"
    (tmp_path / "papers-0002.json").write_text(json.dumps(_recs(3, 5)))
    (tmp_path / "papers-0001.json").write_text(json.dumps(_recs(0, 3)))
    (tmp_path / "papers-queries.json").write_text("[]")              # not a shard: no number
    assert [f.name for f in corpus_files(path)] == ["papers-0001.json", "papers-0002.json"]
    assert [p.title for p in load_corpus(path)] == [f"Paper number {i}" for i in range(5)]   # name order
    path.write_text(json.dumps(_recs(9, 10)))                        # an explicit single file is used as is
    with pytest.warns(UserWarning, match="ignoring 2 numbered shard"):   # ...but the ignored shards are named
        assert [p.title for p in load_corpus(path)] == ["Paper number 9"]


def test_missing_corpus_and_bad_shard_fail_loudly(tmp_path):
    with pytest.raises(FileNotFoundError, match="no corpus"):
        load_corpus(tmp_path / "papers.json")
    (tmp_path / "papers-0001.json").write_text(json.dumps(_recs(0, 2)))
    (tmp_path / "papers-0002.json").write_text(json.dumps({"rows": []}))     # not a known wrapper
    with pytest.raises(ValueError, match="papers-0002.json"):
        load_corpus(tmp_path / "papers.json")


def _w(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


def test_copies_and_backups_are_not_shards(tmp_path):
    _w(tmp_path / "papers-0001.json", [{"title": "one"}])
    _w(tmp_path / "papers-0002.json", [{"title": "two"}])
    _w(tmp_path / "papers-0002 (copy).json", [{"title": "two-stale"}])   # sorted before its original
    _w(tmp_path / "papers-2026-backup.json", [{"title": "bk"}])
    _w(tmp_path / "papers-0001-backup.json", [{"title": "bk1"}])
    assert [f.name for f in corpus_files(tmp_path / "papers.json")] == ["papers-0001.json", "papers-0002.json"]
    assert [p.title for p in load_corpus(tmp_path / "papers.json")] == ["one", "two"]


def test_shards_sort_by_number_and_a_gap_fails_loudly(tmp_path):
    for n in (1, 2, 10):
        _w(tmp_path / f"papers-{n:04d}.json", [{"title": f"t{n}"}])
    with pytest.raises(ValueError, match="0003"):                       # 3..9 missing
        load_corpus(tmp_path / "papers.json")
    (tmp_path / "papers-0010.json").unlink()
    _w(tmp_path / "papers-0004.json", [{"title": "t4"}])
    with pytest.raises(ValueError, match="0003 is missing"):            # a deleted middle shard
        corpus_files(tmp_path / "papers.json")
    _w(tmp_path / "papers-0003.json", [{"title": "t3"}])
    assert [p.title for p in load_corpus(tmp_path / "papers.json")] == ["t1", "t2", "t3", "t4"]


def test_numeric_not_lexical_shard_order(tmp_path):
    for n in range(1, 11):
        _w(tmp_path / f"papers-{n:04d}.json", [{"title": f"t{n}"}])
    _w(tmp_path / "papers-10001.json", [{"title": "late"}])
    with pytest.raises(ValueError):                                     # 11..10000 missing
        corpus_files(tmp_path / "papers.json")
    (tmp_path / "papers-10001.json").unlink()
    assert [p.title for p in load_corpus(tmp_path / "papers.json")] == [f"t{n}" for n in range(1, 11)]


def test_stale_named_file_beside_shards_warns(tmp_path):
    _w(tmp_path / "papers-0001.json", [{"title": "fresh"}])
    _w(tmp_path / "papers-0002.json", [{"title": "fresh2"}])
    _w(tmp_path / "papers.json", [{"title": "stale"}])
    with pytest.warns(UserWarning, match=r"papers\.json.*2 numbered shard"):
        papers = load_corpus(tmp_path / "papers.json")
    assert [p.title for p in papers] == ["stale"]                       # precedence unchanged
    (tmp_path / "papers.json").unlink()
    with warnings.catch_warnings():
        warnings.simplefilter("error")                                  # shards alone: no warning
        assert len(load_corpus(tmp_path / "papers.json")) == 2


def test_directory_path_means_papers_json_or_its_shards(tmp_path):
    _w(tmp_path / "papers-0001.json", [{"title": "a"}])
    assert [p.title for p in load_corpus(tmp_path)] == ["a"]


def test_empty_or_broken_shard_names_the_file(tmp_path):
    _w(tmp_path / "papers-0001.json", [{"title": "a"}])
    (tmp_path / "papers-0002.json").write_text("")
    with pytest.raises(ValueError, match="papers-0002.json"):
        load_corpus(tmp_path / "papers.json")
    (tmp_path / "papers-0002.json").write_text('[{"title": "b"')         # truncated mid-write
    with pytest.raises(ValueError, match="papers-0002.json"):
        load_corpus(tmp_path / "papers.json")


def test_wrapper_dict_is_accepted_in_a_multi_shard_corpus(tmp_path):
    _w(tmp_path / "papers-0001.json", [{"title": "a"}])
    _w(tmp_path / "papers-0002.json", {"papers": [{"title": "b"}]})
    assert [p.title for p in load_corpus(tmp_path / "papers.json")] == ["a", "b"]


def test_author_and_category_entries_are_typed(tmp_path):
    _w(tmp_path / "papers.json", [{
        "title": "t", "authors": [{"name": "X"}, ["y"], "", " Ann Lee ", 3] + [f"A{i}" for i in range(20)],
        "categories": [["q"], "03-materials", None, {"c": 1}],
    }])
    (p,) = load_corpus(tmp_path / "papers.json")
    assert p.authors[0] == "Ann Lee" and len(p.authors) == 12
    assert all(isinstance(a, str) for a in p.authors)
    assert p.categories == ("03-materials",)
    hash(p)                                                             # was TypeError: unhashable


@pytest.mark.parametrize("raw, want", [
    (True, None), (False, None), (2020.0, 2020), (2020.5, None), ("2020", 2020), (" 2021 ", 2021),
    ("\u00b2", None), ("20x0", None), (2019, 2019), (None, None), ([2020], None),
])
def test_year_is_typed_without_aborting_the_load(tmp_path, raw, want):
    _w(tmp_path / "papers.json", [{"title": "t", "year": raw}, {"title": "u", "year": 2000}])
    papers = load_corpus(tmp_path / "papers.json")
    assert papers[0].year == want and papers[1].year == 2000


def test_citations_exclude_bool(tmp_path):
    _w(tmp_path / "papers.json", [{"title": "t", "citations": True}, {"title": "u", "citations": 7}])
    assert [p.citations for p in load_corpus(tmp_path / "papers.json")] == [None, 7]


def test_paper_id_normalises_doi_case_and_arxiv_version(tmp_path):
    _w(tmp_path / "papers.json", [
        {"title": "a", "doi": "10.1000/ABC.Def"},
        {"title": "a again", "doi": "10.1000/abc.def"},                 # same DOI, other case
        {"title": "b", "arxiv_id": "2101.00001v3"},
        {"title": "b again", "arxiv_id": "2101.00001"},
        {"title": "c", "arxiv_id": "hep-th/9901001v2"},
    ])
    papers = load_corpus(tmp_path / "papers.json")
    assert [p.id for p in papers] == ["doi:10.1000/abc.def", "arxiv:2101.00001", "arxiv:hep-th/9901001"]
    assert papers[1].arxiv_id == "2101.00001v3"                         # the stored field is unchanged


def test_skipped_rows_are_counted_and_logged_once(tmp_path, caplog):
    _w(tmp_path / "papers.json", [None, 3, {"title": ""}, {"title": "a", "arxiv_id": "1"},
                                  {"title": "a2", "arxiv_id": "1"}, {"title": "b"}])
    with caplog.at_level(logging.WARNING, logger="aiscience.knowledge.ingest"):
        papers = load_corpus(tmp_path / "papers.json")
    assert [p.title for p in papers] == ["a", "b"]
    recs = [r for r in caplog.records if r.name == "aiscience.knowledge.ingest"]
    assert len(recs) == 1
    msg = recs[0].getMessage()
    assert "2 not an object" in msg and "1 no title" in msg and "1 duplicate id" in msg


def test_empty_directory_names_what_was_looked_for(tmp_path):
    with pytest.raises(FileNotFoundError) as e:
        load_corpus(tmp_path)
    assert "papers.json" in str(e.value) and "papers-NNNN.json" in str(e.value)


def test_invalid_utf8_shard_names_the_file(tmp_path):
    _w(tmp_path / "papers-0001.json", [{"title": "a"}])
    (tmp_path / "papers-0002.json").write_bytes(b'[{"title": "\xff"}]')
    with pytest.raises(ValueError, match="papers-0002.json"):
        load_corpus(tmp_path / "papers.json")


def test_count_corpus_matches_load_corpus_and_logs_the_same_warning(tmp_path, caplog):
    _w(tmp_path / "papers-0001.json", [None, {"title": ""}, {"title": "a", "arxiv_id": "1"}])
    _w(tmp_path / "papers-0002.json", {"papers": [{"title": "a2", "arxiv_id": "1"}, {"title": "b"}]})
    path = tmp_path / "papers.json"
    logged = []
    for fn in (load_corpus, count_corpus):
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="aiscience.knowledge.ingest"):
            result = fn(path)
        logged.append([r.getMessage() for r in caplog.records if r.name == "aiscience.knowledge.ingest"])
        if fn is load_corpus:
            papers = result
    n, files = count_corpus(path)
    assert n == len(papers) == 2 and files == corpus_files(path)
    assert len(logged[0]) == 1 and logged[0] == logged[1]
    with pytest.raises(FileNotFoundError, match="no corpus"):
        count_corpus(tmp_path / "other.json")


def test_crlf_corpus_reads_like_lf_and_reports_the_same_json_error(tmp_path):
    lf, crlf = tmp_path / "lf.json", tmp_path / "crlf.json"
    lf.write_bytes(b'[\n{"title": "a"},\n{"title": "b"}\n]\n')
    crlf.write_bytes(lf.read_bytes().replace(b"\n", b"\r\n"))
    assert load_corpus(crlf) == load_corpus(lf)
    lf.write_bytes(b'[\n{"title": "a"},\n{"title": "b",,}\n]\n')
    crlf.write_bytes(lf.read_bytes().replace(b"\n", b"\r\n"))
    errs = []
    for f in (lf, crlf):
        with pytest.raises(ValueError) as ei:
            load_corpus(f)
        errs.append(str(ei.value).replace(str(f), "<f>"))
    assert errs[0] == errs[1] and "(char 32)" in errs[0]       # read_text's newline translation is kept
