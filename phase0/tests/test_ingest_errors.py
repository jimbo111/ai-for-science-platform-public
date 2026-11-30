"""A corpus file that is not a JSON array says what a corpus file must be."""
from __future__ import annotations

import json

import pytest

from aiscience.knowledge.ingest import load_corpus


def test_csv_corpus_says_csv_and_what_the_format_is(tmp_path):
    p = tmp_path / "my.csv"
    p.write_text("title,abstract\nA paper,An abstract\n", encoding="utf-8")
    with pytest.raises(ValueError) as ei:
        load_corpus(p)
    msg = str(ei.value)
    assert msg.startswith(f"corpus file {p} is a CSV file")
    assert "JSON array" in msg and "AISCI_CORPUS" in msg and '"title"' in msg


@pytest.mark.parametrize("body", ["title,abstract\nA,B\n", "", "{not json"])
def test_non_json_corpus_names_the_file_and_the_format(tmp_path, body):
    p = tmp_path / "papers.json"
    p.write_text(body, encoding="utf-8")
    with pytest.raises(ValueError) as ei:
        load_corpus(p)
    msg = str(ei.value)
    assert str(p) in msg and "is not JSON" in msg and "JSON array" in msg
    assert "Use your own papers" in msg


def test_non_utf8_corpus_names_the_format(tmp_path):
    p = tmp_path / "papers.json"
    p.write_bytes(b"\xff\xfe\x00garbage")
    with pytest.raises(ValueError, match="JSON array") as ei:
        load_corpus(p)
    assert "UTF-8" in str(ei.value)


def test_non_json_shard_names_the_shard(tmp_path):
    (tmp_path / "papers-0001.json").write_text(json.dumps([{"title": "A"}]), encoding="utf-8")
    (tmp_path / "papers-0002.json").write_text("oops", encoding="utf-8")
    with pytest.raises(ValueError, match="papers-0002.json is not JSON"):
        load_corpus(tmp_path / "papers.json")


def test_a_json_array_still_loads_with_or_without_a_bom(tmp_path):
    p = tmp_path / "mine.json"
    p.write_text(json.dumps([{"title": "My paper", "abstract": "x", "year": 2024}]), encoding="utf-8")
    assert [x.title for x in load_corpus(p)] == ["My paper"]
    p.write_text("\ufeff" + json.dumps([{"title": "Exported"}]), encoding="utf-8")
    assert [x.title for x in load_corpus(p)] == ["Exported"]
