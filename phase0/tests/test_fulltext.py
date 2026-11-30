"""Full-text ingestion logic (network mocked)."""
from __future__ import annotations

import json
import logging
import sys
import types
import urllib.error
import urllib.request

import pytest

from aiscience.knowledge import fulltext
from aiscience.types import Paper


def test_build_fulltext_chunks_skips_no_arxiv_and_tags_section(monkeypatch):
    monkeypatch.setattr(fulltext, "fetch_pdf_text",
                        lambda aid, **k: "Body sentence one. Body sentence two. " * 80)
    papers = [
        Paper(id="x", title="t1", abstract="a1", arxiv_id="1.1"),
        Paper(id="y", title="t2", abstract="a2"),                 # no arxiv_id -> skipped
    ]
    chunks = fulltext.build_fulltext_chunks(papers)
    assert chunks
    assert all(c.section == "fulltext" for c in chunks)
    assert {c.paper_id for c in chunks} == {"x"}                  # y skipped
    assert len(chunks) > 1                                        # long body -> multiple chunks


def test_fulltext_limit(monkeypatch):
    monkeypatch.setattr(fulltext, "fetch_pdf_text", lambda aid, **k: "short body text.")
    papers = [Paper(id=f"p{i}", title="t", abstract="a", arxiv_id=f"{i}.1") for i in range(5)]
    chunks = fulltext.build_fulltext_chunks(papers, limit=2)
    assert {c.paper_id for c in chunks} == {"p0", "p1"}           # only first 2 fetched


def test_app_indexes_fulltext_when_enabled(monkeypatch, tmp_path):
    """AISCI_FULLTEXT=1 makes Copilot.index() ingest paper bodies, reachable
    end-to-end (not just as a library function)."""
    monkeypatch.setattr(fulltext, "fetch_pdf_text",
                        lambda aid, **k: "Method body sentence one. Method body sentence two.")
    corpus = [{"title": "Catalyst paper", "abstract": "Abstract sentence.", "arxiv_id": "1234.5678"}]
    cp = tmp_path / "papers.json"
    cp.write_text(json.dumps(corpus), encoding="utf-8")
    monkeypatch.setenv("AISCI_CORPUS", str(cp))
    monkeypatch.setenv("AISCI_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("AISCI_FULLTEXT", "1")

    from aiscience.app import Copilot
    from aiscience.config import load

    s = load()
    assert s.fulltext is True
    cop = Copilot(s)
    sections = {c.section for c in cop.store.chunks}
    assert "fulltext" in sections                    # body reached the index
    assert {"title", "abstract"} <= sections         # abstracts still indexed too


def test_app_skips_fulltext_by_default(monkeypatch, tmp_path):
    corpus = [{"title": "Catalyst paper", "abstract": "Abstract sentence.", "arxiv_id": "1234.5678"}]
    cp = tmp_path / "papers.json"
    cp.write_text(json.dumps(corpus), encoding="utf-8")
    monkeypatch.setenv("AISCI_CORPUS", str(cp))
    monkeypatch.setenv("AISCI_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("AISCI_FULLTEXT", raising=False)

    from aiscience.app import Copilot
    from aiscience.config import load

    cop = Copilot(load())
    assert "fulltext" not in {c.section for c in cop.store.chunks}


# --- Guard rails around the arXiv PDF fetch (urlopen mocked; pypdf faked or absent) ---

_IDS = [f"2101.{i:05d}" for i in range(10)]


def _papers(ids=_IDS):
    return [Paper(id=f"arxiv:{a}", title="t", abstract="a", arxiv_id=a) for a in ids]


@pytest.fixture(autouse=True)
def _fresh_pacing(monkeypatch):
    monkeypatch.setattr(fulltext, "_last_request", None)


@pytest.fixture
def fake_pypdf(monkeypatch):
    mod = types.ModuleType("pypdf")

    class PdfReader:
        def __init__(self, stream):
            body = stream.read().decode("utf-8", "replace")
            self.pages = [types.SimpleNamespace(extract_text=lambda: body)]

    mod.PdfReader = PdfReader
    monkeypatch.setitem(sys.modules, "pypdf", mod)
    return mod


class _Resp:
    def __init__(self, body: bytes):
        self.body, self.asked = body, []

    def read(self, n=-1):
        self.asked.append(n)
        return self.body if n is None or n < 0 else self.body[:n]

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _urlopen(monkeypatch, *, fail=False, body=b"Body sentence one. Body sentence two."):
    calls = []

    def fake(req, timeout=None):
        calls.append(req.full_url)
        if fail:
            raise urllib.error.URLError("down")
        return _Resp(body)

    monkeypatch.setattr(urllib.request, "urlopen", fake)
    return calls


def _no_sleep(monkeypatch):
    waits = []
    monkeypatch.setattr(fulltext.time, "sleep", lambda s: waits.append(s))
    return waits


def test_missing_pypdf_raises_before_any_download(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "pypdf", None)
    calls = _urlopen(monkeypatch)
    with pytest.raises(fulltext.FulltextUnavailable, match=r"\[fulltext\]"):
        fulltext.build_fulltext_chunks(_papers(), limit=2, cache_dir=tmp_path, sleep=0)
    assert calls == []                                   # was 10 downloads, 0 chunks, no error


def test_cache_hit_needs_no_pypdf(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "pypdf", None)
    calls = _urlopen(monkeypatch)
    (tmp_path / "2101.00000.txt").write_text("Cached body.", encoding="utf-8")
    assert fulltext.fetch_pdf_text("2101.00000", cache_dir=tmp_path) == "Cached body."
    assert calls == []


def test_limit_counts_failed_attempts(monkeypatch, tmp_path, fake_pypdf):
    _no_sleep(monkeypatch)
    calls = _urlopen(monkeypatch, fail=True)
    stats = {}
    assert fulltext.build_fulltext_chunks(_papers(), limit=2, cache_dir=tmp_path, stats=stats) == []
    assert len(calls) == 2                               # was 10 with limit=2
    assert stats == {"fetched": 0, "cached": 0, "failed": 2, "invalid": 0, "not_attempted": 8,
                     "stopped": "limit"}


def test_consecutive_failures_stop_the_run_with_one_warning(monkeypatch, tmp_path, fake_pypdf, caplog):
    _no_sleep(monkeypatch)
    calls = _urlopen(monkeypatch, fail=True)
    stats = {}
    with caplog.at_level(logging.WARNING, logger="aiscience.knowledge.fulltext"):
        fulltext.build_fulltext_chunks(_papers(), cache_dir=tmp_path, stats=stats)
    assert len(calls) == fulltext.MAX_CONSECUTIVE_FAILURES == 5
    assert stats["failed"] == 5 and stats["not_attempted"] == 5 and stats["stopped"] == "failures"
    warns = [r for r in caplog.records if r.name == "aiscience.knowledge.fulltext"]
    assert len(warns) == 1 and "5 not attempted" in warns[0].getMessage()


def test_network_fetches_are_paced_and_cache_hits_are_not(monkeypatch, tmp_path, fake_pypdf):
    waits = _no_sleep(monkeypatch)
    calls = _urlopen(monkeypatch)
    ids = _IDS[:2]
    stats = {}
    chunks = fulltext.build_fulltext_chunks(_papers(ids), cache_dir=tmp_path, sleep=8, stats=stats)
    assert len(calls) == 2 and {c.paper_id for c in chunks} == {f"arxiv:{a}" for a in ids}
    assert len(waits) == 1 and 7 < waits[0] <= 8       # one wait, between the two requests
    stats2 = {}
    fulltext.build_fulltext_chunks(_papers(ids), cache_dir=tmp_path, sleep=8, stats=stats2)
    assert len(calls) == 2 and len(waits) == 1          # second run: cache hits, no request, no wait
    assert stats["fetched"] == 2 and stats2["cached"] == 2 and stats2["fetched"] == 0


def test_sleep_defaults_to_the_env_knob_and_is_validated(monkeypatch, tmp_path, fake_pypdf):
    waits = _no_sleep(monkeypatch)
    _urlopen(monkeypatch)
    monkeypatch.setenv("AISCI_FULLTEXT_SLEEP", "3")
    fulltext.build_fulltext_chunks(_papers(_IDS[:2]), cache_dir=tmp_path)
    assert len(waits) == 1 and 2 < waits[0] <= 3
    monkeypatch.setenv("AISCI_FULLTEXT_SLEEP", "fast")
    with pytest.raises(ValueError, match="AISCI_FULLTEXT_SLEEP"):
        fulltext.build_fulltext_chunks(_papers(_IDS[:1]), cache_dir=tmp_path)
    with pytest.raises(ValueError):
        fulltext.build_fulltext_chunks(_papers(_IDS[:1]), cache_dir=tmp_path, sleep=-1)


@pytest.mark.parametrize("bad", ["../../x?y=1", "2101.00001/../../etc", "1.1", "abc"])
def test_invalid_arxiv_id_makes_no_request(monkeypatch, tmp_path, fake_pypdf, bad):
    calls = _urlopen(monkeypatch)
    with pytest.raises(fulltext.InvalidArxivId):
        fulltext.fetch_pdf_text(bad, cache_dir=tmp_path, sleep=0)
    stats = {}
    assert fulltext.build_fulltext_chunks(_papers([bad]), cache_dir=tmp_path, sleep=0, stats=stats) == []
    assert calls == [] and stats["invalid"] == 1 and stats["failed"] == 0


def test_valid_old_and_new_style_ids():
    for ok in ("2101.00001", "0704.0001v2", "hep-th/9901001", "math.GT/0309136v1", "cond-mat/0001001"):
        assert fulltext.valid_arxiv_id(ok), ok


def test_oversized_pdf_is_rejected(monkeypatch, tmp_path, fake_pypdf):
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: resp)
    resp = _Resp(b"x" * 100)
    with pytest.raises(ValueError, match="larger than 10 bytes"):
        fulltext.fetch_pdf_text("2101.00001", cache_dir=tmp_path, sleep=0, max_bytes=10)
    assert resp.asked == [11]                            # never reads more than cap + 1 bytes
    assert list(tmp_path.iterdir()) == []                # nothing cached


def test_cache_write_leaves_no_temp_file(monkeypatch, tmp_path, fake_pypdf):
    _urlopen(monkeypatch, body=b"Parsed body.")
    assert fulltext.fetch_pdf_text("hep-th/9901001", cache_dir=tmp_path, sleep=0) == "Parsed body."
    assert [f.name for f in tmp_path.iterdir()] == ["hep-th_9901001.txt"]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1.0])
def test_non_finite_or_negative_sleep_raises(monkeypatch, tmp_path, fake_pypdf, bad):
    calls = _urlopen(monkeypatch)
    with pytest.raises(ValueError, match="finite"):
        fulltext.fetch_pdf_text("2101.00001", cache_dir=tmp_path, sleep=bad)
    assert calls == []                                   # nan must not silently disable pacing


def test_failed_cache_write_removes_its_temp_file(monkeypatch, tmp_path, fake_pypdf):
    _urlopen(monkeypatch, body=b"Parsed body.")

    def boom(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(fulltext.os, "replace", boom)
    with pytest.raises(OSError, match="disk full"):
        fulltext.fetch_pdf_text("2101.00001", cache_dir=tmp_path, sleep=0)
    assert list(tmp_path.iterdir()) == []                # no temp file left, no 2101.00001.txt


def test_concurrent_cache_writers_use_distinct_temp_files(monkeypatch, tmp_path, fake_pypdf):
    """A second writer for the same id, running while the first is between write and replace,
    must not share (and clobber or move away) the first writer's temp file."""
    _urlopen(monkeypatch, body=b"Parsed body.")
    real_replace = fulltext.os.replace
    srcs = []

    def replace(src, dst):
        srcs.append(str(src))
        if len(srcs) == 1:                               # outer writer: let an inner one run now
            assert fulltext.fetch_pdf_text("2101.00001", cache_dir=tmp_path, sleep=0) == "Parsed body."
            assert __import__("os").path.exists(src)     # the inner writer left ours alone
        real_replace(src, dst)

    monkeypatch.setattr(fulltext.os, "replace", replace)
    assert fulltext.fetch_pdf_text("2101.00001", cache_dir=tmp_path, sleep=0) == "Parsed body."
    assert len(srcs) == 2 and srcs[0] != srcs[1]
    assert [f.name for f in tmp_path.iterdir()] == ["2101.00001.txt"]
