"""eval/_report.py (counts with Wilson intervals, rank-1 ties under the final sort key) and the
missing-landmark checks of eval/run_probes.py and eval/run_dense_probe.py."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from aiscience.types import Chunk, Hit, Paper

_EVAL = Path(__file__).resolve().parents[1] / "eval"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"{name}_under_test", _EVAL / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


report = _load("_report")


def test_wilson_matches_the_reference_values():
    lo, hi = report.wilson(12, 16)
    assert (round(lo, 2), round(hi, 2)) == (0.51, 0.90)
    lo, hi = report.wilson(4, 15)
    assert (round(lo, 2), round(hi, 2)) == (0.11, 0.52)
    assert report.wilson(0, 5)[0] == 0.0 and report.wilson(5, 5)[1] == 1.0
    assert report.wilson(0, 0) == (0.0, 1.0)
    with pytest.raises(ValueError):
        report.wilson(6, 5)


def test_count_prints_k_over_n_percent_and_interval():
    assert report.count(12, 16) == "12/16 (75%) [0.51-0.90]"
    assert report.count(0, 0) == "0/0 (n/a)"


class _Store:
    """query_idf_coverage = share of query words in the text; chunks_of from a dict."""

    def __init__(self, chunks=None):
        self._chunks = chunks or {}

    def query_idf_coverage(self, query, text):
        q = set(query.lower().split())
        return len(q & set(text.lower().split())) / len(q)

    def chunks_of(self, pid):
        return self._chunks.get(pid, [])


def _h(pid: str, title: str, text: str, relevance: float, section: str = "abstract",
       promoted: bool = False) -> Hit:
    p = Paper(id=pid, title=title, abstract=text)
    c = Chunk(id=f"{pid}#1", paper_id=pid, text=text, section=section, ordinal=1)
    return Hit(chunk=c, paper=p, score=0.0, relevance=relevance, promoted=promoted)


def test_rank1_tie_returns_every_hit_sharing_the_leading_key():
    hits = [_h(f"p{i}", "alpha beta", "gamma", 8.0) for i in range(3)]
    assert report.rank1_tie(_Store(), "alpha gamma", hits) == hits


def test_rank1_tie_with_a_distinct_leader_returns_only_it():
    hits = [_h("p0", "alpha beta", "gamma", 9.0),
            _h("p1", "alpha beta", "gamma", 8.0),
            _h("p2", "alpha", "beta", 8.0)]
    assert report.rank1_tie(_Store(), "alpha gamma", hits) == hits[:1]
    assert report.rank1_tie(_Store(), "q", []) == []


def test_rank1_tie_rounds_relevance_like_the_final_sort():
    hits = [_h("p0", "alpha", "x", 7.04), _h("p1", "alpha", "x", 6.96)]
    assert len(report.rank1_tie(_Store(), "alpha", hits)) == 2      # both round to 7.0


def test_final_key_uses_the_title_selection_score_for_a_promoted_hit():
    title = Chunk(id="p0#0", paper_id="p0", text="alpha gamma", section="title", ordinal=0)
    promoted = _h("p0", "alpha gamma", "unrelated body", 2.0, promoted=True)
    llm = SimpleNamespace(score_relevance=lambda q, text: 10.0 if text == "alpha gamma" else 0.0)
    store = _Store({"p0": [title, promoted.chunk]})
    assert report.final_key(store, "alpha gamma", promoted, llm)[0] == 10.0
    assert report.final_key(store, "alpha gamma", promoted)[0] == 2.0   # no llm: shown score


def test_final_key_matches_the_retrievers_order(retriever, store):
    """hits[0] holds the highest key among the returned hits, so rank1_tie describes the order
    `Retriever.retrieve` actually produced."""
    for q in ["catalyst yield", "machine learning interatomic potentials",
              "retrieval augmented generation for scientific question answering",
              "deep learning"]:
        hits = retriever.retrieve(q, k_final=4)
        keys = [report.final_key(store, q, h, retriever.llm) for h in hits]
        assert keys[0] == max(keys), (q, keys)
        assert report.rank1_tie(store, q, hits, retriever.llm)[0] is hits[0]


def test_tie_llm_passes_only_the_stub():
    stub, real = SimpleNamespace(name="stub"), SimpleNamespace(name="custom")
    assert report.tie_llm(stub) is stub
    assert report.tie_llm(real) is None and report.tie_llm(None) is None


def test_hit1_range_over_tie_orders():
    assert report.hit1_range([1, 1], bool) == (1, 1)
    assert report.hit1_range([1, 0], bool) == (0, 1)
    assert report.hit1_range([0], bool) == (0, 0)
    assert report.hit1_range([], bool) == (0, 0)


def _tiny_corpus(tmp_path, monkeypatch) -> list[str]:
    """A 4-paper corpus holding two of the probe landmarks; returns the expected-missing keys."""
    probes = _load("run_probes").PROBES
    keys = list(dict.fromkeys(e for _, e, _ in probes))
    present = {"2010.08895": "Fourier neural operator for parametric partial differential equations",
               "1509.03580": "Discovering governing equations by sparse identification of "
                             "nonlinear dynamical systems"}
    recs = [{"arxiv_id": k, "title": t, "abstract": f"{t}. A method and its evaluation.",
             "year": 2020, "categories": ["05_scientific-discovery-ml"]} for k, t in present.items()]
    recs += [{"arxiv_id": f"9999.0000{i}", "title": f"Unrelated filler paper {i}",
              "abstract": "Filler text about nothing in particular.", "year": 2021}
             for i in (1, 2)]
    corpus = tmp_path / "papers.json"
    corpus.write_text(json.dumps(recs), encoding="utf-8")
    monkeypatch.setenv("AISCI_CORPUS", str(corpus))
    monkeypatch.setenv("AISCI_DATA_DIR", str(tmp_path / "data"))
    return [k for k in keys if k not in present]


def test_run_probes_exits_1_and_names_missing_landmarks(tmp_path, monkeypatch, capsys):
    missing = _tiny_corpus(tmp_path, monkeypatch)
    assert _load("run_probes").main() == 1
    out = capsys.readouterr().out
    assert f"{len(missing)} landmark(s) not in the corpus" in out
    assert all(k in out for k in missing)
    assert "CONCEPT hit@1" not in out                 # nothing is scored


def test_run_dense_probe_exits_1_and_names_missing_landmarks(tmp_path, monkeypatch, capsys):
    missing = _tiny_corpus(tmp_path, monkeypatch)
    assert _load("run_dense_probe").main() == 1
    out = capsys.readouterr().out
    assert all(k in out for k in missing) and "hit@10" not in out
