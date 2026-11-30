"""Corpus-mode detection for the CI evals (eval/_corpus.py) and the mode each eval selects from it:
run_grounding_check.py's relevance floor and changed_number case, robustness_battery.py's
hypothesis checks. Everything runs on small corpora in tmp directories, never the repository's."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import aiscience.models.verifier as verifier_mod
from aiscience.app import Copilot
from aiscience.config import Settings
from aiscience.knowledge.ingest import build_chunks, load_corpus
from aiscience.knowledge.retrieval import RELEVANCE_FLOOR, Retriever
from aiscience.knowledge.store import InMemoryVectorStore
from aiscience.models.embeddings import StubEmbedder
from aiscience.models.gateway import StubLLM
from aiscience.types import Paper
from eval._corpus import PUBLIC_MARKER, CorpusMode, corpus_mode, marker_present

PHASE0 = Path(__file__).resolve().parents[1]
ROOT = PHASE0.parent
CATS = ("10_data-knowledge-infra", "13_chemistry-materials")
RECORDS = [
    {"title": "Retrieval-augmented generation for scientific question answering", "year": 2023,
     "arxiv_id": "2301.00001", "categories": [CATS[0]],
     "abstract": "A retrieval augmented agent answers scientific questions with citations."},
    {"title": "Palladium catalyst screening for coupling yield", "year": 2024,
     "arxiv_id": "2401.00002", "categories": [CATS[1]],
     "abstract": "Automated ligand screening raised the reaction yield to 68% across substrates."},
    {"title": "A record that never had an abstract", "year": 2025, "arxiv_id": "2501.00003",
     "categories": [CATS[1]], "abstract": ""},
]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _gate():
    return _load("run_grounding_check_mode_test", PHASE0 / "eval" / "run_grounding_check.py")


def _battery():
    return _load("robustness_battery_mode_test", PHASE0 / "eval" / "robustness_battery.py")


def _write(folder: Path, records, *, marker: bool, shards: bool = True) -> Path:
    """A corpus in `folder` (shard papers-0001.json, or a single papers.json) and the marker when
    asked; returns the corpus path the evals are given (folder / 'papers.json')."""
    folder.mkdir(parents=True, exist_ok=True)
    name = "papers-0001.json" if shards else "papers.json"
    (folder / name).write_text(json.dumps(records), encoding="utf-8")
    if marker:
        (folder / PUBLIC_MARKER).write_text("{}", encoding="utf-8")
    return folder / "papers.json"


def _blank(records):
    return [{**r, "abstract": ""} for r in records]


def _mode(path: Path) -> CorpusMode:
    return corpus_mode(path, load_corpus(path))


def test_marker_name_is_the_collectors():
    collector = _load("collect_papers_mode_test", ROOT / "collect_papers.py")
    assert PUBLIC_MARKER == collector.PUBLIC_MARKER


def test_corpus_with_abstracts_is_not_title_only(tmp_path):
    mode = _mode(_write(tmp_path / "c", RECORDS, marker=False))
    assert (mode.marker, mode.papers, mode.with_abstract, mode.title_only) == (False, 3, 2, False)
    assert mode.describe() == "corpus: with abstracts (2 of 3 papers have an abstract)"


@pytest.mark.parametrize("shards", [True, False])
def test_marker_and_no_abstracts_is_title_only(tmp_path, shards):
    path = _write(tmp_path / "c", _blank(RECORDS), marker=True, shards=shards)
    mode = _mode(path)
    assert mode.title_only and mode.marker and mode.with_abstract == 0
    assert mode.describe() == ("corpus: public title-only copy (PUBLIC_EXPORT.json; "
                               "0 of 3 papers have an abstract)")
    # the corpus directory itself resolves to the same files
    assert marker_present(path.parent) and _mode(path.parent).title_only


def test_marker_with_abstracts_is_not_title_only(tmp_path):
    """A stale marker (abstracts partly fetched again) never loosens the floor."""
    mode = _mode(_write(tmp_path / "c", RECORDS, marker=True))
    assert mode.marker and not mode.title_only
    assert "present but 2 of 3 papers have an abstract" in mode.describe()


def test_no_abstracts_without_marker_is_not_title_only(tmp_path):
    mode = _mode(_write(tmp_path / "c", _blank(RECORDS), marker=False))
    assert not mode.marker and mode.with_abstract == 0 and not mode.title_only
    assert f"there is no {PUBLIC_MARKER}" in mode.describe()


def test_whitespace_abstract_counts_as_blank():
    papers = [SimpleNamespace(abstract="  \n"), SimpleNamespace(abstract="")]
    assert corpus_mode(Path("/nonexistent/papers.json"), papers).with_abstract == 0


def test_the_exporters_copy_is_title_only_and_its_source_is_not(monkeypatch, tmp_path):
    """End to end through tools/export_public_corpus.py: the copy it writes selects the title-only
    mode, the private source it reads keeps the calibrated one."""
    collector = _load("collect_papers_mode_export", ROOT / "collect_papers.py")
    monkeypatch.setattr(collector, "CATEGORIES", {c: collector.CATEGORIES[c] for c in CATS})
    src = tmp_path / "papers"
    src.mkdir()
    collector.write_corpus(RECORDS, out=src)
    (src / collector.DATA_NOTICE).write_text("# Data notice\n", encoding="utf-8")
    exporter = _load("export_public_corpus_mode_test", ROOT / "tools" / "export_public_corpus.py")
    out = tmp_path / "public"
    exporter.export(src, out, today="2026-11-26", collector=collector, collections=False)

    gate = _gate()
    public, private = _mode(out / "papers.json"), _mode(src / "papers.json")
    assert public.title_only and public.papers == 3
    assert not private.title_only and private.with_abstract == 2
    assert gate.floors(public) == (gate.TITLE_ONLY_REL_FLOOR, gate.TITLE_ONLY_CAT1_FLOOR,
                                   "title-only floor")
    assert gate.floors(private) == (gate.REL_FLOOR, gate.CAT1_FLOOR, "calibrated floor")


def test_floor_selection():
    gate = _gate()
    calibrated = (gate.REL_FLOOR, gate.CAT1_FLOOR, "calibrated floor")
    for marker, with_abstract in [(False, 5), (True, 1), (False, 0)]:
        assert gate.floors(CorpusMode(marker, 5, with_abstract)) == calibrated
    assert gate.floors(CorpusMode(True, 5, 0))[:2] == (7.9, 13)
    # the calibrated floor is the one measured with abstracts, unchanged
    assert (gate.REL_FLOOR, gate.CAT1_FLOOR) == (8.7, 15)


_TITLE_ONLY = [Paper(id=f"arxiv:t{i}", title=t, abstract="", arxiv_id=f"t{i}",
                     categories=("13_chemistry-materials",))
               for i, t in enumerate(["Palladium catalyst screening for cross coupling yield",
                                      "Catalyst yield prediction from reaction text",
                                      "Graph networks for crystal stability"])]


@pytest.fixture
def title_cop():
    store = InMemoryVectorStore(StubEmbedder(dim=128))
    store.index(_TITLE_ONLY, build_chunks(_TITLE_ONLY))
    llm = StubLLM()
    return SimpleNamespace(retriever=Retriever(store, llm), verifier=verifier_mod.StubVerifier(),
                           llm=llm, store=store)


def test_changed_number_does_not_depend_on_the_corpus(title_cop, monkeypatch):
    gate = _gate()
    papers = {p.id: p for p in _TITLE_ONLY}
    ok, detail = gate.adversarial_claims(title_cop, papers, extractive=True)["changed_number"]
    assert ok and "68% -> 221% in the fixed passage" in detail
    assert gate.changed_number(verifier_mod.StubVerifier())[0]
    # still a real check of the verifier's number guard
    monkeypatch.setattr(verifier_mod, "_num_contradiction", lambda claim, passage: False)
    assert gate.changed_number(verifier_mod.StubVerifier())[0] is False


def test_hypotheses_on_titles_and_on_the_fixture_corpus(tmp_path):
    """On a title-only corpus the stub builds no hypothesis (what the battery asserts there), and the
    battery's fixture corpus yields well-formed ones (its non-vacuous check in that mode)."""
    battery = _battery()
    path = _write(tmp_path / "pub", _blank(RECORDS), marker=True)
    settings = Settings(corpus_path=path, data_dir=tmp_path / "data")
    cop = Copilot(settings)
    assert corpus_mode(settings.corpus_path, cop.papers).title_only
    # not an empty result for lack of relevant hits: the top title is above the relevance floor
    assert cop.retriever.retrieve(battery.HYP_QUERY, k_final=3)[0].relevance >= RELEVANCE_FLOOR
    assert cop.hypothesize(battery.HYP_QUERY, n=3) == []
    hs = battery.fixture_hypotheses(settings)
    assert hs
    battery.wellformed(hs)
    assert all(h.supporting[0].startswith("fixture.") for h in hs)
