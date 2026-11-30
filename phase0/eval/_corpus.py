"""Which corpus an eval is running on: the corpus with abstracts, or the public title-only copy.

The public copy of the corpus (tools/export_public_corpus.py) keeps every record's title and
metadata and blanks every abstract, and writes PUBLIC_EXPORT.json beside the shards. The evals'
relevance floors and several of their checks were calibrated on the corpus with abstracts, so
run_grounding_check.py and robustness_battery.py read the mode from here and print it.

A corpus counts as title-only when BOTH hold:
  - PUBLIC_EXPORT.json sits beside the corpus files (the export writes it; the collector treats
    it as the statement that a corpus is abstract-free), and
  - no loaded paper has an abstract.
The marker alone is not enough: a copy whose abstracts were partly fetched again
(AI4SCI_REFETCH_ABSTRACTS) keeps the marker until a complete re-fetch removes it, and the
title-only floor must never apply to a corpus that has abstracts. Missing abstracts alone are not
enough either: a corpus that is not the public export (a user's own titles, a broken load) has no
calibrated title-only numbers, so it keeps the original floor and fails loudly if it misses it.
Every mode, including the two mismatches, is printed by `describe`.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from aiscience.knowledge.ingest import corpus_files

# The file name tools/export_public_corpus.py writes; equal to collect_papers.PUBLIC_MARKER
# (tests/test_eval_corpus_mode.py checks it).
PUBLIC_MARKER = "PUBLIC_EXPORT.json"


@dataclass(frozen=True)
class CorpusMode:
    marker: bool            # PUBLIC_MARKER beside the corpus files
    papers: int             # papers loaded
    with_abstract: int      # papers whose abstract is not blank

    @property
    def title_only(self) -> bool:
        return self.marker and self.with_abstract == 0

    def describe(self) -> str:
        """One line for the eval's output (no trailing effect; the caller appends what it does)."""
        n, k = self.papers, self.with_abstract
        if self.title_only:
            return f"corpus: public title-only copy ({PUBLIC_MARKER}; 0 of {n} papers have an abstract)"
        if self.marker:
            return (f"corpus: {PUBLIC_MARKER} present but {k} of {n} papers have an abstract, "
                    f"so it is not treated as title-only")
        if k == 0:
            return (f"corpus: no paper has an abstract ({n} papers) but there is no {PUBLIC_MARKER}, "
                    f"so it is not treated as title-only")
        return f"corpus: with abstracts ({k} of {n} papers have an abstract)"


def marker_present(corpus_path: str | Path) -> bool:
    """True when PUBLIC_MARKER sits in the directory of the corpus files that `corpus_path`
    resolves to (shards papers-0001.json, ... or a single file; see ingest.corpus_files)."""
    files = corpus_files(corpus_path)
    if files:
        folder = files[0].parent
    else:
        p = Path(corpus_path)
        folder = p if p.is_dir() else p.parent
    return (folder / PUBLIC_MARKER).is_file()


def corpus_mode(corpus_path: str | Path, papers) -> CorpusMode:
    """The mode of the corpus at `corpus_path`, given the papers loaded from it."""
    papers = list(papers)
    return CorpusMode(marker=marker_present(corpus_path), papers=len(papers),
                      with_abstract=sum(1 for p in papers if (p.abstract or "").strip()))
