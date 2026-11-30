"""Retrieval-quality probe — a lightweight eval harness for Phase 0.

Each probe is a (query, expected cite_key, difficulty): 15 probes over 10 distinct landmark
papers (the 5 hard probes reuse easy landmarks). "easy" queries are the landmark's title
words, so its title chunk always matches; `_promote_titles` then shows a body chunk instead,
while the final sort keys on the title chunk's (selection) relevance and breaks ties by IDF
coverage of the title + shown passage. Easy EXACT@1 therefore mostly measures that tie-break
among papers whose titles carry the same words. A landmark with an empty abstract keeps its
title chunk; each run prints those as warnings (on the 67,708-paper corpus, 2026-11-26: AlphaFold 2,
10.1038/s41586-021-03819-2; MACE, 2206.07697; FNO, 2010.08895; in the public copy, whose shards
carry no abstracts, every landmark is warned about). "hard" probes are
conceptual paraphrases with little lexical overlap — where the *stub* embedder (bag-of-words)
is weak and a real semantic embedder is needed.

Two metrics:
  - EXACT hit@k:   the one labelled landmark paper is in the top-k. Strict, and biased toward
    lexical exact-match: an equivalent-but-different paper is scored a miss.
  - CONCEPT hit@k: a category-overlap proxy — a hit is any retrieved paper sharing ANY
    category with the landmark. A random ranker scores about 7% at @1 and 27% at @5 (computed
    over the 67,713-paper corpus of 2026-11), per-landmark chance varies about 6-fold, and @5 is
    saturated (15/15).

Reports both (+ MRR on exact), split by difficulty, as 'k/n (xx%) [lo-hi]' with 95% Wilson
intervals, plus the hit@1 range over the orders of rank-1 ties under the final sort key
(eval/_report.py; under a non-stub LLM no extra model call is made for it, so it is labelled
approximate). A landmark missing from the corpus aborts the run with exit 1 instead of
being scored as a miss; a landmark with an empty abstract is printed as a warning.

  cd phase0 && PYTHONPATH=. python3 eval/run_probes.py

(The script puts phase0 on sys.path itself, so the PYTHONPATH is belt and braces.)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aiscience.app import Copilot                       # noqa: E402
from eval._report import count, hit1_range, rank1_tie, tie_llm    # noqa: E402

# (query, expected cite_key that should surface, difficulty). 10 distinct landmarks: every hard
# probe reuses an easy probe's landmark.
PROBES = [
    # --- easy: the query is the landmark's title words ---
    ("highly accurate protein structure prediction", "10.1038/s41586-021-03819-2", "easy"),
    ("equivariant message passing force fields molecular", "2206.07697", "easy"),
    ("fourier neural operator parametric partial differential equations", "2010.08895", "easy"),
    ("sparse identification nonlinear dynamical systems governing equations", "1509.03580", "easy"),
    ("automated open ended scientific discovery", "2408.06292", "easy"),
    ("retrieval augmented generative agent scientific research", "2312.07559", "easy"),
    ("scientific inspiration machines optimized novelty", "2305.14259", "easy"),
    ("graduate level google proof question answering benchmark", "2311.12022", "easy"),
    ("reflexion language agents verbal reinforcement learning", "2303.11366", "easy"),
    ("data driven discovery with large language models benchmark", "2407.01725", "easy"),
    # --- hard: conceptual paraphrase, little lexical overlap with the title ---
    ("predict the 3D shape of a protein from its amino acid sequence", "10.1038/s41586-021-03819-2", "hard"),
    ("let a computer invent and run its own experiments to make discoveries", "2408.06292", "hard"),
    ("teach an AI agent to learn from its own mistakes across attempts", "2303.11366", "hard"),
    ("automatically find the math equation behind a dataset", "1509.03580", "hard"),
    ("answer research questions without making up fake references", "2312.07559", "hard"),
]


def concept_rank(landmark_cats: set, top_papers: list) -> int:
    """1-based rank of the first retrieved paper sharing ANY category with the landmark, or 0 if
    none in top-k (0 also for a landmark with no categories). A category-overlap proxy for a
    topically-correct result: it credits an on-topic non-landmark paper, but a broad category
    also credits off-topic ones (see the module docstring for chance rates)."""
    if not landmark_cats:
        return 0
    for i, p in enumerate(top_papers, start=1):
        if landmark_cats & set(getattr(p, "categories", ()) or ()):
            return i
    return 0


def missing_landmarks(by_key: dict) -> list[str]:
    """Expected cite_keys of PROBES that are not in the corpus, in first-seen order."""
    return list(dict.fromkeys(e for _, e, _ in PROBES if e not in by_key))


def main() -> int:
    cop = Copilot()
    by_key = {p.cite_key: p for p in cop.store.papers.values()}   # cite_key -> Paper (for categories)
    print(f"corpus: {cop.store.size} chunks | config: {cop.effective_summary()}\n")
    missing = missing_landmarks(by_key)
    if missing:
        print(f"ERROR: {len(missing)} landmark(s) not in the corpus, so the probes cannot score them: "
              f"{', '.join(missing)}")
        return 1
    for key in dict.fromkeys(e for _, e, _ in PROBES):
        if not (by_key[key].abstract or "").strip():
            print(f"warning: landmark {key} has an empty abstract (its title chunk is what is shown)")
    n_landmarks = len({e for _, e, _ in PROBES})
    print(f"{len(PROBES)} probes, {n_landmarks} distinct landmarks\n")
    # each row: (exact_hit1, exact_hit5, mrr, concept_hit1, concept_hit5,
    #            exact@1 lo, exact@1 hi, concept@1 lo, concept@1 hi, rank-1 tie size)
    rows, agg = [], {"easy": [], "hard": []}
    llm = tie_llm(cop.llm)      # the stub only: no extra model call under a real LLM
    for query, expect, diff in PROBES:
        hits = cop.retriever.retrieve(query, k_final=5)
        keys = [h.paper.cite_key for h in hits]
        rank = keys.index(expect) + 1 if expect in keys else 0
        lcats = set(by_key[expect].categories)
        crank = concept_rank(lcats, [h.paper for h in hits])
        tied = rank1_tie(cop.store, query, hits, llm)
        elo, ehi = hit1_range(tied, lambda h: h.paper.cite_key == expect)
        clo, chi = hit1_range(tied, lambda h: concept_rank(lcats, [h.paper]) == 1)
        agg[diff].append((rank == 1, rank != 0, 1.0 / rank if rank else 0.0, crank == 1, crank != 0,
                          elo, ehi, clo, chi, len(tied)))
        mark = "✓1" if rank == 1 else ("·5" if rank else "✗ ")
        rows.append(f"  [{diff:4}] {mark} rank={rank or '—'}  concept@{crank or '—'}  "
                    f"tie={len(tied)}  {query[:44]}")
    print("\n".join(rows))

    def fmt(label, a):
        n = len(a)
        k = [sum(x[j] for x in a) for j in (0, 1, 3, 4)]
        return (f"  {label:4}  exact hit@1={count(k[0], n)}  hit@5={count(k[1], n)}"
                f"  MRR={sum(x[2] for x in a)/n:.2f}\n"
                f"        CONCEPT hit@1={count(k[2], n)}  hit@5={count(k[3], n)}")
    print("\n=== summary — EXACT landmark (strict, lexical-biased) vs CONCEPT (category proxy) ===")
    for diff in ("easy", "hard"):
        if agg[diff]:
            print(fmt(diff, agg[diff]))
    every = agg["easy"] + agg["hard"]
    print(fmt("ALL", every))
    lo_hi = [sum(x[j] for x in every) for j in (5, 6, 7, 8)]
    print(f"  rank-1 ties: {sum(x[9] > 1 for x in every)} of {len(every)} queries; hit@1 range over "
          f"tie orders: exact {lo_hi[0]}-{lo_hi[1]}, CONCEPT {lo_hi[2]}-{lo_hi[3]}"
          + ("" if llm is not None else " (approximate: shown-passage relevance)"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
