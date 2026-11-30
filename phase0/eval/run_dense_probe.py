"""Dense-only retrieval probe — isolates EMBEDDING quality.

run_probes.py and run_grounding_check.py both route through the RCS reranker, so
a weak (stub) RCS masks the embedder. This probe bypasses BM25 and RCS entirely:
it ranks each landmark by `dense_search` alone, so the numbers reflect the
configured embedder and nothing else.

  cd phase0 && PYTHONPATH=. python3 eval/run_dense_probe.py                  # stub (default)
  cd phase0 && AISCI_EMBED=api PYTHONPATH=. python3 eval/run_dense_probe.py  # real (e.g. Ollama nomic)

(The script puts phase0 on sys.path itself, so the PYTHONPATH is belt and braces.)

Reading the numbers:
  - Ranks are CHUNK ranks over the top 10 dense rows, with no per-paper dedup (unlike the dense
    stage of run_retrieval_matrix.py): hit@k means the landmark has a chunk among the top k
    chunks, not among the top k papers. Under the stub embedder the top-10 chunks belong to 9-10
    distinct papers; under a real embedder that is unmeasured.
  - The 'hard' split (conceptual paraphrases, little lexical overlap) is the real
    test — a bag-of-words stub scores ~0 there; a semantic embedder bridges it.
  - hit@1 is UNRELIABLE on this dense corpus: it has many near-duplicate papers,
    so a good semantic embedder clusters relevant siblings and the ONE labelled
    landmark often lands at rank 2-3. Prefer hit@10 + the easy/hard gap.
  - Counts print as 'k/n (xx%) [lo-hi]' with 95% Wilson intervals: n is 10 easy and 5 hard.
    A landmark missing from the corpus aborts the run with exit 1.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aiscience.app import Copilot                       # noqa: E402
from eval._report import count                           # noqa: E402
from eval.run_probes import PROBES, missing_landmarks    # noqa: E402


def main() -> int:
    cop = Copilot()
    print(f"embed={cop.settings.embed} store={cop.settings.store} | {cop.store.size} chunks "
          f"(dense-only — no BM25, no RCS)\n")
    missing = missing_landmarks({p.cite_key: p for p in cop.store.papers.values()})
    if missing:
        print(f"ERROR: {len(missing)} landmark(s) not in the corpus, so the probes cannot score them: "
              f"{', '.join(missing)}")
        return 1
    agg = {"easy": [], "hard": []}
    for query, expect, diff in PROBES:
        rows = cop.store.dense_search(query, 10)
        rank = 0
        for r, (row, _s) in enumerate(rows, 1):
            if cop.store.paper_of(cop.store.chunk_at(row)).cite_key == expect:
                rank = r
                break
        agg[diff].append((rank == 1, 0 < rank <= 5, 0 < rank <= 10, 1.0 / rank if rank else 0.0))

    def line(label, a):
        n = len(a)
        k = [sum(x[j] for x in a) for j in range(3)]
        return (f"  {label:4}  chunk hit@1={count(k[0], n)}  hit@5={count(k[1], n)}  "
                f"hit@10={count(k[2], n)}  MRR={sum(x[3] for x in a) / max(n, 1):.2f}")

    print(line("easy", agg["easy"]))
    print(line("hard", agg["hard"]))
    print(line("ALL", agg["easy"] + agg["hard"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
