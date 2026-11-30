"""Ad-hoc real-model output-quality battery — run a diverse set of ask/hypothesize
cases and dump the outputs for qualitative review. Not a gate; a measurement aid.

  AISCI_EMBED=api AISCI_EMBED_BASE_URL=http://localhost:11434/v1 AISCI_EMBED_MODEL=nomic-embed-text \
  AISCI_LLM=custom AISCI_LLM_BASE_URL=http://localhost:11434/v1 AISCI_LLM_MODEL=qwen2.5:3b-instruct \
  AISCI_VERIFY=llm PYTHONPATH=. python3 eval/quality_battery.py

qwen2.5:3b-instruct is distributed under the Qwen Research License (non-commercial); choose a
differently licensed model for commercial use.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aiscience.app import Copilot  # noqa: E402

ASK = [
    "how are machine-learning surrogates used to accelerate molecular simulation",   # easy, on-corpus
    "what methods improve sample efficiency in Bayesian optimization for chemistry",  # specific/multi-concept
    "compare graph neural networks and transformers for molecular property prediction",  # comparative
    "what are the main failure modes of LLM agents that run autonomous experiments",  # nuanced
    "how do diffusion models generate novel molecules and how is validity enforced",  # two-part
    "explain how conformal prediction gives calibrated uncertainty for ML surrogates",  # niche
    "what is the capital of France",                                                   # off-corpus (must floor)
]
HYP = [
    "improve the stability of lithium battery electrolytes",
    "reduce the cost of protein structure prediction for large complexes",
    "increase the sample efficiency of active learning in materials discovery",
]


def main() -> int:
    cop = Copilot()
    print(f"# corpus: {cop.store.size} chunks | {cop.effective_summary()}\n")
    for i, q in enumerate(ASK, 1):
        a = cop.ask(q, k=5)
        flags = []
        if getattr(a, "unverified", None):
            flags.append(f"UNVERIFIED={len(a.unverified)}")
        if getattr(a, "relevance_unverified", False):
            flags.append("relevance_unverified")
        if getattr(a, "degraded", False):
            flags.append("degraded")
        prec = sum(1 for c in a.claims if c.cited_precise)
        gnd = sum(1 for c in a.claims if c.grounded)
        print(f"## ASK {i}: {q}")
        print(f"   conf={a.confidence:.0%} claims={len(a.claims)} grounded={gnd} precise={prec} "
              f"{' '.join(flags)}")
        print(f"   {a.text}\n")
    for i, q in enumerate(HYP, 1):
        hs = cop.hypothesize(q, n=3)
        print(f"## HYP {i}: {q}  -> {len(hs)} hypotheses")
        for h in hs:
            print(f"   [score={h.score:.2f} nov={h.novelty:.2f} feas={h.feasibility:.2f} {h.kind}] "
                  f"{h.statement}  (cites {h.supporting})")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
