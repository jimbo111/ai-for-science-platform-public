"""Coverage probe for the 2026-11 corpus expansion: does `ask` find strong evidence in the newly
added and previously thin fields? Compare two corpora by running it twice:

    AISCI_CORPUS=/path/to/old/papers.json PYTHONPATH=. python3 eval/run_coverage_probe.py
    PYTHONPATH=. python3 eval/run_coverage_probe.py

HONEST SCOPE: the questions were written AFTER the fields were chosen (not pre-registered) and
there are only 14. With the keyless stub the relevance score is the share of query content words
found in the passage, so a "strong passage" (relevance >= STRONG = 6.0) means at least 60%
query-word overlap. `ask` returns at most k=6 passages per question, so the ceiling is 84 (75
measured on the 2026-11 corpus). The questions closely mirror the collector's own search queries
for these fields, so comparing two corpora mostly shows that the collector's queries returned
papers, not that answers are better or correct.
"""
from __future__ import annotations

from aiscience.app import Copilot

STRONG = 6.0   # RCS relevance (0-10) at or above which a retrieved passage counts as strong evidence

QUESTIONS = [
    ("27 pharmacology", "How is machine learning used to predict ADMET properties and drug toxicity?"),
    ("27 pharmacology", "physiologically based pharmacokinetic modeling with machine learning"),
    ("28 social science", "Can large language models simulate human survey respondents?"),
    ("29 sci computing", "LLM code generation for HPC and Fortran to C++ translation"),
    ("30 integrity", "fabricated citations and hallucinated references in AI generated scientific papers"),
    ("31 engineering/EDA", "reinforcement learning for chip placement and analog circuit sizing"),
    ("32 synthetic biology", "machine learning for metabolic pathway design in biofoundries"),
    ("33 geoscience", "deep learning full waveform inversion for seismic imaging"),
    ("34 instrumentation", "autonomous beamline control with Bayesian optimization at synchrotrons"),
    ("20 energy (thin)", "machine learning prediction of lithium-ion battery degradation and state of health"),
    ("21 security (thin)", "prompt injection defenses for LLM agents"),
    ("35 PQC (new)", "concrete security estimates for lattice-based key encapsulation parameters"),
    ("35 PQC (new)", "machine learning attacks that recover sparse secrets from learning with errors"),
    ("35 PQC (new)", "masking and constant-time countermeasures for lattice cryptography implementations"),
    ("35 PQC (new)", "hybrid post-quantum key exchange deployment and crypto agility"),
    ("18 methods", "online false discovery rate control with e-values"),
    ("10 retrieval", "reasoning-intensive retrieval and reranking benchmarks"),
    ("01 landmark", "AI Scientist-v2 agentic tree search workshop paper"),
]


def main() -> None:
    cop = Copilot()
    print(f"corpus: {len(cop.store.papers)} papers")
    print(f"{'field':20} {'top rel':>7} {'strong':>6}  lead passage")
    tops, strong_total, refused = [], 0, 0
    for field, q in QUESTIONS:
        a = cop.ask(q)
        if a.text.startswith("No sufficiently relevant"):
            refused += 1
            print(f"{field:20} {'REFUSED':>14}")
            tops.append(0.0)
            continue
        strong = sum(1 for h in a.hits if (h.relevance or 0.0) >= STRONG)
        strong_total += strong
        tops.append(a.top_relevance or 0.0)
        print(f"{field:20} {tops[-1]:7.1f} {strong:6d}  {a.hits[0].paper.title[:70] if a.hits else ''}")
    print(f"\nstrong passages (rel >= {STRONG:g}): {strong_total} over {len(QUESTIONS)} questions | "
          f"mean top relevance {sum(tops) / len(tops):.2f} | refused {refused}")


if __name__ == "__main__":
    main()
