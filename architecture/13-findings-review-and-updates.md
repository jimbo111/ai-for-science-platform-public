# 13 — Findings review and architecture updates

Status: design document written 2026-06-27; last revised 2026-11-26. It records design decisions; of
its six updates only parts of U6 exist in code, as pure-Python Benjamini-Hochberg control and split
conformal calibration in `phase0/aiscience/discovery/governance.py` and `discovery/conformal.py`. The
code is the source of truth.

This document reconciles what had been gathered by late June 2026 (the corpus at the time, 4,839
papers; the limits register in [11](11-open-problems-and-limits.md); the open-source survey in
[12](12-open-source-toolkit.md)) against one question: does the architecture need to change?

## Verdict

The six-plane, gated, compounding-loop design holds. The findings call for six incremental updates:
five that strengthen known weak spots or close gaps the open-source survey showed to be solvable, and
one reversal of a core decision (the sandbox). None of them changes the structure, and none removes the
two standing limits ([11 §A1 and §B1](11-open-problems-and-limits.md)).

---

## The six updates

### U1 · Kata Containers becomes the default sandbox (a reversal); resolves [11 §C1](11-open-problems-and-limits.md)
Before: Microsandbox (pre-1.0, on libkrun) was the only sandbox, and multi-GPU jobs ran outside the
microVM, so the most valuable jobs had the weakest isolation. Now: Kata Containers (Apache-2.0, CNCF,
Kubernetes-native, GPU passthrough) is the production default; gVisor (GPU-capable through `nvproxy`)
serves read-only surrogate inference; Microsandbox becomes optional once it matures. This was a critical
item: the security boundary for arbitrary agent code was pre-1.0, and GPU jobs were not isolated. Kata
isolates single-node GPU jobs with passthrough. Truly distributed multi-node HPC jobs still need a
locked-down node pool. Basis: the simulation and infrastructure parts of the survey, plus the documented
GPU support of gVisor and Kata. Updated: ADR-07 in [02](02-architecture-options-and-adrs.md),
[05](05-experiment-execution-layer.md), [11 §C1](11-open-problems-and-limits.md). Not implemented: the
current code runs no model-generated code and has no sandbox.

### U2 · The air-gapped citation verification gap is closed by design; resolves [11 §D2](11-open-problems-and-limits.md)
Before: Gate 3 citation verification resolved DOIs against Crossref or Semantic Scholar and silently
degraded offline. Now: the knowledge plane ingests a local OpenAlex snapshot (about 250M works; the
dataset is CC0), the Crossref public data file and peS2o/S2ORC (ODC-BY as recorded in June 2026), which
gives offline DOI, metadata and full-text resolution for the citation-checking step. Two caveats from a
later license check (2026-11-25): OpenAlex ships abstracts only as an inverted index, and its CC0 cannot
waive publishers' copyright in abstract text. Updated: [03 §3](03-knowledge-and-hypothesis-layer.md),
[11 §D2](11-open-problems-and-limits.md). Not implemented: the code verifies claims only against
passages retrieved from its own corpus.

### U3 · Domain foundation models become a first-class component (from corpus category 06)
The corpus's highest-impact category (AlphaFold, ESM, MatterGen, GNoME, RFdiffusion) had no clear place
in the architecture. These models play two roles, now made explicit:

- Generative models in the hypothesis step: MatterGen (materials), RFdiffusion (proteins) and
  Boltz-design propose candidates far better than blind enumeration.
- Predictive models as a tier in the execution fidelity ladder: Boltz-2 (structure and affinity,
  reported to be about 1000 times faster than free-energy perturbation), ESMFold, MatterSim. For their domains
  these are often the cheapest accurate "experiment".

The execution plugin taxonomy therefore grows from {simulator, ML surrogate} to {simulator, ML
surrogate, domain foundation model}. For a commercial product, use Boltz-2, ESM-2, MatterGen and
MatterSim (all MIT as recorded in June 2026). AlphaFold3 is non-commercial (CC-BY-NC-SA with gated
weights) and is excluded; Boltz-2 replaces it. Microsoft describes MatterGen with MatterSim as a
generate-and-simulate "flywheel", the same shape as the compounding loop here. Updated:
[03](03-knowledge-and-hypothesis-layer.md), [05 §1](05-experiment-execution-layer.md),
[12](12-open-source-toolkit.md). Not implemented: the code's oracles are a stub, RDKit QED, a 3D shape
screen and an AutoDock Vina adapter ([18](18-phase1-cost-asymmetric-oracle.md)).

### U4 · Symbolic regression and equation discovery in the analyzer (from corpus category 05)
Before: the analyzer interpreted results. Now: it can run symbolic regression or sparse system
identification (PySR, Apache-2.0; PySINDy) to turn results into an interpretable governing relationship,
a candidate law rather than a summary. This puts the corpus's "discovery from data" line (SINDy, AI
Feynman, FunSearch, symbolic models) to work and gives a route to an interpretable world model
([10 §4.3](10-throughput-scaling.md)). Updated: [04](04-agent-orchestration-and-loop.md),
[12](12-open-source-toolkit.md). Not implemented.

### U5 · Two operating modes, made explicit (from [11 §B1](11-open-problems-and-limits.md))
The deepest finding of the review is that the world model is calibrated only for parametric problems
rich in surrogates or foundation models. That finding becomes the product framing:

- Mode 1, parametric discovery: a defined variable space with surrogates or foundation models, driven by
  Bayesian optimization (materials screening, molecular design, PDE design spaces). Large speed-ups are
  plausible only here.
- Mode 2, literature-grounded research assistant: everything else (ideation, grounded synthesis, code
  and data analysis). The design estimate was a speed-up of about 10 times, not 1,000 times; neither
  figure has been measured.

The six planes are the same; the operating regime differs. Present Mode 1 where it applies and Mode 2
everywhere else, and do not blur them. Basis: [11 §B1 and §D1](11-open-problems-and-limits.md). Updated:
[README](README.md), [01](01-reference-architecture.md).

### U6 · Named implementations for the critical gaps ([11 §A2 and §A3](11-open-problems-and-limits.md))
Each specified fix gets a library: MAPIE (conformal uncertainty) for the surrogate out-of-distribution (OOD)
escalation gate (A3); statsmodels or `scipy.stats.false_discovery_control` (Benjamini-Hochberg) for the
portfolio false-discovery-rate (FDR) promotion gate (A2); XGrammar (already in vLLM and SGLang) for open-model
tool-call reliability (B2); Inspect AI as the evaluation harness for the gated agent loop; DSPy to compile the
hypothesis and ranker agents instead of hand-tuning prompts. Recorded in [12](12-open-source-toolkit.md).

What was built differs: the code implements Benjamini-Hochberg, Benjamini-Yekutieli and LORD++ itself
in pure Python (`discovery/governance.py`, `federated/ledger.py`, `federated/online_fdr.py`) and split
conformal calibration in numpy (`discovery/conformal.py`), so the default install needs only numpy. It
uses none of MAPIE, statsmodels, XGrammar, Inspect AI or DSPy.

---

## Build-strategy findings (not architecture changes)

- Fork rather than build the Elo tournament: open reimplementations of the AI co-scientist pattern exist
  (two on LangGraph with generate, debate, evolve and Elo). (The code later implemented a small Elo
  ranker of its own, `platform/elo.py`, rated from oracle-derived estimates; see
  [15](15-phase2-platform.md).)
- PaperQA2, ChemCrow and Aviary are forkable libraries for, respectively, the literature agent, a
  domain tool-using designer and the agent evaluation gym.
- The MatterGen and MatterSim "flywheel" and Voyager's skill library (corpus category 07) both match the
  compounding loop with an experiment ledger.

---

## What did not change

The six planes; the gated closed loop; the compounding feedback; LangGraph with Temporal (the Microsoft
Agent Framework reached general availability but does not fit better); Qdrant with Neo4j; vLLM and
SGLang (TGI is in maintenance mode); the Ax/BoTorch loop; the phased roadmap; the three human gates. The
survey confirmed these picks rather than displacing them.

## The two limits no finding removed

1. [A1] In-silico results are not reality. The loop validates against simulators and foundation models,
   which approximate reality, so it can compound artifacts. Every result stays in-silico until an
   out-of-band real-world check. Domain foundation models raise in-silico fidelity; they do not make it
   reality.
2. [B1] A belief model needs coordinates. Large speed-ups are plausible in Mode 1 (parametric) and
   heuristic at best in Mode 2 (open-ended). U5 states this openly.

The findings tightened the architecture (a mature sandbox, an air-gap path for citation checks, two new
component classes from the corpus, named libraries for the hard gaps) without changing its shape. No
redesign is required.
