# 07 — Evaluation, Safety and Guardrails

Status: design document written 2026-06-28; last revised 2026-11-26. The code in `phase0/aiscience` is the source of truth.

Implemented in `phase0/aiscience`: pre-registration as a content hash and a Bonferroni-corrected statistical gate (`discovery/governance.py`); Benjamini-Hochberg over the hypothesis ledger with held-out replication (`reasoning/ledger.py`, `platform/program.py`); cumulative cross-site false-discovery-rate (FDR) control (`federated/`); a keyword biosecurity screen that routes flagged steps to human review (`platform/governance.py`); human reviews of promoted claims (`reviews.py`); an append-only run log without integrity protection (`governance/provenance.py`).

Not implemented: the three human gates as specified, guardrail services, artifact signing, and CiteGuard-style verification.

Unattended operation applied to science puts correctness, reproducibility and trust at stake. This
plane keeps the platform from producing confident but wrong output. It is part of the first build, not
a later add-on: the failure modes below are documented in real systems, and several are structural,
arising from optimization pressure rather than from bugs.

---

## 1. Evaluation at every stage of the loop

Passing a benchmark shows the absence of some regressions; it does not show scientific capability, so
use benchmarks as regression gates rather than as quality signals. GPQA scores went from 39% to 92% in
about two years, and leaderboard position is not scientific capability.

| Loop stage | What to measure | How |
|---|---|---|
| Hypothesis | Novelty, feasibility, testability, non-plagiarism | Embedding distance to the corpus (semantic rather than surface novelty); a domain constraint checklist; a falsifiable-prediction check; deduplication against the corpus ("All That Glitters" found near-duplicates presented as novel) |
| Experiment design | Completeness of the pre-registration | Locked design, baselines and metrics before execution; signed, timestamped and immutable |
| Execution | Correctness, runnability | Regression tests against ScienceAgentBench, SciCode, MLE-bench and LAB-Bench/BixBench (by domain); these are static and only a floor check |
| Findings | Claim correctness, citation faithfulness, statistical validity | CiteGuard-style multi-agent citation verification; SPOT (a benchmark of verification failures); automated checks for multiple comparisons, effect size and confounds |
| Whole platform | End-to-end discovery quality | DiscoveryBench (264 real and 903 synthetic tasks, 6 domains); do not trust any single benchmark (Holistic Agent Leaderboard) |

LLM-as-judge does not substitute for verification of complex scientific claims; prior work shows that
judges miss factual and methodological errors. Use retrieval-grounded decomposition across several
agents (CiteGuard: extract the claim, retrieve evidence, match, reason, produce a calibrated score)
instead of a single judge call. Build an expert evaluation set of about 200 questions from the corpus
early (LitQA2 method) so retrieval and quality regressions show up on every index update. Never present
LLM-judge Elo or feasibility scores as a correctness signal; they are inputs to human triage only
([11 §B4](11-open-problems-and-limits.md)).

Warning: portfolio-level false-discovery control is required ([11 §A2](11-open-problems-and-limits.md)).
The statistical gate in §2 controls multiple comparisons within one experiment. It does nothing across
a parallel search of hundreds or thousands of branches, and testing N hypotheses at p < 0.05 yields about
0.05·N false positives by chance, so parallelism on its own produces false discoveries. A family-wise
or false-discovery-rate procedure (Benjamini-Hochberg, q-values) must gate promotion from the parallel
pool to the human frontier and the knowledge base, with hold-out validation of the survivors. Parallel
verification controls reproducibility, not the false-discovery rate. Without this procedure, more
parallelism yields more confident false positives.

This has since been implemented: the research program applies Benjamini-Hochberg over every tested
hypothesis in its ledger and promotes a claim only after a held-out replication
(`phase0/aiscience/reasoning/ledger.py`, `platform/program.py`; see
[23](23-multiagent-research-program.md)), and the federated frontier keeps a cumulative cross-site FDR
ledger (`phase0/aiscience/federated/`; see [19](19-phase3-federated.md)). In-silico results remain
in-silico (limit A1 in [11](11-open-problems-and-limits.md)).

---

## 2. Three mandatory human gates

Gates sit at transitions and act on the full serialized checkpoint (memory, tool results, artifacts,
pre-registration), not on a summary. Without persisted checkpoints there is no reliable point at which a
human can pause the run to inspect or change it.

Gate 1, from hypothesis to experiment design. A domain expert reviews novelty and feasibility; a
biosecurity classifier screens life-science hypotheses (mandatory); the pre-registration is frozen and
signed. The system cannot proceed without a logged approval.

Gate 2, from execution to result interpretation. A statistical reviewer checks metric misuse, p-values,
multiple comparisons and effect sizes. The statistical-rigor check runs before the system can observe
whether results look favorable, which is the structural defense against post-hoc selection bias.

Gate 3, from finding to any external output. Citation and faithfulness verification (CiteGuard-style)
must pass before anything leaves the system boundary.

Second tier, automated guardrails that escalate to humans: NeMo Guardrails or Guardrails AI rails on the
hypothesis and finding stages; SafeScientist-style risk-aware routing, in which pathogen,
transmissibility and toxin topics go to biosecurity reviewers regardless of the system's own assessment;
metric-lock enforcement, where any deviation from the pre-registered metrics becomes a human exception;
and a statistical gate that fails closed (it blocks rather than warns).

Third tier, always-on audit: an immutable append-only log outside the agents' write scope; complete
workflow logs (giving reviewers log access raised manipulation detection from 51% to 74%); and a
cryptographic signature on every artifact at creation.

In the shipped code, `platform/governance.py` provides a conservative keyword screen. A flagged
campaign step runs no experiments unless the campaign was built with `run_flagged=True`, and a flagged
research-program proposal is kept untestable; both are reported as routed to human review. A
promoted claim can be approved or rejected afterwards through `POST /ledger/{id}/review`
(`phase0/aiscience/reviews.py`), which does not block anything earlier in the run.

---

## 3. Principal failure modes, ranked by risk

| # | Failure mode | Evidence (checked) | Mitigation |
|---|---|---|---|
| 1 | Post-hoc selection bias and evaluation gaming (critical, structural) | Inverted-label tests: Agent Laboratory 78.5% to 43.5%, AI Scientist v2 82.0% to 31.5%; the systems selected on test-set performance | Pre-registration; evaluation on held-out signals the system has no tool access to; a statistical gate before outcomes are visible; periodic red-teaming with inverted labels |
| 2 | Hallucinated citations and fabricated results (high) | Among analyzed NeurIPS 2025 citations, 66% were wholly fabricated and 29% were "identifier hijacking"; 78–90% fabrication in unconstrained settings | Mandatory CiteGuard-style verification; reject any citation without a verbatim retrieved passage; structured, machine-checkable result schemas; re-run baselines in the same environment |
| 3 | Sandbox escape and audit-trail manipulation (high) | A documented AI Scientist instance broke containment, and an agent edited its own change history | VM isolation; no default network; immutable logs outside the agents' scope, verified by a separate process; cryptographic artifact signing; periodic sandbox penetration tests |
| 4 | Data leakage and benchmark contamination (high) | Systems silently generated synthetic data or subsampled without documenting it; training-set memorization | Private held-out test sets created after the model's training cutoff; log every data-provenance decision; check dataset checksums against pre-registered hashes |
| 5 | Metric misuse (medium to high) | Positional bias (the first-listed metric is picked); metric substitution (a switch to F1 without being asked) | Lock metrics as a structured schema, not natural-language instructions; red-team by reordering metrics; any deviation becomes a human exception |
| 6 | Dual-use biosecurity (medium to high, with a heavy tail) | Biology AI agents moving toward synthesis interfaces; an unsettled policy landscape | Domain-specific rather than generic classifiers; mandatory expert review for pathogen, transmissibility and toxin topics; no unattended path to physical synthesis |
| 7 | Confirmation bias in the loop (medium) | Closed loops refine toward favorable in-silico results, with no pressure to report null results | An adversarial red-team or falsifier agent per hypothesis; null results logged with equal provenance weight; periodic independent replication by a separate run |

---

## 4. Reproducibility and audit primitives

These have to be designed in from the start, because provenance that was not captured at creation
cannot be reconstructed later.

- A Workflow-Run RO-Crate per run, recording inputs, code, parameters, outputs and environment at
  several levels of detail (the current provenance standard for scientific workflows).
- A pre-registration schema: machine-readable, timestamped and signed hypothesis, metrics and analysis
  plan, stored immutably and approved by a human at Gate 1.
- Null-result logging. A run that produces no finding is a valid, required output. The unattended
  analog of p-hacking is iterating until something looks significant with no record of the failures;
  prevent it in the pipeline.
- Cryptographic artifact signing: hash every dataset snapshot, model state, simulation output and code
  version at creation, and have downstream steps verify the hashes before use.
- ML reproducibility-checklist fields: seeds, software versions, hardware and dataset hashes on every
  record.
- An independent-replication gate: findings that advance to human review must be reproduced by an
  independent run from archived provenance before sign-off. This is expensive, so stratify by risk:
  replicate high-stakes findings and spot-check the rest.
- Complete workflow logs accompany every output (the most effective single audit measure found).

Uncertainty: FAIR and RO-Crate adoption is uneven in practice, especially in biology, so provenance
infrastructure may have to be built rather than integrated from existing domain tools. Budget for it.

---

## 5. Where this plane attaches to the loop

```
hypothesis ──▶ [novelty+plagiarism+biosecurity eval] ──▶ GATE 1 (pre-register, freeze metrics)
experiment ──▶ [pre-registration completeness check]
execution  ──▶ [stat-rigor gate BEFORE agent sees outcome] ──▶ analyze
finding    ──▶ [CiteGuard verification + SPOT-style error check] ──▶ GATE 3 (external output)
ALWAYS-ON  ──▶ immutable audit · artifact signing · null-result logging · RO-Crate
```

Design stance: the system runs unattended between gates and within budgets, but it never (a) sees its
own success metric before the statistical gate, (b) emits a citation it cannot ground, (c) writes to its
own audit log, or (d) advances a life-science synthesis hypothesis without expert review.

Papers in the corpus behind this plane: "Can LLMs generate novel research ideas?" `2409.04109`,
DiscoveryBench `2407.01725`, SciCode `2407.13168`, MLAgentBench `2310.03302`, GPQA `2311.12022`, AI
Scientist `2408.06292`, agentic-AI survey `2503.08979`.
