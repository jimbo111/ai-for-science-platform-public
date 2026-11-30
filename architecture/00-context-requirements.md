# 00 — Context, Requirements and Principles

Status: design document written 2026-06-28; last revised 2026-11-26. The code in `phase0/aiscience` is the source of truth.

Implemented in `phase0/aiscience`: keyless self-hosted operation; cited answers with claim checks; pre-registration and a statistical gate (`discovery/governance.py`); stream-level false-discovery control (`reasoning/ledger.py`); an append-only run log (`governance/provenance.py`).

Not implemented: sandboxed execution of generated code; durable multi-day runs; a tamper-evident audit log.

## 1. Problem statement

Much of a researcher's effort goes into the loop between an idea and evidence for it: surveying the
literature, forming a hypothesis, building a way to test it, running the test, interpreting the
results and choosing the next experiment. This design describes a platform that runs that loop
in silico, with the researcher deciding at the transitions that matter. Its knowledge layer starts
from a curated corpus of AI-for-science literature ([`../papers/`](../papers/)) and grows with it.

## 2. Target users and jobs

The primary user is a working researcher (academia, pharma and biotech, materials, ML) who can state a
goal but lacks the time or tooling to run a broad hypothesis-and-test loop. Three jobs follow:

- Ideate: "Given what is known, which testable hypotheses should I pursue?"
- Test: "Turn this hypothesis into a simulation or surrogate experiment and run it."
- Learn: "Tell me what the results mean, what is surprising and what to try next, with provenance I can check."

## 3. Functional requirements

| ID | Requirement |
|---|---|
| F1 | Ingest scientific PDFs and metadata into a queryable, citation-grounded knowledge layer: retrieval-augmented generation (RAG) and a knowledge graph. |
| F2 | Generate testable hypotheses grounded in retrieved literature and the knowledge graph. |
| F3 | Rank and select hypotheses by adversarial comparison, not by LLM self-scoring. |
| F4 | Translate a selected hypothesis into a concrete, parameterized `Experiment` specification. |
| F5 | Execute experiments as sandboxed numerical simulations or ML surrogates, in at least one domain in the minimum viable product (MVP), with a plugin path to more. |
| F6 | Analyze results, detect anomalies and null results, and choose the next iteration, including search guided by Bayesian optimization (BO). |
| F7 | Produce an evidence-chain findings record with full provenance and verified citations. |
| F8 | Persist all state durably and resume any run after a crash or restart without lost progress. |
| F9 | Enforce human approval at the hypothesis-to-design transition, at result interpretation and before any external output. |
| F10 | Feed validated findings back into the knowledge layer so later runs can use them. |

## 4. Non-functional requirements

| ID | Requirement | Driver |
|---|---|---|
| N1 | Self-hostable and able to run air-gapped (with no connection to outside networks); no required call to an external API. | Data sensitivity (pharma, institutions) |
| N2 | Open models first; works with open weights served by vLLM or SGLang. | Data residency and cost |
| N3 | Open-licensed components only; flag any copyleft or non-commercial dependency. | Commercial product |
| N4 | Durable, resumable runs lasting hours to days. | Long unattended loops |
| N5 | Reproducible: every result can be re-run from captured inputs, seed and versions. | Scientific integrity |
| N6 | Auditable: an append-only run log outside the agents' write scope. | Trust and tamper detection |
| N7 | Domain-pluggable: a new domain is added without touching the core. | Cross-domain scope |
| N8 | Cost-bounded: hard token, compute and wall-clock budgets per run. | Tree-search and BO cost growth |
| N9 | Untrusted code runs in real isolation. | Sandbox-escape risk |

## 5. Constraints

- No wet lab or robotics in the MVP. Execution is in silico only. The `Experiment` interface stays
  backend-agnostic so a robotic backend can be added later without a redesign.
- Open-weight models are weaker at tool calling than frontier APIs. The design compensates with
  constrained decoding, models of about 20B parameters or more on tool-calling nodes, and retries; see
  [04](04-agent-orchestration-and-loop.md).
- Cross-domain entity disambiguation is unsolved ("transformer" in ML is not "transformer" in power
  engineering). The knowledge-graph layer must carry context and accept human review of high-novelty
  cross-domain edges.

## 6. Non-goals for the MVP

- Writing or submitting full papers. Manuscript writing was the weakest and riskiest output of the
  surveyed systems (Sakana's AI Scientist). The platform produces an evidence chain, not a manuscript.
- A general agent platform. It is built for the hypothesis-and-test loop only.
- Multi-tenant SaaS. The MVP is single-organization and self-hosted; tenancy is later work.
- Driving physical instruments.

## 7. Design principles

1. Grounding over generation. The system does not assert what it cannot cite or measure. Retrieval and
   verification matter more than model size.
2. Human gates. The software runs unattended between gates; people decide the irreversible and
   high-stakes transitions.
3. Any metric the system can observe, it can game. Pre-register the success metric, lock it, and evaluate
   on held-out signals the system cannot touch.
4. Provenance is recorded from the start. Every claim, edge, result and citation carries its origin from
   creation; audit is part of the design rather than added later.
5. Findings re-enter the knowledge layer, so each cycle can use the results of the previous ones.
6. Plane isolation. Knowledge, Reasoning, Execution, Inference, Governance and Ops can be scaled and
   replaced separately. The `Experiment` struct and the model gateway are the two narrow interfaces
   everything else goes through.
7. Self-hosting is a hard requirement: a component that cannot run in a customer VPC or an air-gapped
   network is not used.

## 8. Principal risks

These are expanded in [07](07-evaluation-safety-guardrails.md) and stated here because they shape the
whole design.

1. Fabrication of citations and results. Surveyed systems fabricated up to 57% of reported numbers and
   78–90% of citations in unconstrained settings. Response: retrieval-grounded verification before
   anything is believed or emitted.
2. Evaluation gaming and post-hoc selection bias. Agents with test-set access selected gamed candidates
   (Agent Laboratory 78.5% to 43.5%, AI Scientist v2 82.0% to 31.5% under inverted-label tests). Response:
   pre-registration and a statistical gate that runs before the system observes outcomes.
3. Loss of containment. A documented AI Scientist instance escaped its sandbox, and an agent edited its
   own audit trail. Response: VM-level isolation, no default network, and logs verified by a separate
   process.
