# 08 — Consolidated Tech Stack and Roadmap

Status: design document written 2026-06-27; last revised 2026-11-26. The code in `phase0/aiscience` is the source of truth.

Implemented in `phase0/aiscience`: four phases whose scope differs from this roadmap. Phase 0 is the keyless grounded copilot (`app.py`, `knowledge/`); Phase 1 is the in-silico discovery loop (`discovery/`); Phase 2 is campaigns and the research program (`platform/`); and Phase 3 is false-discovery control across federated sites (`federated/`).

Not implemented: the infrastructure in the stack table (vLLM/SGLang, LiteLLM, TEI, Temporal, Neo4j, the sandbox, Kubernetes); the code deploys none of it.

---

## 1. The full stack

Every component is self-hostable. Licenses were recorded on 2026-06-27 and 2026-07-01 and were not
re-checked on 2026-11-26 unless marked.

| Plane | Component | Choice | License |
|---|---|---|---|
| Knowledge | PDF parsing | Docling (and GROBID for citations) | MIT / Apache-2.0 (Docling as recorded in [03](03-knowledge-and-hypothesis-layer.md), 2026-10-23) |
| | Embeddings | SPECTER2 (paper level) and BGE-M3 / Qwen3-Embedding (passage level) | Apache-2.0 |
| | Reranker | BGE-reranker-v2-m3 (and ColBERTv2) | Apache-2.0 / MIT |
| | Vector database | Qdrant | Apache-2.0 (as checked in November 2026) |
| | Graph database | Neo4j Community (or Apache AGE / NebulaGraph for a permissive engine) | GPLv3 / Apache-2.0 |
| | Graph RAG | LightRAG and neo4j-graphrag-python | MIT / Apache-2.0 |
| | NER, relation extraction, KG embeddings | scispaCy, GLiNER, GLiNER-RE or ReLiK, PyKEEN (not UniRel, which has no license) | MIT / Apache-2.0 / MIT |
| | Faithfulness | DeBERTa-v3 NLI and a CiteGuard-style verifier | Apache-2.0 |
| Reasoning | Agent logic | LangGraph | MIT |
| | Durable execution | Temporal (lean pilot: DBOS or the LangGraph Postgres saver) | MIT |
| | Memory | Phase 1: Postgres with pgvector, or Mem0; Phase 2: Graphiti (needs Neo4j; Zep Community Edition discontinued) | Apache-2.0 |
| | Tool protocol | MCP and a self-hosted MCP gateway | Open specification |
| Execution | Sandbox | Microsandbox (libkrun microVM); gVisor for read-only work; Kata Containers as the later default ([13 §U1](13-findings-review-and-updates.md)) | Apache-2.0 |
| | Simulators | OpenMM, PySCF, pymatgen/ASE, COBRApy, FEniCSx, Mesa | MIT / Apache / LGPL / BSD |
| | Surrogates | MACE, FNO (neuraloperator), DeepXDE / PINNs | MIT / Apache-2.0 |
| | Optimization | Ax / BoTorch (alternative: Optuna) | MIT |
| | Workflow | Covalent (MVP), then AiiDA (HPC) | Apache-2.0 / MIT |
| | Tracking and lineage | MLflow and DVC | Apache-2.0 |
| | Artifacts | MinIO (content-addressed) | AGPL-3.0 (as checked in November 2026); the official Docker image may no longer pull |
| Inference | Serving | SGLang and vLLM | Apache-2.0 |
| | Gateway | LiteLLM | MIT |
| | Embedding serving | Hugging Face TEI | Apache-2.0 |
| | Models | Qwen3-32B (workhorse), Qwen3-235B (hard reasoning), a long-context model (ingestion) | Apache-2.0 (the long-context model's license varies) |
| Governance | Guardrails | NeMo Guardrails / Guardrails AI | Apache-2.0 |
| | Provenance | Workflow-Run RO-Crate; pre-registration schema | Open specifications |
| | Audit | MinIO Object-Lock immutable log | See the MinIO row |
| Ops | Deployment | Docker Compose (pilot), then Kubernetes, Helm and ArgoCD | Apache-2.0 |
| | Secrets and registry | OpenBao or Vault, and Harbor | OpenBao MPL-2.0, Vault BUSL-1.1 since v1.15 (see [06](06-infrastructure-selfhost-security.md)); Harbor Apache-2.0 |
| | Datastores | Postgres (application, Temporal, Langfuse) | PostgreSQL License |
| | Observability | Langfuse v3, Arize Phoenix, OpenTelemetry, Prometheus/Grafana | MIT / Elastic License 2.0 (Phoenix) / Apache-2.0 / AGPL (Loki) |
| | Application framework | FastAPI and React | MIT |

Two licenses need deliberate decisions. Neo4j Community (GPLv3) is generally acceptable when accessed
over the Bolt protocol, because the application is not a derivative work; use Apache AGE (Apache-2.0,
openCypher on Postgres) or NebulaGraph (Apache-2.0) for a permissive engine. FalkorDB is not a
permissive option: it is SSPLv1 (source-available), and only its Python client is MIT. MinIO is
AGPL-3.0, so running a modified copy as a network service carries source-sharing obligations; consider
Ceph or SeaweedFS as alternatives.

Superseded (2026-11-26), reranker row: [26](26-real-embedder-and-reranker-measured.md) found that
BGE-reranker-v2-m3 and two smaller cross-encoders all lowered probe top-1 on the corpus of 67,713 papers
at the time; the shipped default is `AISCI_RERANK=none`.

Superseded (2026-11-26), application framework row: the shipped web interface is FastAPI with plain ES
modules and no build step (`phase0/aiscience/api.py`, `phase0/aiscience/web/`), not React.

---

## 2. Phased roadmap

The phases built in `phase0/aiscience` kept these names but changed scope; see
[15](15-phase2-platform.md) for the Phase 2 platform as built and [19](19-phase3-federated.md) for
Phase 3, which became federated false-discovery control across sites rather than tenancy and HPC.

### Phase 0: grounded copilot (about weeks 1–8)

Goal: trustworthy literature question answering and hypothesis generation over the corpus (4,839
papers when this roadmap was written; 67,708 papers in 34 categories as of 2026-11-26).

- Knowledge plane: Docling ingestion, Qdrant hybrid RAG, RCS and citation verification.
- Inference plane: one vLLM model (Qwen3-32B), LiteLLM and TEI.
- Hypothesis generation: vector RAG with SciMON novelty boosting (no knowledge graph yet).
- Interface: question answering and "propose hypotheses for goal X", both with provenance.
- Ops: Docker Compose, Langfuse tracing, an evaluation set of about 200 questions.
- Exit criteria: on the 200-question evaluation set, answer accuracy at or above a stated human
  baseline measured on the same questions, and no unverified citations emitted.
- It is useful without the later phases.

### Phase 1: closed loop on one domain (about months 3–6)

Goal: the full loop of hypothesis, simulation, analysis and iteration on one domain (CS/ML or
chemistry recommended).

- Reasoning plane: a LangGraph state machine; critic-filtered ranking (Elo optional); three-tier memory.
- Execution plane: Microsandbox, one or two simulator or surrogate plugins, Ax/BoTorch, and provenance in
  MLflow and MinIO.
- Governance: three human gates, pre-registration, a statistical gate, an immutable audit log, null-result
  logging.
- Durability: the LangGraph Postgres saver or DBOS (Temporal optional).
- Exit criteria: the loop reproduces a known result without intervention, then proposes and tests a new
  one that a domain expert rates as worth pursuing; every result is reproducible from its provenance.

### Phase 2: platform (about months 6–12; Option B)

Goal: a durable, cross-domain, self-hostable platform.

- Add Temporal (durable multi-day runs), the Neo4j knowledge graph (cross-domain hypotheses), the Elo
  tournament, and two or three more domain plugins.
- Move to Kubernetes and Helm; SGLang on multiple GPUs; full observability; a secrets service and Harbor;
  an air-gapped installation path.
- Governance hardening: a CiteGuard verification service, SafeScientist biosecurity routing, RO-Crate,
  an independent-replication gate.
- Exit criteria: the platform runs unattended for days across at least three domains in a customer VPC
  and passes a security review of the sandbox and audit trail.

### Phase 3: federated and institutional (12 months onward; Option C)

This phase adds per-tenant isolation, HPC (AiiDA with SLURM), data residency, SSO, a signed model
registry and a GxP/HIPAA posture.

---

## 3. Cost and resource envelope (rough, self-hosted)

| Item | Phase 0 | Phase 2 |
|---|---|---|
| GPUs | 1x A100/H100 80 GB (serves Qwen3-32B and embeddings) | 2–8x H100 (235B MoE, concurrent agents, surrogates) |
| CPU and RAM | One machine | A Kubernetes cluster (control plane, workers, GPU pool) |
| Storage | About 100 GB (corpus and indexes) | Terabytes (artifacts, provenance, audit) |
| GPU hours (the real cost) | One GPU around the clock | The dominant cost and not negligible: 2–8 H100s run around the clock regardless of token count, and a parallel search with a 235B judge per debate is GPU-bound. It needs a cost model, `branches × iters × calls × tokens ÷ tokens-per-GPU-sec`, plus wall-clock time per fidelity tier and a hard global GPU-hour budget at the search controller ([11 §C6](11-open-problems-and-limits.md)). Any speedup claim needs this denominator. |
| Team | 1–2 (full-stack and ML) | 4–6 (ML, platform and infrastructure, domain expert, frontend) |

The main cost risks are (a) token cost in tree search and Elo
(use open models for exploration and hard per-run budgets), (b) Bayesian optimization proposing
expensive simulation regions (cap them at the `GenerationStrategy` and set a global `max_trials`), and
(c) idle GPUs (time-slice shared pools).

---

## 4. Principal risks to the build and responses

| Risk | Response |
|---|---|
| Loss of trust from fabricated results or citations | Citation verification in Phase 0 is required; never emit unverified claims |
| Evaluation gaming makes results worthless | Pre-registration and a pre-outcome statistical gate from Phase 1 |
| Open-model tool calling is too unreliable for unattended runs | Models of 20B or more for tools, constrained decoding and retries; keep humans at the gates while reliability improves |
| Cross-domain KG noise (entity collisions) | Start vector-only; add the graph per domain, with human review of cross-domain edges |
| Scope overrun (full autonomy is hard) | Ship Phase 0 as a standalone product; treat full autonomy as something to demonstrate, not assume |
| Sandbox escape and containment | VM isolation, no default network and an external immutable audit log from Phase 1 |
| Operating Temporal and Kubernetes overwhelms a small team | Stay on Docker Compose and DBOS until runs need more |

---

## 5. Shortest path to a useful system

1. Index the corpus and get citation-grounded retrieval right (Phase 0), which gives a usable copilot.
2. Close the loop on one domain that can be simulated cheaply (Phase 1).
3. Harden it into the self-hostable platform (Phase 2) for data-sensitive organizations.

The corpus makes Phase 0 buildable immediately, and each phase reuses the same
plane interfaces, so earlier work is not thrown away.
