# 02 — Architecture Options and Decision Records

Status: design document written 2026-06-28; last revised 2026-11-26. The code in `phase0/aiscience` is the source of truth.

Implemented in `phase0/aiscience`: part of the "build A as a subset of B" recommendation, namely an OpenAI-compatible gateway (`models/gateway.py`); the `Experiment` struct (`reasoning/scheduler.py`); Qdrant as an optional store (`knowledge/qdrant_store.py`); pre-registration and a statistical gate (`discovery/governance.py`).

Not implemented: LangGraph, Temporal, Neo4j, the sandbox, Covalent/AiiDA, and the MinIO audit log.

This document sets out three architectures on a gradient of complexity and ambition, a decision
matrix, a recommendation, and the architecture decision records (ADRs) for the recommended build.
License statements below were recorded when the document was written and were not re-checked on
2026-11-26 unless marked.

---

## 1. Three architectures

### Option A: lean pilot (single node)

One machine, or one large GPU server, proving the loop on one domain.

- Orchestration: LangGraph with its built-in Postgres checkpointer (no Temporal); optionally DBOS for in-process durability.
- Knowledge: Qdrant only (vector RAG), no knowledge graph; RCS and citation verification on.
- Execution: a gVisor or Microsandbox single-node pool; one or two simulator plugins; an Ax/BoTorch loop.
- Inference: one vLLM-served model (for example Qwen3-32B) and TEI embeddings; LiteLLM optional.
- Ops: Docker Compose; MinIO, Postgres, MLflow, Langfuse.
- Suited to: the first one to three months, proving a result on a real domain with little operations work.
- Limits: weak crash durability for multi-day runs; single tenant; no cross-domain KG reasoning; manual scaling.

### Option B: modular self-hosted platform (recommended)

The target architecture in [01](01-reference-architecture.md): all six planes, service-oriented,
deployed on Kubernetes.

- Orchestration: LangGraph (agent logic), Temporal (durable execution), Zep/Graphiti memory, MCP tool connectors.
- Knowledge: Qdrant (vectors and BM25), Neo4j (knowledge graph built with LightRAG/GraphRAG), GROBID/Docling ingestion.
- Execution: a Microsandbox microVM pool, AiiDA/Covalent workflows, per-domain simulator and surrogate plugins, Ax/BoTorch.
- Inference: vLLM/SGLang on multiple GPUs, a LiteLLM gateway, TEI.
- Governance: the guardrail, verification, evaluation and audit stack, with human gates.
- Ops: Kubernetes and Helm, Vault, Harbor, MinIO, Postgres, Langfuse, Phoenix, OpenTelemetry.
- Suited to: the target deployment, self-hosted in a customer VPC, cross-domain, with durable runs and an audit trail.
- Limits: substantial operations investment (Temporal cluster, Kubernetes, GPU scheduling); not multi-tenant yet.

### Option C: federated institutional (Option B plus scale and tenancy)

Option B extended for multiple teams, data domains and HPC.

- Adds: per-tenant namespace isolation and dedicated model deployments where data must not mix; AiiDA
  with SLURM/PBS for large simulation jobs; data-residency partitioning; risk-stratified replication;
  SSO/LDAP; a signed model registry; a GxP/HIPAA posture.
- Suited to: institutions with several teams, HPC clusters and data-residency rules.
- Limits: a large platform-engineering surface, justified only once Option B is in use by several teams.

---

## 2. Decision matrix

Scores run from 1 (poor) to 5 (best); the weight of each criterion is in parentheses.

| Criterion (weight) | A: lean pilot | B: modular | C: federated |
|---|---|---|---|
| Time to first loop (x3) | 5 | 3 | 1 |
| Durability, long runs (x3) | 2 | 5 | 5 |
| Self-host and data-sensitive fit (x3) | 4 | 5 | 5 |
| Cross-domain reasoning (x2) | 2 | 4 | 5 |
| Operational simplicity (x2) | 5 | 3 | 1 |
| Multi-tenancy and scale (x1) | 1 | 2 | 5 |
| Cost at MVP (x2) | 5 | 3 | 2 |
| Recommendation | Build first | Target | Deferred |

Recommendation: build A, structured as a subset of B. Use B's interfaces (the `Experiment` struct,
the model gateway, the plane boundaries) from the start, but fill them with A's simpler
implementations. Swap in B's heavier components (Temporal, Neo4j, the microVM pool, Kubernetes) when
the simpler version visibly fails. C is deferred until B is in use.

The rest of this file holds the ADRs for the path from A to B.

---

## 3. Architecture decision records

Each record gives the decision, the reason, and the trade-off or the condition for revisiting it.
Claims that were checked against sources are listed in [09](09-sources-and-corpus-map.md).

### ADR-01: orchestration with LangGraph for agent logic and Temporal for durability

Decision: model the loop as a LangGraph typed state machine and wrap it with the official
Temporal–LangGraph integration for crash-durable, resumable execution. Reason: graph control flow maps
directly onto the loop; `interrupt()` gives clean human gates; Temporal's event journal replays
completed activities after a crash, which matters for runs of hours or days. Trade-off: Temporal needs a
server and Postgres or Cassandra. Start on LangGraph's Postgres checkpointer (or DBOS) and adopt
Temporal when runs exceed a few minutes or must survive restarts. AutoGen and CrewAI were rejected
(token cost grows with group chat; weak branching control), as were the OpenAI Agents SDK and Google ADK
(tied to one vendor).

### ADR-02: open models first, served by vLLM/SGLang behind LiteLLM

Decision: serve open weights with vLLM (broad model support) or SGLang (better for prefix-heavy agent
loops, strongest JSON-schema enforcement), and expose one OpenAI-compatible surface through LiteLLM.
Reason: requirements N1 and N2 (self-hosting, no external API); the gateway allows swapping models
without touching agent code. Trade-off: GPU operations, and open models trail frontier APIs on
multi-step tool use; mitigate with models of about 20B parameters or more on tool nodes, constrained
decoding and retries. Avoid TGI, which has been in maintenance mode since 2025-12-11 (Hugging Face
itself points to vLLM and SGLang). Ollama was judged suitable for development only, because it lacked
streaming tool calls and `tool_choice`.

Superseded (2026-11-26): the documented local path in the shipped code is the `AISCI_LLM=ollama`
preset (local Ollama at `http://localhost:11434/v1` with `qwen2.5:3b-instruct`; see
`phase0/aiscience/config.py`). The platform's own model calls are plain chat completions without tool
calling (`phase0/aiscience/models/gateway.py`), so the tool-calling limitation does not apply to them.
The model `qwen2.5:3b-instruct` is distributed under the Qwen Research License (non-commercial); choose a
differently licensed model for commercial use.

### ADR-03: Qwen3-32B as the workhorse, a 200B-class MoE for hard reasoning

Decision: Qwen3-32B as the default tool-calling and agent model; a larger mixture-of-experts (MoE) model (for
example Qwen3-235B-A22B) for the hardest hypothesis and critique steps; a long-context model for
ingestion. Reason: Qwen3-32B was the most reliable open model for tool use that fits on one high-end GPU,
under a permissive license (Apache-2.0 as recorded in 2026-06). Trade-off: larger models need several
GPUs. Route by task difficulty at the gateway and benchmark quarterly, since open models change quickly.
Treat every model name as replaceable.

### ADR-04: knowledge layer vector-first (Qdrant), with the graph (Neo4j) added deliberately

Decision: start with Qdrant hybrid RAG, RCS and citation verification. Add a Neo4j knowledge graph
(built with LightRAG or GraphRAG) for cross-domain hypothesis reasoning in Phase 2, when cross-domain
work is the goal, not in Phase 0 or 1; a single-domain closed loop works on vector RAG alone. Reason:
RAG delivers the copilot immediately; the graph's benefit (Swanson A-B-C, link prediction) is real, but
extraction is noisy and the graph is costly to operate. Trade-off: Neo4j Community is GPLv3. That
matters mainly if Neo4j itself is redistributed; an application that talks to it over the Bolt protocol
is generally not treated as a derivative work, but confirm with counsel before bundling or shipping it.
For a permissive engine, use Apache AGE (Apache-2.0, openCypher on Postgres) or NebulaGraph
(Apache-2.0). Avoid FalkorDB (SSPLv1, source-available; only its Python client is MIT), ArangoDB and
Memgraph (BSL), and Kùzu (repository archived in October 2025 after its acquisition by Apple).

### ADR-05: PDF ingestion with Docling, GROBID for citation graphs

Decision: Docling for fast structured parsing; GROBID (Apache-2.0) where in-text citation networks
matter, for example citation-traversal retrieval. Reason: both are self-hostable and section-aware.
Trade-off: parsing quality caps everything downstream. Avoid MinerU (AGPL-3.0) and Nougat/Marker
(non-commercial terms) for a commercial product.

Superseded (2026-11-26): doc [03](03-knowledge-and-hypothesis-layer.md) §1 (revised 2026-10-23)
records Docling as MIT and MinerU as relicensed off AGPL in 2026; re-check both before relying on
either statement. The shipped code uses neither: `phase0/aiscience/knowledge/fulltext.py` extracts
arXiv PDF text with pypdf, without layout or section awareness, when `AISCI_FULLTEXT=1`.

### ADR-06: embeddings and reranking with a two-level index

Decision: SPECTER2 for paper-level (title and abstract) retrieval; BGE-M3 (or Qwen3-Embedding) for
passage-level retrieval; the BGE-reranker-v2-m3 cross-encoder; then RCS (LLM rerank and summary, as in
PaperQA2). Reason: RCS makes the system less sensitive to embedding and chunk-size choices and
compresses tokens about 5x. Trade-off: RCS needs a model of at least 7–8B parameters, and cross-encoder
latency adds up in agent loops; cap first-stage recall and consider ColBERT as a fast pre-ranker.

Superseded (2026-11-26): [26](26-real-embedder-and-reranker-measured.md) measured three cross-encoders
(including `bge-reranker-v2-m3`) on the corpus of 67,713 papers at the time, and all three lowered probe
top-1; `bge-reranker-v2-m3` also cost about 16 s per query on 4 CPU cores. The shipped default is
`AISCI_RERANK=none`. The same doc measured `bge-small-en-v1.5` as a real embedder; its gains appeared
before the RCS stage but did not survive the stub RCS and final sort.

### ADR-07: execution isolation in a VM-isolated sandbox, never raw Docker

This record was revised; see [13 §U1](13-findings-review-and-updates.md).

Decision: run all generated code in Kata Containers (Apache-2.0, CNCF, mature, Kubernetes-native, with
GPU passthrough) with hard wall-time, memory and CPU caps and no default network. Use gVisor
(Apache-2.0, GPU-capable through `nvproxy`) for lower-risk read-only surrogate inference. Microsandbox
(libkrun, about 320 ms boot, snapshot and fork) is an optional faster path once it passes 1.0. Reason:
arbitrary generated code plus a container escape is unacceptable, and the security boundary has to be
mature rather than pre-1.0. Kata gives VM isolation today and also isolates single-node GPU jobs, which
the earlier design left unisolated. Trade-off: Kata boots more slowly than a warm pool, so use a warm
container pool for sub-second surrogate inference. Distributed multi-node HPC jobs still run on the
scheduler outside any single VM; confine them to a locked-down node pool with no secrets and an egress
firewall rather than accepting and documenting the gap.

No sandbox exists in the shipped code: the in-silico oracles in `phase0/aiscience/discovery/` are
fixed library code called by the application, and the platform does not execute generated code.

### ADR-08: the `Experiment` struct as the only Reasoning-to-Execution contract

Decision: `{run_id, domain, simulator_id, params, seed, resource_caps, idempotency_key, metric_spec}` is
the only interface. Plugins implement `prepare`, `run` and `parse`. Reason: domains and simulators (and
later a robotic backend) can be added without touching the agent loop, and the idempotency key turns
re-runs into content-addressed cache hits. Trade-off: interface discipline up front; some simulators do
not expose seeds and need a deterministic launcher.

In the shipped code, `Experiment` in `phase0/aiscience/reasoning/scheduler.py` has the fields `domain`,
`simulator_id`, `params`, `seed`, `env_digest`, `inputs` and `resource_caps`; its idempotency key is the
SHA-256 of all of them except `resource_caps`. Simulators implement `is_valid` and `evaluate`
(`discovery/simulator.py`) rather than `prepare`, `run` and `parse`.

### ADR-09: workflow and provenance with Covalent for the MVP, AiiDA for scale and HPC

Decision: start with Covalent (Apache-2.0, Python decorators, native parameter sweeps) for a
Python-first loop; move to AiiDA (MIT, HPC-native, immutable provenance graph) when jobs reach SLURM or
PBS clusters. Reason: Covalent needs little infrastructure early; AiiDA's provenance depth and scheduler
integration matter at scale. Trade-off: AiiDA needs RabbitMQ, Postgres and a daemon. Track ML metrics in
MLflow alongside either, and version datasets with DVC.

### ADR-10: adversarial Elo ranking of hypotheses, never LLM self-scoring

Decision: a critic agent attacks each hypothesis, and a pairwise Elo tournament with simulated debate
selects the winners (the Google AI co-scientist pattern). Reason: LLM self-scoring inflates quality, and
Sakana's same-family generate-and-judge loop accepted its own bad output while rejecting 90% of real
papers. Trade-off: more LLM calls. Use open models for exploration, reserve the strongest model for the
critic and judge, and never use the same model family to generate and to judge. Start with
critic-filtered top-k before a full Elo tournament.

In the shipped code, `phase0/aiscience/platform/elo.py` ranks candidates pairwise with a deterministic
comparator by default and is used for display only; promotion is decided by the oracle, the statistical
tests and held-out replication, not by any ranking.

### ADR-11: pre-registration and a statistical gate before outcomes are visible

Decision: freeze the hypothesis, metrics and analysis plan in a signed pre-registration at Gate 1; run the
statistical-rigor check before the system can observe success or failure; lock the metrics so they cannot be
substituted. Reason: the dominant failure mode is post-hoc selection bias, and agents with test-set access
game the evaluation (78.5% to 43.5% and 82.0% to 31.5% under inverted-label tests). Trade-off: more human
review steps and less unattended operation.

The shipped code records the plan as a content hash before any evaluation and applies a statistical
gate (`phase0/aiscience/discovery/governance.py`, `discovery/designer.py`); the research program
controls false discoveries with Benjamini-Hochberg over the whole hypothesis ledger
(`reasoning/ledger.py`, see [23](23-multiagent-research-program.md)). The pre-registration is hashed,
not signed.

### ADR-12: provenance and audit as primitives

Decision: an append-only audit log in MinIO with Object-Lock, outside the agents' write scope and
verified by a separate process; cryptographic hashes on every artifact at creation; a Workflow-Run
RO-Crate per run; seeds, versions and hardware mandatory in every record; null results stored with equal
weight. Reason: a documented agent edited its own history, and giving reviewers log access raised
manipulation detection from 51% to 74%. Trade-off: storage and discipline; the independent-replication
gate is expensive, so replicate high-stakes findings and spot-check the rest.

Not implemented as designed: `phase0/aiscience/governance/provenance.py` appends JSON lines to
`<data_dir>/runlog.jsonl`, with no hash chain, signature or integrity check, so any process that can
write the file can alter it. `platform/governance.py` builds an RO-Crate description as a Python dict.

---

## 4. Rejected and deferred choices

| Rejected | Reason |
|---|---|
| AutoGen / CrewAI as the primary orchestrator | Token use grows linearly with group chat; weak fine-grained branching for long loops |
| OpenAI Agents SDK, Google ADK | Tied to one vendor; conflicts with open-models-first (N2) |
| TGI inference server | Maintenance mode since 2025-12-11 |
| MinerU / Nougat / Marker parsers | AGPL or non-commercial licenses (MinerU's status changed in 2026; see ADR-05) |
| FalkorDB, ArangoDB, Memgraph, Kùzu graph databases | FalkorDB SSPLv1 (source-available); ArangoDB and Memgraph BSL; Kùzu repository archived |
| Manuscript generation (MVP) | Highest fabrication rate and lowest trust; produce evidence chains instead |
| Wet-lab or robotic execution (MVP) | Out of scope; keep `Experiment` backend-agnostic for later |
| Same-model generate-and-judge | A closed feedback loop optimizes against a broken validator |
