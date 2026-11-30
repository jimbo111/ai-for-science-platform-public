# 12 — Open-source toolkit

Status: design document written 2026-06-28; last revised 2026-11-26. Most of this catalog is design
input and not implemented; the packages the code in `phase0/` actually uses are listed in
[§10](#10-what-the-code-in-this-repository-uses) with licenses re-checked on 2026-11-25. The code is the
source of truth.

A catalog of open-source projects to build the platform on, organized by the six planes of
[01](01-reference-architecture.md) and by build phase. It was compiled in June 2026, and the licenses
shown in §0–§8 were recorded from the projects' repositories and model cards at that time. Licenses and
maintenance status change (FalkorDB moved to SSPL, TGI went into maintenance mode, Vault moved to
BUSL), so re-check any entry before you depend on it.

Markers used below: **core** is a recommended pick vetted in [08](08-tech-stack-and-roadmap.md);
**alt** is an alternative or complement; **caveat** flags a license or maturity problem. Read the
[license-trap table in §8](#8-license-traps) first: several popular tools are copyleft (GPL),
source-available (SSPL, BUSL, ELv2) or non-commercial (CC-BY-NC or custom terms) in ways that change
what can be shipped.

---

## 0. Minimum Phase-0 stack (about six systems, Docker Compose)

| Need | Pick | License (June 2026) |
|---|---|---|
| Serve an open model | vLLM | Apache-2.0 |
| One gateway surface | LiteLLM | MIT |
| Embedding and reranker serving | HF TEI (or Infinity) | Apache-2.0 / MIT |
| Vector store with hybrid search | Qdrant | Apache-2.0 |
| PDF to structured text | Docling (plus GROBID for citations) | MIT / Apache-2.0 |
| RAG blueprint to fork | PaperQA2 | Apache-2.0 |
| App, tracing, storage | FastAPI, Langfuse, Postgres, MinIO | MIT / MIT core / PostgreSQL / AGPL-3.0 |
| Structured output (tool-call reliability) | XGrammar (built into vLLM and SGLang) | Apache-2.0 |

What the repository ships is smaller: a FastAPI app, an in-memory or Qdrant store, and an optional
Docker Compose file (`phase0/docker-compose.yml`) that also starts Postgres, MinIO, Langfuse and Ollama.

---

## 1. Knowledge plane: retrieval, knowledge graph, hypotheses

**Scientific RAG and literature QA.** core: PaperQA2 (Apache-2.0), the Phase-0 blueprint; OpenScholar
(Apache-2.0), self-feedback loop. alt: RAGFlow (Apache-2.0, pre-1.0, the closest drop-in appliance);
Haystack (Apache-2.0) and LlamaIndex (MIT) for batteries-included orchestration; txtai (Apache-2.0) as a
single-binary appliance candidate.

**PDF parsing.** core: Docling (MIT) as the primary parser; GROBID (Apache-2.0) for citation graphs.
alt: unstructured (Apache-2.0, open core). caveat: Marker (code GPL-3.0; model under "AI-Pubs
OpenRAIL-M", free only below $2M revenue or funding, so not safe for commercial use); MinerU (relicensed
from AGPL to a custom Apache-based license in its 2026 v3.1; re-evaluate); Nougat (code MIT, weights
CC-BY-NC).

**Embeddings and rerankers, all self-hostable.** core: SPECTER2 (Apache-2.0) at paper level; BGE-M3 and
BGE-reranker-v2-m3 (MIT, FlagEmbedding). alt: Qwen3-Embedding 0.6B/4B/8B (Apache-2.0), SciNCL (MIT),
Nomic-embed-v1.5 and GTE (Apache-2.0), ColBERT (MIT) with RAGatouille (Apache-2.0) for fast
late-interaction pre-ranking.

**Vector databases.** core: Qdrant (Apache-2.0). alt: Milvus (Apache-2.0, billions of vectors), Weaviate
(BSD-3), pgvector and pgvectorscale (PostgreSQL license; DiskANN scale), LanceDB (Apache-2.0, embedded),
Chroma (Apache-2.0, Phase 0 only).

**Knowledge-graph stores.** core: Neo4j Community (GPL-3.0; fine when used over Bolt). alt: Apache AGE
(Apache-2.0, openCypher on Postgres), NebulaGraph (Apache-2.0, distributed), ArcadeDB (Apache-2.0,
multi-model, small community). caveat: FalkorDB (SSPLv1; only its Python client is MIT).

**GraphRAG.** core: LightRAG (MIT). alt: Microsoft GraphRAG (MIT, the reference implementation),
fast-graphrag (MIT), nano-graphrag (MIT, reference only), Cognee (Apache-2.0, KG memory).

**NER, relation extraction, KG embeddings, ontologies.** core: scispaCy (Apache-2.0), GLiNER
(Apache-2.0) for zero-shot NER, PyKEEN (MIT) for link prediction. caveat: REBEL (CC-BY-NC-SA,
non-commercial); UniRel has no license file, which means all rights reserved, so do not use it (an
earlier note called it commercial-safe; that was wrong). Use GLiNER-based relation extraction
(Apache-2.0) or ReLiK (license to be verified) instead. alt: OAK (BSD-3) and GILDA (BSD-2) for OBO
ontology access and grounding; UMLS needs a free UTS license (use scispaCy's linker). Entity
disambiguation, the main cross-domain risk: ReFinED or BERN2 (permissive but unmaintained).

---

## 2. Reasoning plane: agents, orchestration, memory

**Orchestration.** core: LangGraph (MIT) as the state machine. alt: Microsoft Agent Framework (MIT,
generally available in April 2026; AutoGen and Semantic Kernel merged into it and are in maintenance mode),
AG2 (Apache-2.0, community AutoGen), CrewAI (MIT, fast role prototyping), LlamaIndex Workflows (MIT),
DSPy (MIT; worth using to compile the hypothesis and ranker agents as optimized modules), Pydantic-AI
(MIT, typed agent boundaries), Google ADK (Apache-2.0), OpenAI Agents SDK (MIT, provider-agnostic
through LiteLLM), Atomic Agents (MIT, thin glue).

**Durable execution.** core: Temporal (MIT) in Phase 2; DBOS (MIT, a Postgres-only library) as the
lighter on-ramp. alt: Hatchet (MIT, Postgres task queue, a fit for the parallel search controller);
Prefect and Dagster (Apache-2.0) for data and ingestion pipelines rather than agent-step durability.
caveat: Restate (SDKs MIT, runtime BSL); Inngest (SSPL converting to Apache after a delay).

**Memory.** core: Mem0 (Apache-2.0) or Postgres with pgvector in Phase 1; Graphiti (Apache-2.0, needs
Neo4j) in Phase 2. alt: Cognee (Apache-2.0), Letta/MemGPT (Apache-2.0, adds a server). Zep CE is
discontinued; Graphiti is the maintained part.

**MCP (tools and data).** core: the specification and SDKs (MIT) and the reference servers (MIT). alt:
IBM ContextForge (Apache-2.0), the strongest self-hosted MCP gateway (registry, auth, rate limits);
Docker MCP Gateway (open source).

**Constrained decoding** (the open-model tool-call fix, [11 §B2](11-open-problems-and-limits.md)). core:
XGrammar (Apache-2.0), the default structured-output backend in vLLM and SGLang. alt: Outlines
(Apache-2.0), Guidance (MIT). caveat: LMQL (Apache-2.0, low activity; skip).

**Reference research-agent systems.** Libraries to build on: PaperQA2 (Apache-2.0), Aviary (Apache-2.0,
an agent environment and evaluation gym), ChemCrow (MIT, a template for a per-domain tool-using
designer). Systems to study and fork selectively: Sakana AI Scientist v1/v2 (caveat: a custom non-OSI
license derived from RAIL with mandatory AI disclosure; reference only, do not depend on it; useful for
its tree search and its lessons on same-family judge failures), The Virtual Lab (MIT, a PI-and-critic
pattern), Robin (Apache-2.0, specialist agents), data-to-paper (MIT, a provenance and evidence chain for
the scribe and Gate 3), SciAgents (MIT, KG chain-of-ideas), Curie (maps to the statistical-rigor and
pre-registration gates), two open AI co-scientist reimplementations on LangGraph (generate, debate,
evolve, Elo; the closest reference for an Elo tournament), Agent Laboratory (MIT), MLAgentBench (MIT,
benchmark).

---

## 3. Execution plane: sandbox, simulators, surrogates, Bayesian optimization, workflow

**Sandbox (security-critical).** core: Kata Containers (Apache-2.0, CNCF, GPU passthrough,
Kubernetes-native); lead with this. alt: gVisor (Apache-2.0), which now has experimental NVIDIA GPU
support through nvproxy (an earlier "no GPU" note was stale) and suits read-only surrogate inference;
Firecracker (Apache-2.0, about 125 ms start, no GPU) for CPU sandboxes. caveat: Microsandbox
(Apache-2.0, pre-1.0, single vendor) offers true hardware isolation and snapshots, but pair it with Kata as a
fallback. Also: libkrun (LGPL-2.1, the engine), nsjail and bubblewrap (Apache-2.0 and LGPL; process
jails, not VM boundaries).

**Simulators** (flag GPL and commercial). Molecular dynamics: OpenMM (MIT, GPU-native), LAMMPS
(GPL-2.0), GROMACS (LGPL-2.1), ASE (LGPL-2.1 or later; glue for the fidelity ladder). Quantum chemistry:
PySCF (Apache-2.0), Psi4 (LGPL-3), NWChem (ECL-2.0); VASP is commercial and never a default. Materials:
pymatgen (MIT), Quantum ESPRESSO (GPL-2.0; audit pseudopotential downloads), ABINIT (GPL-3). Systems
biology: COBRApy (dual GPL/LGPL; pick LGPL), Tellurium/libRoadRunner (Apache-2.0), BioNetGen. PDE and
physics: FEniCSx (LGPL-3), FiPy (NIST, public domain), SU2 (LGPL-2.1), OpenFOAM (GPL-3; keep at arm's
length). Agent-based models: Mesa (Apache-2.0).

**ML surrogates and potentials.** core: MACE (MIT), NequIP and Allegro (MIT). alt: Orb (Apache-2.0),
SevenNet (MIT), CHGNet and M3GNet/MatGL (BSD-3), MatterSim (MIT), FairChem/OMat24 (code MIT; the OMat24
checkpoints were listed as permissive including commercial use; verify per checkpoint on Hugging Face,
some are gated). Neural operators and PINNs: core neuraloperator/FNO (MIT); DeepXDE (LGPL-2.1), NVIDIA
PhysicsNeMo (Apache-2.0), TorchMD-Net (MIT). caveat: the MACE-OFF organic weights were historically
academic or non-commercial; verify.

**Domain foundation models** ([13 §U3](13-findings-review-and-updates.md)), predictive for the execution
tier and generative for the hypothesis tier. core: Boltz-2 (MIT; structure plus binding affinity,
comparable to AlphaFold3 and reported to be about 1000 times faster than free-energy perturbation; commercial
use allowed), ESM-2 and ESMFold (MIT, proteins), MatterGen (MIT, generative materials) with MatterSim
(MIT, materials property simulation). alt: RFdiffusion (protein design, open), OpenFold (Apache-2.0, an
AlphaFold2 reimplementation). caveat: AlphaFold3 (CC-BY-NC-SA with gated weights; non-commercial only,
use Boltz-2 instead); GNoME (dataset released, model not openly licensed for reuse).

**Symbolic regression and equation discovery** ([13 §U4](13-findings-review-and-updates.md), corpus
category 05; the analyzer's "extract a law from results"). core: PySR and SymbolicRegression.jl
(Apache-2.0); PySINDy (sparse system identification, permissive). alt: gplearn (BSD-3). The FunSearch
method (program search) is a reference with no maintained library.

**Uncertainty quantification** (the surrogate OOD gate, [11 §A3](11-open-problems-and-limits.md)).
core: MAPIE (BSD-3, conformal; the best fit for OOD escalation). alt: crepes (BSD-3), laplace-torch
(MIT), Uncertainty-Toolbox (MIT), deep ensembles (a pattern, no library). The repository's own conformal
layer is a small numpy implementation (`phase0/aiscience/discovery/conformal.py`), not MAPIE.

**Bayesian optimization and active learning.** core: Ax with BoTorch (MIT; multi-fidelity,
multi-objective). alt: Optuna (MIT, sweeps), Honegumi (MIT, BO templating), Dragonfly and NEXTorch
(MIT, low activity). caveat: scikit-optimize (BSD, maintenance mode). The repository's discovery loop
uses its own numpy GP (`discovery/surrogate.py`), not BoTorch.

**Self-driving-lab frameworks.** alt: Bluesky (BSD-3, instrument run control), Atlas, Gryffin and
Olympus (MIT/Apache; research-grade BO and self-driving-lab benchmarking; Olympus is useful for
validating the loop), ESCALATE (MIT).

**Workflow, tracking, provenance.** core: Covalent (Apache-2.0) for the MVP (caveat: it has a paid
cloud product; check its open-source release cadence), then AiiDA (MIT, HPC provenance). alt: Snakemake
(MIT), Nextflow (Apache-2.0, the bio and HPC standard), Prefect and Dagster (Apache-2.0). Tracking: core
MLflow (Apache-2.0); Aim and ClearML (Apache-2.0), DVC (Apache-2.0). Provenance: core ro-crate-py
(Apache-2.0). The repository writes RO-Crate 1.1 metadata as a plain dict
(`platform/governance.py::ro_crate`) without ro-crate-py.

---

## 4. Inference plane: serving, gateway, models

**Serving.** core: vLLM (Apache-2.0, broadest support), SGLang (Apache-2.0, RadixAttention and the best
grammar support). alt: LMDeploy (Apache-2.0, strong quantization), TensorRT-LLM (Apache-2.0, peak
NVIDIA throughput), KServe (Apache-2.0, Kubernetes scale-to-zero), Ray Serve (Apache-2.0), llama.cpp
(MIT) and Ollama (MIT; development use). caveat: TGI entered maintenance mode on 2025-12-11; avoid it
for new builds.

**Gateway and embeddings.** core: LiteLLM (MIT), HF TEI (Apache-2.0). alt: Portkey Gateway (MIT),
OpenLLM (Apache-2.0), RouteLLM (Apache-2.0, cost router), Infinity (MIT, broader model support).

**Open weights.** core: Qwen3 (Apache-2.0 as recorded in June 2026) as the workhorse. Evaluate Llama
(community license, not OSI), DeepSeek (MIT; supply-chain review for pharma), Mistral/Mixtral
(Apache-2.0), Gemma (Gemma terms). Decide by license, tool-call reliability and context length, and
re-check quarterly.

The model the repository names as its example local LLM, `qwen2.5:3b-instruct` (in
`phase0/.env.example`, the Ollama preset and `phase0/docker-compose.yml`), is a different case:
`qwen2.5:3b-instruct` is distributed under the Qwen Research License (non-commercial); choose a
differently licensed model for commercial use.

---

## 5. Governance plane: guardrails, evaluation, statistics, provenance

**Guardrails, safety, PII (self-hostable).** core: NeMo Guardrails (Apache-2.0), Guardrails AI
(Apache-2.0), Microsoft Presidio (MIT, PHI and PII), garak (Apache-2.0; periodic red-teaming, including
inverted-label and metric-reordering probes). alt: LLM Guard (MIT; PII, injection and toxicity scanners
with a LiteLLM callback). caveat: Llama-Guard and Prompt-Guard (Llama Community license; classifier
models for the injection and biosecurity gate). Also: Rebuff (Apache-2.0, low activity).

**Evaluation harnesses.** alt: Inspect AI (MIT, from the UK AI Security Institute; the best fit for a
gated agent loop), lm-eval-harness (MIT, regression gates), DeepEval (Apache-2.0), RAGAS (Apache-2.0,
RAG faithfulness). Science-agent benchmarks: DiscoveryBench, ScienceAgentBench (code MIT, tasks
CC-BY-4.0), SciCode, LAB-Bench and BixBench (Apache-2.0), MLE-bench, MLAgentBench (MIT). caveat:
SciSafeEval (dual-use safety; repository and license unverified, treat as a paper and dataset).

**Statistics and FDR** (the parallel-search false-discovery gate, [11 §A2](11-open-problems-and-limits.md)).
core: statsmodels `multipletests` (BSD-3; Benjamini-Hochberg, Holm), scipy.stats
`false_discovery_control` (BSD-3). alt: MNE-Python (BSD-3, cluster correction). caveat: pingouin (GPL-3;
use as a tool, do not link it as a library). The repository implements BH, BY and LORD++ itself in pure
Python (`discovery/governance.py`, `federated/online_fdr.py`).

**Provenance and signing.** core: ro-crate-py (Apache-2.0), Sigstore/cosign (Apache-2.0, artifact and
weight signing). alt: in-toto (Apache-2.0). Also SLSA (build provenance and SBOMs for model import).

---

## 6. Operations plane: deployment, secrets, observability, air gap

**Deployment and GPUs.** core: Kubernetes with Helm and ArgoCD (Apache-2.0), NVIDIA GPU Operator
(Apache-2.0). alt: KubeRay (Apache-2.0), SkyPilot (Apache-2.0, on-premises and multi-GPU scheduling),
Kompose (Apache-2.0).

**Secrets, registry, storage.** caveat: HashiCorp Vault is BUSL-1.1 (since v1.15); for an open-source
air-gapped install use OpenBao (core; MPL-2.0, a Linux Foundation fork, drop-in `bao` CLI). core: Harbor
(Apache-2.0, CNCF; air-gapped registry with signing and scanning). MinIO is AGPL-3.0: running it
unmodified for self-hosting is fine, while running a modified MinIO as a network service brings
source-sharing duties (re-checked 2026-11-25). Its official Docker image was reported to have stopped
publishing in October 2025, so `minio/minio:latest` in `phase0/docker-compose.yml` may not pull.

**Air-gap install tooling.** alt: Zarf (Apache-2.0; air-gapped Kubernetes bundles, a fit for "no
runtime pulls"), k3s (Apache-2.0, single-binary Kubernetes), Hauler (Apache-2.0).

**Observability.** core: Langfuse (MIT core; some enterprise features are commercial), OpenLLMetry
(Apache-2.0, vendor-neutral OpenTelemetry feeder). alt: Helicone, Opik, Lunary (Apache-2.0). caveat:
Arize Phoenix (Elastic License 2.0; source-available, not OSI; fine internally, cannot be offered as a
managed service). Also Prometheus, Grafana and Loki (Apache-2.0 / AGPL-3.0).

**Local literature and metadata stores** (air-gapped citation verification,
[11 §D2](11-open-problems-and-limits.md)). The terms below for arXiv, OpenAlex and PubMed were
re-checked on 2026-11-25 because the repository's corpus is built from these sources; the others are as
recorded in June 2026.

| Source | Terms | Notes |
|---|---|---|
| OpenAlex snapshot | CC0 for the dataset | About 250M works; the best offline citation graph. OpenAlex ships abstracts only as an inverted index, and its CC0 cannot waive publishers' copyright in abstract text. |
| Crossref public data file | Metadata usable for DOI verification | |
| arXiv metadata (API or bulk) | Descriptive metadata (title, abstract, authors, identifiers, classification) under CC0 1.0 | Full-text e-prints are not covered. arXiv asks for the acknowledgement "Thank you to arXiv for use of its open access interoperability." |
| PubMed/MEDLINE baseline | NLM terms, not CC0 | Credit "MEDLINE/PubMed, a database of the U.S. National Library of Medicine", state that the data may not reflect the most current data available from NLM, and do not imply NLM endorsement. Abstracts may be copyrighted by publishers. |
| S2ORC / peS2o | ODC-BY (June 2026) | Full text for citation checking. |
| Unpaywall data | CC0 (June 2026) | |

How the repository's own corpus handles this is in `papers/DATA-NOTICE.md`.

---

## 7. Changes against the architecture's earlier picks

This survey corrected several earlier picks (the relevant docs were updated too):

- gVisor now supports GPUs through nvproxy; docs 05 and 11 said it blocked GPU passthrough.
- Vault is BUSL-1.1, not MPL, so OpenBao is recommended for an open-source air-gapped install.
- Arize Phoenix is Elastic License 2.0, not Apache-2.0.
- Docling is MIT, not Apache-2.0.
- UniRel has no license (it is not commercial-safe); use GLiNER-based relation extraction or ReLiK.
- MinerU was relicensed away from AGPL in 2026; re-evaluate it as a parser.
- Covalent has a paid cloud product; check open-source maintenance before relying on it for the MVP.

---

## 8. License traps

These are not permissive. Check them before shipping anything.

| Project | License | What it means |
|---|---|---|
| FalkorDB | SSPLv1 | Source-available; cannot be offered as a service. Only the Python client is MIT. |
| Restate (runtime), Memgraph, ArangoDB | BSL | Business Source License: converts to open source after a delay, with usage limits until then. |
| Inngest | SSPL, converting to Apache later | Source-available now. |
| HashiCorp Vault | BUSL-1.1 | Internal use is fine; use OpenBao (MPL-2.0) to be safe. |
| Arize Phoenix | Elastic License 2.0 | Internal self-hosting is fine; cannot be offered as a managed service. |
| MinIO, OpenFOAM, ABINIT, pingouin | AGPL-3.0 / GPL-3 | Copyleft; fine to self-host, risky to link or redistribute. |
| LAMMPS, GROMACS, Quantum ESPRESSO, DeepXDE | GPL-2 / LGPL | Copyleft (LGPL can be linked); audit. |
| meeko | LGPL-2.1-or-later | Optional; imported only by the Vina oracle. Fine as a separately installed library; obligations apply if a modified copy is distributed or it is bundled into a shipped image. |
| REBEL, Nougat (weights), Marker (model) | CC-BY-NC / OpenRAIL variants | Non-commercial; blocked for a product. |
| qwen2.5:3b-instruct | Qwen Research License | Non-commercial; the repository's example local LLM. Choose a differently licensed model for commercial use. |
| UniRel | No license | All rights reserved; do not use. |
| Sakana AI Scientist, Llama-Guard, Llama weights | Custom or community, non-OSI | Usage restrictions; read the terms, use as reference, do not depend on them. |
| VASP | Commercial | Paid; optional plugin only. |

Permissive (Apache-2.0, MIT or BSD) as recorded in June 2026: vLLM, SGLang, LiteLLM, Qdrant, LangGraph,
Temporal, DBOS, Kata, MACE, NequIP, FNO, Ax/BoTorch, MLflow, Mem0, Graphiti, LightRAG, GLiNER, PyKEEN,
scispaCy, MAPIE, statsmodels, NeMo Guardrails, Guardrails AI, Inspect AI, garak, Presidio, ro-crate-py,
cosign, Harbor, Zarf. OpenBao is MPL-2.0 (weak, file-level copyleft). OpenAlex data is CC0.

---

## 9. Provenance of this catalog

Compiled in June 2026 from the stack vetted in [08](08-tech-stack-and-roadmap.md) and a survey of
open-source projects for each plane (knowledge, agents, simulation, infrastructure). Load-bearing
licenses were spot-checked against the projects' repositories at that time. Re-check license and
maintenance status when you adopt a project.

---

## 10. What the code in this repository uses

Licenses re-checked on 2026-11-25. Everything except numpy is optional, and the default configuration
runs on numpy and the standard library alone.

| Package or component | How the code uses it | License |
|---|---|---|
| numpy | Core dependency | BSD-3-Clause |
| sentence-transformers (pulls torch, transformers, huggingface-hub) | Extra `embed`: local embedder, NLI verifier, cross-encoder reranker | Apache-2.0; torch BSD-3-Clause; transformers and huggingface-hub Apache-2.0 |
| qdrant-client | Extra `store` | Apache-2.0 |
| httpx (pulls httpcore, anyio, certifi) | Extra `serve`: OpenAI-compatible LLM and embedding clients | BSD-3-Clause; httpcore BSD-3-Clause; anyio MIT; certifi MPL-2.0 |
| pypdf | Extra `fulltext` | BSD-3-Clause |
| rdkit, selfies | Extra `chem`: RDKit and shape oracles, SELFIES generation | BSD-3-Clause; Apache-2.0 |
| fastapi, uvicorn, pydantic | Extra `api`: HTTP API and web UI | MIT; BSD-3-Clause; MIT |
| pytest | Extra `dev` | MIT |
| scipy | Not declared; `discovery/surrogate.py` uses `cho_solve` when scipy is importable and numpy otherwise | BSD-3-Clause |
| vina | Not declared; lazy import by the Vina oracle | Apache-2.0 |
| meeko | Not declared; lazy import by the Vina oracle; not vendored and not in the Dockerfile | LGPL-2.1-or-later |
| lottie-web (light build) | Vendored in `phase0/aiscience/web/vendor/` | MIT (`web/vendor/LICENSE.lottie-web`) |
| Qdrant, Ollama (Docker images in `phase0/docker-compose.yml`) | Referenced, not redistributed | Apache-2.0; MIT |
| MinIO, Postgres (same file) | Referenced, not redistributed | AGPL-3.0; PostgreSQL License |
| qwen2.5:3b-instruct (example model in `.env.example`, the Ollama preset and the compose file) | Pulled by the user, not redistributed | Qwen Research License (non-commercial) |

The licenses of the other models the code names as defaults (`nomic-embed-text`,
`allenai/specter2_base`, `cross-encoder/nli-deberta-v3-small`, `BAAI/bge-reranker-v2-m3`) and of the Langfuse image were not
re-checked for this revision; check them before relying on them.
