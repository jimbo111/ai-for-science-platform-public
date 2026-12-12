# Architecture documents

These are dated design documents. Docs 00 to 13 describe the target architecture as it was planned in June
2026; docs 14 to 26 record what was later built, measured and corrected. Each document starts with a status
line that gives the date it was written, the date it was last revised, and which parts of it exist in code today.
The code in [`../phase0/aiscience/`](../phase0/aiscience/) and [`../collect_papers.py`](../collect_papers.py)
is the source of truth; where a document and the code disagree, the code wins. For installation, commands and
current test and evaluation figures, start at the top-level [README](../README.md).

The code is a self-hosted research system with three parts: literature question answering with citations and
claim-level checks, hypothesis proposal, and in-silico screening loops whose results pass statistical gates
before a human reviews them. Its knowledge layer is the corpus in [`../papers/`](../papers/): 67,717 papers in
35 categories, stored as seven shard files. The public copy of the corpus holds bibliographic metadata only,
and abstracts must be rebuilt locally ([`../papers/DATA-NOTICE.md`](../papers/DATA-NOTICE.md)); the retrieval
figures in these documents were measured with abstracts present.

The design draws on published descriptions of existing systems (Sakana's AI Scientist v1 and v2, Google's AI
co-scientist, Coscientist, ChemCrow, the Stanford Virtual Lab, FutureHouse Robin and PaperQA2, OpenScholar,
FermiLink) and on self-hostable tooling current in 2025–2026. The sources and the verification log for the
early documents are in [09](09-sources-and-corpus-map.md).

## Scope decisions (June 2026)

| Decision | Choice | Consequence for the design |
|---|---|---|
| Loop | propose, test in silico, critique and iterate, with human review at fixed points | durable, resumable orchestration with explicit gates rather than a chat interface |
| Testing environment | numerical simulation and ML surrogates | a pluggable in-silico execution layer, not laboratory robotics |
| Deployment | self-hosted, for data-sensitive users | open-licensed components, able to run without network access, open-weight models first; no required external API |
| Domains | biology, chemistry and materials, CS and ML | a domain-agnostic core with one plugin per domain |

## The target architecture

The diagram is the design target of docs 01 to 08. Most of it is not implemented: what runs today is a
single-process subset in `phase0/aiscience` (see the status line of [01](01-reference-architecture.md)), and
LangGraph, Temporal, Neo4j, Zep, MLflow, MinIO, the microVM sandbox and the named simulators are not part of
the code.

```mermaid
flowchart TB
    subgraph GOV["Governance and safety plane (cross-cutting)"]
        EVAL[Eval harness] ; GUARD[Guardrails + CiteGuard] ; GATES[Human-in-loop gates] ; AUDIT[Immutable audit + provenance]
    end
    subgraph KNOW["Knowledge plane"]
        ING[Ingest + parse PDFs] --> RAG[(Scientific RAG<br/>Qdrant)] ; ING --> KG[(Knowledge Graph<br/>Neo4j)]
    end
    subgraph REASON["Reasoning / agent plane: LangGraph + Temporal"]
        PI[Orchestrator/PI] --> HYP[Hypothesis Gen] --> RANK[Critic + Elo Ranker]
        RANK --> DES[Experiment Designer] --> ANA[Analyzer] --> SCR[Scribe]
        MEM[(3-tier memory<br/>Zep · vectors)] -.-> HYP
    end
    subgraph EXEC["Execution plane (in silico)"]
        SBX[microVM sandbox] --> SIM[Simulator plugins<br/>OpenMM·PySCF·FEniCSx·COBRApy] ; SBX --> SUR[ML surrogates<br/>MACE·FNO·PINN]
        BO[Bayesian-opt loop] ; PROV[(Provenance<br/>MLflow + MinIO)]
    end
    subgraph INFER["Inference plane"]
        GW[LiteLLM gateway] --> VLLM[vLLM / SGLang<br/>Qwen3 · Llama] ; GW --> TEI[Embeddings/rerankers TEI]
    end
    KNOW --> REASON ; REASON --> EXEC ; EXEC --> REASON
    REASON -. "findings feed back" .-> KNOW
    REASON --> INFER ; EXEC --> INFER ; KNOW --> INFER
    GOV -.-> REASON ; GOV -.-> EXEC
```

Findings that pass the gates are written back into the knowledge layer, so later cycles can start from them.
In the code this is the knowledge graph (`platform/knowledge_graph.py`): campaigns and the research program
write their gated findings to it, and later runs take their starting candidates from it.

## Index

| # | Document | What it covers |
|---|---|---|
| 00 | [Context, Requirements and Principles](00-context-requirements.md) | requirements, constraints, non-goals and principles |
| 01 | [Reference Architecture](01-reference-architecture.md) | the planned planes, the closed loop, data flow and C4 views |
| 02 | [Architecture Options and Decision Records](02-architecture-options-and-adrs.md) | three candidate architectures, a decision matrix and the decision records |
| 03 | [Knowledge and Hypothesis Layer](03-knowledge-and-hypothesis-layer.md) | retrieval over the corpus, the planned literature graph and hypothesis generation |
| 04 | [Agent Orchestration and the Discovery Loop](04-agent-orchestration-and-loop.md) | planned agent roles, state machine, ranking, durability and memory |
| 05 | [Experiment and In-Silico Execution Layer](05-experiment-execution-layer.md) | sandbox, simulators, surrogates, workflow and provenance as planned |
| 06 | [Infrastructure, Self-Hosting and Security](06-infrastructure-selfhost-security.md) | model serving, deployment, data governance and observability as planned |
| 07 | [Evaluation, Safety and Guardrails](07-evaluation-safety-guardrails.md) | evaluation per loop stage, guardrails, human gates, reproducibility, failure modes |
| 08 | [Consolidated Tech Stack and Roadmap](08-tech-stack-and-roadmap.md) | the stack table, a phased roadmap, cost, team and risks |
| 09 | [Sources, Verification Log and Corpus Map](09-sources-and-corpus-map.md) | the sources behind 00 to 10, what was verified, and which corpus papers inform which component |
| 10 | [Throughput Scaling of In-Silico Evaluation](10-throughput-scaling.md) | turning the serial loop into a parallel search, the arithmetic, and where it stops applying |
| 11 | [Open problems and limits](11-open-problems-and-limits.md) | the limits register; read before building. A1: in silico is not reality; A2: parallel search inflates false discovery; B1: a belief model needs coordinates |
| 12 | [Open-source toolkit](12-open-source-toolkit.md) | license-checked open-source projects per plane, and the packages the code actually uses |
| 13 | [Findings review and architecture updates](13-findings-review-and-updates.md) | a reconciliation of the early findings and the six design updates that followed |
| 14 | [Phase 1 bottleneck and roadmap](14-phase1-bottleneck-and-roadmap.md) | why the first discovery loop only ranked a fixed pool, and the generalizing surrogate and candidate generation that followed |
| 15 | [Phase 2: the platform layer](15-phase2-platform.md) | domain plugins, the knowledge graph, Elo display ranking, governance gates and the campaign orchestrator (`aiscience campaign`) |
| 16 | [Real self-hosted models and the meaning-based trust layer](16-real-models-and-trust-layer.md) | running on local Ollama models, the claim-level verifiers (`AISCI_VERIFY` stub, llm, nli) and sentence-grounded attribution |
| 17 | [Bottleneck audit and hardening](17-bottleneck-audit.md) | an audit of performance, correctness and test coverage, the fixes made and the items deferred |
| 18 | [Phase 1: cost-asymmetric oracle and sample efficiency](18-phase1-cost-asymmetric-oracle.md) | structured and expensive oracles (`AISCI_SIM=shape`, `vina`) and the sample-efficiency benchmark |
| 19 | [Phase 3: federated multi-site discovery](19-phase3-federated.md) | several sites in one process contributing to one shared frontier under a cumulative false-discovery ledger, with redaction of what each site shares; the differential-privacy and secure-sum primitives exist but are not used by any run |
| 20 | [Phase 1.4: conformal calibration of the belief's uncertainty](20-phase1.4-conformal-calibration.md) | split-conformal intervals and the replicate-residual band the loop now reports for its winner |
| 21 | [Accuracy, quality and bottleneck pass](21-accuracy-quality-bottleneck-pass.md) | why the exact-landmark probe could not see semantic recall (the CONCEPT metric), a weak LLM relevance sort, pool-based active learning, and what was declined |
| 22 | [Per-layer performance and three borrowed features](22-per-layer-performance-and-borrowed-features.md) | output-preserving speed-ups in retrieval, the GP belief and the knowledge graph; the verifier's unit fix; the diversity gate and the ensemble surrogate |
| 23 | [The research program: a budgeted propose-test-replicate loop with false-discovery control](23-multiagent-research-program.md) | the hypothesis ledger, stream-level Benjamini-Hochberg, held-out replication before promotion, `aiscience research`, and its benchmark against ground truth |
| 24 | [Corpus expansion and the web interface](24-corpus-expansion-and-web-interface.md) | the multi-source collector (4,839 to 22,747 papers) and the web UI and HTTP API |
| 25 | [Corpus branch-out (34 areas) and the PubMed identifier repair](25-corpus-branch-out-and-pubmed-id-repair.md) | growth to 34 categories and 67,713 papers (67,708 after a later repair), the PubMed identifier bug and its repair, the OpenAlex topic filter, and the drop in top-1 retrieval as the corpus grew |
| 26 | [A real embedder and cross-encoder rerankers, measured](26-real-embedder-and-reranker-measured.md) | `bge-small-en-v1.5` and three cross-encoders on CPU: the embedder helps before the relevance stage, no reranker improved top-1, and the final sort was the first thing to fix |
| 27 | [The cryptography and post-quantum research track](27-cryptography-and-pqc-research-track.md) | the `cryptography` domain and its LWE configuration pool, `aiscience boundary`, the attack-reach margin against standardised parameter sets, corpus category 35, and the dual-use position |

## Limits

Docs 00 to 10 describe more than was built. Three limits recorded in [11](11-open-problems-and-limits.md)
apply to everything here and are not removed by any of the engineering described:

- A1: simulators are not reality. A result that passes every in-silico gate is a screening result, and a loop
  can compound simulator artifacts.
- A2: parallel search inflates false discovery. The code controls it with Benjamini-Hochberg over whole
  streams of tests and with held-out replication ([23](23-multiagent-research-program.md),
  [19](19-phase3-federated.md)), which bounds the expected share of false promotions; it does not make a
  promoted claim true.
- B1: a belief model needs coordinates. Surrogates are calibrated only for parametric problems with a defined
  variable space, not for open-ended mechanism discovery.

Two operating regimes follow from B1 ([13](13-findings-review-and-updates.md)): parametric search over a
defined variable space with surrogates, where in-silico screening can replace much manual evaluation; and
literature-grounded assistance with ideation, synthesis and analysis everywhere else, where the gain is
smaller. The published systems that reported validated results (the AI co-scientist, Robin, the Virtual Lab)
kept people at the decision points, and so does this design: every promoted claim waits for human review.
