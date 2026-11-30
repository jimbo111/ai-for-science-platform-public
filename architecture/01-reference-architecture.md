# 01 — Reference Architecture

Status: design document written 2026-06-27; last revised 2026-11-26. The code in `phase0/aiscience` is the source of truth.

Implemented in `phase0/aiscience`: a single-process subset of the six planes, none of them a separate service. It covers hybrid retrieval and claim checks (`knowledge/`); an OpenAI-compatible model gateway (`models/gateway.py`); the discovery loop (`discovery/loop.py`); campaigns and the research program (`platform/`); an append-only run log (`governance/provenance.py`).

Not implemented: LangGraph, Temporal, Neo4j, MinIO, the microVM sandbox, and the three human gates as drawn here.

This is the recommended target architecture, Option B, the modular self-hosted platform (see
[02](02-architecture-options-and-adrs.md) for the alternatives and the reasons for this choice). It is
an event-driven, closed-loop multi-agent system split into six planes.

---

## 1. Common structure of the surveyed systems

The autonomous-science systems surveyed (Sakana AI Scientist v1 and v2, Google AI co-scientist,
Coscientist, ChemCrow, Stanford Virtual Lab, FutureHouse Robin) share one pipeline:

```
literature grounding → hypothesis generation → adversarial ranking →
experiment translation → execution → result critique → iterate → human checkpoint
```

Where they differ, the weaker systems lacked three cross-cutting capabilities: durability (surviving
long runs), grounded verification (not fabricating) and defenses against evaluation gaming (not
optimizing a metric they can see). The design therefore separates concerns into planes rather than one
monolith, with Governance and Inference as planes that cut across the others.

---

## 2. The six planes

| Plane | Owns | Core tech | Detailed in |
|---|---|---|---|
| Knowledge | Corpus, RAG, knowledge graph, world model (belief state), hypothesis substrate | Qdrant, Neo4j, GROBID/Docling, SPECTER2/BGE-M3, LightRAG, Bayesian or causal belief model | [03](03-knowledge-and-hypothesis-layer.md), [10](10-throughput-scaling.md) |
| Reasoning / Agent | The search controller (a portfolio over hypotheses), agent roles, ranking, information-optimal selection, memory | LangGraph, Temporal, Graphiti, MCP, bandit or active-learning policy | [04](04-agent-orchestration-and-loop.md), [10](10-throughput-scaling.md) |
| Execution | In-silico experiments on a multi-fidelity ladder, sandbox, simulators, surrogates, experiment ledger | Microsandbox, AiiDA/Covalent, OpenMM/PySCF/FEniCSx, MACE/FNO, Ax/BoTorch | [05](05-experiment-execution-layer.md), [10](10-throughput-scaling.md) |
| Inference | Self-hosted model serving and routing | vLLM/SGLang, LiteLLM, TEI | [06](06-infrastructure-selfhost-security.md) |
| Governance / Safety | Evaluation, guardrails, parallel verification, human gates at the frontier, provenance, audit | NeMo Guardrails / Guardrails AI, CiteGuard, RO-Crate, pre-registration | [07](07-evaluation-safety-guardrails.md) |
| Ops / Platform | Deployment, secrets, storage, observability | Kubernetes and Helm, Vault, MinIO, Postgres, Langfuse, OpenTelemetry | [06](06-infrastructure-selfhost-security.md) |

Two narrow interfaces carry all traffic between planes, which is what makes components replaceable:

- the `Experiment` struct, the only contract between the Reasoning plane and the Execution plane;
- the model gateway (LiteLLM, OpenAI-compatible `/v1`), the only contract between any plane and the models.

In `phase0/aiscience` the first is `Experiment` in `reasoning/scheduler.py` and the second is
`models/gateway.py`, which calls any OpenAI-compatible `/v1/chat/completions` endpoint directly
(no LiteLLM).

---

## 2.5 From a serial loop to parallel search

Doc 10 adds four components to the serial loop: a belief model, a search controller, a multi-fidelity
ladder and parallel verification. Its throughput estimates are unmeasured and apply only to parametric
problems with cheap surrogates.

- A single serial loop (the first version, described below) is the right thing to build first and
  validates the whole pipeline. It has a hard ceiling, because the cost of research is dominated by a
  long serial chain of experiments.
- The scaled design turns that loop into a parallel search that prunes itself. The search controller
  runs many hypothesis branches at once; the world model, a Bayesian belief state, picks the experiment
  that is most informative per unit of compute; the fidelity ladder runs most of them on cheap
  surrogates; parallel verification keeps up with throughput; and humans review the frontier
  of results instead of every loop.

The arithmetic, the upgrades and the limits that bound them are in
[10 — Throughput scaling of in-silico evaluation](10-throughput-scaling.md). The limits are compute,
verification, correctness, and the fact that parallel search speeds up laborious exploration of a
defined space but does not produce the new ideas that redefine the space.
The gains hold only for parametric problems with cheap surrogates (limit B1 in
[11](11-open-problems-and-limits.md)).

The sections that follow describe the first, serial version of the loop. Doc 10 describes how it grows
into parallel search behind the same plane interfaces.

---

## 3. C4 level 1: system context

```mermaid
flowchart LR
    SCI([Researcher]) -- "goal, approvals, reviews" --> SYS[[Research platform]]
    SYS -- "hypotheses, findings, provenance" --> SCI
    LIT[(Literature and data feeds<br/>papers/ corpus + new PDFs)] --> SYS
    SYS -. "self-hosted, air-gap-capable; no required external API" .- VPC{{Customer VPC / on-prem GPUs}}
    REV([Domain / safety reviewer]) -- "gate decisions" --> SYS
```

The platform sits entirely inside the customer boundary. External literature APIs (Semantic Scholar,
Crossref, PubMed) are optional enrichment behind a feature flag; the system works on the local corpus
alone.

---

## 4. C4 level 2: containers

```mermaid
flowchart TB
    UI[Web UI / API<br/>FastAPI + React] --> ORCH

    subgraph ReasoningPlane
        ORCH[Orchestrator service<br/>LangGraph graph] --- TMP[(Temporal<br/>durable execution)]
        ORCH --- ZEP[(Zep / Graphiti<br/>episodic memory)]
    end

    subgraph KnowledgePlane
        INGEST[Ingestion workers] --> QDR[(Qdrant<br/>vectors + BM25)]
        INGEST --> NEO[(Neo4j<br/>knowledge graph)]
        RET[Retrieval service<br/>hybrid + RCS + verify]
        QDR --- RET ; NEO --- RET
    end

    subgraph ExecutionPlane
        EXSVC[Experiment service] --> SBX[microVM sandbox pool]
        SBX --> PLUG[Simulator/surrogate plugins]
        EXSVC --> WF[(AiiDA/Covalent<br/>workflow + provenance)]
        EXSVC --> MIN[(MinIO<br/>artifacts, content-addressed)]
        EXSVC --> MLF[(MLflow<br/>tracking)]
    end

    subgraph InferencePlane
        GW[LiteLLM gateway] --> LLM[vLLM/SGLang workers]
        GW --> EMB[TEI embeddings/rerankers]
    end

    subgraph GovernancePlane
        GUARD[Guardrail + verification svc] ; EVALSVC[Eval harness] ; AUDIT[(Immutable audit log<br/>MinIO Object-Lock)]
    end

    ORCH --> RET ; ORCH --> EXSVC ; ORCH --> GW
    RET --> GW ; EXSVC --> GW
    ORCH --> GUARD ; EXSVC --> AUDIT ; ORCH --> AUDIT
    PG[(Postgres<br/>app + Temporal + Langfuse)] --- ReasoningPlane
    OBS[Langfuse + Phoenix + OTel] -.-> ReasoningPlane
```

Each container can be deployed and scaled on its own. The orchestrator is stateless application
logic; all durable state lives in Temporal (run journal), Postgres (application), Qdrant and Neo4j
(knowledge), MinIO (artifacts and audit) and Zep (memory).

Superseded (2026-11-26): the shipped web UI is FastAPI with plain ES modules and no build step
(`phase0/aiscience/api.py`, `phase0/aiscience/web/`), not React; see
[24](24-corpus-expansion-and-web-interface.md).

---

## 5. The closed discovery loop

```mermaid
stateDiagram-v2
    [*] --> GoalIntake
    GoalIntake --> Ground: retrieve literature + KG subgraph
    Ground --> Hypothesize: Swanson ABC + KG-CoI + link-pred + novelty boost
    Hypothesize --> Rank: Critic debate → Elo tournament
    Rank --> Gate1
    state Gate1 <<choice>>
    Gate1 --> Hypothesize: rejected / biosecurity flag
    Gate1 --> Design: human approved + pre-registered
    Design --> Execute: Experiment struct → sandbox → simulator/surrogate
    Execute --> StatGate: statistical-rigor check (BEFORE agent sees outcome)
    StatGate --> Analyze
    Analyze --> Critique: adversarial red-team + null-result logging
    Critique --> Decide
    state Decide <<choice>>
    Decide --> Design: iterate (BO-guided), Elo not converged, budget left
    Decide --> Gate2: converged / budget exhausted / anomaly
    Gate2 --> Synthesize: human approved result interpretation
    Synthesize --> Gate3: faithfulness + citation verification
    Gate3 --> Archive: human approved for output
    Archive --> Ground: findings re-indexed (compounding)
    Archive --> [*]
```

Three human gates are mandatory (see [07](07-evaluation-safety-guardrails.md)):

- Gate 1, hypothesis approval, with a biosecurity screen and a pre-registration lock.
- Gate 2, result interpretation by a statistical reviewer. The statistical-rigor check runs before the
  system can observe whether results look good.
- Gate 3, external output. Citation and faithfulness verification must pass before anything leaves the
  boundary.

The loop terminates when any of these holds: the Elo ratings of the top three hypotheses stay within ε
over two rounds; the iteration cap is reached; the token, compute or wall-clock budget is spent; the
analyzer raises an anomaly.

---

## 6. End-to-end data flow for one cycle

1. Intake. The researcher submits a goal with domain, constraints and budget. The orchestrator starts a
   Temporal workflow with a `run_id`.
2. Ground. The retrieval service runs hybrid search (BM25 and dense, fused by reciprocal rank fusion), a
   cross-encoder rerank, then RCS (an LLM relevance score plus a summary of up to 300 words) over the corpus.
   The knowledge-graph (KG) service extracts the relevant subgraph. The output is an evidence pack with
   citations.
3. Hypothesize. The hypothesis agent combines Swanson A-B-C path queries over the KG, KG-CoI
   chain-of-thought over the retrieved subgraph and link-prediction gaps (PyKEEN), then applies
   SciMON-style novelty boosting. The output is N candidate hypotheses, each with supporting edges and
   citations.
4. Rank. A critic agent attacks each candidate, and a pairwise Elo tournament with simulated debate
   ranks them. LLM self-scoring alone is never used, because it inflates scores.
5. Gate 1. The top candidates and their pre-registration (hypothesis, metrics, analysis plan, success
   criteria) go to a human; a biosecurity classifier screens life-science items. On approval the
   pre-registration is frozen and signed in the audit log.
6. Design. A domain-specific experiment designer translates the hypothesis into an `Experiment` struct:
   `{domain, simulator_id, params, seed, resource_caps, idempotency_key, metric_spec}`.
7. Execute. The experiment service schedules the run through the workflow engine, starts a microVM
   sandbox, runs the simulator plugin or ML surrogate, and writes outputs with full provenance to
   content-addressed MinIO storage and MLflow.
8. Statistical gate. Automated checks (multiple comparisons, effect size, confounds) run on the raw
   outputs before the system sees a success or failure signal.
9. Analyze and critique. The analyzer interprets results against the locked metric; a red-team agent
   tries to falsify them; null results are logged with the same weight as positive ones.
10. Decide. If the loop has not converged and budget remains, Bayesian optimization proposes the next
    parameter region and the cycle returns to Design. Otherwise it moves to Gate 2.
11. Synthesize. A scribe agent assembles the evidence-chain findings record (claims, experiments,
    citations).
12. Gate 3 and archive. CiteGuard-style verification runs; on a pass, findings are embedded into Qdrant,
    written as nodes and edges into Neo4j and summarized into Zep memory, so the next run can retrieve them.

---

## 7. Corpus papers behind each plane

Each plane draws on landmark work in [`../papers/`](../papers/) (identifiers as stored in the corpus):

| Plane / component | Papers in the corpus |
|---|---|
| Knowledge / RAG | PaperQA `2312.07559`, OpenScholar `2411.14199`, SciBERT `1903.10676`, RAG `2005.11401`, structured IE `2212.05238` |
| Hypothesis generation | SciMON `2305.14259`, open-domain hypotheses `2309.02726`, "Can LLMs generate novel research ideas?" `2409.04109` |
| Agent loop and reasoning | AI Scientist `2408.06292`, AI co-scientist `2502.18864`, ReAct `2210.03629`, Reflexion `2303.11366`, Toolformer `2302.04761`, Voyager `2305.16291` |
| Execution / surrogates | FNO `2010.08895`, MACE `2206.07697`, graph-network simulation `2002.09405`, PINNs `10.1016/j.jcp.2018.10.045` |
| Discovery from results | SINDy `10.1073/pnas.1517384113`, AI Feynman `1905.11481`, FunSearch `10.1038/s41586-023-06924-6` |
| Experiment design / active learning | Self-driving labs `10.1038/s44160-022-00231-0`, closed-loop battery optimization `10.1038/s41586-020-1994-5` |
| Evaluation | DiscoveryBench `2407.01725`, SciCode `2407.13168`, MLAgentBench `2310.03302`, GPQA `2311.12022` |
| Strategy / framing | Scientific discovery in the age of AI (Nature 2023), agentic-AI survey `2503.08979`, scientific-LLM survey `2401.14656`, AI4Science QACS `2307.08423` |

The Knowledge plane and the hypothesis step alone, run on the corpus, form a usable research copilot before
the full loop exists; see the phased roadmap in [08](08-tech-stack-and-roadmap.md).

---

## 8. Build order

Build first (Phase 0): the Knowledge plane (ingest, RAG, verification), the Inference plane (one vLLM
model and a gateway) and one Execution-plane domain (CS/ML or chemistry, where experiments are
cheapest). This is the smallest system that closes a real loop on a real domain.

Do not build first: the knowledge graph (start vector-only), multi-domain plugins, Temporal (use
LangGraph's Postgres checkpointer until runs exceed minutes) or the full Elo tournament (start with
critic-filtered top-k). Add each when the simpler version visibly fails; see the architecture decision
records (ADRs) in [02](02-architecture-options-and-adrs.md).
