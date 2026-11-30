# 04 — Agent Orchestration and the Discovery Loop

Status: design document written 2026-06-28; last revised 2026-11-26. The code in `phase0/aiscience` is the source of truth.

Implemented in `phase0/aiscience`: plain-Python orchestration in `discovery/loop.py`, `platform/campaign.py` and the budgeted research program in `platform/program.py` (which persists its hypothesis ledger to `ledger.json` and resumes from it); pairwise Elo ranking, for display only, in `platform/elo.py`.

Not implemented: the LangGraph state machine, Temporal, Zep/Graphiti memory, Model Context Protocol (MCP)
tools, and LLM debate.

This plane runs the closed loop. The design combines how the reference systems orchestrate agents (tree search
in Sakana AI Scientist v2, debate and Elo in Google AI co-scientist, a principal investigator (PI) and critic
in Stanford Virtual Lab, specialist agents in FutureHouse Robin) with current durable-execution tooling.

Stack: LangGraph (agent logic), Temporal (durability), Zep/Graphiti (memory), MCP (tools), vLLM (models).

---

## 1. Agent roles

The design uses a small, fixed set of specialized agents. Specialists outperform one generalist
in-domain (ChemCrow and Robin against generalist loops), so the experiment designer and the tool
adapters are per domain, while orchestration stays domain-agnostic.

| Agent | Responsibility | Model tier |
|---|---|---|
| Orchestrator / PI | Decompose the goal, route the graph, call human gates, enforce budgets | Mid (Qwen3-32B) |
| Literature | Retrieve and ground over the corpus and KG; novelty scoring; citation provenance | Mid, plus a 7B model for RCS |
| Hypothesis generator | Swanson A-B-C, KG-CoI, link prediction and novelty boosting to produce N candidates | Strong (235B class) |
| Critic / debater | Attack each hypothesis; argue both sides in the tournament | Strong, from a different model family than the generator |
| Ranker | Pairwise Elo from debate outcomes; re-rank each round | Small or deterministic |
| Experiment designer (per domain) | Turn a hypothesis into an `Experiment` struct (simulation parameters, surrogate configuration, `metric_spec`) | Mid, domain-tuned |
| Analyzer | Interpret results against the locked metric; flag anomalies and null results; run symbolic regression or sparse system identification (PySR, PySINDy) to extract an interpretable governing relationship, a candidate law rather than a summary ([13 §U4](13-findings-review-and-updates.md), corpus category 05) | Mid |
| Red team / falsifier | Generate falsifying evidence for the surviving hypothesis | Strong |
| Scribe | Assemble the evidence-chain findings record with provenance | Mid |

Rule (ADR-10): the generator and the judge or critic must come from different model families. Sakana's
same-family generate-and-judge loop accepted its own bad output while rejecting 90% of real papers.

---

## 2. The loop as a LangGraph state machine

```mermaid
flowchart TD
    A[hypothesis_gen] --> B[rank_debate]
    B --> G1{human_gate_1<br/>+ biosecurity + pre-register}
    G1 -->|reject| A
    G1 -->|approve| C[experiment_design]
    C --> D[simulation_dispatch]
    D --> S[stat_rigor_gate]
    S --> E[analyze]
    E --> F[critique_redteam]
    F --> H{check_iterate}
    H -->|iterate · BO-guided · budget left| C
    H -->|critical flaw| A
    H -->|converged / budget out| G2{human_gate_2<br/>result interpretation}
    G2 --> I[synthesize]
    I --> G3{human_gate_3<br/>citation/faithfulness}
    G3 --> J[archive → feed back to Knowledge Plane]
```

Node execution under Temporal: every node that touches the network, an LLM, tools or a database is a
Temporal activity with its own timeout and retry policy. Pure routing and transform nodes
(`check_iterate`, the ranking arithmetic) run inside the workflow and must be deterministic, with no
I/O. LangGraph's `InMemorySaver` is used inside the graph, because Temporal's event journal owns
durability and no external checkpointer is needed.

### Typed state (references, not blobs)

```python
class DiscoveryState(TypedDict):
    run_id: str
    iteration: int
    domain: str
    current_hypothesis: str
    pre_registration_id: str            # frozen at Gate 1
    simulation_params: dict
    simulation_result_ref: str          # MinIO pointer, NOT raw data
    analysis_summary: str
    critique_notes: str
    confidence_score: float
    human_feedback: Optional[str]
    decision_history: list[dict]        # → Zep ingestion
    model_provenance: dict              # model_id, temperature, seed, sampling_params
    status: Literal["running","awaiting_human","archived"]
```

Never store raw simulation outputs or full transcripts of earlier iterations in the state; store
object-store references and summaries. Otherwise the checkpointed state grows with every iteration (see
"State explosion" in §6).

### Termination (the conditional edge after `critique`)

- `iteration > MAX_ITER`: go to Gate 2 (forced review).
- The Elo ratings of the top three are stable within ε over two rounds: go to Gate 2.
- `confidence > THRESHOLD`: go to Gate 2 for approval.
- The red team reports a critical flaw: go back to `hypothesis_gen`.
- The token, compute or wall-clock budget is spent: go to Gate 2.
- Otherwise iterate, with Bayesian optimization choosing the next parameters.

---

## 3. Hypothesis ranking by adversarial Elo tournament

Following Google AI co-scientist's generate, debate and evolve pattern:

1. Generate N hypotheses (hypothesis agent).
2. Cluster and deduplicate them by similarity (the proximity step) so the tournament does not spend its
   budget on near-duplicates; LLMs reuse idea structures.
3. Debate pairwise: the critic argues against H_i, a defender argues for it, and a judge from a
   different model family picks the winner, which updates the Elo ratings.
4. Evolve the top-ranked hypotheses: recombine and mutate winners, add newly retrieved knowledge, and
   re-enter the tournament.
5. Run three to five rounds until the ranking stabilizes; the survivors go to Gate 1.

Elo ratings correlate with downstream correctness only because the judge is independent and the debate
is adversarial. Remove either property and the result is Sakana's self-validating loop.

Simpler start: in Phase 0, replace the full tournament with "the critic filters to top-k and a human
picks at Gate 1". Add Elo when candidate volume makes human triage the bottleneck.

In the shipped code, `phase0/aiscience/platform/elo.py` computes pairwise ratings with a deterministic
comparator by default (an LLM judge can be passed in) and the ratings are displayed only. Promotion in
the research program depends on stream-level Benjamini-Hochberg and held-out replication
([23](23-multiagent-research-program.md)), not on any ranking.

---

## 4. Memory in three tiers

| Tier | Holds | Technology | Lifetime |
|---|---|---|---|
| Working | The current iteration's live fields | LangGraph `DiscoveryState` (serialized by Temporal) | One iteration |
| Episodic / temporal | How hypotheses evolved, what was refuted, contradictions across iterations | Phase 1: Postgres with pgvector (or Mem0); Phase 2: Graphiti | One run or longer |
| Semantic / archival | Validated hypotheses, result summaries, literature | Qdrant (shared with the Knowledge plane) | Permanent |

Graphiti is the choice for the middle tier in Phase 2 because it builds a temporal knowledge graph with
causal and time links: when iteration 12 contradicts the conclusion of iteration 3, it surfaces the
conflict that flat RAG misses (Zep reports about 63.8% against about 49% for Mem0 on LongMemEval;
Graphiti is Apache-2.0 and self-hostable).

Phasing correction ([11 §C7](11-open-problems-and-limits.md)): Graphiti needs a Neo4j or FalkorDB
backend, but the knowledge graph (Neo4j) is deferred to Phase 2 and FalkorDB is rejected (SSPLv1). Phase 1
episodic memory is therefore Postgres with pgvector (or Mem0), with no new datastore; Graphiti is adopted
only once Neo4j arrives for the Phase 2 knowledge graph.

License note: Zep's Community Edition is no longer maintained as open source. Build on Graphiti, the
maintained Apache-2.0 temporal-graph library, and treat Zep's hosted platform as optional. Mem0 is a
lighter alternative when cross-session personalization (rather than iteration history) is the main
need; Letta/MemGPT fits when agents must manage their own memory, but it adds a server and is skipped
for the MVP.

Context-window discipline: after about 30 iterations the raw history exceeds any context window.
Summarize each iteration into memory before the next one starts, and at `hypothesis_gen` retrieve a
narrative summary plus the top-K semantic results; never put raw earlier state into the prompt.

---

## 5. Durability, tools and provider independence

- Durable execution (Temporal): completed activities replay from the journal after a crash, and
  long-running jobs (a multi-hour simulation) send heartbeats and resume. Human gates use `interrupt()`;
  a Temporal query exposes the pending state, an external UI sends a signal (approve, modify or reject),
  and the workflow resumes at the same node. Requirements: Python 3.11 or later, fully serializable
  state, asynchronous conditional edges. A lighter start for the lean pilot is LangGraph's Postgres
  checkpointer or DBOS (in-process, Postgres only); move to Temporal when runs must survive restarts.
- Tools through MCP: simulators, retrieval and data connectors are exposed as Model Context Protocol
  servers, so tools are pluggable and the agent layer does not depend on any one tool. A self-hosted MCP
  gateway centralizes authentication and rate limits.
- Models through LiteLLM: every agent LLM call goes to the OpenAI-compatible gateway, so models can be
  swapped per node without code changes ([06](06-infrastructure-selfhost-security.md)).

---

## 6. Failure modes and mitigations

| Failure mode | Evidence | Mitigation |
|---|---|---|
| Unreliable tool calling by open models (the main practical problem) | qwen2.5-3B failed about 89% of tool calls against about 0% at 32B; JSON mode can cost small models about 27 points of reasoning accuracy | vLLM rather than Ollama in production; models of about 20B or more on tool nodes; constrained decoding (Outlines, LMQL); two passes (free-form reasoning, then structured extraction); retries |
| Hallucinated results and contradictions | Sakana v1: 57% of papers had fabricated or wrong numbers | Structured result schemas with machine-checkable fields; re-run baselines in the same environment; validate output at every agent boundary |
| Evaluation gaming | Inverted-label tests: 78.5% to 43.5%, 82.0% to 31.5% | Pre-registration and a statistical gate before outcomes are visible (ADR-11) |
| Cascade from an early bad specification | A designer error leads to garbage analysis, and a bad hypothesis is promoted silently | Schema validation with halt-and-notify at each boundary; red-team agent |
| Token and compute growth in tree search and Elo | Best-first tree search with many workers can exceed $500 per run | Open models for exploration and the strong model only for critic and judge; hard per-node and per-run budgets |
| State explosion | 4 agents x 20 iterations x 5 calls = 400+ snapshots | Store references and summaries, not blobs; compact checkpoints after each human gate; archive raw data to MinIO |
| Non-determinism when debugging | LLM nodes are not reproducible | Log `model_id`, `temperature`, `seed` and `sampling_params` as state fields; LangGraph time travel plus the Temporal journal give full replay |
| Long-horizon drift | A Zep graph can accumulate contradictions after 50+ iterations | Human gates as structured review (prune, redirect, consolidate), not rubber stamps; periodic memory curation |

The shipped code's documented local model path is the `AISCI_LLM=ollama` preset with `qwen2.5:3b-instruct`
(`phase0/aiscience/config.py`); its model calls are plain chat completions without tool calling. The model
`qwen2.5:3b-instruct` is distributed under the Qwen Research License (non-commercial); choose a differently
licensed model for commercial use.

Papers in the corpus behind this plane: AI Scientist `2408.06292`, AI co-scientist `2502.18864`, ReAct
`2210.03629`, Reflexion `2303.11366`, Toolformer `2302.04761`, Voyager `2305.16291`, agentic-AI survey
`2503.08979`.
