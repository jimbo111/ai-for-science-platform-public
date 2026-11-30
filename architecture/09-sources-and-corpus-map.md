# 09 — Sources, Verification Log and Corpus Map

Status: design document written 2026-06-28; last revised 2026-11-26. The code is the source of truth.

This is a record of the sources behind docs 00–08 and 10 and has no code of its own. The corpus it maps is `papers/`, built by `collect_papers.py` and read by `phase0/aiscience/knowledge/ingest.py`.

This document records which claims behind the architecture were checked against primary sources, lists
the main external sources for each plane, and maps the corpus onto the design.

---

## 1. Method

The design draws on published accounts of working systems and on the documentation of current
self-hostable tooling, grouped by subsystem: autonomous research systems, retrieval, knowledge graphs,
orchestration, simulation, self-hosting and evaluation. Claims that drive a recommendation, and claims
about events after mid-2025, were checked against primary sources on the web before they entered these
documents. Claims that match well-established published work (the canonical agent and RAG papers) were
taken from those papers.

---

## 2. Verification log (checked 2026-06-26)

| Claim (drives a recommendation) | Result | Note |
|---|---|---|
| FermiLink, a unified multi-domain simulation agent (arXiv 2604.03460) | Confirmed | 56.1% figure reproduction (74 of 132), about 50 packages in 9 domains, four-layer disclosure; uses Codex |
| AI Scientist pitfalls study (arXiv 2509.08713) | Confirmed | Four failure modes including post-hoc selection bias; evaluated Agent Laboratory and AI Scientist v2 |
| Microsandbox (libkrun microVMs) | Confirmed, corrected | Apache-2.0; about 320 ms boot; self-hosted; pre-1.0 |
| Official Temporal–LangGraph integration | Confirmed | Official Temporal documentation; Graph and Functional APIs; `InMemorySaver` with Temporal durability |
| Kùzu graph database status | Confirmed: avoid | Repository archived 2025-10-10 after the acquisition by Apple |
| TGI inference server status | Confirmed: avoid | Maintenance mode since 2025-12-11; Hugging Face points to vLLM and SGLang |
| CiteGuard citation verifier (arXiv 2510.17853) | Confirmed, corrected | ACL 2026; 68.1% on CiteME against 69.2% for humans |
| FalkorDB license | Corrected | SSPLv1 (source-available), not MIT (only the Python client is MIT). Removed as the permissive graph-database choice and replaced with Apache AGE and NebulaGraph (Apache-2.0) |
| Graphiti / Zep memory | Corrected | Graphiti is Apache-2.0 and maintained; Zep Community Edition is discontinued, so the documents name Graphiti specifically |
| Evaluation-gaming figures (78.5% to 43.5%, 82.0% to 31.5%) | Confirmed | Exact, from the full text of the pitfalls paper (control against inverted-label selection of the top candidate) |

Ten claims were checked. Three statements in the design were corrected as a result (Microsandbox license,
CiteGuard score, FalkorDB license), and the Graphiti and Zep recommendation was narrowed. Claims about
autonomous research systems and retrieval were not checked separately, because they restate well-known
published work that is in the corpus (Sakana's AI Scientist, AI co-scientist, PaperQA2, OpenScholar, SPECTER2,
RAG, ReAct and others). Specific model names, benchmark percentages and 2026 tool versions change quickly;
check them again before building.

License findings recorded in November 2026 for the components the code references (Qdrant Apache-2.0,
Ollama MIT, MinIO AGPL-3.0, with a note that MinIO's official Docker image may no longer pull) are
quoted where they apply in [06](06-infrastructure-selfhost-security.md) and
[08](08-tech-stack-and-roadmap.md).

---

## 3. Main external sources by plane

Autonomous systems (Reasoning plane and loop):

- The AI Scientist v1, arXiv 2408.06292; v2 (agentic tree search), arXiv 2504.08066
- Towards an AI co-scientist (Google), arXiv 2502.18864, and the DeepMind blog post
- Coscientist, Nature s41586-023-06792-0; ChemCrow, arXiv 2304.05376
- Stanford Virtual Lab, bioRxiv 2024.11.11.623004; FutureHouse Robin, arXiv 2505.13400
- Agent Laboratory, arXiv 2501.04227; agentic-AI survey, arXiv 2503.08979

Retrieval (Knowledge plane):

- PaperQA2 and the FutureHouse engineering blog; github.com/future-house/paper-qa
- OpenScholar, arXiv 2411.14199; Ai2 Scholar QA, arXiv 2504.10861
- SPECTER2 (Ai2); BGE-M3 (BAAI); Qwen3-Embedding, arXiv 2506.05176; Docling, arXiv 2501.17887
- Late chunking, arXiv 2409.04701; Qdrant documentation on hybrid search and reranking

Knowledge graph and hypotheses:

- LightRAG, arXiv 2410.05779 (github.com/hkuds/lightrag); Microsoft GraphRAG
- Hypothesis-generation survey, arXiv 2504.05496; SciMON, arXiv 2305.14259
- KG-grounded hypotheses, arXiv 2411.02382; MatKG, Nature Scientific Data 2024; Neo4j GraphRAG for Python

Orchestration:

- Temporal LangGraph integration (docs.temporal.io); LangGraph durable-execution documentation
- Comparisons of agent memory systems (Zep, Mem0, Letta); Zep/Graphiti; DBOS durable execution
- Tool-calling reliability, arXiv 2601.16280; the MCP specification

Simulation and execution:

- FermiLink, arXiv 2604.03460; Microsandbox (microsandbox.dev); the awesome-sandbox list
- Benchmark of ML interatomic potentials, IOPscience 10.1088/1361-651X/adf56d
- AiiDA (github.com/aiidateam); Ax/BoTorch; scientific workflows in agentic AI, arXiv 2509.09915

Self-hosting and serving:

- Comparisons of vLLM, SGLang and LMDeploy (2025–2026); LiteLLM (github.com/BerriAI/litellm)
- TEI embeddings; TrueFoundry guides to air-gapped LLM deployment in regulated industries
- Comparisons of Langfuse and Phoenix for observability

Evaluation and safety:

- Hidden Pitfalls of AI Scientist Systems, arXiv 2509.08713
- Can LLMs Generate Novel Research Ideas?, arXiv 2409.04109 (in the corpus)
- ScienceAgentBench, arXiv 2410.05080; SciCode, arXiv 2407.13168; SPOT, arXiv 2505.11855
- CiteGuard, arXiv 2510.17853; SafeScientist, arXiv 2505.23559; All That Glitters, arXiv 2502.16487
- Taxonomy of fabricated citations, arXiv 2602.05930; RO-Crate provenance, PLOS One 2024; FAIR² (fair2.ai)
- Container sandbox-escape capabilities, arXiv 2603.02277

These are the references behind the recommendations; they are not an exhaustive bibliography.

---

## 4. Corpus-to-component map

The corpus in [`../papers/`](../papers/) is the evidence base for this design. On 2026-11-26 it held
67,708 papers in 34 categories, stored as seven shard files `papers/papers-0001.json` to
`papers/papers-0007.json` (10,000 records each, the last 7,708), with 54 landmark records. By source:
arXiv 41,825; PubMed 13,470; OpenAlex 9,175; bioRxiv 2,402; medRxiv 791; hand-curated 45. There is no
single `papers/papers.json` file: that name is the logical corpus path, and
`phase0/aiscience/knowledge/ingest.py` resolves it to the shards beside it.

The public copy of the corpus holds bibliographic metadata only; abstracts are not included and can be
rebuilt locally (see [`../papers/DATA-NOTICE.md`](../papers/DATA-NOTICE.md)).

Identifiers below are arXiv ids or DOIs as stored in the corpus shards; every one was found in the corpus
on 2026-11-26.

| Component | Papers in the corpus |
|---|---|
| Scientific RAG | PaperQA `2312.07559`, OpenScholar `2411.14199`, SciBERT `1903.10676`, RAG `2005.11401`, structured IE `2212.05238` |
| Knowledge graph and literature-based discovery | (Method literature; corpus surveys) agentic-AI survey `2503.08979`, scientific-LLM survey `2401.14656` |
| Hypothesis generation | SciMON `2305.14259`, open-domain hypotheses `2309.02726`, novel-ideas study `2409.04109` |
| Agent loop and orchestration | AI Scientist `2408.06292`, AI co-scientist `2502.18864`, ReAct `2210.03629`, Reflexion `2303.11366`, Toolformer `2302.04761`, Voyager `2305.16291` |
| Execution: surrogates | FNO `2010.08895`, MACE `2206.07697`, graph-network simulation `2002.09405`, PINNs `10.1016/j.jcp.2018.10.045` |
| Discovery from results | SINDy `10.1073/pnas.1517384113`, AI Feynman `1905.11481`, symbolic models `2006.11287`, FunSearch `10.1038/s41586-023-06924-6` |
| Experiment design and active learning | Self-driving labs `10.1038/s44160-022-00231-0`, closed-loop battery optimization `10.1038/s41586-020-1994-5`, autonomous experimentation `10.1016/j.matt.2021.06.036` |
| Foundation models (domain backbones) | AlphaFold `10.1038/s41586-021-03819-2`, AlphaFold3 `10.1038/s41586-024-07487-w`, ESM-2 `10.1126/science.ade2574`, MatterGen `2312.03687`, Galactica `2211.09085` |
| Evaluation and benchmarks | DiscoveryBench `2407.01725`, SciCode `2407.13168`, MLAgentBench `2310.03302`, GPQA `2311.12022`, SciBench `2307.10635` |
| Strategy and framing | Scientific discovery in the age of AI (Nature 2023, `10.1038/s41586-023-06221-2`), AI4Science QACS `2307.08423` |

To regenerate or extend the map, the per-category landmark lists are in `papers/categories/*.md` and
the full machine-readable records are in the shards.

---

## 5. Keeping this current

- Re-check model choices quarterly. The open models (Qwen, Llama, DeepSeek, Mistral) change quickly; the
  architecture (planes, contracts, gates) is stable; the model names are not.
- Re-run the corpus collector, `python3 -u collect_papers.py` from the repository root, to add new
  AI-for-science work. It makes network requests to the paper APIs; `AI4SCI_OFFLINE=1 python3 -u
  collect_papers.py` rewrites the generated outputs without any request and without changing the shards.
  New landmark papers can extend the map above.
- Treat the 2026 tool claims as a snapshot: Microsandbox was pre-1.0; FermiLink was new; LightRAG and
  GraphRAG change often. Pin versions at build time and re-check licenses, especially Neo4j (GPLv3),
  MinIO (AGPL-3.0) and any model released under a community license.
