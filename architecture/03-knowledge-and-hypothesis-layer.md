# 03 — Knowledge and Hypothesis Layer

Status: design document written 2026-06-27; last revised 2026-11-26. The code in `phase0/aiscience` is the source of truth.

Implemented in `phase0/aiscience`: title and abstract chunks, dense plus BM25 retrieval fused by reciprocal rank fusion, RCS, an optional cross-encoder, and claim-level citation checks with stub, LLM or natural language inference (NLI) verifiers (`knowledge/`); literature-grounded recombination (`reasoning/hypotheses.py`).

Not implemented: section-aware parsing, the two-level index, the literature knowledge graph, the local bibliography snapshot, and the Swanson, KG-CoI and link-prediction generators.

This layer is where the platform builds on the literature corpus in [`../papers/`](../papers/)
(67,708 papers in 34 categories as of 2026-11-26). It has two jobs: turn the corpus and ongoing
literature into a citation-grounded knowledge substrate (RAG and a knowledge graph), and use that
substrate to generate testable hypotheses. It is also the part to build first, because it is a usable
research copilot before the full loop exists.

The public copy of the corpus holds bibliographic metadata only; abstracts are not included, so
retrieval there works on titles until abstracts are rebuilt locally (see
[`../papers/DATA-NOTICE.md`](../papers/DATA-NOTICE.md)). Retrieval measurements in later documents were
made with abstracts present.

Literature review is the weakest stage across the autonomous systems surveyed: LLMs confuse recent
with common, take "no search hits" to mean "no prior work", and hallucinate citations in niche
domains. In this design, verification therefore runs on every answer and hypothesis (§3).

---

## 1. Scientific RAG pipeline

```
INGEST → PARSE → CHUNK → EMBED → INDEX → RETRIEVE → RERANK → RCS → GROUND/VERIFY
```

Licenses in this table are as recorded when it was last revised (2026-10-23) and were not re-checked
on 2026-11-26.

| Stage | Choice | Notes (license) |
|---|---|---|
| Parse | Docling primary; GROBID for citation graphs | Section-, table- and equation-aware (Docling MIT, GROBID Apache-2.0). Avoid Nougat (weights CC-BY-NC) and Marker (model under OpenRAIL, non-commercial below $2M revenue). MinerU moved off AGPL in 2026 to a custom Apache-based license; re-evaluate rather than exclude. |
| Chunk | Section-aware, late chunking, parent document | Chunks of about 1,500–2,000 tokens (validated by PaperQA2); embed the full section and pool so each chunk keeps global context; keep a small retrieval chunk plus the parent section for generation; 15–20% overlap. |
| Embed (paper level) | SPECTER2 | Scientific document embeddings trained on citations, 512 tokens; coarse paper retrieval (Apache-2.0). |
| Embed (passage level) | BGE-M3 (or Qwen3-Embedding-8B) | 8,192 tokens; dense, sparse and multi-vector output from one model; fine-grained evidence retrieval (Apache-2.0). |
| Index | Qdrant | Single Rust binary, native hybrid query API with reciprocal rank fusion (RRF), payload filters (DOI, year, venue, section, field), scales to tens of millions of vectors (Apache-2.0). Use pgvector only when already on Postgres and below about 50M vectors. |
| Retrieve | BM25 (Qdrant sparse) and dense, fused with RRF, top 50–100 | Rank fusion avoids score-scale mismatch; adds 10–50 ms. |
| Rerank | BGE-reranker-v2-m3 cross-encoder, top 15–20 | ColBERTv2 (MIT) as an optional fast pre-ranker to cut latency in agent loops. |
| RCS | LLM relevance score (1–10) and a contextual summary of up to 300 words, then re-rank | PaperQA2's main technique: about 5.6x token compression and less sensitivity to upstream chunk and embedding choices. Needs a model of at least 7–8B parameters (Qwen2.5/3-7B). |
| Verify | Claim-level NLI entailment (DeBERTa-v3 NLI) and optional DOI resolution | See §3. |

Superseded (2026-11-26), rerank row: [26](26-real-embedder-and-reranker-measured.md) measured three
cross-encoders (`ms-marco-MiniLM-L6-v2`, `bge-reranker-base`, `bge-reranker-v2-m3`) on the corpus of
67,713 papers at the time. None improved probe top-1 and all three lowered it; `bge-reranker-v2-m3` cost
about 16 s per query on 4 CPU cores. The shipped default is `AISCI_RERANK=none`; the reranker is opt-in
(`phase0/aiscience/knowledge/reranker.py`).

Superseded (2026-11-26), embedding and RCS rows: the shipped code embeds with a keyless stub by
default, and its documented real configuration is `nomic-embed-text` through Ollama
(`phase0/aiscience/models/embeddings.py`). Doc 26 measured `bge-small-en-v1.5`: it improved semantic
ranking before the RCS stage (CONCEPT hit@1 10 to 14 of 15 at the fused stage), but the stub RCS and
the final sort re-order the result, so almost none of the gain reached the shipped pipeline. Whether a
real LLM's RCS keeps those gains was not measured. Chunking in the code packs whole sentences up to a
character limit with no section awareness (`knowledge/chunking.py`).

Indexing levels: keep two Qdrant collections, `papers` (SPECTER2, to find candidate papers) and
`passages` (BGE-M3, to locate evidence), and query from coarse to fine.

Do not merge the two levels into one ranked list. Phase 0 did: it indexed each title as one more chunk beside
its abstract, and the coarse level crowded out the fine one. BM25 length normalization and the dense arm both
preferred a 64-character title to a 1,000-character abstract, while the stub RCS relevance `|q∩p|/|q|`
saturated for any title that contained the query words. Titles took 27 of 30 candidate slots on one real
query, per-paper deduplication kept them, and answers came back as restated titles with no findings. Those
answers passed every integrity check because they were grounded. A title can identify the relevant paper, but
the passage shown as evidence has to come from the abstract or body. Phase 0's keyless fix keeps one
collection but, after deduplication, replaces a title hit with its paper's body passage and re-scores it
(`_promote_titles` in `phase0/aiscience/knowledge/retrieval.py`); the two-collection design here is the
production form. The general lesson: any retrieval signal that saturates lets short, empty text tie with
informative text, and then the tie-break decides the answer.

Freshness: upsert incrementally with ingestion timestamps as a filterable payload; re-embed only new or
changed chunks; expose a `max_paper_date` filter so fast-moving topics can exclude stale hits.

### Reference systems

- PaperQA2 (FutureHouse): an agent loop of `paper_search`, `gather_evidence` (RCS), `generate_answer`
  and `citation_traversal` (pull forward and backward citations of high-scoring passages, deduplicated
  by DOI and title). With RCS on, the embedding model and chunk size mattered less in their experiments.
- OpenScholar (Ai2): retrieve, BGE rerank, then synthesize with iterative self-feedback (the model
  critiques its answer, generates new queries, up to three rounds), plus a specialized 8B synthesis
  model (OS-8B) that outperformed GPT-4o on ScholarQABench at about 1/100 of the cost. This design adopts
  the self-feedback loop.

---

## 2. Knowledge graph (Phase 2, when cross-domain reasoning matters)

A graph over the corpus supports what vector RAG cannot: cross-document, multi-hop hypothesis
reasoning, such as a mechanism in neuroscience that parallels a method in ML.

```
PDF → GROBID sections → [NER + RE] → ontology normalize → Neo4j property graph
                                                              │
                       Leiden communities + LLM summaries (GraphRAG)   ← LightRAG, cheap/local
                                                              │
                          hybrid retrieval: KG traversal + vector similarity
```

| Component | Choice | License / note |
|---|---|---|
| Graph-RAG engine | LightRAG (dual-level entity and chunk retrieval, about 1/100 of GraphRAG's cost, about 200 ms) | MIT; use Microsoft GraphRAG or nano-graphrag as reference |
| Graph store | Neo4j Community (Cypher and native vector index) | GPLv3, generally acceptable when accessed over the Bolt protocol. For a permissive engine use Apache AGE (Apache-2.0, openCypher on Postgres) or NebulaGraph (Apache-2.0). Avoid FalkorDB (SSPLv1), Memgraph and ArangoDB (BSL), Kùzu (archived). |
| Retrieval SDK | `neo4j-graphrag-python` | Apache-2.0; supports provenance metadata |
| NER | scispaCy (`en_core_sci_lg`) and GLiNER (zero-shot, cross-domain) | MIT / Apache-2.0 |
| Relation extraction | GLiNER-based RE (Apache-2.0) or ReLiK | Avoid REBEL (CC-BY-SA-NC) and UniRel (no license, so all rights reserved); neither is safe for commercial use |
| KG embeddings / link prediction | PyKEEN (TransE, RotatE, ComplEx) | MIT |
| Entity disambiguation | ReFinED / BERN2 with sentence context | The largest cross-domain risk; see §6 |
| Ontologies | UMLS, MeSH, GO, ChEBI (biology and chemistry); MatKG (materials); a custom taxonomy (CS/AI) | Various free licenses |

Node and edge schema: `Entity{id,type,canonical_id,ontology_source}` and
`Relation{type,confidence,paper_id,section,span}`. Every edge carries provenance (paper, section, span)
and a confidence. An edge is promoted to the trusted graph only when at least two independent papers
support it.

A property graph is preferred over RDF: better LLM tooling, a native vector index and simpler Cypher.
Export to RDF/Turtle only if OWL interoperability becomes a requirement.

The shipped code has no literature knowledge graph. `phase0/aiscience/platform/knowledge_graph.py`
holds a different, smaller graph: findings and research-program claims written back after runs, used
to warm-start later runs on the same domain and objective.

---

## 3. Citation grounding and faithfulness (the trust layer)

These steps run on every generated answer or hypothesis before it is believed or emitted:

1. Inline attribution at generation. The LLM may assert only content from the retrieved passages it was
   given, and every sentence carries a `[P#]` marker that maps to a passage record.
2. Claim-level NLI. Split the output into claims and score each against its cited passage with a
   DeBERTa-v3 NLI model: entailment of 0.7 or more is kept, 0.5–0.7 is "partially supported", below 0.5
   triggers re-retrieval. Claim-level checking beats sentence-level checking by about 12–15%.
3. Iterative repair. For flagged claims, re-retrieve with a query derived from the claim and regenerate
   (up to three rounds, as in OpenScholar); if a claim is still unverifiable, show it as low confidence
   with no citation.
4. Bibliography verification (CiteGuard-style). Resolve cited DOIs against a local literature snapshot (an
   OpenAlex dump of about 250M works and a Crossref dump, both CC0, plus peS2o/S2ORC full text under ODC-BY)
   so the check works fully air-gapped, rather than calling Crossref or Semantic Scholar live (those remain
   optional online enrichment). This closes, by design, the offline citation-verification gap recorded in [11
   §D2](11-open-problems-and-limits.md) and [13 §U2](13-findings-review-and-updates.md). Reject any reference
   the system cannot back with a verbatim retrieved passage. CiteGuard reaches 68.1% on CiteME (humans about
   69.2%) by decomposing the task across several agents; a single judge call is not enough.

In the shipped code, `phase0/aiscience/knowledge/citations.py` splits answers into cited claims and
checks each against the source text of the passage it cites, using the verifier selected by
`AISCI_VERIFY` (`stub` token overlap, `llm`, or `nli` with `cross-encoder/nli-deberta-v3-small` by
default; `models/verifier.py`). The LLM and NLI verifiers use a single threshold of 0.5, which is not
calibrated. Steps 3 and 4 are not implemented.

Warning: faithfulness is not correctness. NLI confirms that a claim matches a retrieved passage, not
that the passage is right or current. Always put the publication year into the generation context,
show paper dates, and consider filtering by date in fast-moving fields.

---

## 4. Hypothesis generation

A stack of methods, run in order, combines deterministic graph queries with LLM reasoning.

1. Swanson A-B-C path traversal (a deterministic query, only as clean as its edges). This is classic
   literature-based discovery: links A-B and B-C are attested in disjoint sub-corpora, and A-C, with no
   existing edge, is the candidate hypothesis. The Cypher query is fully auditable:

   ```cypher
   MATCH (a:Entity)-[r1]->(b:Entity)<-[r2]-(c:Entity)
   WHERE NOT (a)--(c) AND r1.paper_id <> r2.paper_id
   RETURN a,b,c,r1,r2 ORDER BY (r1.confidence*r2.confidence) DESC
   ```

2. KG-augmented LLM generation (KG-CoI). Serialize the two- or three-hop subgraph around (A, C) and
   prompt a local LLM to propose a testable hypothesis, name the intermediate mechanism B, state the
   observation that would confirm or refute it, and flag the weakest supporting edges. Grounding in the
   graph reduces free-association hallucination.
3. Link prediction. Train RotatE or TransE (PyKEEN) on the graph; predicted cross-domain edges that do
   not yet exist are candidate relationships (the model expects A-C, but it is absent).
4. SciMON-style novelty boosting. Embed each draft hypothesis; if its maximum cosine similarity to the
   corpus exceeds about 0.85, re-prompt toward less similar territory (up to three iterations).
5. Generative domain foundation models as candidate proposers ([13 §U3](13-findings-review-and-updates.md)).
   Where a domain foundation model exists, let it propose the candidates instead of enumerating them blindly:
   MatterGen (inorganic materials, MIT), RFdiffusion (protein design), Boltz design (biomolecules). The LLM
   hypothesis agent then supplies the mechanism and the test; the model supplies the candidate. Papers on
   these models are in corpus category 06 (foundation models for science).

The shipped code implements a smaller version: `phase0/aiscience/reasoning/hypotheses.py` pairs a goal
with retrieved findings and scores novelty as one minus the maximum similarity to retrieved passages
from other papers, and `phase0/aiscience/discovery/claims.py` proposes machine-testable claims of the
form "A > B on an objective in a domain" for the research program.

### Novelty and feasibility scoring

| Signal | Computation |
|---|---|
| Semantic novelty | `1 − max_cosine(hypothesis, corpus)` |
| KG plausibility | RotatE link-prediction score (higher means better grounded and less novel) |
| Cross-domain span | Number of edges crossing ontology namespaces in the supporting subgraph |
| Feasibility (LLM judge) | Structured rating: testable with current methods, specific prediction, falsifiable |
| Citation support density | Number of distinct papers backing each subgraph edge |

```
novelty     = α·semantic_novelty + β·(1 − link_pred_confidence)
feasibility = LLM_judge_avg(testability, specificity, falsifiability)
rank        = w_n·novelty + w_f·feasibility      # w_n, w_f tunable at query time
```

Calibration: in the study by Si et al. with more than 100 NLP experts (`2409.04109`, in the corpus),
LLM-generated ideas were judged more novel but less feasible than human ones, and lacked diversity at
scale. Keep `w_f ≥ 0.4` so the system does not surface attractive but untestable speculation, and keep
the human Gate 1 review mandatory, because no automated metric reliably predicts scientific impact.

---

## 5. Writing findings back

When a finding clears Gate 3, the Knowledge plane ingests it as an internal source: the finding and its
evidence summary are embedded into Qdrant, hypothesis and result nodes and edges are written into Neo4j
with `source=internal_run` and full provenance, and the decision narrative is summarized into
Zep/Graphiti memory ([04](04-agent-orchestration-and-loop.md)). Later iterations retrieve earlier
internal results the same way as literature, so the system can reason over its own accumulated results.

In the shipped code the write-back target is the findings graph in
`phase0/aiscience/platform/knowledge_graph.py` (persisted as `kg.json`), not the retrieval index.

---

## 6. Failure modes and mitigations

| Failure mode | Mitigation |
|---|---|
| Hallucinated citations | Mandatory CiteGuard-style verification; reject any citation without a verbatim retrieved passage |
| Relation-extraction noise (about 15–30% precision on cross-domain text) | At least two supporting papers before an edge is promoted; store confidence and provenance; human review of high-novelty cross-domain edges |
| Cross-domain entity collision ("transformer") | Entity linking with sentence context (ReFinED, BERN2); namespace-aware canonical IDs; the largest engineering risk in this layer |
| Hallucinated community summaries (GraphRAG) | Ground every summary claim in a paper and section; reject claims that cannot be cited |
| Stale index or graph | Incremental upsert; weekly re-embedding and monthly link-prediction retraining; `max_paper_date` filter |
| RCS quality floor | Use a model of at least 7–8B parameters for RCS; below that, RCS hurts (doc [21](21-accuracy-quality-bottleneck-pass.md) measured a net loss from a 3B model's RCS rerank) |
| No evaluation signal after deployment | Build an expert evaluation set of about 200 questions from the corpus early (LitQA2 method); track precision and recall on every index update |
| Novelty is unmeasured | Keep a human in the loop for novelty; semantic distance correlates only weakly with expert judgment |

Papers in the corpus behind this layer: PaperQA `2312.07559`, OpenScholar `2411.14199`, SciBERT
`1903.10676`, RAG `2005.11401`, structured IE `2212.05238`, SciMON `2305.14259`, open-domain hypotheses
`2309.02726`, novel-ideas study `2409.04109`.
