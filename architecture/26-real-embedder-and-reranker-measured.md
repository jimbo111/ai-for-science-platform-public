# 26 — A real embedder and cross-encoder rerankers, measured

Status: design document written 2026-11-22; last revised 2026-11-26. The measurement script is `phase0/eval/run_retrieval_matrix.py` and its raw results are in `phase0/eval/results/`; the final-sort change it pointed to is in `phase0/aiscience/knowledge/retrieval.py`, with an opt-in alternative behind `AISCI_FINAL_SORT=blend`. The code is the source of truth.

## Background and result

[25](25-corpus-branch-out-and-pubmed-id-repair.md) section I recorded that top-1 retrieval fell as the corpus
grew from 38,647 to 67,713 papers under the stub models, and repeated the working hypothesis held since
[21](21-accuracy-quality-bottleneck-pass.md): a real embedder and a cross-encoder reranker are the changes
expected to help most. Neither had been measured on this corpus. This document measures both, on CPU, on
2026-11-22. Everything ran offline except the model downloads, and every figure was measured on the full
corpus with abstracts present, which is not what the public copy holds
([DATA-NOTICE](../papers/DATA-NOTICE.md)).

Result. A real embedder (`bge-small-en-v1.5`) raised CONCEPT@1 from 9/15 to 14/15 at the `dense` stage and
from 10/15 to 14/15 at `fused`, both before the RCS stage. None of the three cross-encoders improved top-1 on the
probe sets; on the 67,713-paper corpus all three lowered it, and the largest and slowest was the worst. Almost
none of either effect reached the shipped pipeline, because the stub RCS stage re-sorted the result. The
embedder part of the hypothesis held, before RCS only; the reranker part did not. The stage that most limited
results was the RCS stage and the final sort.

> Superseded (2026-11-26). What was done about it: the final sort now keys on the scores a paper was selected
> with, so a paper that won its slot on its title keeps that score when its passage is replaced by a body
> chunk. The default sort key (`AISCI_FINAL_SORT=relevance`) is, in order, the selection relevance rounded to
> 0.1, the selection rerank score, the IDF coverage of the query by the paper title plus the shown passage,
> and the fused score. `AISCI_FINAL_SORT=blend` (weight `AISCI_SORT_ALPHA`, default 0.5) instead sorts on a
> convex blend of the normalized fused (or reranker) score and the relevance; it is an experiment switch and
> not the default. With stub models on the 67,708-paper corpus, `eval/run_probes.py` now gives exact hit@1
> 10/15 (it was 4/15 at `shipped5` in the tables below) and CONCEPT hit@1 12/15, hit@5 15/15 (run 2026-11-26).
> A real-LLM RCS stage is still unmeasured.

## How it was measured

- Queries: the 15 retrieval probes of `eval/run_probes.py` (10 easy keyword-style, 5 hard paraphrases;
  `ex` is the rank of the exact landmark paper, `con` (CONCEPT) the rank of the first paper in the landmark's
  category) and the 16 domain questions of `eval/run_grounding_check.py` (`cat` is the rank of the first paper
  in an expected category). One query is 6 to 7 percentage points, so counts are given throughout; nothing
  was tested for significance.
- Stages, so that each component can be read separately:
  `dense` (embedding only), `fused` (dense and BM25 by RRF, no RCS), `fused+ce` (cross-encoder over the 30
  fused candidates), `full` (all of the above plus the stub-LLM RCS, k_final = 10) and `shipped5` (exactly
  what the shipped evaluations called, k_final = 5). `fused+ce-ta` is an evaluation-only variant that reranks
  on title and abstract instead of the chunk text.
- Models: embedder `BAAI/bge-small-en-v1.5`; rerankers `cross-encoder/ms-marco-MiniLM-L6-v2`,
  `BAAI/bge-reranker-base` and `BAAI/bge-reranker-v2-m3` (the platform default for `AISCI_RERANK_MODEL`). The
  RCS stage used the stub LLM in every run.
- Guards: every run asserted that the requested embedder and reranker actually loaded, checked a
  relevant-versus-irrelevant sanity pair, and reproduced the platform's own `fused+ce` ranking on 31 of 31
  queries. Nothing was tuned; every configuration that ran is reported.
- Check: every table row was recomputed from the per-query ranks in the result JSON, and `shipped5` with the
  stub embedder reproduced the figures of [25](25-corpus-branch-out-and-pubmed-id-repair.md) (4/15, 10/15,
  10/15, 12/16 on 67,713 papers).

> Note on the stored results (2026-11-26): the files in `phase0/eval/results/` (named with 67713, 38647 and
> 22747) were produced before two later changes: the extension of the grounding check's accepted categories to
> all 34 categories, and the final-sort change above. Their `full` and `shipped5` stages therefore describe the
> old sort, and their domain-question counts rest on the 19-category accept-lists of that date. They are kept
> as the record of this measurement and were not re-run.

## Results

### Corpus of 67,713 papers

| Configuration | Stage | ex@1 | ex@5 | con@1 | con@5 | cat@1 | cat@5 |
|---|---|---|---|---|---|---|---|
| stub embedder | dense | 8/15 | 10/15 | 9/15 | 14/15 | 9/16 | 16/16 |
| | fused | 9/15 | 10/15 | 10/15 | 14/15 | 11/16 | 16/16 |
| | full | 4/15 | 6/15 | 11/15 | 15/15 | 11/16 | 15/16 |
| | shipped5 | 4/15 | 10/15 | 10/15 | 15/15 | 12/16 | 16/16 |
| bge-small | dense | 7/15 | 10/15 | 14/15 | 15/15 | 14/16 | 16/16 |
| | fused | 10/15 | 10/15 | 14/15 | 15/15 | 11/16 | 16/16 |
| | full | 5/15 | 6/15 | 11/15 | 15/15 | 12/16 | 15/16 |
| | shipped5 | 5/15 | 10/15 | 10/15 | 15/15 | 11/16 | 16/16 |

### Rerankers at the `fused` stage, corpus of 67,713 papers

| Embedder | Reranker | ex@1 | con@1 | cat@1 | Latency per query (mean / max) |
|---|---|---|---|---|---|
| bge-small | none | 10/15 | 14/15 | 11/16 | |
| bge-small | MiniLM-L6 | 7/15 | 10/15 | 14/16 | 0.68 s / 1.02 s |
| bge-small | bge-reranker-base | 6/15 | 7/15 | 13/16 | 4.6 s / 6.6 s |
| bge-small | bge-reranker-v2-m3 (default) | 5/15 | 9/15 | 13/16 | 16.1 s / 23.8 s |
| stub | none | 9/15 | 10/15 | 11/16 | |
| stub | MiniLM-L6 | 7/15 | 9/15 | 15/16 | 0.74 s / 1.64 s |
| stub | bge-reranker-base | 7/15 | 9/15 | 12/16 | 4.4 s / 8.4 s |

Under bge-small no reranker moved a single probe query up at the `fused` stage. Query by query
(`eval/run_retrieval_matrix.py --diff <file>:fused <file>:fused+ce` on the three
`retrieval-matrix-67713-bgesmall-*.json` files, re-run 2026-11-26):

| Reranker | exact: better / worse | CONCEPT: better / worse | domain category: better / worse |
|---|---|---|---|
| MiniLM-L6 | 0 / 3 | 0 / 4 | 3 / 0 |
| bge-reranker-base | 0 / 4 | 0 / 7 | 3 / 1 |
| bge-reranker-v2-m3 | 0 / 5 | 0 / 5 | 3 / 1 |

Reranking on title and abstract (`fused+ce-ta`) was not better: exact@1 6/15 with either small reranker, and
one or two landmarks left the top 10 in every run. The v2-m3 file holds only the `dense`, `fused` and
`fused+ce` stages, so its effect after RCS was not measured.

### Corpus size under the real embedder (bge-small, no reranker)

| Corpus | dense con@1 | dense cat@1 | fused ex@1 | fused con@1 | fused cat@1 | shipped5 con@1 | shipped5 cat@1 |
|---|---|---|---|---|---|---|---|
| 22,747 | 14/15 | 14/16 | 10/15 | 10/15 | 14/16 | 11/15 | 13/16 |
| 38,647 | 14/15 | 14/16 | 10/15 | 11/15 | 13/16 | 11/15 | 13/16 |
| 67,713 | 14/15 | 14/16 | 10/15 | 14/15 | 11/16 | 10/15 | 11/16 |

The dense arm is flat across a threefold growth. At `fused`, CONCEPT rises with size while category hit falls.
At `shipped5` the one- and two-query drop recorded in [25](25-corpus-branch-out-and-pubmed-id-repair.md)
reappears, because that stage was governed by BM25 and the stub RCS, not by the embedder.

### What reached the shipped pipeline (67,713 papers)

- Embedder: at `fused`, bge-small moves five CONCEPT queries to rank 1. At `full`, the CONCEPT rank of all 15
  queries is the same under the stub and under bge-small; none of the five gains survives.
- RCS itself: from `fused` to `full` under bge-small, exact@1 goes from 10/15 to 5/15 (the AlphaFold, Fourier
  neural operator, SINDy and GPQA landmarks go from rank 1 to ranks 8 to 10) and CONCEPT@1 from 14/15 to 11/15.
- Reranker: MiniLM's category gain mostly survives (`shipped5` cat@1 from 11 to 14 on 67,713 papers, 13 to 15
  on 38,647, 13 to 14 on 22,747) and its probe damage mostly does not. With bge-reranker-base the damage does
  survive (`shipped5` exact@1 from 5 to 4, CONCEPT@1 from 10 to 8), because it changes which candidates reach
  RCS.

### Other measurements

- Hard paraphrase probes: the exact landmark is outside the top 10 for all five in every configuration, real
  models included (one exception at rank 6 to 10 on the smallest corpus). A same-category paper does reach
  rank 1 (hard CONCEPT@1 5/5 at `dense` under bge-small).
- The bge query instruction ("Represent this sentence for searching relevant passages: ") helps the keyword
  probes at `dense` by one or two queries and costs the natural-language ones one or two. There is no case for
  adding it; the platform applies none.
- Title chunks: 68% of the fused candidates under bge-small are title chunks (71% under the stub), and the
  platform reranks the chunk text. Scoring title and abstract instead did not help (above), so this is not
  what limits the cross-encoder here.
- Shipped exact hit@5 depended on k_final: the reported 10/15 held at k_final = 5; at k_final = 10 the same
  pipeline gave 6/15, because four landmarks sat at ranks 8 to 10 of 10 but 4 to 5 of 5.

## Cost (4 CPU cores, no GPU)

| Item | Measured |
|---|---|
| Embedding the 67,713-paper corpus (190,818 chunks; 190,478 embedded in this run, 340 from the vector cache) with bge-small | 90 min, 35 chunks/s, peak memory 2.8 GB |
| Re-indexing a smaller corpus from cached vectors | 31 to 87 s |
| Stub embedder, same corpus | 15 s |
| Reranker, 30 candidates per query | MiniLM 0.7 s; bge-reranker-base 4.6 s; v2-m3 16 s |
| Peak memory with a reranker loaded | 2.8 GB (MiniLM); 4.0 GB (base); 4.9 GB (v2-m3) |

## Licenses (read from the model cards on 2026-11-22)

| Model | License | Training-data note |
|---|---|---|
| `BAAI/bge-small-en-v1.5` | MIT | the card does not list datasets |
| `BAAI/bge-reranker-base` | MIT | "multilingual pair data", not listed |
| `BAAI/bge-reranker-v2-m3` | Apache-2.0 | training mix not listed on its card |
| `cross-encoder/ms-marco-MiniLM-L6-v2` | Apache-2.0 | trained on MS MARCO, whose dataset terms are non-commercial |

Warning: the MS MARCO terms need to be resolved before the MiniLM reranker is used in a commercial product.
They were not assessed here.

## Conclusions drawn on 2026-11-22

1. Fix or replace the RCS stage and the final sort first. With the stub LLM, relevance is lexical overlap,
   and it overrode whatever the embedder and reranker produced. Until relevance comes from something better,
   upstream model quality is mostly discarded. Whether a real LLM's RCS keeps the embedder's gains was not
   measured. (Acted on: see the note under "Background and result".)
2. Real embeddings are worth having for semantic queries, at a one-off cost of about 90 CPU-minutes for this
   corpus. The benefit was visible only before RCS.
3. Do not enable the default reranker on CPU. `bge-reranker-v2-m3` costs 16 s per query and was worse than no
   reranker on both probe metrics. `bge-reranker-base` is also worse and costs 4.6 s.
4. MiniLM-L6 is the only reranker with a case: 0.7 s per query and a category-hit gain that survives to the
   shipped pipeline, against lower probe top-1 at `fused` on the largest corpus and the license question above.
5. Corpus size is not what hurts the dense arm. The top-1 drop recorded in
   [25](25-corpus-branch-out-and-pubmed-id-repair.md) belongs to the lexical parts of the pipeline. That
   removes the retrieval argument against the larger corpus but gives no retrieval argument for growing it
   further.
6. Do not change `_apply_reranker` to score title and abstract on this evidence.

## Limits

- 15 and 16 queries; most differences are one to four queries, and none was tested for significance.
- The exact probes are title-like strings, and the exact metric counts a close on-topic neighbor as a miss.
  Part of "the reranker lowers exact@1" is the metric: for the SINDy probe every reranker put LES-SINDy first;
  for the AlphaFold probe one put an RNA contact-map paper first, which is plainly worse.
- Category hits rely on category labels that [25](25-corpus-branch-out-and-pubmed-id-repair.md) records as
  unreliable for the arXiv additions.
- One embedder. Not measured: a second or larger embedder, a GPU, a real-LLM RCS, rerankers over a deeper
  candidate pool than 30, larger or independently labeled query sets.

## Platform observations at the time

- `knowledge/reranker.py` and `knowledge/retrieval.py` (`_apply_reranker`) fell back silently when a reranker
  could not load or raised. Superseded (2026-11-26): `build_reranker` now returns a pass-through reranker
  carrying `load_error`; the effective configuration line shows the fallback (`rerank=cross-encoder->none`),
  `/health` reports `rerank_error` (the exception type), and the full reason is printed once to stderr. A
  reranker that fails during a query is reported on the answer (`reranker_failed`, `degraded`).
- The docstrings in `reranker.py` and `config.py` called the cross-encoder the main retrieval improvement.
  They now cite this measurement instead.
- The default `AISCI_RERANK_MODEL=BAAI/bge-reranker-v2-m3` is impractical on CPU; it is still the default
  model name, and the reranker itself is off by default (`AISCI_RERANK=none`).
- `models/embeddings.py` called a sentence-transformers method that newer versions report as renamed (a
  warning only).

## Reproduce

The first model download needs network access to `huggingface.co` and `us.aws.cdn.hf.co`.

```bash
python3 -m pip install torch "sentence-transformers>=3.0"
cd phase0
AISCI_EMBED=sentence AISCI_EMBED_MODEL=BAAI/bge-small-en-v1.5 \
AISCI_RERANK=cross-encoder AISCI_RERANK_MODEL=cross-encoder/ms-marco-MiniLM-L6-v2 \
AISCI_DATA_DIR=/tmp/aisci-matrix PYTHONPATH=. \
python3 eval/run_retrieval_matrix.py --out /tmp/matrix.json
# compare two runs or stages query by query (runs nothing):
python3 eval/run_retrieval_matrix.py --diff A.json:fused B.json:fused+ce
```

Raw results: `phase0/eval/results/retrieval-matrix-<corpus>-<embedder>-<reranker>.json`. The `bge-small / none`
rows are the reranker-free stages inside the `bgesmall-*` files; there is no separate `bgesmall-none` file.
The 22,747- and 38,647-paper corpora used for the size comparison were earlier states of the corpus and are
not included in this repository; the stored result files are the record of those runs. A re-run today
measures the current sort and the 67,708-paper corpus, so it will not reproduce the stored `full` and
`shipped5` stages.
