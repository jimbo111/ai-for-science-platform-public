# 21 — Accuracy, quality and bottleneck pass

Status: design document written 2026-06-30; last revised 2026-11-26. What it records exists in code: the CONCEPT metric in `phase0/eval/run_probes.py`, pool-based active learning (`AISCI_SEED_SIZE`) in `phase0/aiscience/discovery/loop.py` and the GP belief in `phase0/aiscience/discovery/surrogate.py`. The code is the source of truth.

This document records a review of retrieval accuracy, answer quality and discovery-loop cost, run on
2026-06-30 against the corpus of that date (4,839 papers) with the stub models and with real self-hosted
models served by a local Ollama (`nomic-embed-text` for embeddings, `qwen2.5:3b-instruct` as the LLM).
qwen2.5:3b-instruct is distributed under the Qwen Research License (non-commercial); choose a differently
licensed model for commercial use. Each finding was reproduced before anything was changed. Several results
contradicted what the project had assumed, and some changes were measured and then declined; both are recorded
here.

All retrieval numbers in this document were measured on the 4,839-paper corpus with abstracts present. They
are historical; later measurements are in [24](24-corpus-expansion-and-web-interface.md),
[25](25-corpus-branch-out-and-pubmed-id-repair.md) and [26](26-real-embedder-and-reranker-measured.md).

## Findings

**1. The retrieval probe could not see semantic recall.** The probe scored only exact-landmark hit@k: a hit
is the one labeled landmark paper. A semantic retriever that returns an equivalent but different paper is
scored a miss, so the metric favors lexical exact matches. Through the full pipeline, real nomic embeddings
gave the same exact-landmark figures as the stub embedder (all-query hit@5 between 67% and 73%) and a slightly
lower hit@1, because near-duplicates spread the top ranks. On a graded metric they did help: the grounding
check's category hit@1 rose from 81% to 88%. To make that visible, `run_probes` gained a CONCEPT metric (a hit
is any top-k paper that shares a category with the landmark). On the hard queries it gave CONCEPT@5 of 100%
against exact@5 of 20%: hard retrieval returned on-topic papers, and the exact metric penalized returning a
neighbour of the landmark.

**2. A weak LLM relevance score made reranking worse.** The RCS stage sorted purely on the LLM's relevance
score, so the small qwen2.5:3b judge became the primary sort key and demoted correct results. With real
models, exact hard@5 fell from 20% to 0% and overall from 67% to 53%. A reciprocal-rank blend of retrieval
order and relevance recovered most of it (hard 20%, overall 60%) but lowered the keyless stub default (hard
from 20% to 0%, all queries from 73% to 67%), and the exact metric could not decide between them. The blend
was reverted rather than ship a change that lowered the default. The conclusion at the time was that a
cross-encoder reranker was the real fix.

> Superseded (2026-11-26): three cross-encoders were measured on the 67,713-paper corpus and none improved
> probe top-1 ([26](26-real-embedder-and-reranker-measured.md)). The final sort now keys on the selection
> scores rather than the shown passage's score (selection relevance rounded to 0.1, then the selection rerank
> score, the IDF coverage of the query by title plus shown passage, then the fused score;
> `phase0/aiscience/knowledge/retrieval.py`), and a blend of fused score and relevance exists as an opt-in
> experiment, `AISCI_FINAL_SORT=blend` (default `relevance`).

**3. The GP belief gave no consistent sample-efficiency gain over the independent belief** on these
landscapes. An earlier claim that the GP needed about half the evaluations did not reproduce: its posterior
standard deviation barely varied across candidates (coefficient of variation about 0.03), so UCB behaved like
greedy selection, and on a landscape without feature structure the GP has nothing to generalize from. The gain
that did hold, independent of the belief, was pool-based active learning: until then the loop tested the
whole pool in round 0, so the surrogate's generalization was never used on the pool and an expensive oracle
was paid for every candidate up front.

**4. Hard-query retrieval was limited by the data.** 52 of the 4,839 papers had empty abstracts, and 6 of
the 10 probe landmarks (AlphaFold and Reflexion among them) were title-only, so a paraphrase could not reach
them. Fusion tuning (RRF weights and k sweeps), character-n-gram and IDF changes to the stub embedder, and
query expansion tuned on the probes each moved hard@5 by zero. Back-filling abstracts was the only change
left that could help.

> Superseded (2026-11-26): later collection passes filled most abstracts; in the full corpus, before abstracts
> were removed for publication, 67,086 of 67,708 records carried one. The public copy of the corpus holds
> bibliographic metadata only, and `AI4SCI_REFETCH_ABSTRACTS=all python3 -u collect_papers.py` rebuilds
> abstracts locally (needs network).

## Changes shipped

| Change | Area | Measured effect (2026-06-30) |
|---|---|---|
| GP `_fit` through a triangular `cho_solve` instead of a full LU on the Cholesky factor | performance | alpha solve 378 times faster at m = 1,200; discovery loop at pool size 400 from 19.8 s to 1.8 s. Posterior mean and variance unchanged. Superseded, see below. |
| Pool-based active learning (`seed_size` > 0: seed N candidates, then acquire the top-UCB untested ones) with a stopping guard that waits while an untested candidate is still optimistically promising | discovery | structured 60-candidate pool: about 48 oracle calls instead of 102 at regret 0.002. Opt-in; the default is unchanged. Re-measured below. |
| CONCEPT (category) metric in `run_probes` | evaluation | makes the exact-versus-semantic gap measurable (hard exact@5 20%, CONCEPT@5 100%) |
| SINDy probe label fix (the cite key is the arXiv id, not the DOI) | evaluation | removed a spurious miss: stub easy hit@5 from 90% to 100%, all queries from 67% to 73% |
| Parallel indexing with a real embedder (previously 196 serial requests) | performance | order-preserving; about 1.15 times faster on Ollama, which serializes requests, more on servers that batch |
| `_select_batch` from O(k²n) to O(kn) with a running maximum | performance | diversity selection from 408 ms to 48 ms at n = 400, k = 16; identical selection |

**GP fit, superseded (2026-11-26).** scipy is neither a declared dependency nor installed in CI, so the
`cho_solve` branch does not run in a standard install, and the figures in that row (378 times on the solve,
19.8 s to 1.8 s on the loop) describe an environment where scipy happened to be importable. Today
`GPBelief._fit` and `BoundaryGP` both call `_kinv_from_chol` (`discovery/surrogate.py`), which without scipy
inverts the Cholesky factor once with numpy and forms K⁻¹ from it; alpha and every prediction reuse that K⁻¹.
The numpy-only speed-ups that replaced this change (replicate aggregation, one K⁻¹ per fit, batched
prediction) are in [22](22-per-layer-performance-and-borrowed-features.md). Measured on 2026-11-26 without
scipy on 4 CPU cores, `HashFeaturizer(256)`, best of three fits: 12.7 ms with 400 distinct candidates, 119 ms
with 1,200, and 125 ms with 1,200 candidates observed three times each (the replicates are aggregated, so the
matrix stays 1,200 by 1,200).

**Pool-based active learning, re-measured (2026-11-26).** With the setup of
`tests/test_phase1_finish.py` (structured stub landscape, noise 0.02, 60 candidates,
`GPBelief(HashFeaturizer(64))`, 1 replicate, up to 8 rounds of 6, early stopping): the default screen-the-pool
run made 102 oracle calls and `seed_size=6` made 48; both ended at regret 0.0000. Pool-based acquisition is
used only when the belief generalizes to unseen candidates and `seed_size` is smaller than the pool
(`DiscoveryLoop.run` in `discovery/loop.py`); otherwise the run screens the whole pool and says so in a caveat.

## Declined after measurement

- The reciprocal-rank blend rerank (finding 2): it lowered the keyless default and its gain was not shown.
- A smaller `HashFeaturizer` dimension (256 to 64). The apparent gain was an artifact: the stub simulator's
  own landscape is built on a 64-dimensional hash, so a 64-dimensional GP matched the test bed's feature space.
- Fitting GP hyperparameters by marginal likelihood. It moved interval coverage from 100% to 90% but did not
  change regret, and the split-conformal layer ([20](20-phase1.4-conformal-calibration.md)) already calibrates
  coverage.

## Bottlenecks left open at the time

- A cross-encoder reranker to replace the LLM relevance sort. Measured later and not adopted; see
  [26](26-real-embedder-and-reranker-measured.md).
- Abstract back-fill for the 52 title-only papers (see the note under finding 4).
- On the keyless default, accuracy is capped by the stub models. Real models help the graded category metric,
  which the exact-landmark metric understates, so retrieval should be judged on the graded metrics.
