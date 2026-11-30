# 22 — Per-layer performance and three borrowed features

Status: design document written 2026-08-26; last revised 2026-11-26. The performance changes are in `phase0/aiscience/knowledge/` (`bm25.py`, `store.py`, `retrieval.py`), `discovery/surrogate.py`, `discovery/boundary_gp.py` and `platform/knowledge_graph.py`; the borrowed features are `EloRanker.rank_detailed` in `platform/elo.py` (not used by any run), the hypothesis diversity gate in `reasoning/hypotheses.py` (real embedders only) and `EnsembleGPBelief` in `discovery/surrogate.py` (`AISCI_SURROGATE=ensemble`). The code is the source of truth.

This document records a pass over every platform layer for measurable performance and correctness problems,
and three techniques adapted from published AI-for-science systems (Sakana's AI Scientist v1 and v2, Google's
AI co-scientist, FutureHouse PaperQA2 and Kosmos, Coscientist and ChemCrow, DeepMind GNoME, the Stanford
Virtual Lab). Every finding was measured with a reproduction script before it was acted on. Performance
changes were required to leave outputs unchanged; new behavior was added only as an opt-in path.

## Performance changes (outputs unchanged)

| Layer | Change | Before | After |
|---|---|---|---|
| Knowledge | BM25 `sparse_search` vectorized (postings as numpy arrays, IDF precomputed) | 9.95 ms per natural-language query | 0.38 ms, bit-identical scores |
| Knowledge | `dense_search` top-k by a tie-safe `argpartition` instead of a full lexsort | 1.03 ms for the top-k step | 0.04 to 0.18 ms, identical top-k |
| Knowledge | RCS `_rcs_map` runs serially for the stub LLM (no thread pool) | full `_retrieve` 14 to 24 ms | about 2.3 ms |
| Discovery | GP `_fit` aggregates replicate rows into sufficient statistics | cost O(observations³) | O(distinct candidates³); flat in the replicate count |
| Discovery | GP alpha as a matrix-vector product off K⁻¹, with K⁻¹ from one inverse of the Cholesky factor | two LU factorizations per fit (no-scipy path) | one |
| Discovery | `predict_batch` over the whole acquisition pool | 12.3 ms for m = 120, n = 400 | 1.0 ms, exact |
| Discovery | the scheduler runs a cheap in-process oracle (stub, RDKit) serially | 3.4 ms for a 36-experiment round | 0.8 ms |
| Discovery | `BoundaryGP` precomputes K⁻¹, so predict no longer re-solves against the factor | about 1,920 µs per predict | one O(m²) matrix-vector product |
| Platform | knowledge-graph replace of a single-valued edge is O(1) through an edge-position index | O(F²) compounding run | O(F); about 278 times faster at F = 8,000, identical output |

The cause behind the GP rows: scipy is not a declared dependency, so the triangular `cho_solve` path that
the module documented never ran in a shipped or CI install, and the numpy fallback did full LU
factorizations. GP linear algebra was about 94% of a GP run. Instead of adding scipy, the cost was cut in
numpy: replicate aggregation shrinks the matrices, K⁻¹ is formed once per fit and reused for alpha and every
prediction (`_kinv_from_chol`, shared with `BoundaryGP`), and the pool scan is one batched product. Current
fit timings are in [21](21-accuracy-quality-bottleneck-pass.md).

## Correctness fix: numbers and units in the verifier

The verifier's number-and-unit pattern (`_NUM_UNIT` in `phase0/aiscience/models/verifier.py`) treated a
number followed by any word as a quantity with a unit. A restated count ("50 patients" against "48
patients", "12 layers", "3 datasets") then read as a same-unit contradiction and voided a claim that was
otherwise grounded. Only a generative `AISCI_LLM` hits this; the extractive stub quotes the passage verbatim.
The comparable unit is now limited to `%` and an allowlist of physical units, so genuine unit errors (50% and
5%, 50 mg and 5 mg, 900 nm and 450 nm, 10-fold and 2-fold) are still flagged.

## Statistical layer checks and later corrections

At the time the pass reported that simulation checks of the false-discovery and privacy code found no broken
gate. Later checks contradicted part of that:

- `DPAccountant.spend(nan)` set the spent budget to NaN, after which every later spend passed, and
  `release_mean` could return a non-finite value. `phase0/aiscience/federated/privacy.py` now rejects a
  non-finite or negative epsilon and a non-finite budget, and `tests/test_federated_privacy.py` covers both
  (`test_nan_spend_cannot_disable_the_accountant`, `test_accountant_budget_must_be_finite_and_non_negative`,
  `test_release_mean_does_not_burn_budget_on_invalid_or_unaffordable_query`). The DP and secure-sum
  primitives are not wired into any federated run.
- Fisher's method, used to combine corroborating p-values in the federated ledger, is anti-conservative when
  the same evidence is submitted twice. The frontier now combines only one submission per (claim, site), and
  `--dependence arbitrary` combines with Bonferroni instead (`tests/test_federated_ledger.py`,
  `test_fisher_is_anticonservative_on_duplicated_evidence` and
  `test_arbitrary_dependence_controls_duplicated_null_evidence`).
- Loading a ledger whose stored p-values are negative no longer yields promotions
  (`test_negative_stored_pvalue_is_not_promoted_via_load`).

Nothing in the repository reproduces the original simulation sweep, so it is not quoted here.

## Features adapted from published systems

**Enriched Elo tournament** (from the AI co-scientist). `rank()` keeps its contract; `rank_detailed()` adds
four opt-in mechanisms: an asymmetric K through a `(score, weight)` comparator, so that an experimental result
moves ratings more than a cheap comparison; a Glicko-style rating deviation reported as a second uncertainty
channel; position-bias correction (`swap_average`, which judges both orders and averages); and a
citation-integrity penalty that lowers the rating of a hypothesis whose citations failed `AISCI_VERIFY`.

> Superseded (2026-11-26): `rank_detailed` is not called by any run. The campaign rates its leaderboard with
> the order-free `EloRanker.rank_expected` over the belief's probability of superiority, for display only
> (`_rank` in `platform/campaign.py`), and `CampaignResult.elo_detailed` is always empty.

**Hypothesis diversity gate** (from the co-scientist's proximity graph and the AI Scientist's novelty check).
After exact-statement deduplication, `hypothesize` drops a hypothesis whose statement has cosine similarity
of at least 0.9 to a higher-scored one, so the answer contains distinct directions rather than paraphrases.
The gate runs only with a real embedder. Under the stub embedder it is skipped and only exact-statement
deduplication runs, because shared boilerplate pushes even distinct extractive hypotheses to about 0.96
cosine under the lexical stub (`reasoning/hypotheses.py`).

**Query-by-committee ensemble surrogate** (from GNoME). `AISCI_SURROGATE=ensemble` fits the same observations
with several GPs over different feature hashings and reports `std = sqrt(mean σ² + var μ)`: the members'
average posterior variance plus their disagreement. The disagreement term adds uncertainty where the members'
predictions differ, so UCB explores there and `confident_enough` is harder to satisfy while they disagree.
The ensemble std is not guaranteed to exceed a single GP's, and in practice it is often lower (the
`EnsembleGPBelief` docstring).

## Verification at the time

476 tests passed (1 skipped), the package byte-compiled, and the three keyless CI evaluations passed
(grounding 16/16 with adversarial 3/3, the robustness battery, and a 23-case configuration matrix that
included the ensemble path).

> Superseded (2026-11-26): this document also stated that the discovery benchmark (sections F, G and H of
> `eval/benchmark_phase1.py`) was unchanged by these edits. Later changes to the loop moved sections F and H;
> the current figures are in [18](18-phase1-cost-asymmetric-oracle.md).

Deferred at the time: batching the NLI verifier's `entails` calls (only matters with real models), the O(R)
per-test alpha-wealth computation in LORD++ (inherent to the algorithm), and scipy as an optional accelerator
(the base install stays numpy-only).
