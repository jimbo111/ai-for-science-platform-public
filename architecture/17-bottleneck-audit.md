# 17 — Bottleneck audit and hardening

Status: design document written 2026-06-29; last revised 2026-11-26. The fixes described here live in
`phase0/aiscience/knowledge/retrieval.py`, `knowledge/store.py`, `models/verifier.py`,
`discovery/surrogate.py`, `discovery/loop.py`, `discovery/oracles.py` and `reasoning/scheduler.py`; the
items marked deferred are still open unless noted. The code is the source of truth.

Before the next phase was built, the implementation and its test run were audited from four angles:
performance and scaling, correctness and robustness, test coverage, and the developer loop. Each finding
was checked against the code or a measurement before it was accepted; 16 findings were confirmed and
none refuted. A second, performance-focused round followed after Phase 1.3. Every fix was made with a
test that failed before it. Test counts and timings below are those of June 2026 (the suite then had
149 tests); the current suite is far larger.

## The test run itself

In June 2026 the suite passed cleanly (149 passed, 4 skipped, about 1.8 s), deterministically, and also
under `PYTHONHASHSEED=12345`. Earlier runs of 17–81 s and one run killed with exit code 144 came from
resource contention with other heavy processes on the same machine, not from slow or flaky tests. The 4
skips were tests that need the optional `rdkit` and `selfies` packages.

## First round: 11 resolved

### High: trust and performance

- **#2** A degraded verifier could ground an uncited fabrication. `LLMVerifier.entails` fell back to
  token overlap when the judge failed. The uncited-rescue path trusted a meaning-aware verifier by its
  name, so a failing judge could ground an uncited fabrication on lexical overlap, reopening the hole
  that [16](16-real-models-and-trust-layer.md) had closed. Fix: `LLMVerifier` fails closed; any judge
  failure scores 0.0, below the threshold, so nothing is grounded. Today the failure is also counted,
  and the claim is reported as not checked rather than unsupported.
- **#3** The relevance floor was bypassed when RCS failed completely. When every relevance call fails,
  the top relevance is unknown, so the floor cannot screen out an off-topic query, yet an answer was
  presented without comment. Fix: the answer carries `relevance_unverified`, shown in the CLI and the
  `ask` log. The answer is still produced, as the tested contract requires.
- **#1** RCS wasted about 40% of its model calls. It summarized all ~30 candidates, but only `k_final`
  survive per-paper deduplication and a summary is read only for a final hit. Fix: two phases, scoring
  all candidates, deduplicating, then summarizing only the survivors. About 40% fewer real-LLM calls,
  same results.

### Medium

- **#7** Per-call retriever diagnostics were shared instance state, which races under concurrent
  `ask()` calls. Fix: `_retrieve` returns its diagnostics with the hits (today a `RetrievalDiag`), and the
  verdict is computed from locals onto the `Answer`.
- **#5** The in-memory store re-embedded the whole corpus on every construction (CLI, evals, restarts;
  about 123 s with real nomic embeddings on the corpus of the time). Fix: a fingerprint-keyed cache of
  the dense matrix under the data directory, keyed by an embedder signature that includes a canary
  embedding. The keyless eval re-ran 2.8 times faster warm. The BM25 index has since gained the same
  kind of cache.
- **#6** GP UCB called `predict()` twice per (objective, candidate), doubling the O(m²) solves. Fix: one
  `Estimate` reused for mean and standard deviation. Ranking a whole pool now goes through
  `predict_batch` (`DiscoveryLoop._ucb_map`).
- **#8, #9, #15** Coverage gaps. The grounding gate's invariants and adversarial cases now run in pytest
  (`tests/test_grounding_gate.py`), not only in the standalone script; the production configuration
  (`LLMVerifier` with `attribute=True`) is exercised end to end without keys; `NLIVerifier` and the `nli`
  branch of `build_verifier` are covered through an injected fake cross-encoder.

### Low

- **#12** Hypothesis novelty re-embedded each statement. Fix: `store.max_similarity_batch` (one embedding
  call and one matrix product), implemented by both the in-memory and the Qdrant store and called through
  a `getattr` fallback.

## First round: 5 deferred

- **#4** Attribution verifier calls are serial, and the NLI cross-encoder scores one pair at a time.
  This would matter for NLI, the intended checker, but per-answer cost was acceptable at MVP scale. Still
  open. The ready fix: add `entails_batch(claim, passages)` to the `Verifier` protocol (a loop by default;
  one `CrossEncoder.predict` over all pairs for `NLIVerifier`), and score the remaining passages in
  parallel for `LLMVerifier` as RCS already does.
- **#13** BM25 has no stopword or max-df pruning, so common query terms cost O(Σ df). Deferred because
  pruning query terms can change retrieval results and the relevance eval is tuned to current behavior;
  it should be changed with a before-and-after eval. Still open.
- **#14** The Pareto front is O(|tested|² · |objectives|). No change needed at the default
  `max_pool=256`; switch to a sorted skyline only if the pool limit is raised. Unchanged.
- **#10** The real-chemistry path (RDKit, SELFIES) was always skipped because the packages are optional.
  Resolved since: CI installs `".[dev,serve,store,chem,api]"`, so those tests run on every CI build.
- **#11** Each eval script re-embeds the corpus. Mitigated by #5 for the keyless path. For real
  embedders, a persistent Qdrant store avoids re-embedding: `AISCI_STORE=qdrant
  AISCI_QDRANT_URL=./qdrant_data` (a value without `://` or `host:port` is a local path).

---

## Second round: performance (2026-06-29, after Phase 1.3)

This round looked at performance and the newly added surrogate-screened generation. Six findings were
confirmed: four fixed, two deferred. All fixes preserve behavior and are covered by equivalence tests.
The GP fix cut the suite of the time from about 5.9 s to 2.1 s.

### Fixed

- **R1** `GPBelief.predict` was O(m³), not O(m²). It read the posterior variance with
  `np.linalg.solve(self._L, ks)`, a general LU solve on the already-triangular Cholesky factor, on the
  loop's hot path. Fix: compute K⁻¹ once per `_fit` and read the variance as ksᵀK⁻¹ks, an O(m²)
  matrix-vector product. `_kinv_from_chol` takes the numpy path in practice: it inverts L with
  `np.linalg.inv` and forms K⁻¹ = L⁻ᵀL⁻¹. It uses scipy's `cho_solve` only when scipy is importable, and
  scipy is neither a declared dependency nor installed in CI. The fit itself stays O(m³) (the Cholesky
  factorization); only prediction got cheaper. A test checks the variance against the GP definition
  computed directly (`tests/test_surrogate.py::test_gp_posterior_variance_matches_brute_force_definition`).
  The two GP-heavy tests ran 3 to 6 times faster. An earlier comment that called the solve O(m²) was
  corrected; #6 above had removed only the duplicate call.
- **R2** `ShapeScreenSimulator._score` redid the expensive 3D work about 15 times. The 3D part (conformer
  embedding, MMFF optimization, O3A alignment) depends only on `(smiles, k)`; only the additive noise
  depends on the evaluation seed, and the loop draws a new seed for every replicate and round. Fix:
  memoize by `(smiles, k)` and deduplicate concurrent computations of the same key, because the
  scheduler submits a candidate's replicates at the same time and a plain dictionary would still let
  each of them compute. Measured: 6 computations for 18 evaluations (17 with a plain dictionary). Without
  this fix the cost-asymmetric oracle of [18](18-phase1-cost-asymmetric-oracle.md) would have defeated
  its own purpose. Vina is not cached, because docking is stochastic.
- **R4** Variance solves were thrown away where only the mean was used. Three sort sites per round read
  only the GP mean but paid for the variance, and the tested-candidate filter did a full solve to read a
  count. Fix: `predict_mean` (mean only) and `count` (no solve) on both beliefs and in the `Belief`
  protocol, used at the mean-only sites.
- **R6** `screen_factor > 1` was not a no-op for an independent belief. `SimpleBelief.predict` returns a
  flat prior for unseen candidates, so over-generating and then screening was arbitrary, and the loop
  printed a false "surrogate-screened out" caveat. Fix: a `generalizes` flag (true for the GP beliefs,
  false for `SimpleBelief`); for a non-generalizing belief the loop sets the effective screen factor to 1
  and says in a caveat that `screen_factor` was ignored.

### Deferred

- **R3** Predict the wide net in one batch (one kernel matrix and one solve instead of P scalar
  predictions). Resolved since: `GPBelief.predict_batch` exists and the loop uses it for acquisition over
  the pool and for `confident_enough`.
- **R5** `ExperimentScheduler` builds a thread pool for every round. The in-process stub and surrogate
  runners are bound by the GIL, so the pool adds overhead without parallelism, but the threaded path is
  needed for real subprocess oracles. Partly done: the scheduler now runs inline when `parallel=False`,
  when `max_concurrent` is 1, or when a batch has at most one unique experiment; otherwise it still
  creates one pool per `run()` call.
