# Changelog

Dates are commit dates. The recorded history begins on 2026-06-27 with the design documents and a first
working version already in place. Corpus sizes are as of each entry's date; the corpus now has 70,841
records.

## 2026-12-13

### Collect the post-quantum cryptography corpus

- The category added yesterday held only its 13 curated landmarks. A collection over the 79
  queries of categories 21 and 35, against arXiv and OpenAlex, brings the corpus to 70,841 papers
  in 8 shards: category 35 holds 2,051 and category 21 holds 2,881, up from 13 and 1,555.
- Measured on the result, the coverage probe answers all four post-quantum questions, where one was
  refused before for want of a relevant passage; its mean top relevance over 18 questions is 7.39,
  up from 6.86. The grounding check passes with mean top-1 relevance 8.50, up from 8.25, against a
  title-only floor of 7.9, and the configuration matrix passes 34 of 34.
- The run was partial. Semantic Scholar refused every query from its keyless pool, and OpenAlex had
  30 of 79 queries left when the deadline stopped the run, so a later run will still add to both
  categories.

## 2026-12-12

### A cryptography and post-quantum research track

- `cryptography` is a fourth domain, with a built-in pool of Learning-With-Errors attack
  configurations, so `campaign`, `research`, `federated`, `/domains` and the Knowledge screen cover
  it under the same gates as every other domain. `AISCI_SIM=lwe` no longer raises from the domain
  registry or from `discover`: the configured oracle is placed in the slot that owns its problem
  class, and with a cryptanalysis oracle no `chemistry` domain is registered.
- `aiscience boundary` maps the crack/safe frontier that `BoundaryMapper` computes, which until now
  was reachable only from Python. The pool is an `--n` x `--h` sweep or an explicit `--pool`, and
  `--attack` chooses the placeholder formula or the brute-force sparse-secret search; the run says
  which one produced the frontier.
- `--margin` reports how far a measured frontier sits from a standardised parameter set, in lattice
  dimension and in the expected Hamming weight of the secret. Both, because the attacks in this
  literature need a sparse secret and the standardised secrets are dense: closing the dimension gap
  alone would bring neither ML-KEM nor ML-DSA into reach. Reference parameters are read off
  FIPS 203 Table 2 and FIPS 204 Table 1, with the expected weight computed from eta by the formula
  that fits each scheme -- centred binomial for ML-KEM, uniform on [-eta, eta] for ML-DSA, which is
  the denser of the two. No output converts to bits of security.
- The margin's envelope is the false-discovery-confirmed one (`BoundaryMap.crackable()`), never the
  configurations whose posterior mean clears the threshold. A run that confirms nothing now reports
  no envelope and no gap factors instead of an envelope built from unconfirmed means.
- `AISCI_GENERATE=mutate` on a cryptanalysis oracle proposes valid configurations instead of string
  edits the parser rejects. The LWE oracle declares `kind="cryptanalysis"` and no longer prints as
  an unknown oracle kind.
- Corpus category `35_post-quantum-cryptography` for cryptography proper, with 26 built-in queries,
  a 44-item branch-query file and 13 curated landmark papers; category 21 keeps machine learning for
  software and AI-system security, and its scope line says so. The corpus is 67,717 papers in 35
  categories. The networked collection that fills the category has not been run, so the field is
  thin: `eval/run_coverage_probe.py` scores its four questions at 4.3, 7.1, 3.8 and one below the
  relevance floor.
- The design, limits and dual-use position are in `architecture/27`; the researcher-facing path is
  `discoveries/pqc-research/RESEARCH-GUIDE.md`.

## 2026-11-30

### Web interface

- On a corpus without abstracts (the public copy), `/health` reports `corpus.titles_only`, the demo
  notice says what that means on Ask and Hypothesize, a quoted answer is shown as a list of titles, and
  `/hypothesize` says why it returned nothing (`empty_reason`) instead of advising a rephrase.
- A category or year filter in Library widens the candidate pool until it finds k papers in the filter
  (`filter_exhausted` when it cannot), so a broad query in a small category no longer returns nothing.
- Extractive hypotheses quote their finding as written, without a leading 'Abstract' or 'Background:'
  label; promoted rows carry `run_round`, the round of this run counted from 1.
- Long unbroken text, long chips and the ledger's hidden header no longer widen the page; at phone width
  the header stays compact during the index build.
- Focus stays on a control after Ask, Generate, Stop waiting, Dismiss and a recorded review; fields that
  hold only spaces or exceed 4,000 characters are reported before anything is sent.
- Plainer wording throughout (demo mode, trust panel, errors, research form, Knowledge, About); a run the
  safety screen stopped is shown as 'blocked'; screen names in the address ignore case.

## 2026-11-25 to 2026-11-26

### Statistics

- Research-program p-values use a one-sided Welch-t test (Student-t tail with Welch-Satterthwaite degrees
  of freedom) instead of a normal tail. The normal tail gave null p-values below uniform at 2 to 4
  replicates (`discovery/designer.py`).
- Each hypothesis draws its seeds from its own block, so held-out replication runs on seeds disjoint from
  screening; the oracle and the seeds are bound into the pre-registration hash.
- The discovery loop's gate uses the replicate standard error and refuses leaders with fewer than 2
  measurements; the GP estimates its noise from replicate scatter.
- The winner's band is a split-conformal band over held-out replicate residuals of the other candidates
  (`discovery/conformal.py`); it is a measurement-repeatability scale, not a coverage guarantee for the
  selected winner.
- Benjamini-Hochberg inputs are validated; the federated ledger is saved atomically, validated on load and
  refused under a changed `AISCI_FED_SECRET`.
- New null checks: `tests/test_null_calibration.py` and the all-null arm of `eval/benchmark_program.py`
  (`--null-only`, run in CI).

### API and web interface

- Optional shared bearer token `AISCI_API_TOKEN`; `GET /livez` for liveness, with `/health` answering 503
  until the index is built.
- Job records persist in `<data dir>/jobs.jsonl`; jobs report progress and can be cancelled
  (`POST /jobs/{id}/cancel`). Human reviews of promoted claims (`POST /ledger/{id}/review`,
  `GET /reviews`, and the CLI `review` command). `GET /log` shows recent run-log activity.
- Routes split into `aiscience/routes/`. The UI is split into native ES modules (`web/app.js`,
  `web/js/*.js`), gains an About screen, and vendors the lottie-web light build for its animations.

### Configuration and retrieval

- `.env` loading (`AISCI_ENV_FILE`, else `./.env`) and an `ollama` preset for `AISCI_LLM` and
  `AISCI_EMBED`. Every value is validated at start-up, and `AISCI_VERIFY=llm` with the stub LLM is
  rejected.
- The final retrieval sort keeps the selection order; `AISCI_FINAL_SORT=blend` is an opt-in alternative.

### Corpus and collector

- `AI4SCI_REFETCH_ABSTRACTS=empty|all` re-fetches abstracts by stored identifier with a title check.
- The PubMed repair is evidence-based and replaces abstracts that came with a wrong id; Crossref
  enrichment no longer assigns DOIs by title search; every collector setting is validated before any
  request.
- Records that held another paper's identifier or abstract were repaired, and records sharing an arXiv id
  were merged, leaving 67,708 records.
- `tools/export_public_corpus.py` writes a public copy with abstracts blanked.

### CI

CI checks the exact skip count, runs the UI module syntax check with node, checks that the installed
wheel ships the web UI, and runs the research-program null arm and the attribution demo.

## 2026-11-22

Real embedders and cross-encoder rerankers measured stage by stage on corpora of 22,747, 38,647 and
67,713 records (`architecture/26`), using `eval/run_retrieval_matrix.py` (added 2026-11-21).

## 2026-11-10 to 2026-11-21

- Eight new fields (34 categories) from extra query files; collector contact address made optional.
- PubMed parser fix: it had stored the DOI or PMID of a cited paper, and it now falls back to
  ELocationID for a DOI. The corpus ids were repaired in two passes (`AI4SCI_REPAIR_PUBMED`).
- OpenAlex results gated by topic, and off-topic records pruned (`AI4SCI_PRUNE_OFFTOPIC`).
- Corpus split into shards of 10,000 records; deeper-collection settings (`AI4SCI_ARXIV_PAGES`,
  `AI4SCI_PUBMED_RETMAX`, `AI4SCI_BIORXIV_DAYS`, `AI4SCI_BIORXIV_PAGES`); bioRxiv and medRxiv records
  filed under at most two categories (`AI4SCI_REFILE_RXIV`).
- Corpus at 67,713 records by 2026-11-21 (`architecture/25`).

## 2026-10-24

Web interface (ask, hypothesize, research, library and knowledge screens) and its API (corpus search and
statistics, domains, research jobs, ledger, knowledge graph). The collector gained seven areas and PubMed,
bioRxiv/medRxiv and Semantic Scholar sources; the corpus grew from 4,839 to 22,747 records in 26 areas
(`architecture/24`).

## 2026-10-23

Research program (`platform/program.py`, `architecture/23`): a hypothesis ledger with stream-level
Benjamini-Hochberg control, an experiment designer, a parallel comparison executor, domain claim
generators and a budgeted orchestrator that promotes a claim only after held-out replication. The ledger
separates unsupported (not significant) from refuted (failed replication). Added
`eval/benchmark_program.py` and the CLI `research` command.

## 2026-08-26

Performance work across the layers (`architecture/22`): faster keyless retrieval (BM25, dense and relevance
scoring), GP replicate-row aggregation, one factorization per GP fit and batched GP prediction; a
query-by-committee ensemble surrogate (`AISCI_SURROGATE=ensemble`); a diversity gate for hypothesis
generation; Elo ranking with asymmetric K, rating deviation and debiasing.

## 2026-07-05 to 2026-07-25

- LWE cryptanalysis oracle (`AISCI_SIM=lwe`) with a toy-scale baseline attack, a level-set boundary mapper
  with FDR-controlled verdicts, a lattice-estimator difficulty proxy with conformal calibration and a GP
  boundary surrogate (write-up in `discoveries/`).
- Pre-registration hashes use a canonical candidate order; the persisted federated frontier no longer
  names private contributors; a misspelled value of `AISCI_SIM`, `AISCI_VERIFY`, `AISCI_EMBED`,
  `AISCI_STORE`, `AISCI_SURROGATE` or `AISCI_GENERATE` now stops start-up instead of falling back to the
  default.

## 2026-07-01

Claim checking with real models, and deployment: a cross-encoder reranker option (`AISCI_RERANK`), an IDF
tie-break on the final top-k, an iterative claim-repair loop (`AISCI_REFINE_ROUNDS`), a reproducible LLM seed
(`AISCI_LLM_SEED`), Vina docking-box settings (`AISCI_VINA_CENTER`), the Dockerfile and compose stack,
the GitHub Actions workflow, and the robustness and configuration-matrix eval batteries.

## 2026-06-29 to 2026-06-30

- Batch-diversity acquisition (`AISCI_BATCH_DIVERSITY`) and Benjamini-Hochberg portfolio control of
  campaign promotion (the multiple-testing limit A2 in `architecture/11`).
- Federated core (`architecture/19`): cumulative cross-site FDR ledger, redaction policy for exported
  findings, differential-privacy accountant and secure-aggregation primitives, frontier coordinator,
  orchestrator and the CLI `federated` command; LORD++ online FDR mode.
- Student-t tail for the statistical gate.
- Split-conformal calibration (`discovery/conformal.py`, `architecture/20`) and pool-based active
  learning (`AISCI_SEED_SIZE`).
- CONCEPT metric in the retrieval probe; parallel indexing with real embedders (`architecture/21`).

## 2026-06-28

Cost-asymmetric oracles (`architecture/18`): a structured landscape for the stub simulator, a
shape-screening oracle and an AutoDock Vina adapter, with a gate on active-learning sample efficiency.

## 2026-06-27

First recorded state: design documents 00 to 16; the grounded research copilot (corpus retrieval, cited
answers, claim verification including an NLI checker); the discovery loop (a `Belief` with uncertainty and
the experiment scheduler over a stub simulator); the cross-domain platform (campaign, domain plugins,
knowledge graph, Elo ranking); and the paper collector with its corpus.
