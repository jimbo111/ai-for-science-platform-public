# 24 — Corpus expansion and the web interface

Status: design document written 2026-10-24; last revised 2026-11-26. Both parts exist in code: the multi-source collector is `collect_papers.py` at the repository root, and the web interface is `phase0/aiscience/web/` served by `phase0/aiscience/api.py` with its routes in `phase0/aiscience/routes/`. The code is the source of truth.

Two gaps were closed together on 2026-10-24. The knowledge base was a 4,839-paper reading list about AI for
science (98% arXiv, no biomedical journals, half of it from before 2024), so literature grounding meant
little outside that meta-literature; and the only way to use the platform was the command line. This
document records the changes, the measurements and the gaps that remained. The corpus figures are those of
2026-10-24; later growth is in [25](25-corpus-branch-out-and-pubmed-id-repair.md).

## A. Corpus

### Sources and passes (`collect_papers.py`, keyless)

| Source | Pass | Why |
|---|---|---|
| arXiv | relevance (100 per query) and newest first (50 per query) | the previous run had no recency pass |
| OpenAlex | relevance and `from_publication_date:2025-01-01`, 50 per page | journals, citation counts, venues |
| Semantic Scholar | relevance and `year=2025-`; abstract back-fill by DOI, arXiv id or PMID through the batch endpoint | cross-publisher coverage; fills title-only records |
| PubMed E-utilities | relevance and the last 18 months, biomedical categories only (`BIOMED_CATS`) | biology and medicine publish where arXiv does not |
| bioRxiv and medRxiv | the last 45 days by date, matched to categories by keyword, kept only with an AI signal | the most recent life-science preprints; without the AI filter a half-term match pulled in a third of plain biology (measured: about 1 in 30 recent bioRxiv preprints mention machine learning) |

Deduplication keys are DOI, arXiv id, PMID (new in this pass) and normalized title. Seven areas were added
(categories 20 to 26): energy and batteries; cryptography and security ML (the field of the LWE estimator
oracle in `discovery/estimator_proxy.py`); immunology and infectious disease; robotics and embodied AI;
protein design and structural biology; epidemiology and public health; agriculture and ecology. That made 222
queries over 26 categories. The collector also writes `papers/categories.json` (id to title) for consumers
that see only ids.

### The run of 2026-10-24 (78 minutes, one machine)

| | Before | After |
|---|---|---|
| Papers | 4,839 | 22,747 |
| With abstract | 4,787 | 22,365 (382 title-only) |
| Published 2025 or later | 1,700 | 13,152 (8,504 from 2026) |
| Categories | 19 | 26 |
| Sources | arXiv 4,725, OpenAlex 68, curated 46 | arXiv 16,033, OpenAlex 3,255, PubMed 2,955, bioRxiv 255, medRxiv 203, curated 46 |
| Indexed chunks (stub) | 12,491 | 62,485 (index built in 5.3 s) |

Limits of that run:

- OpenAlex tripped its rate-limit breaker after about 50 of 222 queries and still answered 429 to a single
  request an hour later, so the later categories, including all seven new ones, had no OpenAlex pass.
- Semantic Scholar's keyless pool answered 429 to every search; only its batch back-fill endpoint responded
  (84 of 456 abstracts filled). An `x-api-key` would fix this, but keys are opt-in by policy.
- The corpus holds abstracts, not full text (`AISCI_FULLTEXT` is the opt-in for more depth).

### Effect on retrieval (stub models)

Measured with abstracts present, on 4,839 and 22,747 papers:

| Metric (n = 15 probes, 16 grounding questions) | 4,839 papers | 22,747 papers |
|---|---|---|
| `run_probes` exact-landmark hit@1 / hit@5 / MRR | 53% / 67% / 0.58 | 27% / 67% / 0.38 |
| `run_probes` CONCEPT hit@1 / hit@5 | 67% / 93% | 73% / 100% |
| `run_grounding_check` integrity; category hit@1 | 16/16; 81% | 16/16; 81%, category hit@5 100% |

The exact-landmark metric favors lexical matches and cannot see semantic recall
([21](21-accuracy-quality-bottleneck-pass.md)). With 4.7 times as many papers, the one labeled landmark had
4.7 times as many lexical competitors under the hashed stub embedder, so that metric fell; the CONCEPT
metric rose, and the integrity gate (the hard CI gate) was unchanged.

> Superseded (2026-11-26): the conclusion drawn here, that a cross-encoder reranker and real embeddings
> were the changes expected to help the exact metric most, was tested in
> [26](26-real-embedder-and-reranker-measured.md): the embedder part held before the relevance stage only, and
> the reranker part did not. After the final retrieval sort was changed to key on each paper's selection
> scores (see [26](26-real-embedder-and-reranker-measured.md)), `run_probes` on the
> 67,708-paper corpus with stub models (abstracts present, 2026-11-26) gives exact hit@1 10/15 (easy 10/10,
> hard 0/5) and CONCEPT hit@1 12/15, hit@5 15/15.

## B. Web interface (`phase0/aiscience/web/`, served by `phase0/aiscience/api.py`)

Run from `phase0/` with the `api` extra installed:

```bash
pip install -e ".[api]"
uvicorn aiscience.api:app --port 8080      # then open http://localhost:8080
```

Design constraints, in order: self-hosting first, then making the trust signals part of the layout rather
than footnotes, then usability. Self-hosting here means plain HTML, CSS and JavaScript with no build step, no
CDN and no web fonts, so no request leaves the page's origin; corpus URLs become links only when they are
http or https.

> Superseded (2026-11-26), structure and third-party code: the first version was one `app.js` and one
> `api.py` and contained no third-party code. The UI is now ES modules (`web/app.js` loads `web/js/*.js` with
> `<script type="module">`, still no build step), and the routes are one module each under
> `aiscience/routes/`. The UI vendors the light build of lottie-web 5.13.0 (MIT,
> `web/vendor/LICENSE.lottie-web`) and seven animation files in `web/anim/`, all served from the same
> origin. The interactive API documentation pages (`/docs`, `/redoc`) are disabled because they load their
> assets from a CDN; `/openapi.json` is still served. The Content-Security-Policy is sent as a response
> header on every response, `/static/*` included (`default-src 'self'; img-src 'self' data:; base-uri 'none';
> form-action 'self'; frame-ancestors 'none'`), and `index.html` repeats the first four directives in a
> `<meta>` tag for when the page is opened some other way.

Screens (hash routes; state is kept across navigation):

- Ask: a grounded answer whose `[P#]` markers jump to the source row, and a trust panel that shows the
  grounding percentage, the verifier that actually ran, and warnings for `degraded`, `relevance_unverified`,
  `relevance_marginal` and unverified claims. When the verifier is the lexical stub the panel says so first,
  and it never claims that relevance was verified.
- Hypothesize: cards with score, novelty, feasibility and kind, supporting arXiv ids as links, and the
  rationale collapsed.
- Research: runs the research program ([23](23-multiagent-research-program.md)) as a background job and shows
  how many claims passed the statistical gate in silico, pending human review, followed by the counts in
  pipeline order, the promoted claims, the lessons and the caveats.
- Library: search over the indexed corpus, and corpus statistics (papers, abstracts, papers from 2025 on,
  categories, years, sources).
- Knowledge: the persisted hypothesis ledger with status filters (including `designed`, meaning
  pre-registered and not yet tested) and the knowledge graph's findings and refuted claims per domain.
- About: models, data and recent activity (added later).

### HTTP API

Routes as of 2026-11-26, from `api.py` and `aiscience/routes/`:

| Method and path | Purpose |
|---|---|
| `GET /` and `/static/*` | the web UI and its assets |
| `GET /livez` | liveness: answers without building anything, and reports build progress while the index is built |
| `GET /health` | readiness: 503 with `"status": "indexing"` until the index is built, then the configuration, corpus counts, privacy flags and model-endpoint reachability |
| `POST /ask`, `POST /hypothesize` | a grounded answer; ranked hypotheses |
| `GET /corpus/stats`, `GET /corpus/search` | corpus statistics; search in fused retrieval order (reranked when a reranker is configured), with no LLM relevance scoring |
| `GET /domains` | the domain plugins, their objectives and oracles |
| `POST /research` | starts a research job: 202 with `job_id` |
| `GET /jobs`, `GET /jobs/{id}`, `POST /jobs/{id}/cancel` | job list, one job, cancel a queued or running job (202) |
| `GET /ledger`, `GET /kg` | the hypothesis ledger; the knowledge graph |
| `POST /ledger/{id}/review` (201), `GET /reviews` | record a human approval or rejection of a promoted claim; list reviews |
| `GET /log` | recent run-log events without payloads |

A finished research job's result separates this run from the ledger: `promoted`, `tested`, `rounds_run` and
`evaluations` describe this run, while `ledger.counts` is the cumulative state of the persisted ledger,
including earlier runs on the same data directory (`routes/_payload_runs.py`). Jobs run one at a time in
submission order on a worker thread in the server process, and their records (not their results) are
appended to `<data_dir>/jobs.jsonl`, so a restarted server lists them (`aiscience/jobs.py`).

With `AISCI_API_TOKEN` set, every route except `/`, `/static/*` and `/livez` answers 401 unless the request
sends `Authorization: Bearer <token>`. Unset, the API is open and a warning is logged at start-up; keep it on
localhost then.

Tests, counted with `pytest --collect-only` on 2026-11-26: 210 in `tests/test_api_*.py` (72 of them in
`tests/test_api_ui.py`) and 439 in `tests/test_web_*.py`. Some web tests need Node and Playwright and skip
without them.

## C. Open items at the time

1. Re-run the OpenAlex pass for categories 08 to 26 once the quota resets. Still owed, and since widened to
   categories 01 to 26 and the extra query files; see [25](25-corpus-branch-out-and-pubmed-id-repair.md)
   sections G and I.
2. Re-measure the exact-landmark regression with real embeddings and a reranker. Done in
   [26](26-real-embedder-and-reranker-measured.md).
3. Jobs are process-local; a durable store is needed before the UI runs behind more than one worker.
4. Full-text ingestion at scale (Docling or GROBID) is not built. Free-text literature hypotheses are still
   marked `untestable` because nothing maps them to a domain claim
   ([23](23-multiagent-research-program.md) section 7).
