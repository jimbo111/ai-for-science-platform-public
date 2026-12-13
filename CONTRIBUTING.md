# Contributing

This guide is for anyone changing the code: where things are, how to run the tests and evals, the rules
the code is built to keep, and the commit conventions. The project introduction is [README.md](README.md),
deployment is [DEPLOY.md](DEPLOY.md), and the design documents are in [architecture/](architecture/README.md).
The code is the source of truth; when a document and the code disagree, the code wins and the document
needs fixing.

## What the project is

A self-hosted research platform that does three things. It answers questions from a local paper corpus,
citing its sources, and checks each cited claim against the passage it cites. It proposes hypotheses grounded
in that corpus. It runs in-silico screening loops (simulators plus surrogate models) whose results must
pass statistical gates before they are reported as findings. By default it runs offline and without an API
key ("keyless"), using stub models. Real models are self-hosted and switched on through environment
variables; no external API is required.

## Repository map

- `phase0/` holds the `aiscience` package (version 0.0.1, Python >= 3.11), its tests in `phase0/tests/`
  and its evals in `phase0/eval/`. Inside `phase0/aiscience/`:
  - `knowledge/`: corpus loading (`ingest.py`), chunking, BM25 and dense retrieval, the optional
    cross-encoder reranker, citation handling.
  - `models/`: the LLM gateway, embedders and claim verifiers (stub, LLM judge, NLI).
  - `reasoning/`: `Belief` (estimates with uncertainty), the parallel, content-addressed
    `ExperimentScheduler`, hypothesis generation and the hypothesis ledger.
  - `discovery/`: the in-silico screening loop (`loop.py`), simulators and oracles (stub, RDKit, shape
    screening, AutoDock Vina, LWE), GP surrogates (`surrogate.py`), the statistical gate
    (`governance.py`), conformal bands (`conformal.py`) and the experiment designer (`designer.py`).
  - `platform/`: the cross-domain campaign, domain plugins, knowledge graph, Elo ranking and the research
    program (`program.py`). `domains.py` registers four domains (chemistry, optimization, biology,
    cryptography); `_SIM_DOMAIN_HOME` decides which slot the `AISCI_SIM` oracle takes.
  - `federated/`: the multi-site FDR ledger, frontier and campaign. `privacy.py` holds differential-privacy
    and secure-sum primitives that only the tests and one section of `eval/benchmark_phase3.py` use; the
    federated record path does not call them and sends exact p-values and scores.
  - `governance/provenance.py`: the audit log.
  - `api.py` and `routes/`: the HTTP API, with routes grouped by screen. `jobs.py` runs background jobs,
    `reviews.py` stores human reviews, `web/` is the browser UI, `cli.py` is the command line and
    `config.py` reads and validates the `AISCI_*` settings (all but three; see Configuration).
- `collect_papers.py` (repository root): the corpus collector, configured with `AI4SCI_*` variables.
- `tools/export_public_corpus.py`: writes the public copy of the corpus with abstracts blanked.
- `papers/`: the corpus shards, category reading lists, author collections, extra query files and
  [papers/DATA-NOTICE.md](papers/DATA-NOTICE.md) (source credits and how to rebuild abstracts).
- `architecture/`: design documents 00 to 27. Each starts with a status line saying what exists in code. Read
  `11-open-problems-and-limits.md` before changing how results are described; it defines the limits A1
  (in-silico results are not reality), A2 (parallel search inflates false discoveries) and B1 (calibrated
  uncertainty and information-gain selection are defined only when candidates are points in a fixed parametric
  space, not for open-ended mechanism proposals). Code cites these files by number, so do not rename them.
- `discoveries/`: the cryptography and post-quantum track. `pqc-research/RESEARCH-GUIDE.md` is the
  researcher-facing path (what to ask, what to measure, what not to claim), `pqc-research/SETUP.md`
  the reproduction runbook, and `pqc-ml-lattice-cryptanalysis.md` a worked study. The design is
  `architecture/27`.
- `Dockerfile` (repository root), `phase0/docker-compose.yml` and `DEPLOY.md`: the container build and the
  self-hosted stack.
- `.github/workflows/ci.yml`: the CI gate.
- `docs/figures/`: figures used by the README.
- `LICENSE` (Apache License 2.0), `CHANGELOG.md`.

## Setup

Install the package with the extras the test suite uses, from `phase0/`:

```bash
cd phase0
pip install -e ".[dev,serve,store,chem,api]"
```

The extras are `dev` (pytest), `serve` (httpx, for any HTTP model endpoint), `store` (qdrant-client),
`chem` (rdkit, selfies), `api` (fastapi, uvicorn, pydantic), `embed` (sentence-transformers) and
`fulltext` (pypdf). The core needs only numpy. The browser tests also need node and the Playwright node
package; without them those tests skip.

## Running it

Every command runs from `phase0/` with `PYTHONPATH=.` (or use the installed `aiscience` entry point):

```bash
PYTHONPATH=. python3 -m aiscience.cli info                  # active models and corpus size
PYTHONPATH=. python3 -m aiscience.cli ask "..."             # cited answer from the corpus
PYTHONPATH=. python3 -m aiscience.cli hypothesize "..."     # ranked, grounded hypotheses
PYTHONPATH=. python3 -m aiscience.cli discover quality      # one in-silico screening loop
PYTHONPATH=. python3 -m aiscience.cli boundary --margin     # crack/safe frontier + the gap to ML-KEM
PYTHONPATH=. python3 -m aiscience.cli campaign              # cross-domain campaign with gates
PYTHONPATH=. python3 -m aiscience.cli research "goal"       # research program with FDR control
PYTHONPATH=. python3 -m aiscience.cli federated             # simulated multi-site run
PYTHONPATH=. python3 -m aiscience.cli review                # list or review promoted claims
PYTHONPATH=. python3 -m aiscience.cli log                   # recent audit-log entries
PYTHONPATH=. python3 -m aiscience.cli help <command>        # help for one command
PYTHONPATH=. python3 -m uvicorn aiscience.api:app --port 8080   # web UI and API (needs the api extra)
```

Data goes to `AISCI_DATA_DIR` (default `./.aiscience`). The API keeps job records in
`<data dir>/jobs.jsonl` and human reviews in `<data dir>/reviews.jsonl`. A restarted server lists the
earlier jobs and marks runs that the restart cut off as interrupted. Jobs report progress and can be
cancelled (`POST /jobs/{id}/cancel`). The route list and the optional bearer token (`AISCI_API_TOKEN`,
required on every route except `/`, `/static/*` and `/livez`) are documented at the top of
`aiscience/api.py`. The UI is plain ES modules (`web/app.js` and `web/js/*.js`, no build step). It
includes an About screen and vendors the lottie-web light build (MIT, `web/vendor/LICENSE.lottie-web`).

### Configuration

The defaults are keyless and offline: `llm=stub`, `embed=stub`, `store=memory`, `verify=stub`,
`rerank=none`, `sim=stub`. The docstring of `aiscience/config.py` lists every variable except three:
`AISCI_FED_SECRET` (`federated/records.py`), and `AISCI_LWE_SAGE_ENV` and `AISCI_LWE_ESTIMATOR_DIR`
(both in `discovery/estimator_proxy.py`). A `.env` file is read from the working directory, or from the
path in `AISCI_ENV_FILE`; variables already set in the environment take precedence over the file. The
main selectors are:

| Variable | Values |
|---|---|
| `AISCI_LLM` | stub, ollama, vllm, custom, openai, anthropic, openrouter, groq, together, deepseek |
| `AISCI_EMBED` | stub, sentence, api, ollama |
| `AISCI_STORE` | memory, qdrant |
| `AISCI_RERANK` | none, cross-encoder, ce, bge |
| `AISCI_VERIFY` | stub, llm, nli (llm is rejected when `AISCI_LLM=stub`) |
| `AISCI_SIM` | stub, rdkit, shape, vina, lwe |
| `AISCI_FINAL_SORT` | relevance, blend |

A local model stack is `AISCI_LLM=ollama AISCI_EMBED=ollama AISCI_VERIFY=llm` after
`ollama pull nomic-embed-text` and `ollama pull qwen2.5:3b-instruct` (see `phase0/.env.example`).
qwen2.5:3b-instruct is distributed under the Qwen Research License (non-commercial); choose a
differently licensed model for commercial use. An endpoint counts as external unless its host is
localhost, `host.docker.internal`, a private IP address or a name listed in `AISCI_LOCAL_HOSTS`. An
external LLM endpoint requires `AISCI_LLM_API_KEY`. Sending data to an external LLM is opt-in, and the
data then leaves the self-hosted boundary.

`AISCI_CORPUS` names the corpus by its logical file `papers/papers.json`; the loader resolves that name to
the shards `papers-0001.json`, ... beside it. When the variable is unset, the loader uses
`papers/papers.json` in this checkout (`../papers/papers.json` from `phase0/`). A value you set is
resolved against the current directory, so from `phase0/` write `AISCI_CORPUS=../papers/papers.json`, not
`papers/papers.json`.

## Tests and evals

```bash
cd phase0 && PYTHONPATH=. python3 -m pytest tests -q -p no:cacheprovider
```

With the extras above plus node and Playwright, this gives 2,984 passed and 1 skipped in about 4 minutes 15
seconds (2026-12-01). The one skip, `tests/test_estimator_proxy.py::test_real_estimator_bits_are_sane`, needs
a separate lattice-estimator environment. With node but without Playwright, measured on 2026-12-12:
3,027 passed, 15 skipped and 0 failed in about 1 minute 15 seconds, the same in every timezone and
locale (measured under `TZ=UTC`, `TZ=America/Denver` and `TZ=Pacific/Auckland`, and under
`LC_ALL=de_DE.UTF-8`).

CI (`.github/workflows/ci.yml`) runs on pushes to `main`, on pull requests and on manual dispatch, with
Python 3.11 and 3.12. It installs the package with `pip install ".[dev,serve,store,chem,api]"` and sets up
node, but it does not install Playwright, so every browser test skips. The run fails unless the number of
skips equals `EXPECTED` in the workflow. Fifteen tests skip there: the estimator test, one test for each
of the thirteen `tests/ui/check_*.js` scripts, and the About-page browser check in `tests/test_web_about.py`.
Update `EXPECTED` when a script is added or removed. After pytest, CI runs, in order:
`eval/run_grounding_check.py`, `eval/robustness_battery.py`, `eval/config_matrix.py`,
`eval/benchmark_program.py --null-only`, `eval/attribution_demo.py` and `python -m aiscience.cli info`,
then checks that the installed wheel ships the web UI.

The table lists the keyless evals and their results on 2026-11-26, with stub models, on the 67,708-paper
corpus with abstracts (191,492 chunks):

| Command | Result |
|---|---|
| `eval/run_grounding_check.py` | integrity 16/16, adversarial 5/5, degenerate 2/2; category hit@1 15/16, category hit@5 16/16; mean top-1 relevance 9.02/10 |
| `eval/run_probes.py` | exact hit@1: easy 10/10, hard 0/5, all 10/15; CONCEPT hit@1 12/15, hit@5 15/15 |
| `eval/robustness_battery.py` | PASS |
| `eval/config_matrix.py` | 26 cases, 0 failed |
| `eval/benchmark_program.py --null-only` | 1 of 200 all-null runs promoted a claim (0.005, Wilson 95% interval 0.001 to 0.028; limit q = 0.1) |

The public copy of the corpus has no abstracts, so retrieval and grounding numbers measured on it will be
lower until the abstracts are rebuilt (see [papers/DATA-NOTICE.md](papers/DATA-NOTICE.md)). Always report
these numbers with the model configuration and corpus size they came from. Category hit@k counts a query
as a hit when one of the top k results is filed in a category the query accepts. `run_probes.py` asks 15
queries, each of which targets one of 10 named landmark papers. Its exact metric scores an equivalent
paper as a miss, so use its CONCEPT metric for semantic retrieval.

Two checks cover the false-discovery claims. `tests/test_null_calibration.py` runs the discovery loop 4,000
times on a flat landscape (default per-candidate belief, 2 replicates) and asserts that the gate's
`p_bonferroni` rejection rate is at most the nominal level plus three binomial standard errors, at levels
0.05 and 0.10.
`eval/benchmark_program.py --null-only` runs the research program 200 times on an all-null landscape (4 rounds
each) and exits 1 when the share of runs with any promotion exceeds q. Neither covers the GP belief, the
federated path or other configurations; claims about those need their own measurement.

Other scripts in `phase0/eval/`: `benchmark_phase1.py`, `benchmark_phase3.py`,
`benchmark_conformal.py`, `benchmark_program.py` (full run), `run_dense_probe.py` (embedder only),
`run_retrieval_matrix.py` (per stage; aborts when a requested model did not load), `run_coverage_probe.py`,
`quality_battery.py` and `compare_llm.py`.

## Working rules

- Run the tests or the command and report what it printed, not what should happen. Before depending on a
  package or model, check its version and license; prefer MIT, Apache or BSD, and flag GPL, SSPL, BUSL,
  ELv2 and non-commercial terms.
- No feature may require an API key or send data off the machine by default. An external service is
  opt-in and labeled as such.
- Every selector in `config.py` validates its value. An unknown value stops start-up, and so does a
  combination that cannot run (for example `AISCI_VERIFY=llm` with the stub LLM). Keep that true when
  adding a selector, and make `Settings.summary()` report the mode that actually took effect.
- Keep two interfaces in `aiscience/reasoning/` as they are. Decisions read estimates with uncertainty
  from a `Belief`, never from a raw log of results. Experiments are submitted through `ExperimentScheduler`,
  which runs them in parallel and caches by content hash.
- Only an oracle measurement can promote a claim. Critique by the same model is advisory. A research-program
  claim is promoted only when it is significant under Benjamini-Hochberg over the whole ledger stream and
  then reproduces on held-out seeds (`platform/program.py`, `architecture/23`).
- In code, output and docs, use "unsupported" for a claim that is not yet significant and "refuted" for
  one whose held-out replication failed.
- The claim checker shows that a sentence matches the passage it cites. It cannot tell that an answer is
  vacuous (in one test it passed five restated titles at 100%), so read what an answer says, not only its
  confidence.
- Describe results within limits A1, A2 and B1 from `architecture/11`. Describe an in-silico finding as a
  candidate for a laboratory experiment.

## Commits

- The default branch is `main`; do feature work on a branch.
- Make one logical change per commit. The subject is at most 50 characters, in the imperative mood, with
  no emoji; the body says why the change was made.
- Never commit keys or secrets. `phase0/.env.example` is tracked; `.env` files are ignored.
- Run the test suite before pushing and check the CI result afterwards.

## Publishing the corpus

The working corpus keeps abstracts; the published copy does not. Produce the published copy in this order,
from a machine with open network access to the paper APIs:

1. `AI4SCI_REPAIR_PUBMED=1 python3 -u collect_papers.py` re-checks stored PMIDs and DOIs against PubMed
   and fixes or clears wrong ones. Re-run it while it reports unchecked or unsearched ids, with a larger
   `AI4SCI_DEADLINE` (seconds, default 540) if needed.
2. `AI4SCI_REFETCH_ABSTRACTS=all python3 -u collect_papers.py` re-fetches every abstract by its stored
   identifier, adopts it only when the returned title matches, records `abstract_source` (and the
   bioRxiv or medRxiv `license`), and replaces abstracts that came from another record. It needs the
   repaired ids from step 1 and cannot run with `AI4SCI_OFFLINE=1`. Set `AI4SCI_DEADLINE` high enough
   and check that it reports no unsearched records.
3. `python3 tools/export_public_corpus.py --out DIR` writes the copy: every abstract blanked, reading lists
   without excerpts, and the marker file `PUBLIC_EXPORT.json`. It refuses to write into or over the
   source and reads the result back to confirm no abstract is left.

`AI4SCI_OFFLINE=1 python3 -u collect_papers.py` rewrites the generated outputs (CSV, README, reading
lists) without making any network request and does not change the shards. Plain `python3
collect_papers.py` starts a networked collection.

## Known pitfalls

- A year compared against a paper's year is read in UTC, not local time. A publication year is a
  calendar-year label with no timezone, so `library.js` reads its reference year with `utcYear()`
  and `collect_papers.py` reads the `_plausible_year` ceiling in UTC. Reading the local year dated
  the boundary a day early everywhere west of UTC: the screen marked a legitimately next-year
  record as future-dated, and two jsdom tests failed there while passing in CI, which runs UTC.
  Timestamps of a reader's own runs are the opposite case and stay local (`about.js`,
  `research.js`, `ledger.js`, `knowledge.js`, `reviews.js`), so never set `TZ=UTC` across the suite
  to settle a year question: cases in `test_web_research.py` assert local-time formatting and fail
  under it. To pin one case's zone, pass `tz=` to `run_case`; `tests/test_web_timezone.py` uses it
  to hold the corpus screen to one answer either side of the date line, and its first case is a
  control, because node resolves an unknown zone name to UTC without reporting it.
- The web harness pins `LC_ALL=C` for the node process (`_node_env` in `tests/webui.py`). `int()`
  in `web/js/dom.js` formats through a bare `toLocaleString()`, so without it a developer in a
  German locale sees '67.717' and seven cases across the web tests fail on the separator alone
  (measured 2026-12-12 under `LC_ALL=de_DE.UTF-8`, with and without the pin). Pin a locale
  explicitly in product code where the format is part of the assertion.
- The corpus is sharded (`papers/papers-NNNN.json`, 10,000 records per file, one record per line) because
  GitHub refuses files over 100 MB. Never write a single `papers/papers.json`; read everything with
  `aiscience.knowledge.ingest.load_corpus` or concatenate the shards in name order. The working corpus has
  67,717 records (67 of them curated landmark papers) in 7 shards over 35 categories. Earlier figures in the
  architecture documents (67,713, 38,647, 22,747, 4,839) describe the corpus at the time each was measured.
- Some PubMed identifiers may still be wrong. The parser once stored the DOI or PMID of a paper cited in the
  reference list; the parser was fixed and the corpus repaired. Measured on 2026-11-26: 17 PubMed records
  dated 2025 or later still carry a PMID below 38.5 million (too old for the date), and 134 pairs of
  records with different titles share one identical abstract. Steps 1 and 2 of the publishing procedure
  address both; `AI4SCI_REPAIR_PUBMED=1` is safe to re-run.
- The paper APIs enforce strict rate limits. Keep 8 seconds between arXiv requests (`AI4SCI_ARXIV_SLEEP`,
  the default); an interval of 5 seconds got the address locked out for 78 minutes. OpenAlex's keyless
  allowance is a daily budget per network address, so a shared address may have none left. Semantic
  Scholar's keyless pool rate-limits requests routinely, so treat it as best-effort. The collector adds to
  the existing corpus and deduplicates, so a later re-run is safe.
- Run the collector with `python3 -u`; otherwise output buffering makes its log look stalled.
- OpenAlex matches full text and returns off-topic papers. `search_openalex` filters results with
  `on_topic`; after importing OpenAlex data any other way, run `AI4SCI_PRUNE_OFFTOPIC=1` (no network).
- Category labels of arXiv additions are unreliable: in random samples of those additions, roughly a quarter
  to a third of the papers sat in the wrong category (`architecture/25`).
- The collector sends no contact address unless `AI4SCI_CONTACT` is set. Do not hard-code one.
- Retrieval measurements in `architecture/21` and `architecture/26` predate the change that keeps the
  selection order in the final sort (`knowledge/retrieval.py`, `AISCI_FINAL_SORT`); re-measure with
  `eval/run_retrieval_matrix.py` before relying on them. Per `architecture/26`, the default reranker model
  (`bge-reranker-v2-m3`) lowered probe top-1 and took about 16 seconds per query on 4 CPU cores, so do not
  enable `AISCI_RERANK` on CPU.
- Downloading models for `AISCI_EMBED=sentence`, `AISCI_RERANK` or `AISCI_VERIFY=nli` needs network access
  to `huggingface.co` and its CDN host `us.aws.cdn.hf.co`.
- `discovery/surrogate.py` uses scipy's `cho_solve` when scipy is importable, but scipy is not a declared
  dependency. The triangular-solve speed-up reported in `architecture/21` applies only when scipy is
  installed, and that document marks it superseded. In the default install (and in CI) `_kinv_from_chol`
  inverts the Cholesky factor with numpy, and the speed comes from forming the inverse of K once per fit,
  from aggregating replicates and from batched prediction.
