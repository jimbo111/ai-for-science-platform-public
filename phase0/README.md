# aiscience

The platform package: literature question answering with citations and claim checks,
hypothesis proposal, and in-silico screening loops with statistical gates. Version 0.0.1,
Python 3.11 or later. The [top-level README](../README.md) explains what each part does and
what has been measured; this file covers installation, the commands and the package layout.

## Install and run

The core depends only on numpy and runs offline with stub models. From the repository root:

```bash
python3 -m venv .venv && . .venv/bin/activate && pip install -e "./phase0[api]" && cd phase0 && uvicorn aiscience.api:app --port 8080
```

or with uv:

```bash
uv venv .venv && uv pip install --python .venv/bin/python -e "./phase0[api]" && . .venv/bin/activate && cd phase0 && uvicorn aiscience.api:app --port 8080
```

Open http://localhost:8080. The server indexes the corpus at start: `GET /health` answers 503
`"indexing"` with the build's stage and progress until the index is ready, and `GET /livez`
answers as soon as the process is running. With the stub models on 4 CPU cores, the first build of
the public, title-only copy of the corpus (67,708 chunks) takes 3 to 4 s. On the copy with
abstracts (191,492 chunks) the first build took 32 s; later starts, which reuse the cache in
the data directory, took 6 s.

Install with `-e` (an editable install), because the default corpus path is found relative to
the package source. That path is `papers/papers.json` in the repository, a name that stands for
the shards `papers-0001.json` to `papers-0007.json`. With any other install, set `AISCI_CORPUS`.

The command-line interface is installed as `aiscience`; without installing, run
`PYTHONPATH=. python3 -m aiscience.cli` from `phase0/`:

```bash
aiscience info
aiscience ask "How can Bayesian optimization speed up experiments?"
aiscience hypothesize "discover a better battery electrolyte" -n 5
aiscience discover quality
aiscience campaign
aiscience research "find better candidates"
aiscience federated --private
aiscience review --list
aiscience log
aiscience help discover
```

On the public, title-only copy, `hypothesize` usually finds no grounded evidence and prints "No
grounded hypotheses". Rebuild the abstracts first (see
[Collecting papers](../README.md#collecting-papers)).

A command exits with 0 when it ran, with 2 on a usage, configuration or runtime error (it prints
one `error:` line on stderr) and with 130 when interrupted. Output files go to `AISCI_DATA_DIR` (default
`./.aiscience` in the current directory); each command that writes there prints the paths.

### Extras

| Extra | Installs | Needed for |
|---|---|---|
| `api` | fastapi, uvicorn, pydantic | the HTTP API and the web interface |
| `serve` | httpx | Ollama, vLLM or any OpenAI-compatible endpoint (`AISCI_LLM=ollama\|vllm\|custom`, `AISCI_EMBED=api\|ollama`) |
| `store` | qdrant-client | `AISCI_STORE=qdrant` |
| `embed` | sentence-transformers (and torch) | `AISCI_EMBED=sentence`, `AISCI_VERIFY=nli`, `AISCI_RERANK=cross-encoder` |
| `chem` | rdkit, selfies | `AISCI_SIM=rdkit` and `shape`, and molecule generation |
| `fulltext` | pypdf | `AISCI_FULLTEXT=1` (arXiv PDF bodies) |
| `dev` | pytest | the test suite |

`AISCI_SIM=vina` also needs the `vina` and `meeko` packages, which no extra installs.

## Connect a local model (Ollama)

With [Ollama](https://ollama.com) running on the same machine (port 11434):

```bash
pip install -e ".[serve,api]"          # from phase0/
ollama pull nomic-embed-text
ollama pull qwen2.5:3b-instruct
AISCI_LLM=ollama AISCI_EMBED=ollama AISCI_VERIFY=llm uvicorn aiscience.api:app --port 8080
```

The `ollama` presets point at `http://localhost:11434/v1` with `qwen2.5:3b-instruct` for the
language model and `nomic-embed-text` for embeddings; `AISCI_LLM_MODEL`, `AISCI_EMBED_MODEL`
and the matching `..._BASE_URL` variables override them. `AISCI_VERIFY=llm` makes the claim
check ask the language model whether each cited passage supports its sentence. The same three
variables can go in a `.env` file in the directory you start from (see
[`.env.example`](.env.example)); variables set in the environment take precedence over the file.

To confirm what is running, `aiscience info` prints the effective configuration (here
`llm=self-hosted:ollama:qwen2.5:3b-instruct (http://localhost:11434/v1) | embed=api:nomic-embed-text ...`).
In the web interface the header chip reads "local models", and the About screen lists each
component, what runs in it and whether it sends data off the machine. `/health` also reports
whether the model endpoints answer.

On the first start with a real embedder, the server embeds every chunk through the model
server, which takes far longer than the stub build. The embeddings are cached in the data
directory for later starts.

qwen2.5:3b-instruct is distributed under the Qwen Research License (non-commercial); choose a
differently licensed model for commercial use.

External hosted models are available as presets (`AISCI_LLM=openai`, `anthropic`,
`openrouter`, `groq`, `together`, `deepseek`) and need `AISCI_LLM_API_KEY`. They send your
questions and the retrieved passages to a third party. While one is configured, the CLI prints
a warning and the web interface shows a danger chip. Embeddings stay local unless
`AISCI_EMBED` points elsewhere.

## Use your own papers

Set `AISCI_CORPUS` to a JSON array of records with at least a `title` (and ideally an
`abstract`), and use a separate `AISCI_DATA_DIR` for each corpus. The record format and an
example are in the top-level README under
[Use your own papers](../README.md#use-your-own-papers).

## What an answer contains

`aiscience ask` prints the answer with `[P#]` citations, then a `grounding:` line, the claim
checker that ran, the top relevance score and the sources. Grounding is the share of sentences
supported by their cited passage; it measures faithfulness to the passage, not correctness or
relevance. Sentences that fail the check are listed as unverified.

`POST /ask` (`{"question": "...", "k": 6}`) returns the same information as JSON:

| Field | Meaning |
|---|---|
| `answer`, `sources` | the text and, per `[P#]`, the citation, relevance, URL, title, year, whether the answer cites it, and the passage (up to 800 characters) |
| `writer` | `extractive-stub` when no language model is configured (sentences are quoted from passages), else the model name |
| `grounding` | share of checked sentences supported by their cited passage; `confidence` is an older alias |
| `claims`, `unverified` | number of checked sentences (0 means the system declined to answer) and the sentences that failed |
| `verifier`, `verifier_failures` | the claim checker that ran and how many sentences it could not check |
| `degraded`, `degraded_reason` | a model call failed and the run fell back (for example to extractive text) |
| `top_relevance`, `relevance_method`, `relevance_weak`, `relevance_marginal` | the best passage's relevance (0 to 10), whether it is word overlap or a model score, and whether it is low |
| `relevance_unverified` | every relevance-scoring call failed, so relevance to the question was not assessed |
| `reranker`, `reranker_failed` | the reranker that ran, and whether reranking failed for this question |

## Package layout

```
aiscience/
  config.py            settings from AISCI_* variables; .env loading; local or external endpoints
  app.py               Copilot: wires the components; ask, hypothesize, discover, campaign, federated, research
  cli.py               the aiscience command
  api.py               FastAPI app: /, /livez, /health, start-up index build, token check, headers
  routes/              one router per screen: ask, hypothesize, library (/corpus/*), research (/domains,
                       /research, /jobs), knowledge (/ledger, /kg), reviews, meta (/log); payload builders
  jobs.py              background job queue for research runs, with an on-disk job record
  reviews.py           human reviews of promoted claims (reviews.jsonl)
  surface.py           wording shared by the CLI and the API
  types.py             shared data types
  models/              gateway.py (LLM providers), embeddings.py, verifier.py (stub, llm, nli), _http.py
  knowledge/           ingest.py (corpus files), chunking.py, store.py (in-memory dense + BM25),
                       qdrant_store.py, bm25.py, retrieval.py (fusion, relevance, dedup),
                       reranker.py, citations.py (claim check), fulltext.py (arXiv PDFs)
  reasoning/           belief.py, scheduler.py (content-addressed experiments), hypotheses.py,
                       ledger.py (hypothesis ledger, Benjamini-Hochberg)
  discovery/           loop.py (active-learning loop), simulator.py (stub, rdkit), oracles.py (shape,
                       vina), lwe.py, lwe_instance.py, boundary.py, boundary_gp.py, estimator_proxy.py,
                       surrogate.py (GP belief), conformal.py, governance.py (pre-registration, gate),
                       generators.py, claims.py, designer.py, library.py (built-in candidates)
  platform/            program.py (research program), campaign.py, domains.py, knowledge_graph.py,
                       elo.py, governance.py (replication gate, RO-Crate, dual-use screen)
  federated/           campaign.py, frontier.py, ledger.py (cumulative FDR), online_fdr.py (LORD++),
                       records.py (redaction), privacy.py (DP and secure-sum primitives), _persist.py
  governance/          provenance.py (append-only run log)
  web/                 index.html, app.js, js/*.js (ES modules, no build step), styles.css,
                       anim/ (animations), vendor/ (lottie-web light build, MIT)
```

## Tests and evaluations

```bash
pip install -e ".[dev,serve,store,chem,api]"            # from phase0/
PYTHONPATH=. python3 -m pytest tests -q -p no:cacheprovider
```

On 2026-11-26 this gave 2,786 passed and 1 skipped in about 3 min 24 s, with node and
Playwright also installed (the browser tests skip without them). A minimal environment for the
core tests is `python -m pip install numpy pytest httpx`. Without httpx the model-client tests
skip, and tests that need other extras skip as well.

The evaluation scripts in [`eval/`](eval/) run offline with the stub models:
`run_grounding_check.py` (answer integrity and topical relevance), `run_probes.py` (landmark
retrieval), `robustness_battery.py`, `config_matrix.py`, `attribution_demo.py`,
`benchmark_program.py` (false-discovery control of the research program),
`benchmark_phase1.py`, `benchmark_phase3.py` and `benchmark_conformal.py`. `run_dense_probe.py`,
`run_retrieval_matrix.py` and `compare_llm.py` measure real models. Current results and their
context are in the [top-level README](../README.md#measured-results). The continuous-integration
workflow ([`.github/workflows/ci.yml`](../.github/workflows/ci.yml)) runs the test suite and
several of these scripts on Python 3.11 and 3.12.

## Containers

[`docker-compose.yml`](docker-compose.yml) and the [`Dockerfile`](../Dockerfile) are described
in [`DEPLOY.md`](../DEPLOY.md). `docker compose up -d` builds and starts the app on host port
8080 as well as the infrastructure services, so it collides with a `uvicorn` already running on
that port. `docker compose up -d qdrant ollama` starts only the infrastructure.
