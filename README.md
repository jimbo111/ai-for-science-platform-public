# AI-for-Science Platform

This is a research tool that you run on your own computer. It searches a collection of scientific
papers, answers questions with citations, and checks each sentence of an answer against the paper
it cites. It is for researchers and engineers who want to try literature search and simulated
screening (ranking candidates, such as molecules, by a computed score) without sending data to an
outside service.

In technical terms, it is an open-source retrieval-augmented generation (RAG) system over a local
corpus of about 67,700 papers, with a citation check on every sentence. It also includes Bayesian
optimization loops whose results must pass a statistical test before they are reported.

## What you can do

- Ask a question and get an answer in which every sentence cites a passage from a paper.
- Generate hypotheses, each one tied to passages in the papers.
- Run screening loops: score candidates on a simulator and report a winner only if it passes a
  statistical test.
- Use your own papers in place of the included collection.
- Run fully offline. The defaults need no network connection, no API key and no model download.

Unfamiliar words are defined in [Terms used in this README](#terms-used-in-this-readme).

Two things to know before you start:

- The public copy of the paper collection has titles and metadata only. The abstracts have been
  removed for licensing reasons, so answers from the public copy are lists of paper titles. You can
  rebuild the abstracts on your machine (see [Rebuild the abstracts](#rebuild-the-abstracts)).
- The defaults use **stub models**. A stub model is a small built-in stand-in for a real language
  model: it needs nothing installed, and it only shows that the pipeline works. Real models are
  switched on with environment variables (see [Configuration](#configuration)).

The code is the Python package `aiscience` in [`phase0/`](phase0/) (version 0.0.1, needs Python
3.11 or later). You can use it from the command line, over an HTTP API, or in a browser page
served by that API. The repository also holds:

- [`papers/`](papers/): the paper collection, called the *corpus* from here on
- [`collect_papers.py`](collect_papers.py): the script that builds the corpus
- [`architecture/`](architecture/): the design documents

## Quick start

You need Python 3.11 or later and a clone of this repository. Keep the `-e` option in the
install command (an editable install). The package finds the default corpus relative to its own
source files, so an install without `-e` needs the `AISCI_CORPUS` variable set.

Run these commands from the repository root (Linux or macOS shell):

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -e "./phase0[api]"
cd phase0
uvicorn aiscience.api:app --port 8080
```

If you use [uv](https://docs.astral.sh/uv/), run this block instead:

```bash
uv venv .venv
uv pip install --python .venv/bin/python -e "./phase0[api]"
. .venv/bin/activate
cd phase0
uvicorn aiscience.api:app --port 8080
```

The server is started from `phase0/` so that its data directory is `phase0/.aiscience`. Open
http://localhost:8080 in a browser, choose the Ask screen and type a question. Press Ctrl+C in
the terminal to stop the server.

What you will see:

- The server prints a warning that `AISCI_API_TOKEN` is not set. This is expected. The server
  listens only on your own machine (127.0.0.1). Set a token before you expose it to a network.
- The first start builds the search index in the background. On the public, title-only copy
  (67,708 papers) this took about 3 seconds on 4 CPU cores. The server log prints a line like
  `ready in 2.4 s`.
- While the index is being built, the browser page shows "indexing corpus…". `GET /health`
  answers with HTTP status 503 and a progress report, for example
  `{"ok": false, "status": "indexing", "stage": "embedding", "done": 20480, "total": 67708, "elapsed_s": 1.3}`.
  To check from a second terminal: `curl http://localhost:8080/health`.
- When the index is ready, `GET /health` answers with HTTP status 200 and `"ok": true`, the
  active configuration and the corpus size. `GET /livez` answers with HTTP status 200 as soon as
  the process is running.
- The page has six screens: Ask, Hypothesize, Research, Library, Knowledge and About.

The index is saved in the data directory, so later starts are faster. The data directory is
`.aiscience` in the directory you start from (here `phase0/.aiscience`). Set `AISCI_DATA_DIR` to
change it. On the corpus with abstracts (191,492 passages) the first start took about 20 seconds
and later starts about 4 seconds.

### Command line

The same install gives you the `aiscience` command. Run it from `phase0/` with the virtual
environment active. If you did not install the package, `PYTHONPATH=. python3 -m aiscience.cli`
from `phase0/` does the same. It needs `numpy` (`pip install numpy`).

```bash
aiscience info                                      # active models and corpus size
aiscience ask "How can Bayesian optimization speed up experiments?"
aiscience hypothesize "discover a better battery electrolyte" -n 5
aiscience discover quality                          # one screening loop on the configured simulator
aiscience research "find better candidates"         # test built-in claims in three domains, 3 rounds by default
aiscience federated --private                       # three simulated sites, one shared ledger
aiscience help research                             # help for one command
```

`ask` and `hypothesize` need the search index. They build it on their first run, or reuse the
one the server saved if the data directory is the same.

The text you give `research` is a label for the run. It does not choose what is tested: the
claims come from the built-in candidates of each domain (see
[The research program](#the-research-program-and-false-discovery-control)).

Three more commands:

- `campaign` screens several domains in one run.
- `log` shows the most recent entries of the audit log.
- `review` records a human decision on a claim that passed the statistical tests of `research`
  (a *promoted* claim). `aiscience review --list` shows the promoted claims that are waiting for
  a decision; `aiscience review <entry-id> --approve` or `--reject` records one.

Each command that writes to the data directory prints the paths of the files it saved.

### What the title-only copy means

In the public copy the only searchable text of a paper is its title. With the default stub
models, an answer is built from sentences quoted from the passages found, so:

- `aiscience ask "How can Bayesian optimization speed up experiments?"` returns six paper titles
  as the answer, each with its citation. The titles are relevant, but the answer explains nothing.
- `aiscience hypothesize "discover a better battery electrolyte" -n 5` prints
  `No grounded hypotheses (no relevant evidence).` Titles alone rarely give enough evidence.
- `discover`, `research`, `campaign` and `federated` do not read the papers by default and work
  the same on both copies.

### Rebuild the abstracts

The collector can fetch the abstracts again from the public paper services, using the
identifiers stored in each record (arXiv id, PubMed id, DOI). It needs network access and only
the Python standard library. Run it from the repository root:

```bash
AI4SCI_DEADLINE=7200 AI4SCI_REFETCH_ABSTRACTS=all python3 -u collect_papers.py
```

A run stops after `AI4SCI_DEADLINE` seconds (540 by default). The services limit the request
rate, and the arXiv part alone needs about an hour. Note the prefix: collector variables start
with `AI4SCI_`, package variables with `AISCI_`. To continue an interrupted run, use
`AI4SCI_REFETCH_ABSTRACTS=empty`, which asks only for records whose abstract is still blank.
Repeat until the collector reports no unsearched records. The next start of the server or the
command line builds a new index from the new text. The details, and the terms of each source,
are in [`papers/DATA-NOTICE.md`](papers/DATA-NOTICE.md).

## Terms used in this README

| Term | Meaning here |
|---|---|
| Corpus | The collection of paper records that the platform searches. |
| Passage | A piece of a paper that is indexed on its own: the title, or a part of the abstract. The program's output calls it a chunk. |
| Stub model | A built-in stand-in for a real model. It needs no download and tests the pipeline only. |
| Embedding | A list of numbers that represents a text, so that texts with similar meaning can be found. |
| BM25 | A standard keyword-search formula. A passage scores higher when it contains the rarer words of the question more often. |
| Reciprocal-rank fusion | A way to merge two ranked lists. Each passage gets 1/(60 + rank) from each list, and the two values are added. |
| Grounding | The share of sentences in an answer that are supported by the passage they cite. |
| In silico | Computed in software, not measured in a laboratory. |
| Candidate | One item being compared, for example a molecule. |
| Objective | The score a candidate is ranked by, for example `quality`. |
| Oracle | The program that measures a candidate and returns a score. Here it is always a simulator. |
| Random seed | The number that starts a random-number generator. A different seed gives a different simulated measurement. |
| Replicate | One repeat of the same measurement with a different random seed. |
| Held-out seeds | Random seeds that were not used in the first test. A claim is tested again on them. |
| p-value | The probability of a result at least this strong if there were no real difference. Smaller is stronger evidence. |
| Statistical gate | A test a result must pass before it is reported as a finding. |
| Ledger | A file that records every claim tested so far and its result. |
| False-discovery rate (FDR) | The expected share of accepted claims that are in fact false. |
| Benjamini-Hochberg | A standard procedure that decides which of many tested claims to accept so that the false-discovery rate stays below a chosen limit q. |
| Bonferroni correction | A correction for making many comparisons: each p-value is multiplied by the number of comparisons. It is stricter than Benjamini-Hochberg. |
| Conformal band | An interval calculated from repeat measurements of other candidates. It says how far a repeat measurement is expected to fall from the estimate. |
| Promoted, unsupported, refuted | Promoted: the claim passed the test and the repeat test. Unsupported: not significant with the measurements made so far. Refuted: the repeat test failed. |

## What it does not do

- It does not run experiments. Every screening result comes from a simulator. The default
  simulator is a placeholder that returns a pseudo-random score for each candidate. A promoted
  claim is a statement about the simulator. A person must review it, and a laboratory must test it.
- It is not a hosted service. There is no account system. The API has an optional shared bearer
  token (`AISCI_API_TOKEN`); without it, the API trusts whoever can reach it.
- The stub models do not write or understand text. With them, an answer is made of sentences
  quoted from the passages found, relevance is word overlap with the question, and the claim
  check is word overlap with the cited passage.

## How it works

### Answering a question

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/hybrid-retrieval-dark.svg">
  <img src="docs/figures/hybrid-retrieval-light.svg" alt="A question is searched by vector similarity and by BM25; the two ranked lists are fused by reciprocal rank, each candidate passage is scored for relevance, and six passages from six different papers are kept.">
</picture>

Each paper is split into passages: one for the title and one or more for the abstract. The
platform searches for a question in two ways. One search compares embeddings, and the other
uses BM25 keyword scoring. Reciprocal-rank fusion merges the two ranked lists into one. Each
passage in the merged list then gets a relevance score from 0 to 10. The platform keeps at most
six passages, and at most one passage per paper. If the best passage scores below 3, the
platform answers that the corpus has no sufficiently relevant evidence.

<details>
<summary>Details of the search</summary>

- The fusion score of a passage is the sum of 1/(60 + rank) over the two lists.
- An optional cross-encoder can reorder the merged list (`AISCI_RERANK`, off by default). A
  cross-encoder is a model that reads the question and a passage together and scores the pair.
- When no language model is configured, passages with relevance 0 are left out of the answer.
- The code is in [`phase0/aiscience/knowledge/retrieval.py`](phase0/aiscience/knowledge/retrieval.py)
  and [`store.py`](phase0/aiscience/knowledge/store.py).

</details>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/claim-verification-dark.svg">
  <img src="docs/figures/claim-verification-light.svg" alt="Four answer sentences are each compared with the passage they cite. One matches and is marked supported; one states a different percentage, one is negated by its passage, and one cites the wrong passage, and those three are marked unverified.">
</picture>

The answer is split into sentences, and each sentence is checked against the passage it cites.
A sentence that fails the check is not removed. It is listed as unverified. The reported
**grounding** is the share of sentences that their cited passage supports. Grounding measures
whether the answer is faithful to the passages. It does not measure whether the answer is
correct or relevant.

<details>
<summary>The three claim checkers</summary>

Select the checker with `AISCI_VERIFY`:

- `stub` (default) compares words. It has two extra guards, for a changed number and for a
  negation.
- `llm` asks the configured language model whether the passage supports the sentence.
- `nli` uses a natural-language-inference cross-encoder, a model trained to decide whether one
  text follows from another.

The code is in [`citations.py`](phase0/aiscience/knowledge/citations.py) and
[`verifier.py`](phase0/aiscience/models/verifier.py).

</details>

### Screening candidates on a simulator

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/discovery-loop-dark.svg">
  <img src="docs/figures/discovery-loop-light.svg" alt="Sixteen candidates start with the same wide uncertainty. Four are measured, the model then picks the eight most promising unmeasured ones, then the last four. Each measurement narrows that candidate's interval. One candidate predicted at 0.76 measures 0.05. The final lead is too small to pass the statistical gate.">
</picture>

`aiscience discover` runs a loop that chooses what to measure next (active learning). A belief
model keeps an estimate and an uncertainty for every candidate. In each round, the loop measures
the candidates that could still turn out best: those for which the estimate and the uncertainty
add up to the highest value. Each measurement is repeated three times. At the end, the loop
reports the candidate with the highest score, together with a statistical gate. The gate tests
whether the winner's lead over the runner-up is larger than chance would give, after a
correction for the number of candidates compared. If the gate does not pass, the output says
"no discovery" and calls the result a screening ranking.

The run in the figure is `AISCI_SURROGATE=gp AISCI_SEED_SIZE=4 aiscience discover quality`. It
measured 4 of the 16 built-in candidates first, then 8, then the last 4, in 48 evaluations.
Its leader did not pass the gate (corrected p = 1.0).

<details>
<summary>Details of the loop and the simulators</summary>

- Belief model: by default an independent estimate per candidate. With `AISCI_SURROGATE=gp` it
  is a Gaussian process with a Tanimoto kernel (a similarity measure for molecules), which also
  predicts candidates that have not been measured.
- Selection rule: the upper confidence bound, mean + 1.0 × standard deviation.
- Measurements go through a scheduler that runs them in parallel and caches each result by a
  hash of its content.
- Gate: a one-sided Welch t-test (a test for a difference between two means) of the winner
  against the runner-up, with a Bonferroni correction for the number of candidates compared.
- When enough replicates exist, a split-conformal band gives the expected spread of a repeat
  measurement (90% band).
- The code is in [`phase0/aiscience/discovery/loop.py`](phase0/aiscience/discovery/loop.py) and
  [`conformal.py`](phase0/aiscience/discovery/conformal.py).

Select the simulator with `AISCI_SIM`:

| Value | What it computes |
|---|---|
| `stub` (default) | The placeholder: a pseudo-random score per candidate. |
| `rdkit` | Three scores from 0 to 1, computed with the RDKit chemistry library: QED (drug-likeness); logP, a measure of how fat-soluble the molecule is (best at 2.5 by default); and molecular weight (full score up to 500 daltons, lower above that). Install with `pip install -e "./phase0[chem]"`. |
| `shape` | 3D shape overlap with a reference molecule. Also uses RDKit. |
| `vina` | Docking: a simulated fit of a molecule into a protein. Needs the `vina` and `meeko` packages, which you must install yourself. |
| `lwe` | A placeholder proxy for machine-learning attacks on lattice-cryptography parameters. |

</details>

### The research program and false-discovery control

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/fdr-ledger-dark.svg">
  <img src="docs/figures/fdr-ledger-light.svg" alt="P-values of 24 tested hypotheses sorted by rank against the Benjamini-Hochberg line, which gets shallower as more hypotheses are tested. Seven fall under the line; each is re-tested on held-out seeds; six pass and are promoted, one fails and is marked refuted.">
</picture>

`aiscience research` tests claims in three built-in domains: chemistry, an optimization
benchmark and peptide hydrophobicity. It stops after 3 rounds, 2,000 simulator evaluations or 10
minutes, whichever comes first. In each round it proposes claims of the form "A scores higher
than B on objective O", drops duplicates, and tests each claim on the simulator. Every result is
added to the hypothesis ledger, a file that is kept between runs.

Testing many claims produces some false positives by chance. To limit them, the program applies
Benjamini-Hochberg at q = 0.1 to every hypothesis in the ledger, not to each round separately.
Testing more claims therefore raises the bar for each one. A claim that passes is tested again
on held-out seeds. It is **promoted** only if this second test also passes (p ≤ 0.05).

Two outcomes are kept apart. **Unsupported** means the claim is not significant with the
measurements made so far. **Refuted** means the test on held-out seeds failed. The figure shows
a run of three rounds: 24 claims tested, 7 under the line, 6 promoted and 1 refuted. See
[`phase0/aiscience/platform/program.py`](phase0/aiscience/platform/program.py),
[`reasoning/ledger.py`](phase0/aiscience/reasoning/ledger.py) and
[`architecture/23`](architecture/23-multiagent-research-program.md).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/knowledge-compounding-dark.svg">
  <img src="docs/figures/knowledge-compounding-light.svg" alt="Six tested chemistry claims from one run are written into a graph of candidates. Five promoted claims give their two candidates a score, the mean of their held-out scores; the refuted claim is stored without a score. The two scored candidates head the candidate list of the next run.">
</picture>

Promoted and refuted claims are written to a knowledge graph, the file `kg.json` in the data
directory. Only promoted claims give their candidate a score. The score is the mean, across
those claims, of the candidate's measurements on held-out seeds (or its screening measurements
when no held-out run exists). The next run puts the scored candidates at the head of its
candidate list. See
[`phase0/aiscience/platform/knowledge_graph.py`](phase0/aiscience/platform/knowledge_graph.py).

### Federated screening across sites

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/federated-frontier-dark.svg">
  <img src="docs/figures/federated-frontier-light.svg" alt="Three sites each test their own candidates. Each sends one record across a trust boundary containing a hashed claim id, a p-value, a score and an accepted flag, while the candidate itself stays behind. The consortium ranks the three p-values against a false-discovery threshold; two pass and are listed for human review.">
</picture>

`aiscience federated` simulates several sites, for example laboratories that do not share
their candidates. Each site screens its own part of a candidate pool and exports one record per
finding. With `--private`, the record carries a hashed claim id, a p-value, a score and the
site's accept flag, but not the candidate. A shared ledger applies Benjamini-Hochberg to every
claim that the sites have reported. This is a simulation: the sites run in one process and
share one oracle.

The shared ledger uses the limit q = 0.05 and by default assumes that the sites' tests are
independent. If the sites use the same measurement method, their tests are not independent; pass
`--dependence arbitrary`. It combines the sites' p-values for a claim with a Bonferroni
correction and replaces Benjamini-Hochberg with Benjamini-Yekutieli, a stricter version that
stays valid when tests depend on each other. See
[`phase0/aiscience/federated/`](phase0/aiscience/federated/) and
[`architecture/19`](architecture/19-phase3-federated.md).

### The corpus

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/corpus-assembly-dark.svg">
  <img src="docs/figures/corpus-assembly-light.svg" alt="Six paper sources feed a merge step that deduplicates by DOI, then arXiv id, then PMID, then normalized title, and writes 67,708 papers into seven files of at most 10,000.">
</picture>

The corpus holds 67,708 papers in 34 categories. Of these, 54 are landmark papers, a
hand-picked list of widely cited work. The records are stored in seven files,
`papers/papers-0001.json` to `papers-0007.json` (10,000 records each, 7,708 in the last). The
program reports the corpus as `papers/papers.json`. No file has that name; it stands for the
seven numbered files.

Records by first source: arXiv 41,825; PubMed 13,470; OpenAlex 9,175; bioRxiv 2,402; medRxiv
791; hand-curated 45. The collector treats two
records as the same paper when they share a DOI, then an arXiv id, then a PubMed id (PMID),
then a normalized title.

The public copy holds bibliographic metadata only. Every abstract is blank, so a fresh index of
the public copy has 67,708 passages, one title per paper. The copy with abstracts is not
redistributed here for licensing reasons. In that copy, 67,086 records have an abstract and the
stub-model index has 191,492 passages. Every evaluation number in this README was measured on
the copy with abstracts. Source credits and terms are in
[`papers/DATA-NOTICE.md`](papers/DATA-NOTICE.md); the generated overview is
[`papers/README.md`](papers/README.md).

## Use your own papers

A corpus is a JSON array of paper records. It can also be an object that wraps the array under
`papers`, `records`, `data` or `results`. Only `title` is required:

```json
[
  {"title": "Active learning for alloy discovery", "abstract": "We use Gaussian-process active learning to choose which alloys to synthesize next.", "year": 2024},
  {"title": "Surrogate models for battery electrolytes", "abstract": "A graph neural network surrogate predicts electrolyte conductivity.", "doi": "10.0000/example.2"}
]
```

| Field | Use |
|---|---|
| `title` | Required. Records without a title are skipped. |
| `abstract` | Split into passages. Without it, only the title is searchable. |
| `year`, `venue`, `authors` (list, first 12 kept), `url` | Shown with citations. |
| `doi`, `arxiv_id` | Identity of the paper: the arXiv id first, then the DOI, then a hash of the title. Duplicates are skipped. (The loader uses this order; the collector checks the DOI first.) |
| `categories` (list), `citations` (integer), `source` | Metadata for the Library screen. |

Set `AISCI_CORPUS` to the file. Give each corpus its own data directory, so that the indexes,
run logs, hypothesis ledger and knowledge graph of different corpora do not mix:

```bash
AISCI_CORPUS=/path/to/my-papers.json AISCI_DATA_DIR=/path/to/my-data aiscience ask "How does active learning reduce experiments?"
```

With the two example records above, this command answers with the sentence from the first
abstract and cites that paper. It also prints an off-topic warning, because a two-paper corpus
shares few words with the question. That is expected here.

A relative `AISCI_CORPUS` path is read from the current directory. CSV files are not read. If
a file named `NAME.json` does not exist, the name stands for the numbered files
`NAME-0001.json`, `NAME-0002.json`, ... beside it, read in order. The loader is
[`phase0/aiscience/knowledge/ingest.py`](phase0/aiscience/knowledge/ingest.py).

## Configuration

Every setting is an environment variable. At start, the platform also reads a `.env` file in
the working directory, or the file named by `AISCI_ENV_FILE`. A variable that is already set in
the environment wins over the file. `aiscience info` prints the configuration that took effect.

The main settings each take one value from a fixed list. Each one is checked at start, and an
unknown value stops the start with an error:

| Variable | Selects | Values (default first) |
|---|---|---|
| `AISCI_LLM` | language model | `stub`, `ollama`, `vllm`, `custom`, and the external presets `openai`, `anthropic`, `openrouter`, `groq`, `together`, `deepseek` |
| `AISCI_EMBED` | embedder | `stub`, `sentence`, `api`, `ollama` |
| `AISCI_VERIFY` | claim checker | `stub`, `llm` (refused when `AISCI_LLM=stub`), `nli` |
| `AISCI_RERANK` | reranker | `none`, `cross-encoder` (aliases `ce`, `bge`) |
| `AISCI_STORE` | vector store | `memory`, `qdrant` |
| `AISCI_SIM` | simulator | `stub`, `rdkit`, `shape`, `vina`, `lwe` |
| `AISCI_FINAL_SORT` | order of the final passages | `relevance`, `blend` |

What the less obvious values mean:

- `vllm`, `custom`: an OpenAI-compatible server that you run yourself.
- `sentence`: a local sentence-transformers model.
- `api`: an OpenAI-compatible embeddings endpoint. `ollama` is another name for it.
- `qdrant`: a Qdrant database.
- `blend`: order the passages by a mix of the fusion (or reranker) score and the relevance score.

Where your data goes depends on the model endpoint. An endpoint counts as local when its host
is `localhost`, `host.docker.internal`, a private address, or a host listed in
`AISCI_LOCAL_HOSTS`. Every other endpoint counts as external. An external language-model
endpoint requires `AISCI_LLM_API_KEY`, and the command line and the browser interface then say
that data leaves the machine. The external presets are opt-in. They send your questions and
the passages found to a third party.

To run on local models with [Ollama](https://ollama.com), see
[`phase0/README.md`](phase0/README.md#connect-a-local-model-ollama). The full list of variables
is in the docstring of [`phase0/aiscience/config.py`](phase0/aiscience/config.py) and in
[`phase0/.env.example`](phase0/.env.example). Containers and the compose stack are covered in
[`DEPLOY.md`](DEPLOY.md).

## Measured results

The numbers in the table were measured on 2026-11-26, except the test suite, which was run on
2026-11-30. All runs used the stub models: no language model, the stub embedder and the stub
claim checker. The corpus was the copy with abstracts: 67,708 papers (67,086 of them with an
abstract) and 191,492 passages. That copy is not redistributed; rebuild it as described under
[Rebuild the abstracts](#rebuild-the-abstracts). The numbers test the pipeline and guard against
regressions. They say little about answer quality with real models.

Run each command from `phase0/` with the virtual environment active. The test suite needs more
packages: `pip install -e "./phase0[dev,serve,store,chem,api]"` from the repository root. The
evaluation scripts add entries to the run log in the data directory; set `AISCI_DATA_DIR` to a
scratch directory to keep them apart.

| Check | Command | Result |
|---|---|---|
| Test suite | `python3 -m pytest tests -q -p no:cacheprovider` | 2,867 passed, 1 skipped, 2 min 35 s on 4 CPU cores (extras `dev,serve,store,chem,api`, with node and Playwright installed) |
| Answer integrity | `python3 eval/run_grounding_check.py` | 16/16 answers cite their sources, are logged and pass the claim check. 5/5 adversarial cases are handled (no shared words, negated copy, changed number, wrong citation, added words). 2/2 degenerate inputs are handled. |
| Topical relevance | same command | The top result is in the expected category for 15/16 questions (16/16 within the top 5). Mean relevance of the top result: 9.02 of 10. |
| Landmark retrieval | `python3 eval/run_probes.py` | The exact landmark paper is at rank 1 for 10/10 queries made of its title words and for 0/5 paraphrased queries. A paper on the right concept is at rank 1 for 12/15 queries and in the top 5 for 15/15. |
| Robustness and configuration | `python3 eval/robustness_battery.py`, `python3 eval/config_matrix.py` | Both pass; 26 configurations, 0 failed. |
| False-discovery control | `python3 eval/benchmark_program.py` | In 200 runs on a landscape where every claim is false, 1 run promoted a claim: 0.005 (Wilson 95% interval 0.001 to 0.028), against the limit q = 0.1. On the structured landscape: 0 false promotions over 20 seeds at 1 to 8 rounds, with power 0.41 to 0.43. |

On the public, title-only copy (67,708 passages), two of these checks fail:

- `run_grounding_check.py` exits with a failure. The top result is in the expected category for
  13/16 questions and the mean top-result relevance is 8.25, which is below the script's
  regression floor. Its changed-number test also needs a passage that contains a percentage,
  and titles do not supply one.
- `robustness_battery.py` fails because, on titles alone, `hypothesize` returns no grounded
  hypothesis for its reference query.

Both pass again once the abstracts are rebuilt.

Measurements with real embedders and rerankers are in
[`architecture/26`](architecture/26-real-embedder-and-reranker-measured.md). The conformal
calibration is in [`architecture/20`](architecture/20-phase1.4-conformal-calibration.md).

## Limits

These are the standing limits from
[`architecture/11`](architecture/11-open-problems-and-limits.md), with their ids, followed by
four limits of the current code.

- **A1. In silico is not reality.** A promoted claim says that the simulator ranks A above B. The
  default simulator is a placeholder, and `rdkit` computes drug-likeness properties, not
  activity. Promoted research claims stay pending until a person records a decision with
  `aiscience review`. The other commands end with a reminder that a person must review the
  result.
- **A2. Parallel search inflates false discoveries.** The gates correct for the tests inside one
  run. In the research program and the federated ledger, they also correct across all runs that
  share a ledger. They do not correct for tests run outside the ledger, and the federated
  default assumes that the site tests are independent.
- **B1. The belief model needs coordinates.** The Gaussian-process belief and the selection rule
  work over a fixed list of candidates with a measurable objective. Open-ended hypotheses in
  free text have no such list. For them, the platform is a retrieval and drafting assistant.
- **Grounding is not usefulness.** The claim check shows that a sentence matches its cited passage.
  It cannot tell whether the passage answers the question. With the stub models on the copy
  with abstracts, `aiscience ask "How can Bayesian optimization speed up experiments?"` reports
  100% grounding. Alongside relevant papers, it also cites one on adversarial suffixes for
  language-model jailbreaks, because that paper shares the words "Bayesian optimization".
- **Paraphrased questions miss exact papers.** With the stub models, none of the 5 paraphrased
  probes returns its landmark paper at rank 1 (see [Measured results](#measured-results)).
- **Federated privacy covers candidates only.** The `--private` policy withholds candidate
  structures. The
  differential-privacy and secure-aggregation functions in
  [`federated/privacy.py`](phase0/aiscience/federated/privacy.py) are not used by any run.
- **The server is a single process.** The index and the job queue live in it, and research runs
  lock the data directory. Run one server worker per data directory.

## Collecting papers

[`collect_papers.py`](collect_papers.py) builds and extends the corpus from arXiv, OpenAlex,
PubMed, bioRxiv, medRxiv, Semantic Scholar and Crossref. It needs no API key. It starts from
the stored corpus and merges new records into it. Run it from the repository root:

```bash
AI4SCI_OFFLINE=1 python3 -u collect_papers.py                    # rewrite papers.csv, categories and README from the stored records; no network
AI4SCI_REFETCH_ABSTRACTS=empty python3 -u collect_papers.py      # fetch missing abstracts by stored identifier (network)
AI4SCI_REFETCH_ABSTRACTS=all python3 -u collect_papers.py        # fetch again every abstract whose record has an identifier (network)
python3 -u collect_papers.py                                     # a collection run (network)
```

The collector sends no contact address to the paper services unless you set `AI4SCI_CONTACT`.
The public services limit the request rate; arXiv requests are spaced 8 seconds apart by
default (`AI4SCI_ARXIV_SLEEP`). The remaining options are listed in the docstring at the top of
the script. `python3 tools/export_public_corpus.py --out DIR` writes the public copy without
abstracts.

## Repository layout

| Path | Contents |
|---|---|
| [`phase0/`](phase0/) | the `aiscience` package, its tests and evaluation scripts ([`phase0/README.md`](phase0/README.md)) |
| [`papers/`](papers/) | corpus files, `papers.csv`, a reading list per category, `categories.json` and, where present, author collections |
| [`collect_papers.py`](collect_papers.py) | the corpus collector |
| [`tools/`](tools/) | `export_public_corpus.py` and `build_public_tree.sh`, which write the public copy |
| [`architecture/`](architecture/) | design documents 00 to 26, each dated; start at [`architecture/README.md`](architecture/README.md) |
| [`discoveries/`](discoveries/) | a worked example: a write-up of the lattice-cryptanalysis study run with the `lwe` simulator |
| [`docs/figures/`](docs/figures/) | the figures in this README |
| [`Dockerfile`](Dockerfile), [`phase0/docker-compose.yml`](phase0/docker-compose.yml) | container image and self-hosted stack ([`DEPLOY.md`](DEPLOY.md)) |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | contributor guide |
| [`CHANGELOG.md`](CHANGELOG.md) | release notes |

## License

Code: Apache License 2.0 (see [`LICENSE`](LICENSE)).

Corpus: the compilation (selection, categories, landmark list) is dedicated to the public domain
under CC0 1.0. The public copy holds bibliographic metadata only; abstracts are not included.
See [`papers/DATA-NOTICE.md`](papers/DATA-NOTICE.md) for source credits and how to rebuild
abstracts locally.

Models are not distributed with this repository. The `ollama` preset defaults to
`qwen2.5:3b-instruct`, which is distributed under the Qwen Research License (non-commercial).
Choose a model with a different license for commercial use.
