<h1>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/banner-dark.svg">
  <img src="docs/figures/banner-light.svg" width="100%" alt="AI-for-Science Platform. Cited answers from 67,717 papers; every sentence is checked against the passage it cites.">
</picture>
</h1>

A research tool that runs on your own computer and, by default, needs no network connection, API
key or model download. It answers questions from a local collection of about 67,700 scientific
papers, cites a passage for every sentence and checks each sentence against the passage it cites.
It also runs simulated screening loops that rank candidates, such as molecules, by a computed score
and report a winner only when it passes a statistical test.

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#encryption-and-post-quantum-cryptography">Encryption &amp; PQC</a> ·
  <a href="#use-your-own-papers">Use your own papers</a> ·
  <a href="#measured-results">Measured results</a> ·
  <a href="#limits">Limits</a>
</p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/ask-demo-dark.gif">
  <img src="docs/figures/ask-demo-light.gif" width="100%" alt="The Ask screen. A question about Bayesian optimization for materials discovery is typed and sent. Six quoted passages from six papers appear, each labelled P1 to P6, next to a panel giving the best match, the warnings and how the answer was checked, followed by the list of cited sources.">
</picture>

<sub>Ask with the default stub models, on the corpus with abstracts rebuilt. The answer is quoted
sentences; a connected language model writes its own text and is held to the same check.</sub>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/screens-dark.png">
  <img src="docs/figures/screens-light.png" width="100%" alt="Three screens side by side. Hypothesize: findings to test, each with a score, novelty, feasibility and supporting papers. Knowledge: counts of tested claims, refuted claims and candidates, and the best candidates for each domain. Library: the newest papers in the Chemistry, Catalysis and Materials category.">
</picture>

<sub>Hypothesize, Knowledge and Library.</sub>

## What you can do

- Ask a question and get an answer in which every sentence cites a passage from a paper.
- Generate hypotheses, each tied to passages in the papers.
- Screen candidates on a simulator and report a winner only if it passes a statistical test.
- Map where an attack on lattice cryptography stops working, and how far that frontier sits from
  a standardised parameter set ([`aiscience boundary`](#encryption-and-post-quantum-cryptography)).
- Use your own papers in place of the included collection.

Technically, it is a retrieval-augmented generation (RAG) system with per-sentence citation checks,
plus Bayesian-optimization loops under false-discovery control. Unfamiliar words are defined in
[Terms used in this README](#terms-used-in-this-readme).

The code is the Python package `aiscience` in [`phase0/`](phase0/) (version 0.0.1, Python 3.11 or
later), with a command line, an HTTP API and a browser interface served by the API.
[Repository layout](#repository-layout) lists the rest.

## Before you start

- The public copy of the papers has titles and metadata only; the abstracts were removed for
  licensing reasons. Its answers are lists of relevant titles until you
  [rebuild the abstracts](#rebuild-the-abstracts).
- The default models are **stub models**: built-in stand-ins that need nothing installed and do not
  understand text. Answers are quoted sentences, and relevance and the claim check are word overlap.
  Real models are switched on with environment variables (see [Configuration](#configuration)).
- Every screening result comes from a simulator, by default a placeholder that returns a
  pseudo-random score per candidate.
- It is not a hosted service and has no user accounts. Without the optional shared bearer token
  `AISCI_API_TOKEN`, the API trusts whoever can reach it.

## Quick start

From the repository root, in a Linux or macOS shell:

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -e "./phase0[api]"
cd phase0
uvicorn aiscience.api:app --port 8080
```

Keep the `-e` (editable install): the package finds the default corpus relative to its own source
files, so any other install needs `AISCI_CORPUS` set. The same steps with
[uv](https://docs.astral.sh/uv/) are in [`phase0/README.md`](phase0/README.md#install-and-run).

Open http://localhost:8080, choose the Ask screen and type a question. The other screens are
Hypothesize, Research, Library, Knowledge and About. Ctrl+C stops the server.

On start, the server warns that `AISCI_API_TOKEN` is not set. This is expected, because it listens
only on 127.0.0.1; set a token before you expose it to a network. It then builds the search index
in the background, which takes about 3 seconds on the public copy on 4 CPU cores and ends with a
log line like `ready in 2.9 s`. Until then the page shows "indexing corpus…" and `GET /health`
answers 503 with the build's progress; afterwards it answers 200 with the active configuration and
the corpus size. `GET /livez` answers 200 as soon as the process runs (see
[DEPLOY.md](DEPLOY.md#start-up-and-health-checks)). The index is saved in the data directory,
`.aiscience` in the directory you start from (here `phase0/.aiscience`; set `AISCI_DATA_DIR` to
change it), so later starts are faster.

### Command line

The same install gives you the `aiscience` command. Run it from `phase0/` with the virtual
environment active (without installing, use `PYTHONPATH=. python3 -m aiscience.cli`, which needs
only `numpy`).

```bash
aiscience info                                      # active models and corpus size
aiscience ask "How can Bayesian optimization speed up experiments?"
aiscience hypothesize "discover a better battery electrolyte" -n 5
aiscience discover quality                          # one screening loop on the configured simulator
aiscience research "find better candidates"         # test built-in claims in three domains, 3 rounds by default
aiscience federated --private                       # three simulated sites, one shared ledger
aiscience help research                             # help for one command
```

`ask` and `hypothesize` build the search index on first use, or reuse the server's when the data
directory is the same. The goal you give `research` does not choose what is tested; the claims come
from each domain's built-in candidates. `campaign` screens several domains in one run, and `log`
shows the latest audit-log entries. `review` records a human decision on a claim that passed the
statistical tests of `research` (a *promoted* claim): `aiscience review --list` shows the claims
waiting for one, and `aiscience review <entry-id> --approve` (or `--reject`) records it.

### What the title-only copy means

With the stub models, an answer quotes sentences from the passages found, and in the public copy
those are titles. The `ask` example above returns six relevant, cited titles and explains nothing.
The `hypothesize` example prints `No grounded hypotheses (no relevant evidence).`, because the stub
generator skips passages that are only a title. `discover`, `research`, `campaign` and `federated`
do not read the papers by default and behave the same on both copies.

### Rebuild the abstracts

The collector can fetch the abstracts again by each record's stored identifier (arXiv id, PubMed
id, DOI). It needs network access but only the Python standard library. From the repository root:

```bash
AI4SCI_DEADLINE=7200 AI4SCI_REFETCH_ABSTRACTS=all python3 -u collect_papers.py
```

A run stops after `AI4SCI_DEADLINE` seconds (540 by default). The services limit the request rate,
and the arXiv part alone takes about an hour. Collector variables start with `AI4SCI_`, package
variables with `AISCI_`. To continue an interrupted run, use `AI4SCI_REFETCH_ABSTRACTS=empty`
(records whose abstract is still blank) and repeat until the collector reports no unsearched
records. The next start builds a new index. Details and each source's terms are in
[`papers/DATA-NOTICE.md`](papers/DATA-NOTICE.md#rebuilding-the-abstracts-locally).

## Terms used in this README

| Term | Meaning here |
|---|---|
| Corpus | The collection of paper records the platform searches. |
| Passage | A piece of a paper indexed on its own: the title, or part of the abstract. Program output calls it a chunk. |
| Stub model | A built-in stand-in for a real model, for testing the pipeline. |
| Embedding | A list of numbers representing a text, so that texts with similar meaning can be found. |
| BM25 | A standard keyword-search formula. A passage scores higher when it contains the question's rarer words more often. |
| Reciprocal-rank fusion | A way to merge two ranked lists: each passage gets 1/(60 + rank) from each list, and the two values are added. |
| Grounding | The share of an answer's sentences that the passage they cite supports. |
| In silico | Computed in software, not measured in a laboratory. |
| Candidate | One item being compared, for example a molecule. |
| Objective | The score a candidate is ranked by, for example `quality`. |
| Oracle | The program that measures a candidate and returns a score; here always a simulator. |
| Random seed | The number that starts a random-number generator; another seed gives another simulated measurement. |
| Replicate | One repeat of a measurement with a different random seed. |
| Held-out seeds | Seeds not used in the first test, on which a claim is tested again. |
| p-value | The probability of a result at least this strong if there were no real difference. Smaller is stronger evidence. |
| Statistical gate | A test a result must pass before it is reported as a finding. |
| Ledger | A file that records every claim tested so far and its result. |
| False-discovery rate (FDR) | The expected share of accepted claims that are in fact false. |
| Benjamini-Hochberg | A standard procedure that picks which of many tested claims to accept while keeping the false-discovery rate below a chosen limit q. |
| Bonferroni correction | A correction for many comparisons: each p-value is multiplied by the number of comparisons. Stricter than Benjamini-Hochberg. |
| Conformal band | An interval, computed from repeat measurements of other candidates, for how far a repeat measurement is expected to fall from the estimate. |
| Promoted, unsupported, refuted | Promoted: passed the test and the repeat test. Unsupported: not significant with the measurements so far. Refuted: failed the repeat test. |

## How it works

### Answering a question

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/hybrid-retrieval-dark.svg">
  <img src="docs/figures/hybrid-retrieval-light.svg" alt="A question is searched by vector similarity and by BM25; the two ranked lists are fused by reciprocal rank, each candidate passage is scored for relevance, and six passages from six different papers are kept.">
</picture>

Each paper is split into passages: the title and one or more pieces of the abstract. A question is
searched by comparing embeddings and with BM25, and reciprocal-rank fusion merges the two lists.
Each merged passage gets a relevance score from 0 to 10, and the platform keeps at most six, no more
than one per paper. If the best scores below 3, it answers that the corpus has no
sufficiently relevant evidence. An optional cross-encoder (`AISCI_RERANK`, off by default) can
reorder the merged list; it reads the question and a passage together and scores the pair. Code:
[`retrieval.py`](phase0/aiscience/knowledge/retrieval.py),
[`store.py`](phase0/aiscience/knowledge/store.py).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/claim-verification-dark.svg">
  <img src="docs/figures/claim-verification-light.svg" alt="Four answer sentences are each compared with the passage they cite. One matches and is marked supported; one states a different percentage, one is negated by its passage, and one cites the wrong passage, and those three are marked unverified.">
</picture>

Each sentence of the answer is checked against the passage it cites. A sentence that fails stays in
the answer, listed as unverified. **Grounding**, the share of sentences their cited passage
supports, measures faithfulness to the passages, not whether the answer is correct or relevant.

`AISCI_VERIFY` selects the checker. `stub` (the default) compares words, with extra guards for a
changed number and a negation. `llm` asks the configured language model whether the passage
supports the sentence. `nli` uses a natural-language-inference cross-encoder, a model trained to
decide whether one text follows from another. Code:
[`citations.py`](phase0/aiscience/knowledge/citations.py),
[`verifier.py`](phase0/aiscience/models/verifier.py).

### Screening candidates on a simulator

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/discovery-loop-dark.svg">
  <img src="docs/figures/discovery-loop-light.svg" alt="Sixteen candidates start with the same wide uncertainty. Four are measured, the model then picks the eight most promising unmeasured ones, then the last four. Each measurement narrows that candidate's interval. One candidate predicted at 0.76 measures 0.05. The final lead is too small to pass the statistical gate.">
</picture>

`aiscience discover` runs an active-learning loop, which chooses what to measure next. A belief
model keeps an estimate and an uncertainty for each candidate. Each round measures, three times
each, the candidates whose estimate plus uncertainty is highest. At the end the loop reports the top
candidate and a statistical gate: is its lead over the runner-up larger than chance, after
correcting for the number of candidates compared? If not, the output says "no discovery" and calls
the result a screening ranking.

The figure is a run of `AISCI_SURROGATE=gp AISCI_SEED_SIZE=4 aiscience discover quality` on the 16
built-in candidates: 48 evaluations, and the leader did not pass the gate (corrected p = 1).

<details>
<summary>Details of the loop and the simulators</summary>

- Belief model: by default an independent estimate per candidate. With `AISCI_SURROGATE=gp` it is a
  Gaussian process with a Tanimoto kernel (a similarity measure for molecules), which also predicts
  candidates that have not been measured.
- Selection rule: the upper confidence bound, mean + 1.0 × standard deviation.
- Measurements run in parallel through a scheduler that caches each result by a hash of its content.
- Gate: a one-sided Welch t-test (a test for a difference between two means) of the winner against
  the runner-up, with a Bonferroni correction for the number of candidates compared.
- When enough replicates exist, a split-conformal band gives the expected spread of a repeat
  measurement (90% band).
- Code: [`loop.py`](phase0/aiscience/discovery/loop.py),
  [`conformal.py`](phase0/aiscience/discovery/conformal.py).

Select the simulator with `AISCI_SIM`:

| Value | What it computes |
|---|---|
| `stub` (default) | The placeholder: a pseudo-random score per candidate. |
| `rdkit` | Three 0-to-1 scores from the RDKit chemistry library: QED (drug-likeness); logP, how fat-soluble the molecule is (best at 2.5 by default); and molecular weight (full score up to 500 daltons). Install with `pip install -e "./phase0[chem]"`. |
| `shape` | 3D shape overlap with a reference molecule. Also uses RDKit. |
| `vina` | Docking: a simulated fit of a molecule into a protein. Needs the `vina` and `meeko` packages, which you must install yourself. |
| `lwe` | Learning-With-Errors attack configurations. The default build scores them with a placeholder formula; a real brute-force search over sparse secrets ships too, and `aiscience boundary` chooses between them. See [Encryption and post-quantum cryptography](#encryption-and-post-quantum-cryptography). |

</details>

### Encryption and post-quantum cryptography

People ask whether AI is going to break encryption. That is a measurable question — how far does an
attack reach over a parameter space — and this is the screening loop pointed at it.

`aiscience boundary` maps the crack/safe frontier of an attack on Learning With Errors, the lattice
problem under ML-KEM and ML-DSA. It spends its budget on the configurations whose outcome is least
certain, then reports a critical secret weight for each dimension, with the crackable set chosen
under false-discovery control:

```bash
cd phase0
PYTHONPATH=. python3 -m aiscience.cli boundary --n 24,32,48 --h 1-5 --beta 5 \
    --attack baseline --budget 180 --batch 3 --margin
```

```
  frontier (per config group: n -> critical h, bracketed by last-crack / first-safe):
    n=24,beta=5               h*≈4.7 in (4, 5)
    n=32,beta=5               h*≈3.9 in (3, 4)
    n=48,beta=5               h*≈3.6 in (3, 4)

attack-reach margin: brute-force sparse-secret search, budget 5000*beta, 180 evaluations, crack threshold 0.50
  confirmed reach: n=48, secret weight h=4 (8.3% of n, binary secret) over 10 confirmed config(s)
  5 config(s) in the pool were not confirmed crackable and bound nothing; they are unsupported, not safe
    reference               dimension      secret weight   in reach?
    ML-KEM-512                 10.7x short    88.0x short  no  (secret is not sparse)
    ML-KEM-768                 16.0x short   120.0x short  no  (secret is not sparse)
    ML-DSA-44                  21.3x short   204.8x short  no  (secret is not sparse)
```

`--margin` is the part that answers the question. It reports the gap to each standardised parameter
set in **two** directions, because they are not interchangeable: the attacks in this literature need
a *sparse* secret, while the standardised secrets are dense — ML-KEM draws every coefficient from a
centred binomial distribution (about two thirds non-zero) and ML-DSA uniformly from [−η, η] (four
fifths or more). Closing the dimension gap alone would not bring either within reach: the attack
class does not apply to a dense secret at any dimension. Which of the two gaps would have to move is
the useful thing to know.

The reach is what the run **confirmed**: configurations that cleared the threshold under
Benjamini-Hochberg over the pool, never ones whose average merely looks crackable. A run that
confirms nothing reports no gap at all rather than an encouraging-looking number.

What this is not: a hardness estimate, a security margin, or a statement about any deployed scheme. A
factor here is a ratio of parameters and does not convert to bits. The attack that ships is a
brute-force search that succeeds only on toy parameters, and a configuration it did not crack is
unsupported at that budget, not safe. The default `--attack proxy` runs no attack at all — it
evaluates a formula — so a frontier from it is evidence about the formula.

The corpus category `35_post-quantum-cryptography` carries the literature: schemes and parameters,
classical, quantum and machine-learning attack cost, side channels and faults, and the defensive side
— masking, constant-time implementation, formal verification, hybrid key exchange and migration.
It holds 13 curated landmark papers and is thin until you
[run a collection](#collecting-papers).

Start at [`discoveries/pqc-research/RESEARCH-GUIDE.md`](discoveries/pqc-research/RESEARCH-GUIDE.md);
the design and the dual-use position are in
[`architecture/27`](architecture/27-cryptography-and-pqc-research-track.md).

### The research program and false-discovery control

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/fdr-ledger-dark.svg">
  <img src="docs/figures/fdr-ledger-light.svg" alt="P-values of 24 tested hypotheses sorted by rank against the Benjamini-Hochberg line, which gets shallower as more hypotheses are tested. Seven fall under the line; each is re-tested on held-out seeds; six pass and are promoted, one fails and is marked refuted.">
</picture>

`aiscience research` tests claims of the form "A scores higher than B on objective O" in three
built-in domains: chemistry, an optimization benchmark and peptide hydrophobicity. It stops after 3
rounds, 2,000 simulator evaluations or 10 minutes, whichever comes first. Each round proposes
claims, drops duplicates and tests them on the simulator, and every result goes into the hypothesis
ledger, a file kept between runs.

Benjamini-Hochberg at q = 0.1 is applied to every hypothesis in the ledger, not to each round, so
each new claim raises the bar for the rest. A claim that passes is tested again on held-out seeds
and promoted only if that test also passes (p ≤ 0.05). See
[`program.py`](phase0/aiscience/platform/program.py),
[`ledger.py`](phase0/aiscience/reasoning/ledger.py) and
[`architecture/23`](architecture/23-multiagent-research-program.md).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/knowledge-compounding-dark.svg">
  <img src="docs/figures/knowledge-compounding-light.svg" alt="Six tested chemistry claims from one run are written into a graph of candidates. Five promoted claims give their two candidates a score, the mean of their held-out scores; the refuted claim is stored without a score. The two scored candidates head the candidate list of the next run.">
</picture>

Promoted and refuted claims are written to a knowledge graph, `kg.json` in the data directory. Only
promoted claims score their candidate: the mean of its held-out measurements across those claims
(or of its screening measurements when no held-out run exists). The next run puts scored candidates
first. See [`knowledge_graph.py`](phase0/aiscience/platform/knowledge_graph.py).

### Federated screening across sites

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/federated-frontier-dark.svg">
  <img src="docs/figures/federated-frontier-light.svg" alt="Three sites each test their own candidates. Each sends one record across a trust boundary containing a hashed claim id, a p-value, a score and an accepted flag, while the candidate itself stays behind. The consortium ranks the three p-values against a false-discovery threshold; two pass and are listed for human review.">
</picture>

`aiscience federated` simulates several sites, such as laboratories that do not share their
candidates, in one process with one shared oracle. Each site screens its own part of a candidate
pool and exports one record per finding; with `--private` the record leaves out the candidate. A
shared ledger applies Benjamini-Hochberg at q = 0.05 to every claim the sites report, assuming by
default that their tests are independent. Sites that share a measurement method, as the built-in
ones do, are not: pass `--dependence arbitrary`, which combines a claim's p-values with a
Bonferroni correction and uses Benjamini-Yekutieli, a stricter version of Benjamini-Hochberg that
stays valid when tests depend on each other. See
[`phase0/aiscience/federated/`](phase0/aiscience/federated/) and
[`architecture/19`](architecture/19-phase3-federated.md).

### The corpus

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/corpus-assembly-dark.svg">
  <img src="docs/figures/corpus-assembly-light.svg" alt="Six paper sources feed a merge step that deduplicates by DOI, then arXiv id, then PMID, then normalized title, and writes 67,717 papers into seven files of at most 10,000.">
</picture>

The corpus holds 67,717 papers in 35 categories, including 67 hand-picked, widely cited landmark
papers. The records are in seven files, `papers/papers-0001.json` to `papers-0007.json` (10,000
each, 7,708 in the last); the program refers to them by the single name `papers/papers.json`. By
first source: arXiv 41,825; PubMed 13,470; OpenAlex 9,175; bioRxiv 2,402; medRxiv 791; hand-curated 54.

The public copy's index has 67,717 passages, one title per paper. In the copy with abstracts, which
is not redistributed, 67,086 records have an abstract and the stub-model index has 191,492 passages.
[`papers/README.md`](papers/README.md) is a generated overview of the corpus.

## Use your own papers

A corpus is a JSON array of paper records, or an object that wraps the array under `papers`,
`records`, `data` or `results`. Only `title` is required:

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
| `doi`, `arxiv_id` | Identity of the paper: the arXiv id, else the DOI, else a hash of the title. Duplicates are skipped. |
| `categories` (list), `citations` (integer), `source` | Metadata for the Library screen. |

Set `AISCI_CORPUS` to the file, and give each corpus its own data directory so that their indexes,
logs, ledgers and knowledge graphs do not mix:

```bash
AISCI_CORPUS=/path/to/my-papers.json AISCI_DATA_DIR=/path/to/my-data aiscience ask "How does active learning reduce experiments?"
```

With the two example records, it answers with the first abstract's sentence, cites that paper and
warns that the answer may be off-topic, as expected from a two-paper corpus.

A relative `AISCI_CORPUS` path is read from the current directory. CSV is not read. If `NAME.json`
does not exist, the name stands for the numbered files `NAME-0001.json`, `NAME-0002.json`, ...
beside it, read in order. The loader is [`ingest.py`](phase0/aiscience/knowledge/ingest.py).

## Configuration

Every setting is an environment variable. At start, the platform also reads a `.env` file in the
working directory, or the file named by `AISCI_ENV_FILE`; a variable already set in the environment
wins. `aiscience info` prints the configuration in effect.

An unknown value for any of these main settings stops the start with an error:

| Variable | Selects | Values (default first) |
|---|---|---|
| `AISCI_LLM` | language model | `stub`, `ollama`, `vllm`, `custom`, and the external presets `openai`, `anthropic`, `openrouter`, `groq`, `together`, `deepseek` |
| `AISCI_EMBED` | embedder | `stub`, `sentence`, `api`, `ollama` |
| `AISCI_VERIFY` | claim checker | `stub`, `llm` (refused when `AISCI_LLM=stub`), `nli` |
| `AISCI_RERANK` | reranker | `none`, `cross-encoder` (aliases `ce`, `bge`) |
| `AISCI_STORE` | vector store | `memory`, `qdrant` |
| `AISCI_SIM` | simulator | `stub`, `rdkit`, `shape`, `vina`, `lwe` |
| `AISCI_FINAL_SORT` | order of the final passages | `relevance`, `blend` |

`vllm` and `custom` mean an OpenAI-compatible server you run yourself. `sentence` is a local
sentence-transformers model. `api` is an OpenAI-compatible embeddings endpoint; `ollama` is another
name for it. `blend` orders passages by a mix of the fusion (or reranker) score and relevance.

An endpoint is local when its host is `localhost`, `host.docker.internal`, a private address or a
host listed in `AISCI_LOCAL_HOSTS`, and external otherwise. An external language-model endpoint
requires `AISCI_LLM_API_KEY`, and the command line and browser interface then warn that data leaves
the machine. The external presets are opt-in: they send your questions and the passages found to a
third party.

For local models with [Ollama](https://ollama.com), see
[Connect a local model (Ollama)](phase0/README.md#connect-a-local-model-ollama). Every variable is
listed in [`phase0/.env.example`](phase0/.env.example), and most are explained in the docstring of
[`config.py`](phase0/aiscience/config.py). Containers are covered in [`DEPLOY.md`](DEPLOY.md).

## Measured results

The table was measured on 2026-11-26, except the test suite (2026-12-01). All runs used the stub
models on the corpus with abstracts (191,492 passages). The numbers test the pipeline and guard
against regressions; they say little about answer quality with real models.

Run the commands from `phase0/`. The test suite needs
`pip install -e "./phase0[dev,serve,store,chem,api]"` (from the repository root). The evaluation
scripts append to the run log, so point `AISCI_DATA_DIR` at a scratch directory.

| Check | Command | Result |
|---|---|---|
| Test suite | `python3 -m pytest tests -q -p no:cacheprovider` | 2,984 passed, 1 skipped, 4 min 15 s on 4 CPU cores (extras `dev,serve,store,chem,api`, with node and Playwright installed) |
| Answer integrity | `python3 eval/run_grounding_check.py` | 16/16 answers cite their sources, are logged and pass the claim check. 5/5 adversarial cases are handled (no shared words, negated copy, changed number, wrong citation, added words). 2/2 degenerate inputs are handled. |
| Topical relevance | same command | The top result is in the expected category for 15/16 questions (16/16 within the top 5). Mean relevance of the top result: 9.02 of 10. |
| Landmark retrieval | `python3 eval/run_probes.py` | The exact landmark paper is at rank 1 for 10/10 queries made of its title words and for 0/5 paraphrased queries. A paper on the right concept is at rank 1 for 12/15 queries and in the top 5 for 15/15. |
| Robustness and configuration | `python3 eval/robustness_battery.py`, `python3 eval/config_matrix.py` | Both pass; 26 configurations, 0 failed. |
| False-discovery control | `python3 eval/benchmark_program.py` | In 200 runs on a landscape where every claim is false, 1 run promoted a claim: 0.005 (Wilson 95% interval 0.001 to 0.028), against the limit q = 0.1. On the structured landscape: 0 false promotions over 20 seeds at 1 to 8 rounds, with power 0.41 to 0.43. |

On the public copy, `run_grounding_check.py` and `robustness_battery.py` recognize it by its
`PUBLIC_EXPORT.json` marker and switch to checks calibrated for titles. The top result is then in
the expected category for 13/16 questions, with a mean top-result relevance of 8.25 (title-only
floors: 13/16 and 7.9), and `robustness_battery.py` expects `hypothesize` to return nothing. Both
pass.

Real embedders and rerankers are measured in
[`architecture/26`](architecture/26-real-embedder-and-reranker-measured.md), the conformal
calibration in [`architecture/20`](architecture/20-phase1.4-conformal-calibration.md).

## Limits

A1, A2 and B1 are the standing limits from
[`architecture/11`](architecture/11-open-problems-and-limits.md); the rest come from the current
code.

- A1, in silico is not reality. A promoted claim says the simulator ranks A above B, and `rdkit`
  computes drug-likeness properties, not activity. Promoted research claims stay pending until a
  person records a decision with `aiscience review`, and a laboratory must still test them.
- A2, parallel search inflates false discoveries. The gates correct for the tests in one run and,
  in the research program and the federated ledger, across all runs that share a ledger. They do
  not correct for tests outside the ledger, and the federated default assumes independent sites.
- B1, the belief model needs coordinates. The Gaussian-process belief and the selection rule need
  a fixed list of candidates with a measurable objective. For open-ended hypotheses in free text,
  the platform is a retrieval and drafting assistant.
- Grounding is not usefulness. With the stub models on the copy with abstracts,
  `aiscience ask "How can Bayesian optimization speed up experiments?"` reports 100% grounding and,
  next to relevant papers, cites one on adversarial suffixes for language-model jailbreaks, because
  it shares the words "Bayesian optimization".
- Paraphrased questions miss exact papers: none of the 5 paraphrased probes returns its landmark
  paper at rank 1 (see [Measured results](#measured-results)).
- Federated privacy covers candidates only. The differential-privacy and secure-aggregation
  functions in [`privacy.py`](phase0/aiscience/federated/privacy.py) are not used by the federated
  commands.
- The server is a single process. The index and the job queue live in it, and research runs lock
  the data directory. Run one server worker per data directory.

## Collecting papers

[`collect_papers.py`](collect_papers.py) builds and extends the corpus from arXiv, OpenAlex, PubMed,
bioRxiv, medRxiv, Semantic Scholar and Crossref, without an API key. It starts from the stored
corpus and merges new records into it, treating two records as the same paper when they share a
DOI, then an arXiv id, then a PubMed id, then a normalized title. Run it from the repository root:

```bash
AI4SCI_OFFLINE=1 python3 -u collect_papers.py                    # rewrite the outputs from the stored records, no network
AI4SCI_REFETCH_ABSTRACTS=empty python3 -u collect_papers.py      # fetch blank abstracts by stored identifier
AI4SCI_REFETCH_ABSTRACTS=all python3 -u collect_papers.py        # fetch every abstract again by stored identifier
python3 -u collect_papers.py                                     # a collection run
```

The collector sends no contact address to the paper services unless you set `AI4SCI_CONTACT`. arXiv
requests are spaced 8 seconds apart by default (`AI4SCI_ARXIV_SLEEP`). Other options are in the
docstring at the top of the script. `python3 tools/export_public_corpus.py --out DIR` writes the
public copy without abstracts.

## Repository layout

| Path | Contents |
|---|---|
| [`phase0/`](phase0/) | the `aiscience` package, its tests and evaluation scripts ([`phase0/README.md`](phase0/README.md)) |
| [`papers/`](papers/) | corpus files, `papers.csv`, per-category reading lists, `categories.json` and author collections where present |
| [`collect_papers.py`](collect_papers.py) | the corpus collector |
| [`tools/`](tools/) | `export_public_corpus.py` and `build_public_tree.sh`, which write the public copy |
| [`architecture/`](architecture/) | design documents 00 to 27, each dated; start at [`architecture/README.md`](architecture/README.md) |
| [`discoveries/`](discoveries/) | the cryptography track: a research guide, a reproduction runbook and a write-up of a lattice-cryptanalysis study ([`discoveries/pqc-research/RESEARCH-GUIDE.md`](discoveries/pqc-research/RESEARCH-GUIDE.md)) |
| [`Dockerfile`](Dockerfile), [`phase0/docker-compose.yml`](phase0/docker-compose.yml) | container image and self-hosted stack ([`DEPLOY.md`](DEPLOY.md)) |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | contributor guide |
| [`CHANGELOG.md`](CHANGELOG.md) | release notes |

## License

Code: Apache License 2.0 ([`LICENSE`](LICENSE)).

Corpus: the compilation (selection, categories, landmark list) is dedicated to the public domain
under CC0 1.0. [`papers/DATA-NOTICE.md`](papers/DATA-NOTICE.md) gives the source credits and how
to rebuild the abstracts locally.

No models are distributed here. The default model of the `ollama` preset has a non-commercial
license (see [Connect a local model (Ollama)](phase0/README.md#connect-a-local-model-ollama));
choose a differently licensed model for commercial use.
