# 16 — Real self-hosted models and the meaning-based trust layer

Status: design document written 2026-06-28; last revised 2026-11-26. The verifiers are implemented in
`phase0/aiscience/models/verifier.py` and claim checking with sentence-grounded attribution in
`phase0/aiscience/knowledge/citations.py`; the real-model measurements below date from 2026-06-28 to
2026-07-01 and were not repeated. The code is the source of truth.

This note records the first runs with real self-hosted models in place of the keyless stubs, the gap
in the trust layer those runs exposed, the fix, and what the measurements showed. All corpus figures in
the measurement sections refer to the corpus at the time (4,839 papers); the corpus now holds 67,708.

## Setup (June 2026)

Every model ran through a local Ollama server (OpenAI-compatible `/v1` API), with no API key and no data
leaving the machine:

| Slot | Model | Result |
|---|---|---|
| Embedder | `nomic-embed-text` (768 dimensions) | Worked. Indexed the corpus of the time (4,839 papers, 12,491 chunks) in about 123 s and persisted it to Qdrant. |
| LLM | `qwen2.5:3b-instruct` | Worked, with clean output. |
| LLM (rejected) | `qwen3-vl:4b` | Unusable. It is a thinking-only model: its reasoning fills a separate field and `content` stays empty even with `think: false`, and it was far too slow to score every passage. |

qwen2.5:3b-instruct is distributed under the Qwen Research License (non-commercial); choose a
differently licensed model for commercial use.

To reproduce the setup today: `ollama pull nomic-embed-text` and `ollama pull qwen2.5:3b-instruct`, then
run with `AISCI_LLM=ollama AISCI_EMBED=ollama AISCI_VERIFY=llm` (see `phase0/.env.example`).

## What the first numbers showed

| Eval (16 domain questions, corpus of 4,839 papers) | Stub models | nomic embedder, stub LLM | Real embedder and LLM |
|---|---|---|---|
| Domain category hit@1 | 81% | 88% | 94% |
| Grounding integrity | 16/16 | 16/16 | 5/16 |
| Dense exact-landmark hit@10 | 60% | 27% | not run |

Two findings came out of this table.

1. The exact-landmark dense probe is lexically biased. The stub embedder hashes tokens, which amounts to
   lexical matching, so it finds landmark papers from their own wording. Real `nomic` embeddings match by
   meaning, and on a corpus full of near-duplicates they rank relevant sibling papers ahead of the one
   labeled paper. The stub therefore "beats" nomic on that metric, which is an artifact. Domain relevance
   and reading the results of paraphrased queries are the better measures.

2. The integrity gate had been built for an extractive writer. Its `grounded` invariant required every
   answer token to appear verbatim in the cited passage. That is trivially true for the stub, which
   copies passage sentences, and impossible for an LLM that paraphrases faithfully. The real LLM also
   exposed a citation-format mismatch: it writes `(P1)` and the parser matched only `[P1]`. The first
   full-stack run scored 0/16 for these reasons, not because the answers were unfaithful.

## The fix: a swappable, meaning-based fact-checker

`phase0/aiscience/models/verifier.py` defines a `Verifier` selected by `AISCI_VERIFY`:

- `stub` (the default; keyless): the share of the claim's content words found in the passage, with a
  clause-scoped negation guard and a unit-scoped numeric contradiction guard. Adequate for extractive
  answers, lexically biased on paraphrase.
- `llm`: the configured self-hosted LLM rates support from 0 to 10 for each (claim, passage) pair. Any
  failure (an exception, an empty reply, no number, a number outside 0–10) scores 0.0 and is counted;
  the verifier fails closed and never falls back to token overlap. `AISCI_VERIFY=llm` with
  `AISCI_LLM=stub` is rejected at start-up (`config.py`, and `build_verifier` raises the same error),
  so the trust layer cannot silently become the stub. The 0.5 threshold is not calibrated.
- `nli`: a DeBERTa-class NLI cross-encoder (default `cross-encoder/nli-deberta-v3-small`, overridable
  with `AISCI_VERIFY_MODEL`) loaded lazily through sentence-transformers. It resolves the entailment
  class from the model's label map and refuses a checkpoint whose entailment class it cannot identify.

The verifier is wired through `Copilot`, `Retriever` and `verify_answer`. It judges each claim against
the cited hit's source text (`h.chunk.text`), never against the RCS summary: with a real LLM the summary
is that model's own unchecked output. The citation parser accepts `[P1]`, `(P1)`, groups such as
`[P1, P3]` and ranges such as `[P1-P3]`; a parenthesized group counts as a citation only when every
number in it names a retrieved passage, so "(p53)" stays prose.

The grounding eval (`eval/run_grounding_check.py`) gates on `verified`: every claim supported by its
cited passage according to the configured verifier. The verbatim `grounded` invariant is reported, and
gated only when the writer is the extractive stub. On 2026-11-26 the stub configuration scored 16/16 on
integrity (stub models, the private corpus of 67,708 papers with abstracts).

## The full real stack in June 2026

With real embeddings, the real LLM and the LLM judge, integrity was 5/16 (up from 0/16) and category
hit@1 was 94%. The remaining failures were limits of the small model:

- as a writer, `qwen2.5:3b` sometimes dropped a citation from a sentence (`all_cited` failed);
- as a judge, it was inconsistent on some faithful claims (`verified` failed).

Deterministic tests show the mechanism behaves as intended: a faithful paraphrase that the stub flags
is verified by a judge that rates it as supported, and an unsupported claim is still rejected.

## The NLI fact-checker (June 2026)

`AISCI_VERIFY=nli` ran `cross-encoder/nli-deberta-v3-small` through sentence-transformers. It was
measured in a clean virtual environment with `transformers==4.44.2`, `sentence-transformers==2.7.0` and
`numpy==1.26.4` (at the time `transformers` 5.12.x failed with `NameError: nn`). The `embed` extra in
`phase0/pyproject.toml` now requires `sentence-transformers>=3.0`, so these numbers were measured on a
version the project no longer installs; they have not been re-measured.

| Pair | NLI entailment |
|---|---|
| Faithful paraphrase | 0.907 |
| Directly supported | 0.991 |
| Contradiction ("does not improve" against "improves") | 0.000 |
| Unrelated | 0.000 |

The NLI checker was stricter than the LLM judge, and it showed that the 3B writer misattributes
citations. One answer sentence about a solution ("multiscale equivariant + active learning") was tagged
`[P1]`, but `[P1]` describes the problem ("struggle with organic systems"); NLI scored the pair 0.001,
correctly, while the LLM judge let such claims through. Integrity on the same 16 questions with the same
3B writer, by verifier:

| Verifier | Integrity | Note |
|---|---|---|
| Stub (extractive answers) | 16/16 | The stub writer quotes passages verbatim. |
| LLM judge (qwen2.5:3b) | 5/16 | Passes some misattributed claims. |
| NLI (DeBERTa) | 0/16 | Rejects every misattributed citation. |

Category hit@1 stayed at 94% throughout. The stricter the checker, the more of the small writer's
misattributed citations it rejected, which locates the limit in the writer, not the verifier.

## Sentence-grounded attribution

`verify_answer(..., attribute=True)` in `phase0/aiscience/knowledge/citations.py`, called from
`Retriever.answer`, re-cites each sentence to a passage that supports it. A small self-hosted writer is
good at prose and poor at picking the exact passage, while a meaning-aware checker can tell which
passage supports a sentence. Letting the checker repair citations turns a misattributed but grounded
claim into a fixable citation, without a larger model.

Per sentence:

1. Score the claim against its cited passages. If one clears the threshold, the citation is
   `cited_precise`.
2. Otherwise, and only when the verifier is meaning-aware (`llm` or `nli`) and the first check did not
   error, score the claim against the retrieved passages it did not cite. An uncited sentence has no
   cited passages, so with a meaning-aware verifier every retrieved passage is scanned.
3. If some passage clears the threshold, the sentence is `grounded`, and its `[P#]` marker is rewritten
   to that passage. If none does, it stays in `unverified`; with a meaning-aware verifier its wrong
   marker is also removed from the text. A claim no passage supports is never rescued.

Each `Claim` carries `grounded` (some passage supports it) and `cited_precise` (the writer's own
citation was right) separately; `supported` equals `grounded`, and `passage_id` is the passage the claim
was attributed to. The `ask` run log records `precise` and `attributed` counts, and the grounding eval
reports writer citation precision separately from groundedness.

The stub verifier never re-cites across passages: token overlap cannot tell a faithful restatement from
a fabrication that shares words with another passage, so under the stub an uncited sentence stays
unverifiable and a mis-cited one is not rescued. A later review found six problems in the first version
of attribution, all fixed with tests; the main one was that the stub could ground an uncited sentence on
overlap alone, which is why rescue is limited to meaning-aware verifiers. The others: re-citing keeps a
sentence's `?` or `!`, a trailing citation fragment ("…. [P1]") is not a separate claim, and cited
passages are not scored twice.

Verifier and retrieval failures are reported on the answer rather than hidden. A claim whose check
raised is recorded as not checked (`Answer.verifier_failures`) instead of unsupported, and after two
consecutive failing sentences the verifier is not called again for that answer. `Answer.reranker_failed`
says the reranker raised or returned unusable scores (the fused order is kept), and `Answer.degraded`
with `degraded_reason` names the first retrieval, synthesis or verifier failure.

`tests/test_attribution.py` covers the mechanism without real models, including the qwen
misattribution above and a fabricated claim that must stay flagged. `eval/attribution_demo.py` runs four
cases through the configured verifier. On 2026-11-26 with the default stub verifier
(`PYTHONPATH=. python3 eval/attribution_demo.py`), it re-cited 0 of the 2 misattributed claims, as
designed for the stub; the already-precise case passed unchanged, and the fabrication stayed flagged.
With `AISCI_VERIFY=nli` or `llm` the two misattributed claims are expected to be re-cited; that run needs
the model and was not repeated for this revision.

## Real-model measurement (2026-07-01)

The 16-question grounding gate was run on the real self-hosted stack (`nomic-embed-text`,
`qwen2.5:3b-instruct`, `AISCI_VERIFY=llm`), with the sampler seed pinned (`AISCI_LLM_SEED`), on the
corpus of the time (4,839 papers):

- Real embeddings raised domain category hit@1 from 88% to 94%.
- The bare `qwen2.5:3b` writer (a tuned synthesis prompt, no refinement): integrity 13/16, groundedness
  94%. All three failures were the writer dropping or mangling a citation (an uncited opening sentence,
  a bare "P1 and P4" reference, a dropped mid-sentence marker); none was a fabrication.
- With `AISCI_REFINE_ROUNDS=2` (OpenScholar-style self-feedback that re-retrieves and regenerates flagged
  claims): integrity 16/16, groundedness 100%, adversarial 3/3 (the adversarial set had three cases
  then; it has five now). Writer citation precision stayed at about 2%. That metric takes the single
  best-scoring passage among several similar ones, so it says little here; groundedness is the useful
  number.

On that run, attribution plus two refinement rounds removed the integrity failures without a larger
model. `AISCI_REFINE_ROUNDS=2` is the suggested setting for a small self-hosted writer. These figures
come from one seed on one 16-question set and have not been repeated on the current corpus.

## Open items

- Run the NLI verifier on the real stack and compare it with the LLM judge on the same questions; this
  also needs a re-measurement with sentence-transformers 3.x.
- A stronger self-hosted writer (a 14B or 32B model) would raise the writer's own citation precision so
  fewer re-citations are needed; attribution keeps integrity independent of writer strength.
- Grounding at generation time (one sentence per passage) is an alternative to post-hoc attribution, but
  a stricter synthesis prompt made the 3B model worse, so post-hoc attribution stays the default.
