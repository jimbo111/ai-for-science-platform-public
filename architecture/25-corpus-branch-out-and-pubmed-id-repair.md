# 25 — Corpus branch-out (34 areas) and the PubMed identifier repair

Status: design document written 2026-11-10; last revised 2026-11-26. What it describes exists in code: the collector knobs, the PubMed parser fix, the repair mode and the OpenAlex topic filter are in `collect_papers.py`, and the corpus is the seven shards `papers/papers-0001.json` to `papers-0007.json`. The code is the source of truth.

The corpus from [24](24-corpus-expansion-and-web-interface.md) was broad in the fields it already covered and
had nothing outside them: no pharmacology or ADMET, social-science simulation, scientific computing, research
integrity, engineering design, synthetic biology, solid-earth geoscience or instrument control. This pass
added those fields. Counting the result exposed a parser bug: since the October PubMed pass, records had been
stored under the identifiers of a paper they cite. Both are recorded here with what was measured and what is
still owed.

Dates: first pass measured 2026-11-10; owed passes, second identifier repair and off-topic prune 2026-11-12
(sections C to E and H); sharding, deeper collection and second-round queries 2026-11-21 (sections B and I).
All counts in sections C to I describe the corpus on those dates, measured with abstracts present.

> Superseded (2026-11-26): after a repair of mismatched records and a re-deduplication on 2026-11-26 the
> corpus holds 67,708 papers in seven shards (10,000 per file, the last 7,708): arXiv 41,825, PubMed 13,470,
> OpenAlex 9,175, bioRxiv 2,402, medRxiv 791, curated 45; 34 categories; 54 landmark records. Before abstracts
> were removed for publication, 67,086 of the 67,708 records had one. The public copy holds bibliographic
> metadata only (abstracts blanked by `tools/export_public_corpus.py`);
> `AI4SCI_REFETCH_ABSTRACTS=all python3 -u collect_papers.py` rebuilds abstracts locally from the stored
> identifiers and needs network access. Every retrieval figure in this document was measured with abstracts
> present.

## A. How the query plan was built

The query plan was built field by field. For each group of fields, web searches for 2025–2026 work supplied
new queries that repeat none of the existing ones. Candidate fields with no home in the 26 categories were
listed and each was accepted or rejected (below).

- 423 extra queries over the 26 existing categories, in `papers/branch-queries-2026-11.json`
  (`{category, subtopic, query, landmark}`). 143 are exact titles of named papers. Every title was seen in a
  web-search result; the papers were not opened, so a title is evidence that the paper exists, not that its
  content was checked.
- 8 new categories (27 to 34), 12 queries each, added to `CATEGORIES` in `collect_papers.py`: pharmacology,
  ADMET and drug development; social science, economics and behavior; scientific computing, HPC and research
  software; research integrity and governance; engineering design and EDA; synthetic biology and metabolic
  engineering; geoscience, subsurface and solid earth; scientific instrumentation and facilities. The collector
  then carried 318 built-in queries over 34 categories.
- Rejected as categories: a stand-alone drug-discovery area (generative design already lives in 12 and 13, so
  27 is narrowed to pharmacology and translation), a stand-alone AI-safety area (split between 21 and 30),
  neuroscience-inspired AI, and education and science communication (no in-silico oracle).

## B. Collector changes (`collect_papers.py`)

| Knob | What it does |
|---|---|
| `AI4SCI_QUERIES=<file>` | Adds queries from a JSON list of `{category, query}`. An unknown category stops the run with an error, so a typo cannot spend a rate-limited run on nothing. Duplicates are dropped ignoring case and spacing. |
| `AI4SCI_QUERIES_ONLY=1` | Runs only the queries from that file (`AI4SCI_ONLY_CATS` still filters afterwards). |
| `AI4SCI_CONTACT=<address>` | The contact address sent to the paper APIs. Since 2026-11-21 none is sent by default and none is stored in the code; setting it opts in to the APIs' polite pools. No run recorded here sent one. |
| `AI4SCI_REPAIR_PUBMED=1` | Re-checks every stored PMID against PubMed and fixes or clears wrong identifiers (section D), then rewrites the corpus files. |
| `AI4SCI_PRUNE_OFFTOPIC=1` | Drops stored records that only OpenAlex vouches for and that nothing ties to their category (section H), offline. |
| `AI4SCI_ARXIV_PAGES=N` | The arXiv relevance pass reads up to N pages of 100 per query; a further page is requested only when the previous one came back full. |
| `AI4SCI_PUBMED_RETMAX=N` | PubMed ids per request (default 50). |
| `AI4SCI_BIORXIV_DAYS=N` | bioRxiv and medRxiv window in days (default 45). |
| `AI4SCI_REFILE_RXIV=1` | Re-derives the categories of stored bioRxiv and medRxiv records with the two-category cap (section I), offline. |

Corpus layout (2026-11-21). The corpus is written as shards `papers/papers-0001.json`, … of 10,000 papers,
one record per line, because the single `papers.json` had reached 78.8 MB and GitHub refuses files over
100 MB. `papers/papers.json` is kept only as a logical name: `AISCI_CORPUS` defaults to the repository's
`papers/papers.json` (an absolute path computed from the package location, so it works from any directory; an
explicit value is resolved against the current directory), and `load_corpus` resolves it to the shards
beside it. The conversion was checked to give the same list in the same order, and every evaluation read the
same.

`BIOMED_CATS` (the categories PubMed is asked about) gained 27 and 32. The knobs, the shipped query files, the
parser fix, the repair, the OpenAlex filter and the prune are covered by offline tests in
`phase0/tests/test_collector_knobs.py` (79 tests collected on 2026-11-26).

## C. What the runs produced

Collection ran on a machine with network access to the arXiv, OpenAlex, Semantic Scholar, PubMed, bioRxiv
and Crossref APIs.

| | 2026-10-24 | 2026-11-10 | 2026-11-12 (after the prune) |
|---|---|---|---|
| Papers | 22,747 | 32,310 | 38,647 |
| With abstract | 22,365 | 31,954 | 38,040 (607 title-only) |
| Published 2025 or later | 13,152 | 19,450 | 23,576 (15,468 from 2026) |
| Categories | 26 | 34 | 34 |
| arXiv | 16,033 | 23,123 | 23,630 |
| OpenAlex | 3,255 | 3,345 | 9,175 |
| PubMed | 2,955 | 4,975 | 4,975 |
| bioRxiv / medRxiv / curated | 255 / 203 / 46 | 542 / 279 / 46 | 542 / 279 / 46 |
| Indexed chunks (stub) | 62,485 | 89,607 | 107,472 |
| `papers.json` size | | 65.5 MB | 78.8 MB |

New categories from 2026-11-10 to 2026-11-12: 27 pharmacology 917 to 1,487; 28 social science 476 to 1,279;
29 scientific computing 426 to 1,220; 30 research integrity 175 to 1,042; 31 engineering design 590 to 1,450;
32 synthetic biology 481 to 1,152; 33 geoscience 121 to 911; 34 instrumentation 139 to 883.

Of the 143 named papers, 128 were in the corpus by exact normalized title (116 before the OpenAlex pass; an
earlier figure of 119 used a looser match). The 15 missing include Evo 2, the Virtual Lab under its long title,
and pi0; several entries are descriptive strings rather than exact titles and will never match exactly.

What each source delivered on 2026-11-10:

| Source | Result |
|---|---|
| arXiv, new categories | +1,829 |
| arXiv, extra queries | relevance pass complete (423 of 423); the newest-first pass tripped the rate-limit breaker after 38 of 423 queries. +5,261 |
| PubMed | +688 (new categories) and +444 (extra queries) before the repair; +889 more after it (section D) |
| bioRxiv / medRxiv | +363 |
| OpenAlex | rate-limited from the first request: the keyless daily quota was already spent. +90 from one retry |
| Semantic Scholar | 0 queries answered (the keyless pool returns 429); 29 abstracts back-filled |

What the owed passes delivered on 2026-11-11 and 2026-11-12 (no contact address sent):

| Pass | Result |
|---|---|
| arXiv, extra queries | relevance 423 of 423 and newest-first 423 of 423, none rate-limited. +507 |
| OpenAlex, before the quota reset | 0 answered in both passes; 429 "free daily budget used up, resets at midnight UTC" |
| OpenAlex, after the reset | the keyless budget is 1,000 credits per day per network address and covered 123 queries: the 27 named papers still missing, then the 96 built-in queries of categories 27 to 34. +8,539, of which 1,977 were later pruned as off topic (section H) |
| Semantic Scholar | 0 of 318 queries answered; three separate probes also returned 429. Skipped |
| PubMed repair | see section D |

## D. The PubMed identifier bug and its repair

The bug. `_pubmed_fetch` matched `.//ArticleIdList/ArticleId`, which also matches the identifier lists inside
an article's reference list, and kept the last value it saw. Any PubMed record that included references was
therefore stored under a cited paper's DOI and PMID; one 2026 paper was filed under a 1995 DOI. Answers cite
by DOI and link by URL, so those citations pointed at the wrong paper. Deduplication also merged distinct
papers that happened to cite the same last reference, dropping records. The bug had been in the corpus since
the October PubMed pass.

Size. 4,200 records carried a PMID. Checked against PubMed, 1,382 had their own identifier, 2,660 had one
taken from a reference list (63%), and 158 could not be checked.

The fix. The parser now reads `PubmedData/ArticleIdList/ArticleId`, the article's own list. The repair mode
then walks the stored corpus:

1. Fetch every stored PMID and compare titles. A match confirms the PMID and sets the article's own DOI.
2. For a mismatch, search PubMed for the record's title. If the real article is found, adopt its PMID, DOI
   and URL.
3. If it is not found, clear the wrong identifiers. A record without a PMID can still be cited by title; a
   wrong PMID makes the platform cite a different paper.
4. A PMID for which the fetch returned no record is left untouched and counted as unchecked.

| Repair outcome (2026-11-10) | Records |
|---|---|
| confirmed (already correct) | 1,382 |
| repaired (real identifiers adopted) | 2,397 |
| cleared (real article not found by title) | 263 |
| unchecked (no record returned) | 158 |

Plausibility check: PubMed records dated 2025 or later with a PMID below 38.5 million (a PMID that old cannot
belong to a 2025 paper). 1,285 of 2,583 before the repair, 57 of 3,347 after. Re-running the PubMed searches
with the fixed parser then recovered records the bug had merged away: 31,421 to 32,310 papers (+889).

Second repair pass (2026-11-11). Repeating the repair over the 5,055 ids then stored confirmed 4,958,
repaired 81, cleared 8 and left 8 unchecked. Implausible PMIDs on 2025-or-later PubMed records went from 57 to
9. A third run on 2026-11-12 confirmed 5,039 of 5,047 and changed nothing. The parser also falls back to the
article's own `ELocationID` for a DOI when its identifier list has none; a cited paper's DOI is never used.

What was left unfixed on 2026-11-12, as recorded then: 9 implausible PMIDs, thought at the time to carry a
wrong year rather than a wrong id; 8 unchecked ids, thought to point at book entries; abstracts not audited.

> Superseded (2026-11-26):
> - The parser of that date read only `PubmedArticle` elements, so a book entry (`PubmedBookArticle`) was
>   dropped by the collector, not absent at PubMed. Whether the 8 unchecked ids are book entries was not
>   confirmed. The repair mode now fetches with `books=True` and parses book entries too (`_pubmed_fetch` in
>   `collect_papers.py`).
> - Re-counted on the 67,708-paper corpus: 17 PubMed records dated 2025 or later carry a PMID below
>   38.5 million (of 8,174 such records with a PMID). Examples such as a 2025 record with PMID 24830066 and a
>   2023 bioRxiv DOI show an id years older than the paper, so the id is wrong, not the year. These have not
>   been re-checked against PubMed.
> - The repair mode now also compares abstracts: when a PMID is confirmed or repaired and PubMed's abstract
>   differs from the stored one, PubMed's is adopted, and another record carrying that same abstract has its
>   abstract cleared. A separate repair on 2026-11-26 cleared or restored the mismatched abstracts of several
>   landmark records, and `phase0/tests/test_corpus_integrity.py` pins the result. On the 67,708-paper corpus,
>   134 abstract texts are each shared by exactly two records (268 records); they are not all errors (a
>   preprint and its journal version can share one) and were not checked one by one.

Title matching is exact or near (similarity 0.93 or more), so a paper whose PubMed title differs materially
from the stored one is cleared, not repaired.

## E. Measured effect (stub models)

| Check | 22,747 papers | 32,310 papers | 38,647 papers |
|---|---|---|---|
| Grounding gate | 16/16, adversarial 3/3 | 16/16, adversarial 3/3 | 16/16, adversarial 3/3 |
| Category hit@1 / hit@5 | 81% / 100% | 81% / 100% | 81% / 100% |
| Retrieval probes, exact landmark hit@1 / hit@5 | 27% / 67% | 27% / 67% | 27% / 67% |
| Retrieval probes, CONCEPT hit@1 | 73% | 73% | 73% |
| Retrieval probes, CONCEPT hit@5 | 100% | 93% | 93% |
| Coverage probe: strong passages over 14 new-field questions | 59 | 73 | 74 |
| Coverage probe: mean top relevance | 8.36 | 9.20 | 9.29 |

The third column is identical before and after the prune (41,356 and 38,647 papers), so removing 2,709
records cost nothing these checks can see. In between, at 32,817 papers (after the arXiv newest-first pass
alone), CONCEPT hit@5 was 87%.

Reading the table:

- On the fields the corpus already covered nothing improved, and one hard probe dropped out of the top five
  because 70% more papers competed for the same slots under a lexical stub embedder. About 6,000 more
  papers raised the new-field coverage probe by one passage (73 to 74).
- On the new fields, on-topic evidence now exists. Scientific computing and engineering design went from no
  strong passage to three each. `phase0/eval/run_coverage_probe.py` is the instrument (`AISCI_CORPUS=<older
  papers.json>` compares corpora).
- The coverage questions were written after the fields were chosen, n is 14, and the stub scores relevance by
  word overlap. The probe shows that papers on the topic can be retrieved, not that answers are better.
- None of this was measured with real embeddings or a real writer.

## F. Leads for the platform's own layers

These are leads from the web searches made while writing the queries (titles seen, papers not opened). Each is
in the corpus or queued for it; none has been evaluated against the code.

| Layer | Finding | Why it matters here |
|---|---|---|
| Retrieval | The BRIGHT benchmark (reasoning-intensive retrieval) produced ReasonIR, Rank1 (a reranker trained on reasoning traces) and Reason-ModernColBERT, a 150M late-interaction model its vendor reports ahead of 7B dense retrievers | Candidates for the reranker measurement; licenses to be checked |
| Trust layer | OpenScholar (Nature 2026), CiteAudit (a hallucinated-reference benchmark), LettuceDetect (a token-level hallucination detector), MiniCheck | Alternatives or complements to the `AISCI_VERIFY` claim checker |
| Statistical control | POPPER (ICML 2025) controls Type-I error for agentic falsification with e-values; conformal selection with FDR control; feedback-enhanced online multiple testing | The closest published work to the ledger's stream-level BH plus held-out replication; e-values are the natural comparison |
| Surrogates and experiment design | "LLMs for Bayesian Optimization in Scientific Domains: Are We There Yet?" finds classical GP and bandit methods beat LLM agents, and hybrids that keep a surrogate report gains; TabPFN v2 as an in-context surrogate; "Vanilla Bayesian Optimization Performs Great in High Dimensions" | Supports keeping the GP or ensemble belief as the decision-maker; TabPFN is a surrogate worth benchmarking |
| Multi-agent design | MAST ("Why Do Multi-Agent LLM Systems Fail?", 14 failure modes); several papers find debate loses to majority vote or self-consistency | Consistent with the rule that only the oracle gates promotion |
| Research-agent reliability | "The More You Automate, the Less You See"; MLR-Bench (agents fabricate or fail to verify results in most runs); "The Ideation-Execution Gap" | The failure modes category 30 now covers |
| Domain models to host | Boltz-2, UMA / OMol25, Orb-v3, Skala, Aurora, AlphaEarth Foundations, BoltzGen, RFantibody, Evo 2, ether0 | Candidate oracles and foundation models per domain plugin; every license must be checked before use ([12](12-open-source-toolkit.md)) |
| Biology caution | PertEval-scFM, the Virtual Cell Challenge and a Nature Methods 2025 paper find simple baselines still match single-cell foundation models on perturbation prediction | A warning against treating a foundation model as an oracle without a baseline |

## G. Still owed

Updated 2026-11-21: the deeper collection closed only the file-size item below; OpenAlex and Semantic Scholar
did not answer once that day. Section I adds its own follow-ups.

1. OpenAlex for categories 01 to 26 (222 built-in queries), 396 of the 423 extra queries, and all 606
   queries of `papers/branch-queries-2026-11b.json` (section I). The keyless budget covers roughly 120
   queries a day per network address, so this is ten or more daily runs:
   `AI4SCI_SOURCE=openalex AI4SCI_OPENALEX_SLEEP=2.5 AI4SCI_ONLY_CATS=<prefixes> python3 -u collect_papers.py`,
   then the same with `AI4SCI_QUERIES=papers/branch-queries-2026-11.json AI4SCI_QUERIES_ONLY=1`, and with
   `AI4SCI_QUERIES=papers/branch-queries-2026-11b.json AI4SCI_QUERIES_ONLY=1`. The collector has no option
   to send an OpenAlex or Semantic Scholar API key, so using a key would need a code change; the only
   supported opt-in is `AI4SCI_CONTACT=<address>`, which is never set by default. The first such run should
   also confirm the relevance-ordered 2025-or-later request (section H) against the live API.
2. Semantic Scholar, all of it. Its keyless pool answered nothing in three attempts over two days, and the
   collector cannot send it an API key (item 1).
3. Done 2026-11-21: `papers.json` had reached 78.8 MB; the corpus is now sharded (section B).
4. Re-measure with real embeddings and a reranker before collecting more. Done in
   [26](26-real-embedder-and-reranker-measured.md).
5. Collection needs network access to the paper APIs; behind a proxy that refuses them, every request fails.

## H. Off-topic OpenAlex results and the topic filter (2026-11-12)

What happened. The first OpenAlex pass after the quota reset added 8,539 records from 123 queries. 5,109 were
dated 2026 and 572 had no abstract. A sample included a food-chemistry review under research integrity and a
customs-brokerage paper under engineering design.

Why. OpenAlex `search` also matches a work's full text, so a query returns papers whose title and abstract
never mention it. The collector made two requests per query, and the second sorted 2025-or-later matches
newest first, which returns whatever was published last among those loose matches.

Size. The test: does the record's title and abstract carry an AI signal, or at least half the terms of some
query in its category?

| Source | Records | Fail the test |
|---|---|---|
| arXiv | 23,630 | 2% |
| PubMed | 4,975 | 3% |
| OpenAlex, October pass | 3,345 | 23% |
| OpenAlex, 2026-11-12 pass | 8,539 | 23% |

In a hand sample of 25 OpenAlex failures, 24 were off topic. The October records were as affected as the new
ones; this had gone unnoticed since [24](24-corpus-expansion-and-web-interface.md).

Fix:

- `search_openalex` drops results that fail the test (`on_topic`) and prints how many it dropped.
- The 2025-or-later request keeps relevance order. Not yet exercised against the live API (the day's quota
  was spent).
- `AI4SCI_PRUNE_OFFTOPIC=1` applies the test to the stored corpus. Only records that OpenAlex alone vouches
  for can be dropped; a landmark, or a record with an arXiv id or PMID, is always kept.

Prune result: 41,356 to 38,647 papers, 2,709 dropped (1,977 from the new pass, 732 from October), none of
them a landmark or one of the 128 named papers. Empty abstracts went from 924 to 607.

What the test does not do. It is a floor. A record that mentions AI, or shares half a query's words, passes
even when it belongs to another field: of the OpenAlex records that pass on the AI signal alone (about 12%), a
sample was on topic roughly half the time. The remaining share of misfiled OpenAlex records was not measured.

## I. Deeper collection and second-round queries (2026-11-21)

Collection ran on a machine with network access; no contact address was sent. The figures below were
re-counted after the runs.

Second query round. 606 more queries were written (`papers/branch-queries-2026-11b.json`), none repeating the
924 that existed; 141 are exact titles of named papers (each seen in a web search, papers not opened; about 20
flagged as possibly absent from arXiv). The eight new categories, which had 12 queries each, got 19 to 26
more. 124 of the 141 named papers are now in the corpus by exact title (72 already were).

What ran:

| Pass | Queries answered | Papers added | Additions failing `on_topic` |
|---|---|---|---|
| PubMed, built-in, 200 ids per request | 68 of 70 | +5,409 | 3.8% |
| PubMed, first extra file, 200 ids | 106 of 108 | +254 | 0.4% |
| arXiv, built-in, up to 3 pages (two attempts) | 323 of 318+272 | +9,670 | 1.7% / 1.3% |
| arXiv, first extra file, up to 3 pages | 399 of 423 | +1,412 | 4.5% |
| bioRxiv / medRxiv, 180-day window | | +2,372 | 0% (filtered by construction) |
| PubMed, second-round file, 100 ids | 136 of 138 | +2,832 | 1.6% |
| arXiv, second-round file, one page | 606 of 606 (newest-first 592) | +7,117 | 0.9% |
| OpenAlex, Semantic Scholar | 0 | 0 | |

| | 2026-11-12 | 2026-11-21 |
|---|---|---|
| Papers | 38,647 | 67,713 |
| With abstract | 38,040 | 67,096 (617 title-only) |
| Published 2025 or later | 23,576 | 40,658 (26,108 from 2026) |
| arXiv | 23,630 | 41,829 |
| PubMed | 4,975 | 13,470 |
| OpenAlex | 9,175 | 9,175 |
| bioRxiv / medRxiv / curated | 542 / 279 / 46 | 2,402 / 791 / 46 |
| Indexed chunks (stub) | 107,472 | 190,818 |
| Corpus files | 1 (78.8 MB) | 7 shards (largest 21.6 MB) |

No paper present at 38,647 was missing. Of the 29,066 additions, 1.2% of the arXiv and 2.8% of the PubMed
ones fail `on_topic` (the stored-corpus rates were 2% and 3%).

> Superseded (2026-11-26): the repair and re-deduplication of 2026-11-26 merged five records that shared an
> arXiv id and blanked mismatched abstracts, giving 67,708 papers (arXiv 41,825, curated 45, the other sources
> unchanged), 67,086 with an abstract, and 191,492 indexed chunks with stub models (123,784 abstract chunks,
> 67,708 title chunks). The measurements below are of the 67,713-paper corpus.

Measured effect (stub models):

| Check | 38,647 papers | 57,764 papers | 67,713 papers |
|---|---|---|---|
| Grounding gate | 16/16, adversarial 3/3 | 16/16, adversarial 3/3 | 16/16, adversarial 3/3 |
| Category hit@1 / hit@5 | 81% / 100% | 75% / 100% | 75% / 100% |
| Retrieval probes, exact hit@1 / hit@5 | 27% / 67% | 27% / 67% | 27% / 67% |
| Retrieval probes, CONCEPT hit@1 | 73% | 67% | 67% |
| Retrieval probes, CONCEPT hit@5 | 93% | 100% | 100% |
| Coverage probe: strong passages (14 questions) | 74 | 75 | 75 |

Top-1 got worse. With 75% more papers the stub retriever more often ranked a neighbour first: category hit@1
and CONCEPT hit@1 each lost one question (n = 16 and 15), while every top-5 figure held or rose. The last 9,949
papers changed none of these figures. Adding papers no longer improved these retrieval checks, so a reranker
and real embeddings were measured next ([26](26-real-embedder-and-reranker-measured.md)).

What the `on_topic` floor does not show:

- Misfiled categories. In random samples of the arXiv additions, roughly a quarter to a third sit in the
  wrong category while passing `on_topic` (an LLM question-answering paper under engineering design, a LoRA
  tuning paper under chemistry). Two causes: result pages 2 and 3 are looser than page 1, and an exact-title
  query files its whole result page under the title's category. The papers are AI-for-science papers; their
  category label is unreliable. Not corrected.
- bioRxiv and medRxiv over-assignment, fixed. Generic ML words ("deep", "learning", "prediction") satisfied
  half of many queries' terms, so the new preprints were filed under 4.2 categories each (201 of 1,860 under
  all eight biomedical ones). `_match_categories` now ranks the categories that pass by field-specific terms
  and keeps two; 2,193 stored records were re-filed (1.9 categories on average). Which preprints are collected
  is unchanged.
- PubMed category 16 took 1,208 of the second round's 2,832 additions; its queries are broad, and a few
  additions have no AI content.
- 39 PubMed records are dated 2027 (re-counted on the 67,708-paper corpus on 2026-11-26).

Operational findings:

- The keyless OpenAlex budget is shared per network address. From a shared network address it was already
  spent before the first request on three separate days. Run OpenAlex from a machine with its own address.
- arXiv: a 5-second pace tripped the breaker and arXiv then refused requests for 78 minutes; 8 seconds
  (`AI4SCI_ARXIV_SLEEP=8`) ran clean. A single 429 lost its query (the collector did not re-queue it): 2
  PubMed and about 40 arXiv queries were lost across the day.
- Semantic Scholar's keyless pool refused every probe again.

Follow-ups this run pointed to (not done when written):

1. For exact-title queries, keep only results whose title matches, instead of the whole result page. Done:
   named-paper queries now run as exact-title lookups and only a same-title result is merged
   (`run_title_phase` in `collect_papers.py`).
2. Re-queue rate-limited queries once at the end of a phase.
3. Measure misfiling properly with a labeled sample per category, since `on_topic` cannot see it.
4. Measure a reranker and real embeddings before collecting more. Done in
   [26](26-real-embedder-and-reranker-measured.md).
