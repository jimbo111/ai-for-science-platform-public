# Data notice for the paper corpus

This notice covers the data in the corpus directory: the record shards `papers-0001.json` to
`papers-0007.json`, `papers.csv`, `categories.json`, the reading lists in `categories/`, the query
lists `branch-queries*.json` and the author collections in `collections/`. The code that builds
them (`collect_papers.py`, `tools/export_public_corpus.py`) is under the Apache License 2.0 (see
`LICENSE` at the repository root). This notice describes the sources and the project's choices; it
is not legal advice.

## License of the compilation

The compilation (selection, categories, landmark list) is dedicated to the public domain under
[CC0 1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/). That covers what the
project itself contributed: which papers were selected and by which queries, the category taxonomy
and the assignment of papers to categories, and the curated list of landmark papers. The
bibliographic facts in each record come from the sources credited below. Abstract text belongs to
its authors or publishers and is not covered by this dedication.

## What the public copy contains

The public copy holds bibliographic metadata only; abstracts are not included. Each record keeps
its title, authors, year, venue, identifiers (DOI, arXiv id, PMID), links, citation count, category
ids and landmark flag, plus `abstract_source` and `license` where the record has them. Every
`abstract` field is an empty string, in the shards and in `collections/*.json`, and the reading
lists quote no abstract. The file `PUBLIC_EXPORT.json` marks such a copy and records how many
abstracts were removed. `python3 tools/export_public_corpus.py --out DIR` writes the public copy
from the private working copy, which keeps the abstracts.

Abstracts are left out for these reasons:

- PubMed abstracts are the copyright of their publishers or authors. NLM does not hold that
  copyright and cannot grant rights to redistribute them.
- OpenAlex does not distribute plaintext abstracts, for legal reasons, and offers only an inverted
  word index. The collector rebuilds the text from that index (`reconstruct_abstract`), which
  undoes the safeguard OpenAlex chose.
- Each bioRxiv and medRxiv preprint carries the license its authors chose. Those licenses range
  from CC0 and CC BY to no reuse.
- Semantic Scholar's API license does not permit redistributing its data, and the collector has
  back-filled abstracts from it (`backfill_abstracts`).
- For records stored before the `abstract_source` field existed, the source of the stored abstract
  was not recorded. On an identifier match the collector keeps the longer of two abstracts, so an
  abstract on an arXiv record may have come from another source, and the terms that apply to it
  cannot be read from the record.

Retrieval over the public copy works on titles and the other metadata only. The retrieval and
grounding numbers reported for the platform were measured on the private copy, with abstracts
present.

## Sources and credits

### arXiv

Metadata of arXiv e-prints, retrieved through the
[arXiv API](https://info.arxiv.org/help/api/index.html). Thank you to arXiv for use of its open
access interoperability. arXiv's [API terms of use](https://info.arxiv.org/help/api/tou.html) place
descriptive metadata under CC0 1.0. Naming arXiv here does not imply that arXiv endorses this
project.

### OpenAlex

Bibliographic records, venues and citation counts from
[OpenAlex](https://openalex.org), whose data is released under CC0 1.0.

### Crossref

Citation counts (`is-referenced-by-count`) from the
[Crossref REST API](https://api.crossref.org), fetched when the collector runs with
`AI4SCI_CROSSREF=1`. The current collector takes only citation counts from Crossref. Earlier
versions also filled a missing DOI from a Crossref title search, so some stored DOIs may have come
from Crossref. No other text is taken from Crossref.

### PubMed

Records from MEDLINE/PubMed, a database of the U.S. National Library of Medicine,
retrieved through the [NCBI E-utilities](https://www.ncbi.nlm.nih.gov/books/NBK25501/). The data in
this corpus may not reflect the most current data available from NLM. NLM does not endorse this
project. NLM's terms: <https://www.nlm.nih.gov/databases/download.html>.

### bioRxiv and medRxiv

Preprint metadata from the [bioRxiv/medRxiv API](https://api.biorxiv.org).
Each preprint is distributed under its own license. When the collector fetches a bioRxiv or medRxiv
record, it stores the license the API reports in the record's `license` field (for example
`cc_by`, `cc_by_nc_nd` or `cc_no`).

### Semantic Scholar

Searched on a best-effort basis and used to back-fill abstracts of records that had none. No stored
record came from its search, and the public copy carries no abstract text from it.

### Citation counts

Citation counts are a snapshot from OpenAlex and Crossref, taken when each record was collected or
enriched; they are not kept current.

## Rebuilding the abstracts locally

From the repository root, with the public copy's files in `papers/` and network access to the
paper APIs:

```bash
AI4SCI_REFETCH_ABSTRACTS=all python3 -u collect_papers.py
```

The collector asks each source for the record by its stored identifier, in this order: the arXiv
id (arXiv API), the PMID (PubMed), the bioRxiv or medRxiv DOI (bioRxiv/medRxiv API), and last the
DOI on OpenAlex, which is asked only when the earlier sources answered without an abstract. It
adopts an abstract only when the returned title matches the stored one, and then sets
`abstract_source`; a bioRxiv or medRxiv answer also sets `license`. A record whose source refused,
was rate-limited, failed or ran out of time is left unchanged. When every source has answered for
every record, the collector removes `PUBLIC_EXPORT.json`. `AI4SCI_REFETCH_ABSTRACTS=empty` asks
only for records whose abstract is still blank; use it to continue an interrupted run. Neither
mode can be combined with `AI4SCI_OFFLINE=1`.

The run stops at `AI4SCI_DEADLINE` seconds (540 by default). At the default pacing the arXiv pass
alone needs about an hour (43,415 arXiv ids, asked 100 per request with 8 s between requests), so
raise the deadline or re-run with `empty` until the collector reports no unsearched records.
Whoever runs the rebuild fetches the abstracts under each source's terms, and the result is a local
copy; this notice grants no rights in it.
