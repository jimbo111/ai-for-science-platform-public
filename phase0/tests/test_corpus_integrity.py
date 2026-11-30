"""Integrity checks over the shipped corpus shards (papers/papers-NNNN.json).

These read the stored records as the collector wrote them, not through the retrieval stack, and
pin the record-level damage that once made the platform cite the wrong content: an identifier on
two records, a landmark carrying another paper's abstract, the FNO landmark holding an unrelated
SSRN DOI and abstract, and PubMed records with a PMID but no link. Skipped when the shards are not
present (a checkout without the corpus)."""
import json
import re
from collections import defaultdict
from pathlib import Path

import pytest

PAPERS = Path(__file__).resolve().parents[2] / "papers"
SHARD_RE = re.compile(r"papers-(\d{4,})\.json")


def _shards():
    found = []
    for f in PAPERS.glob("papers-*.json"):
        m = SHARD_RE.fullmatch(f.name)
        if m:
            found.append((int(m.group(1)), f))
    return [f for _, f in sorted(found)]


@pytest.fixture(scope="module")
def records():
    files = _shards()
    if not files:
        pytest.skip(f"no corpus shards under {PAPERS}")
    out = []
    for f in files:
        out += json.loads(f.read_text(encoding="utf-8"))
    return out


def _norm_title(t) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(t or "").lower()).strip()


def _norm_abstract(a) -> str:
    """Lower-cased, whitespace-collapsed, without a leading 'Abstract' label (some sources prefix
    the text with it), so the same text from two sources compares equal."""
    s = " ".join(str(a or "").lower().split())
    return re.sub(r"^abstract[\s:.]+", "", s)


def _sources(r) -> set:
    return {s for s in (r.get("sources") or [r.get("source")]) if s}


def test_shards_are_numbered_without_gaps():
    nums = sorted(int(SHARD_RE.fullmatch(f.name).group(1)) for f in _shards())
    if not nums:
        pytest.skip(f"no corpus shards under {PAPERS}")
    assert nums == list(range(1, len(nums) + 1))
    assert not (PAPERS / "papers.json").exists(), "a single papers.json beside the shards"


DATACITE_ARXIV = re.compile(r"^10\.48550/arxiv\.(.+?)(v\d+)?$", re.IGNORECASE)


def _arxiv(r) -> str:
    """A record's arXiv id without version, taken from a DataCite arXiv DOI (10.48550/arXiv.<id>)
    when the field is empty: the collector treats both as the same identifier."""
    v = re.sub(r"v\d+$", "", str(r.get("arxiv_id") or "").strip().lower())
    if not v:
        m = DATACITE_ARXIV.match(str(r.get("doi") or "").strip())
        v = m.group(1).lower() if m else ""
    return v


@pytest.mark.parametrize("field", ["doi", "arxiv_id", "pmid"])
def test_no_identifier_on_two_records(records, field):
    owners = defaultdict(list)
    for i, r in enumerate(records):
        v = _arxiv(r) if field == "arxiv_id" else str(r.get(field) or "").strip().lower()
        if v:
            owners[v].append(i)
    dup = {v: [records[i]["title"][:60] for i in ix] for v, ix in owners.items() if len(ix) > 1}
    assert not dup, f"{len(dup)} {field} value(s) on more than one record, e.g. {list(dup.items())[:3]}"


def test_no_landmark_shares_an_abstract_with_another_paper(records):
    by_abstract = defaultdict(list)
    for r in records:
        a = _norm_abstract(r.get("abstract"))
        if len(a) >= 200:
            by_abstract[a].append(r)
    bad = []
    for group in by_abstract.values():
        if len({_norm_title(r.get("title")) for r in group}) < 2:
            continue
        bad += [r["title"][:80] for r in group if r.get("landmark")]
    assert not bad, f"landmark(s) whose abstract is another paper's: {bad}"


def test_fno_landmark_is_not_the_ssrn_notebook(records):
    fno = [r for r in records if _arxiv(r) == "2010.08895"]
    assert len(fno) == 1, f"{len(fno)} records carry arXiv 2010.08895"
    r = fno[0]
    assert r.get("landmark") is True
    assert not str(r.get("abstract") or "").startswith("A notebook-first")
    assert not str(r.get("doi") or "").lower().startswith("10.2139/ssrn")


def test_known_wrong_landmark_abstracts_are_gone(records):
    """Each of these PMIDs once held the abstract of a different, newer PubMed paper."""
    wrong_start = {
        "34265844": "antibiotic-resistant bacterial infections",      # AlphaFold
        "38718835": "the classification of novel protein folds",       # AlphaFold3
        "36927031": "phosphorylation, a critical post-translational",  # ESMFold
        "32939066": "membrane transporters play a crucial role",       # NumPy
    }
    by_pmid = {str(r.get("pmid")): r for r in records if r.get("pmid")}
    for pmid, start in wrong_start.items():
        assert pmid in by_pmid, f"pmid {pmid} is missing from the corpus"
        assert not _norm_abstract(by_pmid[pmid].get("abstract")).startswith(start), pmid
    numpy_abstract = _norm_abstract(by_pmid["32939066"].get("abstract"))
    if (PAPERS / "PUBLIC_EXPORT.json").is_file():
        # The public copy (tools/export_public_corpus.py) blanks every abstract, so there is no
        # restored abstract to find; a rebuilt one must still be NumPy's own.
        assert numpy_abstract == "" or numpy_abstract.startswith(
            "array programming provides a powerful"), "pmid 32939066 holds another abstract"
    else:
        assert numpy_abstract.startswith(
            "array programming provides a powerful"), "NumPy's own abstract was not restored"


def test_pubmed_records_with_a_pmid_have_a_url(records):
    missing = [r["title"][:60] for r in records
               if "pubmed" in _sources(r) and r.get("pmid") and not r.get("url")]
    assert not missing, f"{len(missing)} PubMed record(s) with a PMID and no url, e.g. {missing[:3]}"
