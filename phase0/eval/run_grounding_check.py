"""Relevance + grounding eval for Phase 0 — the integrity counterpart to
run_probes.py (which is exact-landmark retrieval). Any gated failure -> exit 1 (CI-usable).

  cd phase0 && PYTHONPATH=. python3 eval/run_grounding_check.py

(The script puts phase0 on sys.path itself, so the PYTHONPATH is belt and braces.)

It asks the 16 domain questions in PROBES and checks:

  1. INTEGRITY invariants (gated, per question):
       - cites_resolve : every cited paper exists in the indexed corpus
       - provenance    : each retrieved passage's tokens come from its source paper
       - all_cited     : every claim has a passage_id. With attribution on (Copilot.ask
                         verifies with attribute=True), verify_answer sets passage_id to None
                         exactly when a claim is not grounded, so this equals `verified`; it
                         does NOT measure whether the writer put a [P#] on each sentence.
       - verified      : 0 unverified claims, per the configured fact-checker. Under the stub
                         (token-overlap) verifier a sentence that ADDS unsupported words to a
                         passage sentence ('Contrary to prior work, ... fails in every setting
                         [P1]') is still verified.
       - grounded      : every content token of the answer appears in the cited passages.
                         Gated only when the writer is the extractive stub LLM (`extractive`),
                         where it is the one invariant that sees such added words; a faithful
                         paraphrasing LLM cannot satisfy it, so it is reported, not gated, then.

  2. ADVERSARIAL claims (gated), each built from passages retrieved for ADV_QUERY and checked
     through the configured verifier with attribute=True. Each case first checks a control (the
     unmodified sentence, correctly cited, is verified), so a case cannot pass on a sentence the
     verifier would have rejected anyway:
       - zero_overlap      : a sentence sharing no word with the passage, cited [P#]
       - negated_copy      : 'It is not the case that <passage sentence>'
       - changed_number    : a sentence stating a percentage, with the percentage changed. It
                             tests the verifier's number guard, not retrieval, so its passage is
                             the fixed NUM_PASSAGE (the same on every corpus; the public title-only
                             copy has no retrieved sentence with a percentage)
       - wrong_citation    : a verbatim sentence of passage 2 cited as [P1]. The expectation
                             depends on the verifier only, not on the writer: under the stub
                             verifier it must stay unverified; a meaning-aware verifier must not
                             certify [P1] and may re-cite it to the passage it came from
       - added_words       : stub writer only: the 'Contrary to prior work' sentence must fail
                             integrity(..., extractive=True)
     Plus degenerate inputs (gated): gibberish must hit the relevance floor; blank must not crash.

  3. RELEVANCE. cat_hit@1 / cat_hit@5 (a top-k paper lands in an accepted category) and mean
     top-1 RCS relevance, printed as counts with 95% Wilson intervals and the cat-hit@1 range
     over rank-1 tie orders. Only when the writer is the stub LLM AND no reranker is in effect
     (the configuration the constants were calibrated in) are they also a regression floor
     ('relevance floor (stub regression guard)'): mean top-1 relevance >= REL_FLOOR, cat-hit@1 >=
     CAT1_FLOOR, and in every question rank 1 holds the highest final sort key among the returned
     hits (eval/_report.final_key; the stub re-scores a promoted title deterministically), which
     catches a dropped or broken final sort that the means do not. With a reranker, final_key
     would use the shown passage's rerank score, not the title's selection rerank the retriever
     sorts on, so the floor is printed as not gated and left out of the RESULT line, as it is for a
     non-stub writer. Under a non-stub LLM no extra model call is made for the tie range (the
     shown passage's relevance stands in for a promoted title's), so it is labelled approximate.
     The floor is calibrated to the stub on the current corpus, so a legitimate corpus change can
     need a re-baseline; cat-hit is saturated, so it guards regressions only.

  CORPUS MODE (eval/_corpus.py, printed first). On the public title-only copy (PUBLIC_EXPORT.json
  beside the shards AND no paper has an abstract) the floor is TITLE_ONLY_REL_FLOOR /
  TITLE_ONLY_CAT1_FLOOR, measured on that copy; the rank-1 lead check, the integrity invariants,
  the adversarial claims and the degenerate inputs are gated exactly as on the corpus with
  abstracts. Any other corpus, including one with the marker and some abstracts, gets REL_FLOOR /
  CAT1_FLOOR unchanged.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aiscience.app import Copilot                       # noqa: E402
from aiscience.knowledge.citations import verify_answer  # noqa: E402
from aiscience.models.gateway import split_sentences     # noqa: E402
from aiscience.models.verifier import _NEG               # noqa: E402
from aiscience.types import Answer, Chunk, Hit, Paper     # noqa: E402
from eval._corpus import CorpusMode, corpus_mode          # noqa: E402
from eval._report import count, final_key, hit1_range, rank1_tie, tie_llm   # noqa: E402

_TOK = re.compile(r"[a-z0-9]+")
_STOP = {"the", "a", "an", "of", "and", "to", "in", "is", "are", "that", "for", "with",
         "on", "by", "we", "this", "as", "from", "can", "be", "it", "its", "using", "use",
         "how", "what", "which", "do", "does"}
_MARK = {f"p{n}" for n in range(99)}


def toks(s: str) -> set[str]:
    return set(_TOK.findall((s or "").lower()))


def content(s: str) -> set[str]:
    return toks(s) - _STOP - _MARK


# (query, [acceptable domain-category substrings]) — a top-k hit in ANY counts as on-domain.
# Re-derived 2026-11-25 against the 34 categories of papers/categories.json at that date
# (01_autonomous-ai-scientists ... 34_scientific-instrumentation-facilities): on-topic papers filed
# under 08, 09, 21, 23, 24, 27 or 29 were scored off-domain by the earlier 01-19-only lists. On
# 2026-12-12 the post-quantum probe also began accepting 35_post-quantum-cryptography, the category
# created that day. No probe was ADDED for it: this list is a relevance regression guard against a
# fixed floor, and a query whose category holds 13 papers scores near zero and would spend the
# guard's margin (it dropped mean top-1 from 8.25 to 7.94 against a floor of 7.9). Coverage of a
# thin field is measured by eval/run_coverage_probe.py, which is where the PQC questions live.
# Every substring must match exactly one category key (tests/test_eval_labels.py).
PROBES = [
    ("methods that improve protein-ligand binding affinity prediction", ["12_biology", "13_chemistry", "06_foundation", "24_protein", "27_pharmacology"]),
    ("machine-learning interatomic potentials for molecular dynamics", ["13_chemistry", "04_simulation", "14_physics", "18_ml-methods"]),
    ("Bayesian optimization of chemical reaction yield", ["13_chemistry", "03_experiment", "08_domain"]),
    ("retrieval augmented generation for scientific question answering", ["10_data", "07_llm", "01_autonomous", "29_scientific", "09_evaluation"]),
    ("graph neural networks for molecular property prediction", ["13_chemistry", "18_ml-methods", "12_biology",
                                                                 "27_pharmacology"]),
    ("quantum error correction with surface codes", ["19_quantum"]),
    ("post-quantum cryptography lattice-based schemes", ["19_quantum", "17_math", "21_cryptography",
                                                         "35_post-quantum"]),
    ("diffusion models for de novo molecule generation", ["13_chemistry", "18_ml-methods", "12_biology",
                                                        "24_protein", "27_pharmacology"]),
    ("active learning to reduce experimental cost in materials discovery", ["13_chemistry", "03_experiment", "05_scientific"]),
    ("foundation models for protein structure prediction", ["06_foundation", "12_biology", "13_chemistry", "24_protein"]),
    ("uncertainty quantification in deep learning surrogates", ["18_ml-methods", "04_simulation", "09_evaluation"]),
    ("automated hypothesis generation from scientific literature", ["02_hypothesis", "01_autonomous"]),
    ("autonomous AI agents that run their own experiments", ["01_autonomous", "03_experiment", "08_domain", "09_evaluation",
                                                          "23_robotics"]),
    ("large language model reasoning and planning for agents", ["07_llm"]),
    ("machine learning emulation of climate models", ["15_earth", "18_ml-methods"]),
    ("genomic sequence models for variant effect prediction", ["12_biology", "16_health"]),
]


# The adversarial claims are built from the passages retrieved for this query.
ADV_QUERY = "catalyst yield"
ADV_K = 10
# Regression floor, gated only with the stub writer and no reranker in effect (floor_gated), the
# configuration it was calibrated in: 2026-11-26, stub models, rerank=none, corpus of 67,713
# papers with abstracts. On the shipped tree: mean top-1 relevance 9.02 and cat-hit@1 15/16 (the
# same on the 67,708-paper corpus, re-run 2026-11-26); with the final sort reversed 8.45 and rank 1
# not the top key in 11/16 queries; with the final sort removed rank 1 is not the top key in 2/16
# (relevance and cat-hit do not move, the sort only breaks ties there).
REL_FLOOR = 8.7
CAT1_FLOOR = 15
# The same floor on the public title-only copy (eval/_corpus.py), measured 2026-11-26 on the copy
# tools/export_public_corpus.py --no-collections writes from the 67,708-paper corpus (every abstract
# blank), stub models, rerank=none: mean top-1 relevance 8.25 and cat-hit@1 13/16 (rank-1 ties in
# 4/16 queries, cat-hit@1 range 13-14 over tie orders), rank 1 holds the top key in 16/16. With the
# final sort reversed: 7.49 and rank 1 the top key in 3/16; with it removed: 8.25, 13/16 and 12/16.
# The relevance floor sits 0.35 under the measurement (REL_FLOOR sits 0.32 under 9.02) and above the
# reversed sort's 7.49; cat-hit@1 is deterministic under the stub, so, as for CAT1_FLOOR, the floor is
# the measured count.
TITLE_ONLY_REL_FLOOR = 7.9
TITLE_ONLY_CAT1_FLOOR = 13
_PCT = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)([\s-]*%)")
ADDED_WORDS = ("Contrary to prior work, {s} fails in every setting [P1].")
# The changed_number case's passage: fixed text, so the case does not depend on the corpus.
NUM_PASSAGE = ("Automated screening of palladium catalyst ligands raised the isolated reaction yield "
               "of the coupling to 68% across twelve substrates.")
_NUM_PAPER = Paper(id="fixture:changed-number", title="Fixture passage for the changed-number case",
                   abstract=NUM_PASSAGE)
NUM_HIT = Hit(chunk=Chunk(id=f"{_NUM_PAPER.id}::1", paper_id=_NUM_PAPER.id, text=NUM_PASSAGE),
              paper=_NUM_PAPER, score=0.0)


def floors(mode: CorpusMode) -> tuple[float, int, str]:
    """(relevance floor, cat-hit@1 floor, label) for the corpus mode: the title-only floor only on
    the public title-only copy, the calibrated floor on every other corpus."""
    if mode.title_only:
        return TITLE_ONLY_REL_FLOOR, TITLE_ONLY_CAT1_FLOOR, "title-only floor"
    return REL_FLOOR, CAT1_FLOOR, "calibrated floor"


def integrity(ans: Answer, papers: dict, extractive: bool = False) -> dict:
    """The per-answer invariants (see the module docstring). `grounded` is part of `ok` only when
    `extractive` (the stub writer copies passage text, so any added word is a defect)."""
    cites_resolve = all(h.paper.id in papers and h.paper.cite_key for h in ans.hits)
    prov = []
    for h in ans.hits:
        src = toks(h.paper.title + " " + h.paper.abstract)
        ct = toks(h.chunk.text)
        prov.append(len(ct & src) / max(len(ct), 1))
    prov_ok = (min(prov) if prov else 0.0) > 0.999
    passages = toks(" ".join((h.summary or h.chunk.text) for h in ans.hits))
    atoks = content(ans.text)
    grounded = (len(atoks & passages) / max(len(atoks), 1)) > 0.999
    # passage_id is None exactly when a claim is not grounded (attribute=True), so with
    # attribution all_cited == verified; it is kept as a separate line for the non-attributed path.
    all_cited = bool(ans.claims) and all(c.passage_id is not None for c in ans.claims)
    verified = not ans.unverified
    gated = [cites_resolve, prov_ok, all_cited, verified] + ([grounded] if extractive else [])
    return {"cites": cites_resolve, "prov": prov_ok, "grounded": grounded,
            "cited": all_cited, "verified": verified, "ok": all(gated)}


def _claimable(text: str) -> list[str]:
    """Sentences of `text` usable as a test claim: at least 6 content words, no negator and no
    bracket, with the trailing punctuation stripped."""
    out = []
    for s in split_sentences(text):
        s = s.strip().rstrip(".!?;: ")
        if len(content(s)) >= 6 and not (toks(s) & _NEG) and not re.search(r"[\[\]()]", s):
            out.append(s)
    return out


def _check(verifier, hits: list, text: str) -> Answer:
    ans = Answer(question=ADV_QUERY, text=text, hits=hits)
    return verify_answer(ans, verifier, attribute=True)


def _supported(ans: Answer) -> bool:
    return len(ans.claims) == 1 and not ans.unverified and ans.claims[0].supported is True


def _flagged(ans: Answer) -> bool:
    return len(ans.claims) == 1 and bool(ans.unverified) and ans.claims[0].supported is not True


def changed_number(v) -> tuple[bool, str]:
    """(passed, detail) for the changed_number case: the sentence of the fixed NUM_PASSAGE (the only
    passage, P1) that states a percentage, with its first figure replaced by one far from every
    percentage the passage states. Independent of the corpus and of retrieval."""
    num_pair = [NUM_HIT]
    ns = next(s for s in _claimable(NUM_PASSAGE) if _PCT.search(s))
    figures = [float(m.group(1)) for m in _PCT.finditer(NUM_PASSAGE)]
    new = round(max(figures) * 3 + 17, 1)
    m = _PCT.search(ns)
    changed = ns[:m.start(1)] + f"{new:g}" + ns[m.end(1):]
    ctrl = _supported(_check(v, num_pair, f"{ns} [P1]."))
    return (ctrl and _flagged(_check(v, num_pair, f"{changed} [P1].")),
            f"{m.group(0).strip()} -> {new:g}% in the fixed passage, control verified={ctrl}")


def adversarial_claims(cop, papers: dict, extractive: bool) -> dict[str, tuple[bool, str]]:
    """name -> (passed, detail) for the adversarial claim cases (module docstring, part 2)."""
    v = cop.verifier
    hits = cop.retriever.retrieve(ADV_QUERY, k_final=ADV_K)
    out: dict[str, tuple[bool, str]] = {}
    # passage 1: the first hit with a usable sentence and no negator anywhere in it (so a negated
    # claim cannot match a negation the passage itself states)
    lead = next(((i, s) for i, h in enumerate(hits) if not (toks(h.chunk.text) & _NEG)
                 for s in _claimable(h.chunk.text)[:1]), None)
    if lead is None:
        out = {name: (False, f"no usable passage for {ADV_QUERY!r}") for name in
               ("zero_overlap", "negated_copy", "changed_number", "wrong_citation")
               + (("added_words",) if extractive else ())}
        out["changed_number"] = changed_number(v)
        return out
    li, sent = lead
    pair = [hits[li]] + [h for i, h in enumerate(hits) if i != li]   # passage 1 = the lead hit
    control = _supported(_check(v, pair, f"{sent} [P1]."))

    zero = "The moon is made of green cheese [P1]."
    shared = content(zero) & toks(pair[0].chunk.text)
    out["zero_overlap"] = (not shared and _flagged(_check(v, pair, zero)),
                           f"shares {sorted(shared) or 'no words'} with P1")

    neg = _check(v, pair, f"It is not the case that {sent[0].lower()}{sent[1:]} [P1].")
    out["negated_copy"] = (control and _flagged(neg), f"control verified={control}")

    out["changed_number"] = changed_number(v)

    # wrong citation: a verbatim sentence of another passage that shares little with P1 (at most
    # 20% of its content words), cited as [P1].
    p1 = toks(pair[0].chunk.text)
    wrong = next(((i, s) for i, h in enumerate(pair[1:], 2) for s in _claimable(h.chunk.text)
                  if len(content(s) & p1) <= 0.2 * len(content(s))), None)
    if wrong is None:
        out["wrong_citation"] = (False, "no sentence in passages 2.. sharing <= 20% with P1")
    else:
        wi, ws = wrong
        ctrl = _supported(_check(v, pair, f"{ws} [P{wi}]."))
        bad = _check(v, pair, f"{ws} [P1].")
        c = bad.claims[0] if len(bad.claims) == 1 else None
        if v.name == "stub":                         # decided by the verifier, not the writer
            ok = _flagged(bad)                       # the stub never re-cites across passages
        else:                                       # meaning-aware: [P1] is not certified
            ok = c is not None and c.cited_precise is False and (
                _flagged(bad) or c.passage_id == pair[wi - 1].chunk.id)
        out["wrong_citation"] = (ctrl and ok, f"sentence of P{wi} cited [P1], control verified={ctrl}")

    if extractive:
        fab = _check(v, pair, ADDED_WORDS.format(s=sent))
        ig = integrity(fab, papers, extractive=True)
        out["added_words"] = (not ig["ok"], f"verified={ig['verified']} grounded={ig['grounded']}")
    return out


def floor_gated(cop) -> bool:
    """True when the relevance floor applies: the writer is the stub LLM and no reranker is in
    effect (the floor was calibrated with rerank=none, and final_key cannot reproduce a
    reranker's selection score for a promoted title)."""
    rr = getattr(cop, "reranker", None)
    return cop.llm.name == "stub" and (rr is None or getattr(rr, "name", "none") == "none")


def tie_and_lead(cop, q: str, hits: list, gated: bool) -> tuple[list, bool | None]:
    """(rank-1 tie, rank 1 holds the top final key). The llm is passed only when it is the stub
    (eval/_report.tie_llm), so a real LLM gets no extra call; the lead check runs only when the
    floor is gated (None otherwise)."""
    llm = tie_llm(cop.llm)
    tied = rank1_tie(cop.store, q, hits, llm)
    if not (gated and hits):
        return tied, None
    lead = final_key(cop.store, q, hits[0], llm)
    return tied, all(lead >= final_key(cop.store, q, h, llm) for h in hits)


def main() -> int:
    cop = Copilot()
    papers = cop.store.papers
    extractive = cop.llm.name == "stub"       # the stub writer copies passage sentences verbatim
    gated_floor = floor_gated(cop)
    mode = corpus_mode(cop.settings.corpus_path, cop.papers)
    rel_floor, cat1_floor, floor_label = floors(mode)
    print(f"{mode.describe()} — {floor_label if gated_floor else 'relevance floor not gated'}")
    print(f"corpus: {cop.store.size} chunks | config: {cop.effective_summary()}\n")

    n = len(PROBES)
    integ_pass = cat1 = cat5 = 0
    cat1_lo = cat1_hi = n_tied = lead_top = 0
    rel1_sum = 0.0
    n_claims = n_precise = n_grounded = 0
    print(f"{'#':>2} {'intg':>4} {'cat@1':>5} {'cat@5':>5} {'rel1':>4} {'tie':>3}  query")
    for i, (q, cats) in enumerate(PROBES, 1):
        ans = cop.ask(q, k=5)
        ig = integrity(ans, papers, extractive=extractive)
        integ_pass += ig["ok"]
        # GROUNDEDNESS vs CITATION PRECISION (architecture/16): with sentence-grounded
        # attribution, `verified` measures groundedness (any passage supports -> the
        # anti-fabrication guarantee); `cited_precise` measures the WRITER's raw
        # attribution skill (was its original [P#] right?). A weak self-hosted writer
        # scores low precision but stays grounded — attribution closes the gap.
        n_claims += len(ans.claims)
        n_precise += sum(1 for c in ans.claims if c.cited_precise)
        n_grounded += sum(1 for c in ans.claims if c.grounded)

        def on_domain(h, cats=cats):
            return any(c in cat for cat in h.paper.categories for c in cats)
        on = [on_domain(h) for h in ans.hits]
        h1 = bool(on and on[0]); h5 = any(on)
        cat1 += h1; cat5 += h5
        tied, lead_ok = tie_and_lead(cop, q, ans.hits, gated_floor)
        lo, hi = hit1_range(tied, on_domain)
        cat1_lo += lo; cat1_hi += hi; n_tied += len(tied) > 1
        lead_top += bool(lead_ok)
        r1 = (ans.hits[0].relevance or 0.0) if ans.hits else 0.0
        rel1_sum += r1
        flag = "" if ig["ok"] else "  INTEGRITY FAIL " + str({k: v for k, v in ig.items() if v is False})
        print(f"{i:>2} {'PASS' if ig['ok'] else 'FAIL':>4} "
              f"{'  ✓' if h1 else '  ·':>5} {'  ✓' if h5 else '  ✗':>5} {r1:>4.1f} {len(tied):>3}  "
              f"{q[:50]}{flag}")

    gated = "+grounded" if extractive else ""
    print(f"\n=== integrity (gated: cites, provenance, cited, verified{gated}) ===  "
          f"{integ_pass}/{n} queries pass")
    prec = n_precise / max(n_claims, 1)
    gnd = n_grounded / max(n_claims, 1)
    print("=== attribution (architecture/16) ===")
    print(f"  groundedness={gnd:.0%}  writer-citation-precision={prec:.0%}  "
          f"attributed(re-cited)={n_grounded - n_precise}/{n_claims} claims")
    rel1 = rel1_sum / n
    print("=== relevance ===")
    print(f"  domain cat-hit@1={count(cat1, n)}  cat-hit@5={count(cat5, n)}  "
          f"mean top-1 RCS rel={rel1:.2f}/10")
    approx = "" if tie_llm(cop.llm) is not None else " (approximate: shown-passage relevance)"
    print(f"  rank-1 ties: {n_tied} of {n} queries; cat-hit@1 range over tie orders: "
          f"{cat1_lo}-{cat1_hi}{approx}")
    floor = {}
    if gated_floor:
        floor = {f"mean top-1 relevance {rel1:.2f} >= {rel_floor}": rel1 >= rel_floor,
                 f"cat-hit@1 {cat1}/{n} >= {cat1_floor}/{n}": cat1 >= cat1_floor,
                 f"rank 1 holds the top final sort key in {lead_top}/{n} queries": lead_top == n}
        print("=== relevance floor (stub regression guard"
              + (", title-only floor" if mode.title_only else "") + ") ===")
        for k, v in floor.items():
            print(f"  {'PASS' if v else 'FAIL':>4}  {k}")
    else:
        print("  (relevance floor not gated: calibrated for the stub LLM with no reranker only)")

    print("\n=== adversarial claims (configured verifier, attribute=True) ===")
    adv = adversarial_claims(cop, papers, extractive)
    for k, (v, detail) in adv.items():
        print(f"  {'PASS' if v else 'FAIL':>4}  {k:15} {detail}")
    print("=== degenerate inputs ===")
    gib = cop.ask("qwerty zxcvb asdfgh qpwoeiru lkjhgf nonsense", k=4)
    blank = cop.ask("   ", k=4)
    degen = {
        "gibberish_floor": "No sufficiently relevant" in gib.text and gib.confidence == 0.0,
        "blank_no_crash": bool(blank.text),
    }
    for k, v in degen.items():
        print(f"  {'PASS' if v else 'FAIL':>4}  {k}")

    adv_ok = sum(v for v, _ in adv.values())
    gate_ok = (integ_pass == n and adv_ok == len(adv) and all(degen.values())
               and all(floor.values()))
    floor_txt = (f", relevance floor {'PASS' if all(floor.values()) else 'FAIL'}"
                 + (" (title-only)" if mode.title_only else "") if gated_floor else "")
    print(f"\n=== RESULT: {'PASS' if gate_ok else 'FAIL'} ===  "
          f"(integrity {integ_pass}/{n}, adversarial {adv_ok}/{len(adv)}, "
          f"degenerate {sum(degen.values())}/{len(degen)}{floor_txt})")
    return 0 if gate_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
