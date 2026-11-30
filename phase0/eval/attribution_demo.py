"""Sentence-grounded attribution — a keyless before/after demo (architecture/16).

architecture/16 proved Phase-0 integrity is GENERATION-GATED: the 3B writer
paraphrases faithfully but MISATTRIBUTES citations (tags a sentence [P1] when some
OTHER retrieved passage supports it), so a strict checker scores it 0/16 — for the
wrong reason (the claim is grounded; the *citation* is wrong).

Sentence-grounded attribution fixes the citation post-hoc with the verifier:
  - GROUNDED  (some passage supports it)  -> trustworthy, re-cited to that passage.
  - FABRICATED (no passage supports it)   -> still flagged.

The verifier is the configured one (AISCI_VERIFY, default stub; build_verifier). Cross-passage
re-citation only runs for a meaning-aware verifier (nli/llm): citations.verify_answer gates it on
`meaning_aware`, so under the keyless stub the two misattribution cases, which are verbatim copies
of the OTHER passage, stay flagged by design, and the run shows only that the fabrication stays
flagged. With AISCI_VERIFY=nli or llm the misattributions are expected to be re-cited to [P2]. Run:
    PYTHONPATH=. python3 eval/attribution_demo.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aiscience.config import load                         # noqa: E402
from aiscience.knowledge.citations import verify_answer   # noqa: E402
from aiscience.models.gateway import build_llm            # noqa: E402
from aiscience.models.verifier import build_verifier      # noqa: E402
from aiscience.types import Answer, Chunk, Hit, Paper      # noqa: E402


def _hit(cid: str, text: str) -> Hit:
    return Hit(chunk=Chunk(id=cid, paper_id=cid, text=text),
               paper=Paper(id=cid, title=cid, abstract=text), score=1.0, summary=text)


# Each case: (kind, label, [passages], writer_output). The real 3B failure ALWAYS cites — just
# the wrong [P#] (the misattribution); here the sentence is a verbatim copy of [P2]. The
# fabrication is the control: no passage backs it, so it must stay flagged.
CASES = [
    ("misattribution", "misattribution (the architecture/16 example)",
     ["Organic systems struggle with existing machine-learning interatomic potentials.",   # P1 = problem
      "Multiscale equivariant models with active learning improve data efficiency."],       # P2 = solution
     "Multiscale equivariant models with active learning improve data efficiency [P1]."),    # cited P1 (wrong)
    ("misattribution", "misattribution (cited the wrong neighbour)",
     ["Bayesian optimization improves catalyst reaction yield with fewer experiments.",      # P1
      "Graph neural networks predict molecular properties accurately from structure."],       # P2 = the support
     "Graph neural networks predict molecular properties accurately from structure [P1]."),    # cited P1 (wrong)
    ("precise", "already precise (no change expected)",
     ["Bayesian optimization improves catalyst reaction yield with fewer experiments.",
      "Protein structure prediction from sequence with deep learning."],
     "Bayesian optimization improves catalyst reaction yield with fewer experiments [P1]."),
    ("fabrication", "fabrication (must stay flagged)",
     ["The catalyst improves reaction yield under mild conditions."],
     "The moon is made of green cheese [P1]."),
]


def _run(text: str, hits: list[Hit], verifier, *, attribute: bool) -> Answer:
    ans = Answer(question="q", text=text, hits=hits)
    verify_answer(ans, verifier, attribute=attribute)
    return ans


def main(verifier=None) -> int:
    if verifier is None:
        s = load()
        verifier = build_verifier(s, build_llm(s))          # the configured AISCI_VERIFY
    vname = getattr(verifier, "name", "stub")
    print(f"verifier: {vname}\n")
    print(f"{'case':<46} {'legacy':>8} {'+attrib':>9}  result")
    print("-" * 86)
    fixed = 0
    for kind, label, passages, writer in CASES:
        hits = [_hit(f"c{i+1}", p) for i, p in enumerate(passages)]
        legacy = _run(writer, hits, verifier, attribute=False)
        attrib = _run(writer, hits, verifier, attribute=True)
        legacy_ok = not legacy.unverified
        attrib_ok = not attrib.unverified
        c = attrib.claims[0]
        if attrib_ok and not legacy_ok:
            fixed += 1
            note = f"RE-CITED -> [{c.passage_id}] (grounded, precise={c.cited_precise})"
        elif attrib_ok and legacy_ok:
            note = "unchanged (already precise)"
        elif kind == "fabrication":
            note = f"flagged (grounded={c.grounded}) — fabrication stays flagged"
        elif kind == "misattribution":
            note = (f"flagged (grounded={c.grounded}) — misattribution not rescued"
                    + (" by the stub" if vname == "stub" else ""))
        else:
            note = f"flagged (grounded={c.grounded})"
        print(f"{label:<46} {'PASS' if legacy_ok else 'FLAG':>8} "
              f"{'PASS' if attrib_ok else 'FLAG':>9}  {note}")

    print("-" * 86)
    n_mis = sum(1 for k, *_ in CASES if k == "misattribution")
    if fixed:
        print(f"attribution recovered {fixed} of {n_mis} grounded-but-miscited claim(s) the strict "
              f"checker would otherwise reject.")
    elif vname == "stub":
        # Both misattribution sentences are verbatim copies of [P2], so the stub's token overlap
        # would support them; what stops the re-cite is the meaning_aware gate, not paraphrase.
        print(f"Under the stub verifier attribution recovered 0 of {n_mis} miscited claims: the stub "
              f"is barred from\ncross-passage re-citation by design (citations.verify_answer: "
              f"meaning_aware), because token\noverlap cannot tell a faithful restatement from a "
              f"lexical-overlap fabrication. Set\nAISCI_VERIFY=nli or llm to run this demo with a "
              f"meaning-aware verifier.")
    else:
        print(f"attribution recovered 0 of {n_mis} miscited claims with verifier '{vname}'.")
    print("The fabrication case must stay flagged under every verifier.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
