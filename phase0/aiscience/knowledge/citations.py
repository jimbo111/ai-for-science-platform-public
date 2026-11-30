"""Citation / faithfulness verification — the trust layer (architecture 03 §3 / 16).

Parses an answer into claims (each tagged with a [P#]/(P#) citation), then asks a
`Verifier` whether each claim is *supported by* the passage it cites. The verifier judges the
claim against the cited hit's SOURCE text (`h.chunk.text`), never against `h.summary`: with a
real LLM the summary is that model's own unchecked output, so judging against it would let a
hallucinated or injected summary certify a claim the source does not make. The summary is
writer context only. The verifier is swappable (token-overlap stub / self-hosted LLM judge /
NLI cross-encoder) — see `aiscience/models/verifier.py`. Unsupported claims are flagged,
never silently passed.

With `attribute=True` (sentence-grounded attribution, see architecture/16) the verifier
also re-cites each sentence to the passage that supports it. A weak self-hosted writer produces faithful prose but tags the wrong [P#];
attribution fixes the citation post-hoc using the (strong, correct) checker, so a small
model's misattribution no longer reads as fabrication. It separates groundedness (some
passage supports it, the anti-fabrication guarantee) from citation precision (the
model's original [P#] was right). A sentence no passage supports is still flagged.
"""
from __future__ import annotations

import re

from ..models.gateway import split_sentences
from ..models.verifier import CITE_MARK, StubVerifier
from ..types import Answer, Claim

# A citation MARKER group is a CITE_MARK match (shared with the verifier; linear-time, matched
# brackets only, so "[P1)" is not a marker): [P1] (P1), grouped [P1, P3] (P1 and P2), adjacent
# [P1][P2] (two matches), ranges [P1-P3] [P1–P3] [P1 to P3]. A SQUARE-bracket group is always a
# marker. A PARENTHESISED group is a marker only when every number in it (ranges expanded) names a
# retrieved passage (1..n_hits); otherwise it is prose such as "(p53)" or "(P450)" and is left
# in the text untouched. `_is_marker` is the one place that rule lives; extraction, the content-
# token check, re-citing and stripping all go through it.
# a range token ("P1-P3" / "P1 to P3") vs a single number, left-to-right to preserve order. The
# second number may carry its own 'P' prefix (P1-P3), so skip an optional 'P' before it.
_RANGE_OR_NUM = re.compile(r"(\d+)\s*(?:-|–|—|to)\s*P?\s*(\d+)|(\d+)", re.I)
_TOK = re.compile(r"[a-z0-9]+")
# a line break with the whitespace around it. It separates two claims only at a paragraph break (a
# blank line) or before a list item (see `_LIST_ITEM`); any other single newline is a hard wrap
# inside a sentence and is read as a space (see `_blocks`).
_LINE_BREAK = re.compile(r"(\s*\n\s*)")
# a line that starts a list item: "-", "*", "•", or digits followed by "." or ")", then whitespace
# (or the end of the line), so "-5 °C" or "3.5 mg" at the start of a wrapped line is not a list item
_LIST_ITEM = re.compile(r"(?:[-*•]|\d+[.)])(?:\s|$)")
# the most content tokens an uncited lead-in line ("Key findings:") may have and not be a claim
_LEAD_IN_MAX_TOKENS = 4


def _toks(s: str) -> set[str]:
    return set(_TOK.findall((s or "").lower()))


def _blocks(text: str) -> tuple[list[str], list[str]]:
    """Split `text` at its claim boundaries: (blocks, separators), len(separators) ==
    len(blocks) - 1, where separators[i] is the original whitespace between blocks i and i+1.
    A line break is a boundary when it holds a blank line, when the next line starts a list item,
    or at the end of the text; any other line break is a hard wrap and is joined into the block
    with one space, so a sentence (or a marker such as "[P1,\nP2]") that wraps is read whole."""
    parts = _LINE_BREAK.split(text or "")
    blocks, seps = [parts[0]], []
    for i in range(1, len(parts), 2):
        sep, line = parts[i], parts[i + 1]
        if sep.count("\n") >= 2 or not line or _LIST_ITEM.match(line):
            seps.append(sep)
            blocks.append(line)
        else:
            blocks[-1] += " " + line
    return blocks, seps


def _starts_list(blocks: list[str], after: int) -> bool:
    """Whether the first non-empty block after index `after` starts with a list marker."""
    for b in blocks[after + 1:]:
        if b.strip():
            return bool(_LIST_ITEM.match(b.lstrip()))
    return False


def _group_nums(group: str) -> list[int]:
    """The passage numbers in one marker group, ranges expanded inclusively, first-seen order."""
    seen: dict[int, None] = {}
    for m in _RANGE_OR_NUM.finditer(group):
        if m.group(3) is not None:                       # a single number
            seen.setdefault(int(m.group(3)), None)
        else:                                            # a range a-b -> expand inclusively
            lo, hi = sorted((int(m.group(1)), int(m.group(2))))
            if hi - lo <= 50:                            # sanity bound (a marker isn't a huge range)
                for x in range(lo, hi + 1):
                    seen.setdefault(x, None)
            else:
                seen.setdefault(lo, None)
                seen.setdefault(hi, None)
    return list(seen)


def _is_marker(group: str, n_hits: int | None) -> bool:
    """Whether a CITE_MARK match is a citation marker. Square brackets: always. Parentheses: only
    when every number in the group is in 1..n_hits. n_hits=None (no passage count known) treats
    every match as a marker."""
    if n_hits is None or group.startswith("["):
        return True
    nums = _group_nums(group)
    return bool(nums) and all(1 <= x <= n_hits for x in nums)


def _markers(text: str, n_hits: int | None = None) -> list[str]:
    """The marker groups in `text`, in order."""
    return [m.group(0) for m in CITE_MARK.finditer(text or "") if _is_marker(m.group(0), n_hits)]


def _strip_markers(text: str, n_hits: int | None = None, repl: str = " ") -> str:
    """`text` with its marker groups replaced by `repl`; non-marker brackets are kept as written."""
    return CITE_MARK.sub(lambda m: repl if _is_marker(m.group(0), n_hits) else m.group(0), text or "")


def _cite_nums(text: str, n_hits: int | None = None) -> list[int]:
    """Cited passage numbers in `text`, de-duplicated in first-seen order. Handles single, grouped,
    adjacent, and range markers ([P1] (P2) [P1, P3] (P1 and P2) [P1][P2] [P1-P3] [P1 to P3]) — a
    small writer varies wildly; a range is expanded to its full inclusive set. With
    `n_hits`, a parenthesised group counts only when all its numbers are in 1..n_hits, so prose
    such as "(p53)" is not read as a citation."""
    seen: dict[int, None] = {}
    for g in _markers(text, n_hits):
        for x in _group_nums(g):
            seen.setdefault(x, None)
    return list(seen)


def _best_support(verifier, claim: str, candidates: list) -> tuple:
    """(best_hit, best_score, errors, raised) over `candidates` by verifier entailment;
    (None, 0.0, 0, "") when there are none. The claim is judged against each hit's SOURCE text
    (`chunk.text`). `errors` counts verifier calls that failed: an exception raised here, plus any increase of
    the verifier's own `failures` counter (LLMVerifier catches its errors, scores 0.0 and counts
    them). Iteration stops at the first error, so a dead judge is not called once per passage.
    The `failures` delta is read from a verifier object that is shared across concurrent requests,
    so a failure in another request can be counted here; the effect is conservative (the claim is
    marked not checked, never wrongly grounded). `raised` is the text of the last exception the
    verifier raised here ("" when none), for the answer's degraded_reason."""
    if not candidates:
        return None, 0.0, 0, ""
    best_hit, best = candidates[0], -1.0
    errors = 0
    raised = ""
    for h in candidates:
        before = getattr(verifier, "failures", 0)
        try:
            s = verifier.entails(claim, h.chunk.text)   # the source passage, not the RCS summary
        except Exception as e:                     # a verifier that RAISES (e.g. an NLI cross-encoder
            s = 0.0                                 # OOM/bad-input) must fail CLOSED, never crash the
            errors += 1                             # answer pipeline; the failure is counted.
            raised = f"{type(e).__name__}: {e}"[:200]
        errors += max(0, getattr(verifier, "failures", 0) - before)
        if s > best:
            best, best_hit = s, h
        if errors:
            break
    return best_hit, best, errors, raised


def _recite(sent: str, n: int, n_hits: int | None = None) -> str:
    """Strip any existing [P#]/(P#) markers (see `_is_marker`) and re-cite the sentence to
    passage n, preserving the sentence's terminal punctuation (don't coerce '?'/'!' into '.')
    and normalizing whitespace (no leading/double space from a removed inline marker)."""
    base = re.sub(r"\s+", " ", _strip_markers(sent, n_hits)).strip()
    m = re.search(r"[.!?]+$", base)
    if m:
        end, base = base[m.start():], base[:m.start()].rstrip()   # keep the FULL run ("..."/"?!"), not [0]
    else:
        end = "."
    return f"{base} [P{n}]{end}"


def verify_answer(answer: Answer, verifier=None, *, attribute: bool = False) -> Answer:
    """Populate answer.claims and answer.unverified. Mutates and returns answer.
    `verifier` judges support (meaning-based when LLM/NLI; token-overlap when stub).
    `attribute=True` re-cites each sentence to the passage that grounds it (sentence-
    grounded attribution) and rewrites answer.text accordingly.

    A sentence the verifier could not check (it raised, or LLMVerifier counted a failure) is NOT
    reported as unsupported: it keeps its markers, is recorded as Claim(supported=None,
    grounded=None, cited_precise=None) and listed in `unverified`, and it counts towards
    `answer.verifier_failures`, which also sets `answer.degraded`. When the cited check errors the
    cross-passage rescan is skipped, and after two consecutive sentences with errors the verifier
    is not called again for this answer (the remaining claims are recorded as unchecked).

    The answer is cut into blocks at paragraph breaks (a blank line) and before list items (a
    line starting with -, *, •, or digits followed by '.' or ')'); each block is split into
    sentences on its own, so a supported bullet cannot certify a fabricated one next to it. Any
    other single newline is a hard wrap and is read as a space, so a wrapped sentence is one claim.
    Without a repair answer.text is left byte-identical; a rewrite keeps the original separators
    between blocks (a hard wrap inside a rewritten block becomes one space).

    An uncited sentence ending in ':' is a lead-in and not a claim only when it is the last
    sentence of its block, the next non-empty line starts a list item, and it has at most
    `_LEAD_IN_MAX_TOKENS` tokens once markers are stripped ("Key findings:"). Otherwise it is an
    ordinary claim, and an uncited one is listed in `unverified`."""
    verifier = verifier or StubVerifier()
    answer.verifier = getattr(verifier, "name", "stub")           # record which verifier gated it
    meaning_aware = answer.verifier != "stub"                     # NLI/LLM judge meaning, not overlap
    hits = answer.hits
    n_hits = len(hits)
    by_marker = {f"P{i+1}": h for i, h in enumerate(hits)}
    pos = {id(h): i for i, h in enumerate(hits)}            # hit -> its [P#] index
    answer.claims = []
    answer.unverified = []
    blocks, seps = _blocks(answer.text or "")
    out_blocks: list[str] = []                               # the (possibly rewritten) blocks
    repaired = False
    unchecked = 0                                            # claims the verifier could not check
    error_run = 0                                            # consecutive sentences whose check errored
    first_error = ""

    for bi, block in enumerate(blocks):
        out: list[str] = []
        sents = split_sentences(block)
        for si, sent in enumerate(sents):
            markers = _cite_nums(sent, n_hits)             # multi-aware: [P1] (P1,P2) [P1][P2] ...
            n_toks = len(_toks(_strip_markers(sent, n_hits, "")))
            # a sentence needs >=2 CONTENT tokens (markers stripped) to be a claim — so a
            # bare "[P1]" fragment (a citation that split off after a '.') is not a phantom claim.
            # A short uncited sentence ending in ':' that ends its block and is followed by a list
            # ("Key findings:" then "- ...") introduces the list and asserts nothing itself, so it
            # is not a claim either. Any other uncited sentence ending in ':' is a claim.
            lead_in = (not markers and sent.rstrip().endswith(":") and si == len(sents) - 1
                       and n_toks <= _LEAD_IN_MAX_TOKENS and _starts_list(blocks, bi))
            if n_toks < 2 or lead_in:
                out.append(sent)                           # blank / marker-only / lead-in: skip
                continue

            cited = [by_marker[f"P{m}"] for m in markers if f"P{m}" in by_marker]
            if error_run >= 2:
                # the verifier failed on the last two sentences: stop calling it for this answer
                _record_unchecked(answer, sent)
                out.append(sent)
                unchecked += 1
                continue
            cited_hit, cited_score, errors, raised = _best_support(verifier, sent, cited)
            cited_precise = cited_hit is not None and cited_score >= verifier.threshold

            # attribution: if the cited passage didn't support it, look across the OTHER passages
            # for one that does (groundedness). Lazy — only when the citation failed; scans the
            # non-cited remainder so cited passages aren't re-scored. Cross-passage re-attribution
            # requires a MEANING-AWARE verifier (NLI/LLM): the token-overlap stub can't tell a
            # faithful paraphrase from a lexical-overlap FABRICATION, so letting it re-cite a
            # mis-cited claim would manufacture false provenance. For the stub,
            # "uncited => unverifiable" and "mis-cited => not rescued" both hold. With a
            # meaning-aware verifier and attribute=True an uncited sentence has cited == [], so
            # every hit is scanned and the sentence is re-cited to the best supporting one.
            # Skipped when the cited check errored: the verifier is failing, not disagreeing.
            hit, score = cited_hit, cited_score
            if attribute and not cited_precise and meaning_aware and not errors:
                cited_ids = {id(c) for c in cited}
                rest_hit, rest_score, rest_errors, rest_raised = _best_support(
                    verifier, sent, [h for h in hits if id(h) not in cited_ids])
                errors += rest_errors
                raised = rest_raised or raised
                if rest_score > score:
                    hit, score = rest_hit, rest_score
            grounded = hit is not None and score >= verifier.threshold

            error_run = error_run + 1 if errors else 0
            if errors and not first_error:
                first_error = (getattr(verifier, "last_error", "") or raised
                               or "the verifier raised an exception")
            if errors and not grounded:
                # the "not grounded" verdict came from a failure, not from the passages: keep the
                # sentence as written (no strip, no re-cite) and record it as not CHECKED.
                _record_unchecked(answer, sent)
                out.append(sent)
                unchecked += 1
                continue

            if attribute and grounded and not cited_precise:
                sent = _recite(sent, pos[id(hit)] + 1, n_hits)   # re-cite to the supporting passage
                repaired = True
            elif attribute and meaning_aware and not grounded and _markers(sent, n_hits):
                # nothing grounds this sentence: strip its (wrong) [P#] so the rewritten prose does
                # not show a live citation on an unsupported claim — it stays flagged in `unverified`.
                # Gated on meaning_aware (like cross-passage re-cite): the stub's
                # "ungrounded" is unreliable on paraphrase, so it would strip valid citations; legacy
                # non-attribute and stub modes keep the marker (back-compat). Prose in parentheses
                # that is not a marker ("(p53)") stays.
                sent = re.sub(r"\s+([.!?,;:])", r"\1",
                              re.sub(r"\s+", " ", _strip_markers(sent, n_hits)).strip())
                repaired = True

            out.append(sent)
            if grounded:
                passage_id = hit.chunk.id
            elif attribute:
                passage_id = None                          # not grounded -> nothing to attribute to
            else:
                passage_id = hit.chunk.id if hit is not None else None   # legacy: keep the (failed) cite
            answer.claims.append(Claim(text=sent, passage_id=passage_id, supported=grounded,
                                       entailment=round(max(score, 0.0), 3),
                                       grounded=grounded, cited_precise=cited_precise))
            if not grounded:
                answer.unverified.append(sent)
        out_blocks.append(" ".join(out))                   # sentences within a block: one space

    if repaired:
        answer.text = out_blocks[0] + "".join(sep + b for sep, b in zip(seps, out_blocks[1:]))
    answer.verifier_failures = unchecked
    answer.degraded = answer.degraded or unchecked > 0
    if unchecked and not answer.degraded_reason:
        answer.degraded_reason = f"verifier: {first_error}"[:300]
    return answer


def _record_unchecked(answer: Answer, sent: str) -> None:
    """Record a sentence the verifier could not check: no verdict either way, listed as unverified."""
    answer.claims.append(Claim(text=sent, passage_id=None, supported=None, entailment=0.0,
                               grounded=None, cited_precise=None))
    answer.unverified.append(sent)
