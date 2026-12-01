"""Grounded hypothesis generation (architecture 03 §4).

Phase 0 implements literature-grounded *recombination* (the deterministic
core of Swanson/SciMON): for a goal, retrieve the most relevant prior work and
propose testable directions that pair the goal with a retrieved finding. Every
hypothesis is tied to real citations; novelty = 1 - max similarity to the retrieved
passages of *other* papers (one source paper is excluded; it is not a prior-art
search, see `_novelties`); feasibility is a transparent heuristic (`feasibility`).

With a non-stub LLM the prompt is the goal, the optional research-program lessons
and one '[key] summary' line per retrieved hit; no knowledge graph is involved. When
the reply uses hypothesis labels ('HYPOTHESIS:', 'Hypothesis 2.', ...) only the
labelled fields are parsed (`_field_text`). Otherwise the reply is split into blocks
on blank lines and list enumerations, each block is scanned whole for retrieved
keys, and echoed evidence headers and lead-ins are skipped. Either way only
retrieved keys ground a hypothesis. When that path yields nothing (endpoint error,
empty completion, no grounded hypothesis) the extractive path runs instead, and
every hypothesis records the path that produced it in `generator` ('llm',
'extractive' or 'extractive-fallback:<reason>').

If a Belief is passed, the ranked statements are registered into it with a prior
(score as mean); registration keeps the first prior a statement was given, and
nothing in this module reads the Belief back.

Honesty (11 §A4): hypotheses are labelled `kind="association"` unless the LLM's
KIND field is exactly a mechanism label ('proposed-mechanism', 'mechanism', see
`_parse_kind`), which gives `kind="proposed-mechanism"`. An echoed template line,
a negation or any other value is an association. Neither kind claims the mechanism
is established.
"""
from __future__ import annotations

import re

import numpy as np

from ..knowledge.retrieval import RELEVANCE_FLOOR, Retriever
from ..models.gateway import LLM, split_sentences
from ..types import Hit, Hypothesis
from .belief import Belief

_MAX_STATEMENT = 300
_POOL = 20          # least number of papers retrieved (and extractive hypotheses built), whatever n
_MAX_FINDING = 160

_MEASURABLE = re.compile(
    r"\b(improv|increas|reduc|predict|accuracy|yield|efficien|rate|bind|stabilit|"
    r"performance|error|energy|optimi|select|sensitiv|robust)\w*", re.I)
# a concrete object: a named method/entity (capitalised, not sentence-initial), a
# number, or a common chemical/biological noun. Transparent on purpose — the real
# implementation is an LLM judge over (testable, specific, falsifiable).
_DOMAIN_NOUN = re.compile(
    r"\b(protein|enzyme|catalyst|ligand|molecule|compound|polymer|crystal|alloy|"
    r"electrode|electrolyte|battery|semiconductor|peptide|antibody|receptor|gene|"
    r"genome|cell|tissue|inhibitor|solvent|reagent|substrate|nanoparticle|membrane|"
    r"reactor|potential|force field|surrogate|dataset|benchmark)s?\b", re.I)
_NUMBER = re.compile(r"\d")
_NAMED = re.compile(r"^[“”\"'(\[]*[A-Z][A-Za-z0-9-]+")
_WORD = re.compile(r"[a-z][a-z0-9-]{3,}")
_CITE_TAG = re.compile(r"\s*\[[^\]]*\]")
# citation keys the model may write bare: modern (2303.03543) and old-scheme (quant-ph/0204101,
# cs.LG/0308032) arXiv ids plus DOIs — else a legit hypothesis citing a pre-2007 paper was silently
# dropped as "ungrounded". The DOI arm excludes list separators so a comma/paren after
# a key isn't swallowed; the caller strips a trailing '.' — else the greedy match failed the lookup
# against the retrieved keys and re-dropped the very hypotheses it should keep.
_CITE_KEY = re.compile(r"\d{4}\.\d{4,5}|[a-z][a-z-]*(?:\.[A-Z]{2})?/\d{7}|10\.\d{4,9}/[^\s,;)\]]+", re.I)
_STOP = {
    "this", "that", "these", "those", "with", "from", "into", "than", "then", "when",
    "where", "which", "while", "about", "after", "before", "between", "through", "over",
    "under", "such", "both", "each", "more", "most", "very", "also", "only", "same",
    "other", "their", "there", "they", "them", "what", "whether", "could", "would",
    "should", "have", "been", "being", "were", "will", "does", "using", "used", "based",
    "goal", "test", "advance", "approach", "method", "results", "study", "paper", "show",
    "shows", "shown", "propose", "proposed", "present", "novel", "toward", "towards",
}

_MD = re.compile(r"^[\s>#*_`-]+|[\s*_`]+$")            # leading/trailing markdown decoration
# a line that is only a field label ("TEST:", "**HYPOTHESIS:**") — never a valid statement
_LABEL_ONLY = re.compile(r"^\s*[*_`#> ]*[A-Za-z][A-Za-z /-]{0,24}:\s*[*_`]*\s*$")
# a line that BELONGS to another labelled field (its content is not the hypothesis statement)
_OTHER_FIELD = re.compile(r"(?i)^[*_`#>\s]*(?:mechanism|test|cites?|kind)\s*:")
_ANY_FIELD = re.compile(r"(?i)^[*_`#>\s]*(?:hypothesis|mechanism|test|cites?|kind)\s*:")
# a block-opening hypothesis label: "HYPOTHESIS:", "Hypothesis 2:", "Hypothesis 2.", "Hypothesis 2)",
# "**Hypothesis 3.**", "**Hypothesis 3:**", "**Hypothesis 3**:", "1. HYPOTHESIS:"
_HYP_LABEL = r"[*_`#>\s]*(?:\d{1,2}[.)]\s*)?hypothesis\s*\d*\s*[*_`]*\s*[:.)]"
# the whole hypothesis label at the start of a line, with its number, punctuation and any markdown
# closing it, so the statement after it comes out clean (and `_field` reads it as the HYPOTHESIS value)
_HYP_LABEL_FIELD = _HYP_LABEL + r"[*_`]*"
_HYP_LABEL_STRIP = re.compile(rf"(?i)^{_HYP_LABEL_FIELD}\s*")
# a line that starts one of the recognised fields of a labelled block
_FIELD_LINE = re.compile(
    r"(?i)^(?:" + _HYP_LABEL + r"|[*_`#>\s-]*(?:mechanism|test|cites?|citations?|"
    r"(?:supporting\s+)?citation\s+keys?|kind)\s*:)")
# a line that looks like a label of its own ('Note:', 'Sources used across all hypotheses:') but is
# not a recognised field, and a markdown rule ('---', '***', '___'): either ends the current field.
# '(?!//)' keeps a URL ('https://...') from reading as a label.
_OTHER_LABEL = re.compile(r"^[*_`#>\s-]*[A-Za-z][A-Za-z /-]{0,40}[*_`]*:(?!//)")
_RULE_LINE = re.compile(r"^\s*([-*_])(?:\s*\1){2,}\s*$")
# unlabelled mode: a block whose statement is an echoed evidence header or a lead-in ('Here are three
# hypotheses', 'Sure, here is ...'), not a hypothesis. 'here is/are' counts only within the first few
# words, so a hypothesis that says '... studied here is stabilised ...' is kept.
_NOT_A_HYPOTHESIS = re.compile(
    r"(?i)^(?:relevant prior work|sources?|references?|evidence)\b|^(?:\w+,?\s+){0,3}here (?:are|is)\b")


_KIND_MECHANISM = re.compile(r"(?:proposed[-\s]+)?(?:causal[-\s]+)?mechanism")


def _parse_kind(value: str) -> str:
    """Map a KIND field value onto the exact vocabulary (11 §A4). Lower-case it, drop parentheticals,
    markdown and surrounding punctuation; only a value that is then exactly '[proposed ][causal ]
    mechanism' is 'proposed-mechanism'. Everything else — the template line 'association |
    proposed-mechanism' echoed back, a negation ('not a mechanism'), prose — is 'association'."""
    v = re.sub(r"\([^)]*\)", " ", (value or "").lower())
    v = v.strip(" \t*_`'\".,;:!")
    return "proposed-mechanism" if _KIND_MECHANISM.fullmatch(v) else "association"


def _field_text(block: str) -> str:
    """Reduce a labelled block to the text of its recognised fields: a field line plus its following
    non-blank continuation lines. A field ends at a blank line (unless the last kept line is a label
    with no value: 'CITES:' then the id on a later line), at a line that looks like a label but is not
    a recognised field ('Note: ...', 'Sources used across all hypotheses: ...'), and at a markdown rule
    ('---'); lines are then dropped until the next recognised field line. So free text outside the
    fields (a preamble, a trailing sources footer, with or without a blank line before it) cannot
    ground the hypothesis."""
    keep: list[str] = []
    in_field = False
    for raw in block.splitlines():
        if _FIELD_LINE.match(raw):
            in_field = True
            keep.append(raw)
        elif not raw.strip():
            in_field = bool(in_field and keep and _LABEL_ONLY.match(keep[-1]))
        elif _RULE_LINE.match(raw) or _OTHER_LABEL.match(raw):
            in_field = False
        elif in_field:
            keep.append(raw)
    return "\n".join(keep)


def _field(block: str, name: str, *, label: str | None = None) -> str:
    """Read a `NAME: value` field from a labelled LLM block (case-insensitive). Handles the value on
    the same line or (for a small model that emits 'NAME:\\n<value>') on the following non-empty
    line, but stops (returns '') if that next line is itself another field label, so a sibling
    field's content is never mistaken for this field's value. `label` replaces the 'NAME:' pattern
    (the hypothesis label also comes as 'Hypothesis 2.', '**Hypothesis 2**:', see `_HYP_LABEL`)."""
    # Horizontal whitespace ([ \t]) around the label, not \s, which in re.M crosses the newline and
    # reads the next line as this field's value (a MECHANISM line was read as the hypothesis).
    pat = label if label is not None else rf"[*_`#> \t-]*{name}[ \t]*:"   # '-': a bulleted field
    m = re.search(rf"(?im)^{pat}[ \t]*(.*)$", block)
    if not m:
        return ""
    val = _MD.sub("", m.group(1)).strip()
    if val:
        return val
    for raw in block[m.end():].splitlines():              # label had no inline value -> next real line
        s = _MD.sub("", raw).strip()
        if not s:
            continue
        if _LABEL_ONLY.match(raw) or _ANY_FIELD.match(raw):   # the next line is a different field, not our value
            return ""
        return s
    return ""


def _clean_statement(text: str) -> str:
    """Reduce an LLM block to a single clean hypothesis sentence: strip markdown headers/bullets and
    the model's own hypothesis label in any form `_HYP_LABEL` accepts ('Hypothesis 1.', '**Hypothesis
    1**:', '1. HYPOTHESIS:'), SKIP label-only lines AND lines that belong to another field
    (MECHANISM/TEST/CITES/KIND), then take the first sentence. Returns '' when the block
    carries no hypothesis text (the caller drops it) rather than mislabeling a sibling field."""
    for raw in (text or "").splitlines():
        if _LABEL_ONLY.match(raw) or _OTHER_FIELD.match(raw):   # not the hypothesis line
            continue
        s = _MD.sub("", _HYP_LABEL_STRIP.sub("", raw)).strip()   # the whole label, then markdown
        s = re.sub(r"^\s*\d+[.)]\s+", "", s)              # strip a leading list enumeration '1. '
        s = _MD.sub("", _HYP_LABEL_STRIP.sub("", s)).strip()     # a label after the enumeration
        if s:
            # one sentence, not the whole block — via the gateway's abbreviation-aware splitter: a
            # naive (?<=[.!?])\s+ split truncated real-LLM statements at "e.g.", "i.e.", "et al."
            # ("Adding a co-catalyst (e.g." became the statement, the dedup key, and the belief
            # key). split_sentences re-joins those false breaks.
            sents = split_sentences(s)
            return (sents[0] if sents else s).strip()
    return ""


def _content_words(text: str) -> set[str]:
    return {w for w in _WORD.findall((text or "").lower()) if w not in _STOP}


def is_specific(text: str) -> bool:
    """A statement is *specific* when it names a measurable cue (improve/yield/
    accuracy/...) AND a concrete object: a capitalised, non-sentence-initial token
    (a named method/entity), a number, or a chemical/biological noun."""
    text = _CITE_TAG.sub("", text or "")      # arXiv ids / DOIs in [cite] tags are digits, not specificity
    if not _MEASURABLE.search(text):
        return False
    if _NUMBER.search(text) or _DOMAIN_NOUN.search(text):
        return True
    for sent in split_sentences(text):
        if any(_NAMED.match(w) for w in sent.split()[1:]):
            return True
    return False


def feasibility(statement: str, supporting_papers: int, specific: bool) -> float:
    """Transparent heuristic, 0..1.

      specificity  0.6 weight: 1.0 when `specific` (see `is_specific`), else 0.4
      grounding    0.4 weight: distinct supporting papers / 3, capped at 1.0

    One vague hypothesis on one paper scores 0.373; three corroborating papers
    plus a concrete measurable claim score 1.0. `statement` is kept in the
    signature so a learned judge can replace this without a call-site change."""
    del statement
    grounding = min(1.0, max(0, supporting_papers) / 3.0)
    specificity = 1.0 if specific else 0.4
    return round(0.6 * specificity + 0.4 * grounding, 3)


# A section label some sources put in front of the abstract text ('Abstract', 'Background:',
# 'Summary.', 'Purpose - '): not part of the finding. The label must be followed by ':', '.' or
# an em dash, or by a hyphen or en dash with a space before it, so 'Context-dependent ...' keeps
# its first word. A bare 'Abstract' counts only when it is capitalised and followed by another
# capitalised word, so 'Abstract reasoning in ...' is kept.
_LEAD_LABEL = re.compile(
    r"^\s*(?:(?i:abstract|background|summary|introduction|context|purpose|objectives?)"
    r"(?:\s*[:.—]|\s+[-–])\s*"
    r"|Abstract\s+(?=[A-Z]))")


def _strip_label(text: str) -> str:
    return _LEAD_LABEL.sub("", text or "", count=1).strip()


def _finding_clause(text: str) -> str:
    """First sentence of the retrieved finding, without a leading section label and without
    its final full stop, clipped at a word boundary to `_MAX_FINDING` (ending in '…'). Its case
    is kept: the statement quotes it."""
    text = _strip_label(text)
    sents = split_sentences(text) or [text]
    s = sents[0].rstrip(". ")
    if len(s) > _MAX_FINDING:
        s = s[:_MAX_FINDING].rsplit(" ", 1)[0].rstrip(",;: ") + "…"
    return s


def _clip(text: str, limit: int = _MAX_STATEMENT) -> str:
    return text if len(text) <= limit else text[: limit - 1].rsplit(" ", 1)[0] + "…"


def _norm(s: str) -> str:
    return " ".join(_WORD.findall((s or "").lower()))


# Novelty when it cannot be assessed (no other retrieved paper's passage to compare against, or the
# embedder failed): a neutral midpoint, flagged in the rationale, rather than the maximum 1.0.
_NOVELTY_UNKNOWN = 0.5
_NOVELTY_NOT_ASSESSED = (
    "Novelty not assessed: no other retrieved paper's passage could be compared against it "
    "(novelty is measured against the retrieved, abstract-level passages of other papers; "
    "it is not a prior-art search).")


def _novelty(sim: float) -> float:
    # clamp to [0,1]: real (signed) embeddings give cosine in [-1,1], so a corpus-anti-correlated
    # statement (s<0) would yield novelty>1 -> score>1 and an out-of-range Belief prior.
    return round(min(1.0, max(0.0, 1.0 - float(sim))), 3)


class HypothesisGenerator:
    def __init__(self, retriever: Retriever, llm: LLM):
        self.retriever = retriever
        self.llm = llm

    def _extractive(self, goal: str, hits: list[Hit], n: int) -> list[Hypothesis]:
        """Keyless / degraded generation: recombine each retrieved finding into a grounded, cited
        'Test whether the finding "<finding>" [key] can advance: <goal>' hypothesis (the finding's
        first sentence quoted as written, see `_finding_clause`; strictly extractive, no
        fabrication). Used by the stub path and as the fallback when a real LLM endpoint
        misbehaves. The FIRST supporting key is always the finding's own paper; the rest are
        corroborators (see `_corroborators`). Title-only hits are skipped without using up a slot;
        at most max(2n, _POOL) hypotheses are built (one per usable hit of generate()'s pool, so
        a small n does not cut the candidates generate() ranks; it caps them at n)."""
        goal_words = _content_words(goal)
        out: list[Hypothesis] = []
        for h in hits:
            if len(out) >= max(n * 2, _POOL):
                break
            finding = (h.summary or h.chunk.text).strip()
            # vacuity guard: a passage that is just the title restates the locator,
            # not a finding — there is nothing to test, so emit nothing.
            if not finding or _norm(finding) == _norm(h.paper.title):
                continue
            clause = _finding_clause(finding)
            stmt = _clip(f'Test whether the finding "{clause}" [{h.paper.cite_key}] can advance: {goal}')
            # supporting = CITATION count (the grounding paper + corroborators), matching the LLM
            # path's len(supporting). Passing a word count instead inflated grounding to ~1.0 and
            # made feasibility non-comparable across the two generation paths.
            supporting = [h.paper.cite_key] + self._corroborators(h, hits, goal_words)
            # specificity of the FINDING's first sentence, not of the statement: the statement embeds
            # the goal text, so a capitalised word, a digit or a domain noun in the goal made every
            # extractive hypothesis 'specific' and moved the 0.6-weight feasibility term
            specific = is_specific((split_sentences(finding) or [finding])[0])
            out.append(Hypothesis(
                statement=stmt,
                rationale=f"Grounded in: {_strip_label(finding).rstrip('. ')} [{h.paper.cite_key}].",
                supporting=supporting,
                novelty=0.0,                          # filled in one batch by generate()
                feasibility=feasibility(stmt, len(supporting), specific),
                kind="association",
            ))
        return out

    def generate(self, goal: str, *, n: int = 5, belief: Belief | None = None,
                 context: str | None = None) -> list[Hypothesis]:
        """`context` = the research program's meta-review lessons (what was supported /
        refuted so far). It is prepended to the LLM prompt — the co-scientist pattern of
        feeding recurring critique back into generation. The extractive path ignores it."""
        return self.generate_with_relevance(goal, n=n, belief=belief, context=context)[0]

    def generate_with_relevance(self, goal: str, *, n: int = 5, belief: Belief | None = None,
                                context: str | None = None) -> tuple[list[Hypothesis], float | None]:
        """`generate`, plus the highest relevance among the retrieved passages (0..10, the number
        the relevance floor judges; None when nothing was retrieved or no passage has a relevance
        score). It is returned with the hypotheses rather than kept on the generator, so concurrent
        calls cannot read each other's value."""
        n = max(0, int(n))                                   # a negative n produced garbage/partial output
        if n == 0:
            return [], None
        # The pool does not shrink with n (at least _POOL papers), so for n <= _POOL / 2 the
        # hypotheses ranked first do not depend on how many were asked for (a pool of max(2n, 8)
        # let n=1 miss a better-scoring paper that n=5 saw).
        hits = self.retriever.retrieve(goal, k_final=max(n * 2, _POOL))
        # Relevance floor (mirrors Retriever.answer): an off-corpus goal must yield
        # no grounded hypotheses, not filler "test whether X advances the goal".
        # MAX relevance, not hits[0]: retrieve()'s IDF tiebreak can reorder a below-floor hit to the
        # lead (the same rule as Retriever.answer); the floor must judge the most relevant hit.
        _rels = [h.relevance for h in hits if h.relevance is not None]
        top_rel = max(_rels) if _rels else None
        if not hits or (top_rel is not None and top_rel < RELEVANCE_FLOOR):
            return [], top_rel
        # drop marginally-relevant passages (keep None = RCS degraded, don't over-filter)
        relevant = [h for h in hits if h.relevance is None or h.relevance >= RELEVANCE_FLOOR]
        hits = relevant or hits

        by_key = {h.paper.cite_key: h for h in hits}
        key_to_paper = {k: h.paper.id for k, h in by_key.items()}

        def _sources(hs: list[Hypothesis], *, first_only: bool) -> list[set[str]]:
            # per hypothesis: candidate paper ids to exclude from novelty. Extractive hypotheses pass
            # only the finding's own paper (supporting[0]); LLM hypotheses pass every cited paper, and
            # `_novelties` then excludes only the cited paper closest to the statement.
            return [{key_to_paper[k] for k in (h.supporting[:1] if first_only else h.supporting)
                     if k in key_to_paper} for h in hs]

        hyps: list[Hypothesis] = []
        sources: list[set[str]] = []
        # which path produced the result, stamped on every hypothesis as `generator`: 'extractive'
        # (stub LLM), 'llm', or 'extractive-fallback:<reason>' when a configured LLM produced none of it
        mode = "extractive"
        if getattr(self.llm, "name", "stub") == "stub":
            hyps = self._extractive(goal, hits, n)
            sources = _sources(hyps, first_only=True)
        else:
            evidence = "\n".join(f"[{h.paper.cite_key}] {h.summary or h.chunk.text}" for h in hits)
            lessons = f"What this research program has learned so far:\n{context}\n\n" if context else ""
            prompt = (
                f"{lessons}Goal: {goal}\n\nRelevant prior work:\n{evidence}\n\n"
                f"Propose {n} novel, testable hypotheses grounded ONLY in the prior work above. "
                f"For EACH hypothesis output exactly these labelled lines and nothing else:\n"
                f"HYPOTHESIS: <one self-contained sentence>\n"
                f"MECHANISM: <the intermediate mechanism, one sentence>\n"
                f"TEST: <the observation that would confirm or refute it>\n"
                f"CITES: <supporting citation keys from the prior work, comma-separated>\n"
                f"KIND: <one word>\n"
                f"Separate hypotheses with a blank line. Write Kind: association unless the hypothesis "
                f"itself proposes a causal pathway, then write Kind: proposed-mechanism. Neither label "
                f"claims that the mechanism is established."
            )
            # A completion that raised or is not a string is an endpoint error; None, '' and whitespace
            # are an empty completion (the OpenAI-compatible client strips the content, so an empty or
            # whitespace answer arrives as ''). Either way nothing is parsed and the fallback below runs.
            fallback = "no-grounded-hypothesis"
            try:
                raw = self.llm.complete(prompt, max_tokens=700)
            except Exception:   # noqa: BLE001 - endpoint misbehaved -> extractive fallback, not a crash
                raw, fallback = "", "llm-error"
            else:
                if raw is None or (isinstance(raw, str) and not raw.strip()):
                    raw, fallback = "", "empty-completion"
                elif not isinstance(raw, str):
                    raw, fallback = "", "llm-error"
            # Split into per-hypothesis blocks. A small model often puts a BLANK LINE between every
            # labelled field (HYPOTHESIS / MECHANISM / TEST / CITES / KIND), so a plain blank-line split
            # splits one hypothesis into single-field fragments — the statement and its CITES land in
            # different fragments and both get dropped by the grounding filter (real-model regression).
            # Prefer splitting at each hypothesis label ('HYPOTHESIS:', 'Hypothesis 2.', '**Hypothesis 2**:',
            # '1. Hypothesis:') so all of a hypothesis's fields stay together. In that mode the text before
            # the first label (a preamble) is dropped and each block is reduced to its field text
            # (`_field_text`: a field ends at a blank line, an unrecognised 'Label:' line or a '---' rule),
            # so a citing preamble or a trailing sources/notes footer cannot ground or become a hypothesis.
            # Without labels, split on blank lines / list enumerations ('1. ', '2) '); the enumeration
            # needs 1-2 digits and a space so a bare arXiv id on its own line ('2301.00002') stays put.
            labelled = bool(re.search(rf"(?im)^{_HYP_LABEL}", raw))
            if labelled:
                parts = re.split(rf"(?im)^(?={_HYP_LABEL})", raw)
                parts = [_field_text(b) for b in parts if re.match(rf"(?i){_HYP_LABEL}", b)]
            else:
                parts = re.split(r"\n\s*\n|\n(?=\d{1,2}[.)]\s+\S)", raw)
            lower_keys = {k.lower(): k for k in by_key}       # DOIs are case-insensitive
            # Parse all blocks, not the first n: the [:n] cap here ran before the grounding
            # filter, so a preamble line or an ungrounded block consumed a slot and a real, cited
            # hypothesis was dropped. The grounding filter drops non-cited blocks and the final
            # `sorted(...)[:n]` below caps the OUTPUT at n. Bound work at a small multiple of n.
            for block in [b for b in parts if b.strip()][: max(4 * n, 12)]:
                # statement = just the hypothesis sentence, not the raw multi-line block:
                # strip markdown + the model's own hypothesis label (any `_HYP_LABEL` form) so the
                # displayed/embedded statement is clean. A bare label / stray fragment (< 3 content
                # words) is not a hypothesis — seen on a real qwen2.5:3b run as a trailing
                # `Kind: association` block.
                stmt = _clean_statement(_field(block, "HYPOTHESIS", label=_HYP_LABEL_FIELD) or block)
                if not stmt or len(_content_words(stmt)) < 3:
                    continue
                if not labelled and (_NOT_A_HYPOTHESIS.search(stmt) or stmt.rstrip().endswith(":")):
                    continue                    # an echoed evidence header or a lead-in, not a hypothesis
                # GROUNDING GUARD (the B3/anti-fabrication guarantee `answer` has via verify_answer):
                # keep only citation keys the model's text shares with the retrieved evidence, and
                # DROP a hypothesis that grounds in none — a weak writer that emits no parseable key,
                # or one that hallucinates a cite_key, must not yield an "ungrounded" hypothesis that
                # contradicts the module's "every hypothesis tied to real citations" promise.
                # de-dup, order-preserving: a small writer often repeats a key (inline + a trailing
                # "Supporting Citation Key:" line), which double-counted a single source and inflated
                # the feasibility grounding term (len(supporting)).
                # Two passes, both restricted to the retrieved keys (the anti-hallucination guard) and
                # both case-insensitive (a model writes 'S2589' for the stored 's2589'): (1) bare arXiv
                # ids / DOIs the model wrote (`_CITE_KEY`), in text order, (2) any retrieved key that
                # appears as a whole token (e.g. inside a `[key]` tag), in hit order — covers id schemes
                # the pattern does not know, without matching a key that is merely a substring of a
                # longer number. Iterating the hits, not a set, keeps `supporting` order deterministic.
                _seen: dict[str, None] = {}
                for k in _CITE_KEY.findall(block):
                    k = lower_keys.get(k.rstrip(".,;:)]}").lower())
                    if k is not None:
                        _seen.setdefault(k, None)
                for k in by_key:
                    if k not in _seen and re.search(rf"(?i)(?<!\w){re.escape(k)}(?!\w)", block):
                        _seen.setdefault(k, None)
                supporting = list(_seen)
                if not supporting:
                    continue
                # KIND: the model's explicit flag against an exact vocabulary (`_parse_kind`); anything
                # else (no flag, an echoed template, a negation) defaults to "association" (11 §A4).
                kind = _parse_kind(_field(block, "KIND"))
                # rationale = the model's mechanism/test + the grounding titles, not a fixed boilerplate
                # string.
                rat = []
                if _field(block, "MECHANISM"):
                    rat.append("Mechanism: " + _field(block, "MECHANISM"))
                if _field(block, "TEST"):
                    rat.append("Test: " + _field(block, "TEST"))
                grounded_in = "; ".join(f"{by_key[k].paper.title} [{k}]" for k in supporting if k in by_key)
                if grounded_in:
                    rat.append("Grounded in: " + grounded_in)
                rationale = " ".join(rat) or "Grounded in retrieved evidence."
                hyps.append(Hypothesis(
                    statement=stmt, rationale=rationale,
                    supporting=supporting,
                    novelty=0.0,                          # filled in one batch below
                    feasibility=feasibility(stmt, len(supporting), is_specific(stmt)),
                    kind=kind,
                ))
                sources.append({key_to_paper[k] for k in supporting if k in key_to_paper})

            # The LLM path produced no hypothesis: the endpoint failed, the completion was empty, or
            # nothing survived the grounding filter (the writer failed to cite the relevant evidence
            # that IS present). Fall back to the extractive path, not [] under the caller's
            # misleading "no relevant evidence" message, and record why in `generator`.
            if hyps:
                mode = "llm"
            else:
                hyps = self._extractive(goal, hits, n)
                sources = _sources(hyps, first_only=True)
                mode = f"extractive-fallback:{fallback}"
        for hyp in hyps:
            hyp.generator = mode

        # novelty in one batch (embed all statements + one matrix product) instead of
        # a per-hypothesis embed+scan; must precede ranking since score depends on novelty.
        unknown: list[int] = []
        for hyp, nov in zip(hyps, self._novelties([h.statement for h in hyps], sources, hits,
                                                  unknown=unknown)):
            hyp.novelty = nov
        for i in unknown:
            hyps[i].rationale = f"{hyps[i].rationale} {_NOVELTY_NOT_ASSESSED}".strip()

        # de-dup exact, drop near-duplicate paraphrases (diversity gate), register into the
        # world-model with a prior, rank by score. The diversity gate is a SEMANTIC feature: the
        # lexical stub embedder can't tell a distinct hypothesis from a paraphrase (shared boilerplate
        # pushes even DISTINCT extractive hypotheses to ~0.96 cosine — measured), so applying it there
        # would silently drop distinct ideas. Run it only with a real (semantic) embedder; the keyless
        # stub keeps just the exact-statement dedup.
        uniq: dict[str, Hypothesis] = {}
        for hyp in hyps:
            uniq.setdefault(hyp.statement, hyp)
        if getattr(getattr(self.retriever.store, "embedder", None), "name", "stub") == "stub":
            ranked = sorted(uniq.values(), key=lambda x: x.score, reverse=True)[:n]
        else:
            ranked = self._diversify(list(uniq.values()))[:n]
        if belief is not None:
            for hyp in ranked:
                # prior mean from score; prior uncertainty high (nothing tested yet)
                belief.register(hyp.statement, prior_mean=hyp.score, prior_std=0.5)
        return ranked, top_rel

    @staticmethod
    def _corroborators(src: Hit, hits: list[Hit], goal_words: set[str]) -> list[str]:
        """Cite keys of OTHER retrieved papers whose passage shares >= 2 content words
        (len >= 4, not stopwords) with the source finding — *beyond* the goal's own
        words, which every retrieved passage shares by construction."""
        finding_words = _content_words(src.summary or src.chunk.text) - goal_words
        out: list[str] = []
        for h in hits:
            if h.paper.id == src.paper.id or h.paper.cite_key in out:
                continue
            shared = finding_words & _content_words(h.summary or h.chunk.text)
            if len(shared) >= 2:
                out.append(h.paper.cite_key)
        return out

    # Drop a hypothesis whose statement is at least this cosine-similar to a higher-scored kept one.
    # Tuned for a SEMANTIC embedder, where paraphrases cluster near 1.0 and distinct ideas sit well
    # below. `generate()` only applies the gate with a real embedder — on the lexical stub, boilerplate
    # pushes even DISTINCT hypotheses to ~0.96 cosine, so there is no safe threshold and the gate is
    # skipped there entirely (see generate()).
    _DIVERSITY_COS = 0.9

    def _diversify(self, hyps: list[Hypothesis], *, cos_threshold: float | None = None) -> list[Hypothesis]:
        """Proximity/diversity gate (Google AI co-scientist): from the score-sorted hypotheses, keep
        one only if its statement is NOT a near-duplicate (cosine >= threshold) of an already-kept,
        higher-scored one — so `hypothesize` returns distinct directions, not n paraphrases of a single
        idea (the failure mode automated ideation is repeatedly criticized for). Exact-statement
        duplicates are already merged upstream; this catches paraphrases the exact key misses. Deterministic
        (uses the store's embedder); never returns empty and degrades to score order if embedding is
        unavailable. `generate()` calls this ONLY for a semantic embedder — a lexical embedder can't
        separate distinct hypotheses from paraphrases (see _DIVERSITY_COS). `cos_threshold` overrides the
        default (used by tests to exercise the merge on the stub at a semantic-scale threshold)."""
        thr = self._DIVERSITY_COS if cos_threshold is None else cos_threshold
        if len(hyps) <= 1:
            return list(hyps)
        ranked = sorted(hyps, key=lambda h: h.score, reverse=True)
        try:
            V = np.asarray(self.retriever.store.embedder.embed_query([h.statement for h in ranked]),
                           dtype=float)
        except Exception:   # noqa: BLE001 - embedder down -> skip the gate, keep all (score order)
            return ranked
        V = V / np.clip(np.linalg.norm(V, axis=1, keepdims=True), 1e-9, None)   # cosine-ready
        kept: list[int] = []
        for i in range(len(ranked)):
            if kept and float(np.max(V[kept] @ V[i])) >= thr:
                continue                    # near-duplicate of an already-kept, higher-scored hypothesis
            kept.append(i)
        return [ranked[i] for i in kept]

    def _novelties(self, statements: list[str], sources: list[set[str]] | None = None,
                   hits: list[Hit] | None = None, *, unknown: list[int] | None = None) -> list[float]:
        """novelty = 1 - max cosine similarity between the statement and the retrieved
        passages of papers OTHER than the hypothesis's own source, clamped to [0, 1].

        This is measured against the passages retrieved for this goal (abstract-level records),
        not the whole corpus: it is not a prior-art search, and a close paper that was not
        retrieved is invisible to it.

        The source is ONE paper for every hypothesis, so LLM and extractive hypotheses use the
        same reference set: `sources[j]` holds the candidate source papers (the extractive
        finding's own paper, or every paper an LLM hypothesis cites) and, when it holds more
        than one, only the candidate whose passages are most similar to the statement is
        excluded. Excluding every cited paper made citing more papers raise novelty, up to 1.0
        when all retrieved papers were cited.

        When nothing is left to compare against (only the source paper was retrieved), or the
        embedder fails, novelty is `_NOVELTY_UNKNOWN` (0.5) rather than the maximum, and the
        statement's index is appended to `unknown` so the caller can say it was not assessed.

        Why not the store-wide `max_similarity`: the extractive statement quotes its source
        passage, and that passage is indexed, so corpus-wide max-sim is self-similarity
        (it measured how much of the statement the quote occupied, i.e. title length).
        Path used: `store.embedder` (both the in-memory and Qdrant stores expose it) —
        one `embed_query` over the statements, the store's indexed vectors for the distinct
        passages (or one `embed` when it cannot hand them back), one matrix product. If a
        store has no embedder, or no `sources`/`hits` are given, fall back to store-wide
        similarity (batched when the store supports it, else per-text — graceful, no hard
        dep). Citation tags `[key]` are stripped before embedding in both paths."""
        if not statements:
            return []
        texts = [_CITE_TAG.sub("", s) for s in statements]
        store = self.retriever.store
        embedder = getattr(store, "embedder", None)
        if embedder is None or sources is None or not hits:
            batch = getattr(store, "max_similarity_batch", None)
            sims = batch(texts) if batch else [store.max_similarity(t) for t in texts]
            return [_novelty(s) for s in sims]

        passages: dict[str, tuple[str, str]] = {}          # chunk id -> (paper id, text)
        for h in hits:
            passages.setdefault(h.chunk.id, (h.paper.id, h.chunk.text))
        paper_ids = np.array([p for p, _ in passages.values()])
        # reuse the store's indexed chunk vectors when it can hand them back (no re-embedding,
        # no extra egress of corpus text on the API path); embed only what it cannot
        try:
            vectors_for = getattr(store, "vectors_for", None)
            p_vecs = vectors_for(list(passages)) if vectors_for else None
            if p_vecs is None:
                p_vecs = embedder.embed([t for _, t in passages.values()])  # (m, dim)
            s_vecs = embedder.embed_query(texts)                             # (t, dim)
            sims = np.asarray(s_vecs, dtype=float) @ np.asarray(p_vecs, dtype=float).T   # (t, m)
        except Exception:   # noqa: BLE001 - embedder down -> neutral, flagged novelty, not a crash
            if unknown is not None:
                unknown.extend(range(len(statements)))
            return [_NOVELTY_UNKNOWN] * len(statements)
        out: list[float] = []
        for j, cands in enumerate(sources):
            cands = [p for p in cands if p in paper_ids]
            if len(cands) > 1:                # exclude only the cited paper closest to the statement
                cands = [max(sorted(cands), key=lambda p: float(np.max(sims[j][paper_ids == p])))]
            mask = ~np.isin(paper_ids, cands)
            if mask.any():
                out.append(_novelty(float(np.max(sims[j][mask]))))
            else:
                out.append(_NOVELTY_UNKNOWN)
                if unknown is not None:
                    unknown.append(j)
        return out
