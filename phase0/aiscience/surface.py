"""Shared wording for what the API and the CLI show about a run.

One place for the labels both surfaces print, so the web UI and the command line never describe
the same result differently: who wrote an answer, what kind of oracle scored a claim, what the
relevance number measures, what a research run covered in each selected domain, and a one-line
summary of each run-log event.

Standard library only. This module must stay importable without fastapi, numpy or the retrieval
stack, so it reads the objects it describes through getattr and never imports their classes.
"""
from __future__ import annotations

import datetime as _dt
from typing import Any

# ---------------- who wrote the answer ----------------
EXTRACTIVE_STUB = "extractive-stub"


def _is_stub(llm: Any) -> bool:
    return llm is None or getattr(llm, "name", "stub") == "stub"


def writer_label(llm: Any) -> str:
    """'extractive-stub' when no language model wrote the answer (no LLM, or the StubLLM, which
    copies sentences from the retrieved passages); otherwise the model name, e.g.
    'qwen2.5:3b-instruct'. The model name comes from the LLM's `model` or `_model` attribute and
    falls back to its provider `name` (e.g. 'openai') when it has neither."""
    if _is_stub(llm):
        return EXTRACTIVE_STUB
    for attr in ("model", "_model"):
        v = getattr(llm, attr, None)
        if isinstance(v, str) and v.strip():
            return v.strip()
    name = getattr(llm, "name", None)
    return name if isinstance(name, str) and name.strip() else "unknown"


# ---------------- what scored the claim ----------------
ORACLE_LABELS: dict[str, str] = {
    "placeholder": ("placeholder oracle: pseudo-random score per candidate "
                    "(tests the pipeline, says nothing about the candidates)"),
    "benchmark": "closed-form benchmark function",
    "heuristic": "sequence heuristic",
    "cheminformatics": "computed descriptors",
    "physics": "structure-based score",
    "cryptanalysis": ("attack-configuration proxy: how often one stated attack recovers the secret "
                      "at its stated budget (not a hardness or security estimate)"),
    "unknown": "unknown oracle kind",
}


def oracle_info(sim: Any) -> dict:
    """{name, kind, label} for a simulator. `kind` is the simulator's optional class attribute
    (one of ORACLE_LABELS); a simulator without one, or with a kind not listed there, reads as
    'unknown'. `name` is the simulator's `name` ('' when it has none)."""
    name = getattr(sim, "name", "")
    kind = getattr(sim, "kind", None)
    if not isinstance(kind, str) or kind not in ORACLE_LABELS:
        kind = "unknown"
    return {"name": name if isinstance(name, str) else str(name), "kind": kind,
            "label": ORACLE_LABELS[kind]}


# ---------------- what a research run covered ----------------
def _claim_of(entry: Any) -> dict | None:
    claim = getattr(entry, "claim", None)
    return claim if isinstance(claim, dict) else None


def _objectives_of(domain: Any) -> list:
    objs = getattr(domain, "objectives", None)
    if callable(objs):                     # a simulator-like object: objectives() is a method
        try:
            objs = objs()
        except Exception:  # noqa: BLE001 - a label must never break a result
            objs = None
    return [str(o) for o in objs] if isinstance(objs, (list, tuple)) else []


def run_coverage(entries, domains, *, tested=None, promoted=None) -> list[dict]:
    """What one research run did in each selected domain: a list of rows {domain, objective,
    oracle_kind, tested, promoted, waiting}, the same counts for the API and the CLI.

    `entries` are the ledger entries the run added; `tested` the entries that got their p-value
    during the run (by default the ones in `entries` that have one) and `promoted` the entries
    promoted during it (by default the ones in `entries` whose status is 'promoted'). Both can
    hold entries an earlier run added (a design that waited, a claim replicated this run).
    `waiting` counts the run's own entries still 'designed' (pre-registered, not screened yet).

    `domains` is the run's selection: a mapping of name -> Domain plugin (its `simulator` gives
    oracle_kind through oracle_info, its `objectives` the row order) or an iterable of names
    (oracle_kind 'unknown'). Each selected domain gets one row per objective its entries name,
    in the domain's objective order and then alphabetically, or a single all-zero row on its
    first objective (the one the domain's claim generator tests) when the run has none there;
    an entry for a domain outside the selection gets a row after them, so the tested column
    sums to len(tested) for entries that have a stored structured claim; a tested entry without
    one (free text) is in no row. literature_counts() counts the literature proposals."""
    entries = list(entries or ())
    doms = dict(domains) if hasattr(domains, "items") else {str(n): None for n in domains or ()}
    tested = [e for e in entries if getattr(e, "p", None) is not None] if tested is None else list(tested)
    promoted = ([e for e in entries if getattr(e, "status", None) == "promoted"]
                if promoted is None else list(promoted))
    counts: dict[tuple, dict] = {}

    def bump(entry, column):
        claim = _claim_of(entry)
        if claim is None:
            return
        key = (str(claim.get("domain") or ""), str(claim.get("objective") or ""))
        counts.setdefault(key, {"tested": 0, "promoted": 0, "waiting": 0})[column] += 1

    for e in tested:
        bump(e, "tested")
    for e in promoted:
        bump(e, "promoted")
    for e in entries:
        if getattr(e, "status", None) == "designed":
            bump(e, "waiting")

    rows = []

    def row(name, objective, dom):
        kind = oracle_info(getattr(dom, "simulator", None))["kind"] if dom is not None else "unknown"
        c = counts.get((name, objective), {"tested": 0, "promoted": 0, "waiting": 0})
        rows.append({"domain": name, "objective": objective, "oracle_kind": kind, **c})

    def emit(name, dom):
        order = _objectives_of(dom)
        seen = sorted({o for d, o in counts if d == name},
                      key=lambda o: (order.index(o) if o in order else len(order), o))
        for objective in seen or [order[0] if order else ""]:
            row(name, objective, dom)

    for name, dom in doms.items():
        emit(str(name), dom)
    for name in sorted({d for d, _ in counts if d not in {str(n) for n in doms}}):
        emit(name, None)
    return rows


def literature_counts(entries) -> dict:
    """{proposed, untestable} over the literature proposals among `entries` (the entries a run
    added): those with op 'generate', the op the literature proposer's hypotheses carry (domain
    generators use 'domain' and 'evolve', refinements 'refine'). `untestable` are the ones
    marked 'untestable': no oracle test could be built for them, or the safety screen flagged
    them. A near-duplicate gets its own entry and counts as proposed; an exact repeat of an
    earlier proposal adds no entry and is not counted."""
    entries = list(entries or ())
    lit = [e for e in entries if getattr(e, "op", None) == "generate"]
    return {"proposed": len(lit),
            "untestable": sum(1 for e in lit if getattr(e, "status", None) == "untestable")}


def coverage_text(row: dict) -> str:
    """One coverage row as a line, e.g. 'chemistry / quality: 8 tested, 6 promoted' or
    'biology / helix: 0 tested, 8 designed, not tested yet (a later run tests them)'."""
    head = f"{row.get('domain', '')} / {row.get('objective', '')}" if row.get("objective") \
        else str(row.get("domain", ""))
    parts = [f"{row.get('tested', 0)} tested"]
    if row.get("promoted"):
        parts.append(f"{row['promoted']} promoted")
    if row.get("waiting"):
        parts.append(f"{row['waiting']} designed, not tested yet (a later run tests them)")
    return f"{head}: {', '.join(parts)}"


# ---------------- what the relevance number measures ----------------
WEAK_RELEVANCE = 7.0      # display caution only; the retrieval floor (retrieval.RELEVANCE_FLOOR) is separate


def relevance_method(llm: Any) -> str:
    """'word-overlap' under the StubLLM (its score_relevance is 10 x the share of the query's
    content words found in the passage), 'model' when a language model scores relevance."""
    return "word-overlap" if _is_stub(llm) else "model"


def weak_relevance(top: float | None, method: str) -> bool:
    """True when the best passage's word-overlap relevance is below WEAK_RELEVANCE (fewer than 70%
    of the question's content words appear in it). Only a display caution: it never filters hits,
    and a model-scored relevance or a missing top score is never flagged."""
    if method != "word-overlap" or top is None:
        return False
    try:
        return float(top) < WEAK_RELEVANCE
    except (TypeError, ValueError):
        return False


# ---------------- run-log event summaries ----------------
_TEXT_MAX = 80


def _short(v: Any, n: int = _TEXT_MAX) -> str:
    s = " ".join(str(v).split())
    return s if len(s) <= n else s[: n - 1] + "…"


def _scalar(v: Any) -> bool:
    return v is None or isinstance(v, (str, int, float, bool))


def _pairs(event: dict, keys) -> str:
    """'k=v' for each key present with a scalar value, joined with ', '."""
    out = []
    for k in keys:
        if k in event and _scalar(event[k]):
            v = event[k]
            out.append(f"{k}={_short(v) if isinstance(v, str) else v}")
    return ", ".join(out)


def _fallback(event: dict) -> str:
    keys = [k for k, v in event.items() if k not in ("ts", "event") and _scalar(v)][:3]
    return _pairs(event, keys)


def _sum_index(e: dict) -> str:
    return _pairs(e, ("papers", "chunks", "fulltext_chunks"))


def _sum_ask(e: dict) -> str:
    q = e.get("question")
    q = _short(q) if isinstance(q, str) else ""          # a missing or non-string question reads as empty
    conf = e.get("confidence")
    tail = f" (grounding {conf:.2f})" if isinstance(conf, (int, float)) and not isinstance(conf, bool) else ""
    return f'"{q}"{tail}'


def _sum_hypothesize(e: dict) -> str:
    hyps = e.get("hypotheses")
    n = len(hyps) if isinstance(hyps, list) else e.get("n")
    goal = e.get("goal")
    head = f'"{_short(goal) if isinstance(goal, str) else ""}"'
    if isinstance(n, int) and not isinstance(n, bool):   # leave the count out when it is unknown
        return f"{head} ({n} {'hypothesis' if n == 1 else 'hypotheses'})"
    return head


def _sum_program(e: dict) -> str:
    head = _pairs(e, ("tested", "promoted", "stopped"))
    goal = e.get("goal")
    return f'"{_short(goal, 60)}": {head}' if isinstance(goal, str) and goal else head


def _sum_discover(e: dict) -> str:
    return _pairs(e, ("best", "evaluations", "stat_gate_pass"))


def _int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _sum_review(e: dict) -> str:
    # routes/reviews.py and `aiscience review`: entry_id, decision ('approved' / 'rejected'),
    # reviewer (may be empty), note (left out)
    decision, entry = e.get("decision"), e.get("entry_id")
    if decision not in ("approved", "rejected") or not isinstance(entry, str) or not entry.strip():
        return _fallback(e)
    who = e.get("reviewer")
    tail = f" by {_short(who, 40)}" if isinstance(who, str) and who.strip() else ""
    return f"{decision.capitalize()} {_short(entry, 40)}{tail}"


def _sum_design(e: dict) -> str:
    # 'design' (discovery/designer.py: hash, plan, seed0) and 'preregister' (discovery/loop.py:
    # hash, plan): the plan's content hash; the seed is left out
    h = e.get("hash")
    if not isinstance(h, str) or not h.strip():
        return _fallback(e)
    return f"Pre-registered design {_short(h, 40)}"


def _sum_program_round(e: dict) -> str:
    # platform/program.py: goal, round, the ledger's status counts, evaluations (and halted).
    # `round` is the ledger's round tag, counted from 0 across runs; people count from 1.
    r, n = e.get("round"), e.get("proposed")
    if not _int(r):
        return _fallback(e)
    head = f"Round {r + 1}" + (f": {n} proposed" if _int(n) else "")
    goal = e.get("goal")
    return f'{head}, "{_short(goal)}"' if isinstance(goal, str) and goal.strip() else head


_SUMMARISERS = {
    "index": _sum_index,
    "ask": _sum_ask,
    "hypothesize": _sum_hypothesize,
    "program": _sum_program,
    "discover": _sum_discover,
    "review": _sum_review,
    "design": _sum_design,
    "preregister": _sum_design,
    "program_round": _sum_program_round,
}


def summarise_event(event: dict) -> str:
    """A short, single-line summary of one run-log event (a dict as RunLog.tail returns it), never
    the full payload: index -> papers/chunks; ask -> the question (first 80 chars) and its
    grounding; hypothesize -> goal and count ('1 hypothesis', '3 hypotheses'); program ->
    tested/promoted/stopped; discover -> best/evaluations/gate; review -> 'Approved <entry id>
    by <reviewer>' or 'Rejected <entry id>' (no ' by' without a reviewer, the note left out);
    design and preregister -> 'Pre-registered design <hash>' (the seed left out); program_round
    -> 'Round 2: 0 proposed, "<goal>"' (the 0-based round tag plus one). Any other event, a
    record whose 'event' is not a string, or one a summariser cannot read (a review without an
    entry id or with another decision, a design without a hash, a round without a number) shows
    its first three scalar keys as k=v. A missing or non-string question or goal reads as empty
    and an unknown hypothesis count is left out (never printed as 'None'). Strings are
    whitespace-collapsed and cut to 80 characters (entry ids, reviewers and hashes to 40)."""
    if not isinstance(event, dict):
        return _short(event)
    kind = event.get("event")
    fn = _SUMMARISERS.get(kind, _fallback) if isinstance(kind, str) else _fallback
    try:
        return fn(event)
    except Exception:  # noqa: BLE001 - one malformed record must not break the log view
        return _fallback(event)


def event_time(event: dict) -> str:
    """The event's `ts` (epoch seconds) as a local ISO time to the second, or '' when missing."""
    ts = event.get("ts") if isinstance(event, dict) else None
    if not isinstance(ts, (int, float)) or isinstance(ts, bool):
        return ""
    try:
        return _dt.datetime.fromtimestamp(ts).astimezone().isoformat(timespec="seconds")
    except (OverflowError, OSError, ValueError):
        return ""
