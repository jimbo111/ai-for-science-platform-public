"""Response bodies built from the hypothesis ledger and the knowledge graph: one ledger
entry, a promoted claim, the meta-review's statement lists, the whole-ledger counts, and
the /ledger and /kg bodies. Plain functions: no fastapi and no retrieval stack, so the
CLI can import them. Errors propagate and the routes turn them into HTTP responses, with
one exception: a domain registry that cannot be built only leaves the oracle of entries
that did not store one (older ledger files) and of the graph's cards 'unknown'."""
from __future__ import annotations

import functools
import logging
from pathlib import Path

from ..surface import oracle_info

# The api module's logger, as the routes use.
log = logging.getLogger("aiscience.api")

LESSON_ITEMS = 5      # statements per list in `lessons_items` (ledger.lessons() also shows 5)


def _entry_domain(entry) -> str:
    claim = getattr(entry, "claim", None)
    return str(claim.get("domain") or "") if isinstance(claim, dict) else ""


def _names(value) -> list:
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value]
    return [] if value is None else [str(value)]


@functools.lru_cache(maxsize=4096)
def _molecule_name(smiles: str) -> str | None:
    """The library name of a chemistry candidate (discovery.library.name_of, which also matches
    the canonical spelling when RDKit is installed), or None when it has none."""
    from ..discovery.library import name_of
    try:
        name = name_of(smiles)
    except Exception:            # an RDKit failure on an odd string: show the SMILES, unnamed
        return None
    return name if isinstance(name, str) and name and name != smiles else None


def _entry_claim(entry) -> dict | None:
    """The entry's structured claim for display ({arms, controls, objective, domain,
    replicates, arm_labels, control_labels}), or None for a free-text statement. The UI
    renders from this instead of parsing the statement string, so a refinement's replicates
    stay visible and free text is never cut up. For a chemistry claim `arm_labels` and
    `control_labels` give each SMILES's library name, position by position (None for a
    molecule without one); for other domains both are None."""
    claim = getattr(entry, "claim", None)
    if not isinstance(claim, dict):
        return None
    reps = claim.get("replicates")
    arms, controls = _names(claim.get("arms")), _names(claim.get("controls"))
    domain = str(claim.get("domain") or "")
    chem = domain == "chemistry"
    return {"arms": arms, "controls": controls,
            "objective": str(claim.get("objective") or ""), "domain": domain,
            "replicates": reps if isinstance(reps, int) and not isinstance(reps, bool) else None,
            "arm_labels": [_molecule_name(a) for a in arms] if chem else None,
            "control_labels": [_molecule_name(c) for c in controls] if chem else None}


# ---------------- the oracle that scored a claim ----------------
def _known_oracles() -> dict:
    """{name: simulator class} for the built-in oracles, so a stored oracle name maps to its
    kind when the current registry runs a different one. The classes carry `name` and `kind`
    as class attributes, which is all surface.oracle_info reads."""
    from ..discovery.oracles import ShapeScreenSimulator, VinaSimulator
    from ..discovery.simulator import RDKitSimulator, StubSimulator
    from ..platform.domains import BenchmarkSimulator, PeptideSimulator
    return {c.name: c for c in (StubSimulator, RDKitSimulator, ShapeScreenSimulator,
                                VinaSimulator, BenchmarkSimulator, PeptideSimulator)}


def _registry_of(registry) -> dict:
    """The domain registry ({name: Domain}) from a dict, a zero-argument callable returning
    one, or None. A callable that raises (e.g. AISCI_SIM names an oracle build_domains rejects)
    is logged and yields {}: the payload still serves, with those oracles 'unknown'."""
    if callable(registry):
        try:
            registry = registry()
        except Exception as e:   # display fallback only; the research route reports the error
            log.warning("domain registry unavailable for oracle labels: %s: %s",
                        type(e).__name__, e)
            return {}
    return registry if isinstance(registry, dict) else {}


def _oracle_named(name: str, registry: dict) -> dict:
    """{name, kind, label} for a stored oracle name: the built-in oracle class of that name,
    else the registry's simulator of that name, else kind 'unknown' with the name kept. The
    built-ins are checked first, and ledger_payload builds the registry whenever a stored name
    is not a built-in, so the answer for a stored name never depends on other entries."""
    cls = _known_oracles().get(name)
    if cls is not None:
        return oracle_info(cls)
    for d in registry.values():
        sim = getattr(d, "simulator", None)
        if getattr(sim, "name", None) == name:
            return oracle_info(sim)
    info = oracle_info(None)
    info["name"] = name
    return info


def _assumed_oracle(domain: str, registry: dict) -> dict:
    """The oracle the current registry runs for `domain`, marked assumed: true (nothing stored
    which oracle produced the value). Kind 'unknown' and name '' when the domain is not
    registered."""
    d = registry.get(domain) if domain else None
    return {**oracle_info(getattr(d, "simulator", None)), "assumed": True}


def _entry_oracle(entry, registry: dict) -> dict | None:
    """{name, kind, label, assumed} for the oracle that ran the entry's screening test: the
    name the ledger stored (assumed: false), or for a tested entry from an older file without
    one, the current registry's oracle for its domain (assumed: true). None when the entry has
    not been tested."""
    name = getattr(entry, "oracle", "")
    if isinstance(name, str) and name:
        return {**_oracle_named(name, registry), "assumed": False}
    if getattr(entry, "p", None) is None:
        return None
    return _assumed_oracle(_entry_domain(entry), registry)


def _needs_registry(entry) -> bool:
    """True when the entry's oracle cannot be named without the registry: a stored name that
    is not a built-in oracle, or a tested entry that stored no name."""
    name = getattr(entry, "oracle", "")
    if isinstance(name, str) and name:
        return name not in _known_oracles()
    return getattr(entry, "p", None) is not None


def _str_list(value) -> list:
    """A hand-editable list field (notes, supporting) for display: a list or tuple as a list,
    None as [], any other value (a string, a number) as the one-item list [str(value)], so a
    hand-edited file is shown rather than split into characters or turned into a 500."""
    if isinstance(value, (list, tuple)):
        return list(value)
    return [] if value is None else [str(value)]


def _lessons_items(summary: dict) -> dict:
    """The meta-review's statement lists, structurally, from HypothesisLedger.summary(): what to
    build on (supported), promoted claims no longer BH-significant (provisional), refuted on
    held-out seeds, and not significant so far (unsupported); at most LESSON_ITEMS each."""
    def items(key):
        v = summary.get(key) or []
        return [str(x) for x in v][:LESSON_ITEMS] if isinstance(v, list) else []
    return {"supported": items("supported_statements"),
            "provisional": items("promoted_not_significant_statements"),
            "refuted": items("refuted_statements"), "unsupported": items("unsupported_statements")}


def _entry_dict(e, registry: dict | None = None) -> dict:
    """One ledger entry as /ledger lists it: the table fields, the structured claim, the oracle
    that scored it (see _entry_oracle; `registry` is the current domain registry, used only for
    entries that stored no oracle name or a name that is not a built-in oracle) and the detail
    fields (n per arm, the pre-registered design hash, parent id, notes, supporting papers,
    creation time, the stream BH verdict). Hand-edited notes / supporting are shown as given,
    one item when they are not a list."""
    return {"id": e.id, "statement": e.statement, "status": e.status, "p": e.p,
            "holdout_p": e.holdout_p, "effect": e.effect, "round": e.round, "op": e.op,
            "domain": _entry_domain(e), "claim": _entry_claim(e),
            "oracle": _entry_oracle(e, registry or {}),
            "n": e.n, "design_hash": e.design_hash, "parent": e.parent,
            "notes": _str_list(e.notes), "supporting": _str_list(e.supporting),
            "created": e.created, "bh_significant": e.bh_significant}


def _promoted_row(e, registry: dict | None = None, first_round: int | None = None) -> dict:
    """One claim a research run promoted, as the job result lists it, with the oracle that
    scored it (a run records its name, so `registry` matters only for entries from older files
    and for stored names that are not built-in oracles). `round` is the ledger's round tag
    (counted from 0 over every run in the data directory); `run_round` is the round of this run
    the claim was proposed in, counted from 1 (`first_round` is the tag of the run's round 1),
    and null for a claim proposed in an earlier run and replicated in this one, or when
    `first_round` is not given."""
    run_round = (e.round - first_round + 1
                 if first_round is not None and isinstance(e.round, int) and e.round >= first_round else None)
    return {"statement": e.statement, "p": e.p, "holdout_p": e.holdout_p,
            "effect": e.effect, "round": e.round, "run_round": run_round, "domain": _entry_domain(e),
            "claim": _entry_claim(e), "oracle": _entry_oracle(e, registry or {})}


def _ledger_counts(summary: dict) -> dict:
    """Whole-ledger counts from HypothesisLedger.summary(): one per status, except that 'tested'
    is the number of entries with a p-value (summary() overwrites the status count with it), plus
    'total'. In a finished run every entry has left the transient 'tested' status, so the status
    counts other than 'tested' sum to 'total'."""
    from ..reasoning.ledger import STATUSES
    counts = {k: int(summary.get(k, 0) or 0) for k in STATUSES if k != "tested"}
    counts["tested"] = int(summary.get("tested", 0) or 0)
    counts["total"] = int(summary.get("total", 0) or 0)
    return counts


def ledger_payload(path: Path, registry=None) -> dict:
    """The /ledger body for the ledger file at `path` (an empty ledger when it does not exist):
    summary() minus its statement lists as `counts`, every entry, `lessons_items`, and `fdr`
    (ledger.fdr_info(): the Benjamini-Hochberg q, family size and held-out alpha). `registry`
    (a {name: Domain} dict or a zero-argument callable returning one) names the oracle of
    tested entries that stored none and of stored names that are not built-in oracles; it is
    resolved only when such an entry exists. A file that cannot be read or parsed raises
    (OSError, ValueError, KeyError, TypeError or AttributeError)."""
    from ..reasoning.ledger import HypothesisLedger
    path = Path(path)
    led = HypothesisLedger.load(path) if path.exists() else HypothesisLedger()
    summary = led.summary()
    counts = {k: v for k, v in summary.items() if not k.endswith("_statements")}
    values = list(led.entries.values())
    reg = _registry_of(registry) if any(_needs_registry(e) for e in values) else {}
    entries = [_entry_dict(e, reg) for e in values]
    return {"counts": counts, "entries": entries, "lessons_items": _lessons_items(summary),
            "fdr": led.fdr_info()}


def kg_payload(graph, registry=None) -> dict:
    """The /kg body from the knowledge graph's snapshot(), which reads the graph under its lock
    so a research job writing to it cannot tear it. In `stats`, the graph's finding-node count
    is `campaign_findings` (findings recorded by campaigns, not the cards below) and
    `scored_objectives` is the number of (domain, objective) cards in `findings`. Each card
    carries `oracle`: the current registry's oracle for its domain, assumed: true, since the
    graph does not store which oracle produced a score. `registry` is as for ledger_payload."""
    snap = graph.snapshot()
    stats = dict(snap.get("stats") or {})
    stats["campaign_findings"] = stats.pop("findings", 0)
    cards = list(snap.get("findings") or [])
    stats["scored_objectives"] = len(cards)
    reg = _registry_of(registry) if cards else {}
    findings = [{**c, "oracle": _assumed_oracle(str(c.get("domain") or ""), reg)} for c in cards]
    return {**snap, "stats": stats, "findings": findings}
