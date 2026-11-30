"""Response bodies for research runs and the domain registry: a research job's result and
the /domains list. Plain functions: no fastapi and no retrieval stack, so the CLI can
import them."""
from __future__ import annotations

from ..surface import literature_counts, oracle_info, run_coverage
from ._payload_claims import _ledger_counts, _lessons_items, _promoted_row


def _domain_registry(cop) -> dict:
    """The Copilot's domain plugins by name, built from its settings on first use and cached
    on the instance."""
    reg = getattr(cop, "_domain_registry", None)
    if reg is None:
        from ..platform.domains import build_domains
        reg = build_domains(cop.settings)
        cop._domain_registry = reg
    return reg


def _objective_info(d) -> dict:
    """{objective: {label, higher_is_better, scale}} for a domain plugin, from
    Domain.objective_info; an objective it cannot describe gets its name as the label."""
    fn = getattr(d, "objective_info", None)
    out = {}
    for name in d.objectives:
        try:
            out[name] = fn(name) if callable(fn) else None
        except Exception:  # noqa: BLE001 - one bad objective must not break the listing
            out[name] = None
        if not isinstance(out[name], dict):
            out[name] = {"label": str(name), "higher_is_better": True, "scale": None}
    return out


def domains_payload(cop) -> list:
    """The /domains body: each registered domain's name, description, objectives, candidate
    count, oracle name, oracle kind and label (surface.oracle_info: 'placeholder' for the
    hash-based stub, 'unknown' for a simulator that declares no kind) and objective_info (per
    objective: what the score is, that higher is better, and its scale)."""
    out = []
    for d in _domain_registry(cop).values():
        oracle = oracle_info(d.simulator)
        out.append({"name": d.name, "description": d.description, "objectives": list(d.objectives),
                    "candidates": len(d.candidates), "oracle": getattr(d.simulator, "name", ""),
                    "oracle_kind": oracle["kind"], "oracle_label": oracle["label"],
                    "objective_info": _objective_info(d)})
    return out


def _run_coverage(res) -> tuple:
    """(coverage, literature) for a ProgramResult, or (None, None) when the result does not say
    which domains the run selected and which entries it added and tested (`domains` missing or
    empty, `entries_new` or `tested_entries_new` missing); a real run always selects a domain."""
    domains = getattr(res, "domains", None)
    added = getattr(res, "entries_new", None)
    tested = getattr(res, "tested_entries_new", None)
    if not domains or added is None or tested is None:
        return None, None
    rows = run_coverage(added, domains, tested=tested, promoted=getattr(res, "promoted_new", None) or [])
    return rows, literature_counts(added)


def _program_result_dict(res) -> dict:
    """A research job's result. `promoted`, `tested`, `rounds_run` and `evaluations` are THIS
    run's (ProgramResult.promoted_new / tested_new); `ledger.counts` is the cumulative state of
    the persisted ledger, earlier runs on the same data_dir included. `budget_kind` names the
    limit ('evaluations' or 'seconds') when stopped_reason is 'budget', else ''.

    `coverage` (surface.run_coverage) has one row per selected domain and objective: what this
    run tested, promoted and left 'designed' (waiting) there. `literature` counts this run's
    literature proposals and how many stayed untestable. `fdr` (HypothesisLedger.fdr_info())
    says what the promotion gate corrected for: the method, q, the family size (ledger entries
    with a p-value) and the held-out alpha; the p-values listed are unadjusted. Each of the
    three is null when the result does not carry what it is computed from (empty counts as
    missing)."""
    s = res.summary or {}
    coverage, literature = _run_coverage(res)
    fdr = getattr(res, "fdr", None)
    return {
        "goal": res.goal, "rounds_run": res.rounds_run, "tested": res.tested_new,
        "evaluations": res.evaluations, "stopped_reason": res.stopped_reason,
        "budget_kind": res.budget_kind, "gate": res.gate,
        "lessons": res.lessons, "lessons_items": _lessons_items(s), "caveats": list(res.caveats),
        "ledger": {"counts": _ledger_counts(s)},
        "promoted": [_promoted_row(e, first_round=getattr(res, "first_round", None)) for e in res.promoted_new],
        "coverage": coverage, "literature": literature,
        "fdr": dict(fdr) if isinstance(fdr, dict) and fdr else None,
    }
