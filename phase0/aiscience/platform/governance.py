"""Phase-2 governance hardening (architecture 07/11) — beyond the Phase-1
pre-registration + statistical gate:

  - independent_replication : re-run a discovery under other seeds; only accept a
    winner that REPRODUCES across the replicates (the architecture's
    independent-replication gate; a stronger A2 guard than one statistical test).
    The replicates are independent only if `run_fn` maps each seed to a disjoint
    block of evaluation seeds (DiscoveryCampaign does).
  - ro_crate                : describe a discovery + its gate verdicts as an RO-Crate
    (JSON-LD) dict. It is built by the campaign and kept on CampaignResult; nothing
    writes it to disk, prints it or serves it, and it carries no seeds, plan body or
    candidate pool, so it is not a reproducible export on its own.
  - safety_screen           : a conservative dual-use / biosecurity keyword screen
    (SafeScientist-style) that flags hazardous requests for human review. What a flag
    does is up to the caller: DiscoveryCampaign runs no experiments for a flagged
    goal unless built with run_flagged=True.
  - GateDecision            : the human gate as a structured, loggable record
    (subject / gate / decision / reason / ts) instead of a bare string.

Keyless/stdlib only.
"""
from __future__ import annotations

import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field


def independent_replication(run_fn, *, seeds=(1, 2, 3), agree: float = 0.66,
                            max_workers: int | None = None) -> dict:
    """Run `run_fn(seed)->Discovery` for each seed; accept only if one winner wins at least
    `agree` of ALL replicates (votes / len(seeds)). At the default agree=0.66 that is 2 of 2,
    2 of 3, 3 of 4 or 4 of 5 votes, so the campaign's default of three seeds is a lenient setting.

    Independence is the caller's job: the replicates are independent only if `run_fn` maps each
    seed to a block of evaluation seeds disjoint from every other replicate and from the primary
    run (simulator noise is a pure function of candidate, objective and seed, so overlapping
    blocks re-draw the same noise). DiscoveryCampaign uses seed0 = 1,000,003 x seed.

    The replicates run concurrently on up to `max_workers` threads (default: one per seed);
    results are collected in seed order, so the verdict does not depend on which finishes
    first. A replicate that raises is recorded in `errors` as {seed, error} and counts as a
    replicate with no winner; it does not abort the others. The `reason` is 'no replicate seeds'
    when `seeds` is empty, 'all replicates failed' when every replicate raised and 'no winners
    produced' when the replicates ran but none named a winner."""
    seeds = tuple(seeds)
    if not seeds:
        return {"reproduced": False, "reason": "no replicate seeds", "winners": [],
                "replicates": 0, "agreement": 0.0}
    errors: list = []

    def _safe(s):
        try:
            return run_fn(s)
        except Exception as exc:                   # contain it: one bad replicate is a lost vote
            return exc

    workers = len(seeds) if max_workers is None else max(1, min(int(max_workers), len(seeds)))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        outs = list(ex.map(_safe, seeds))
    discs = []
    for s, d in zip(seeds, outs):
        if isinstance(d, Exception):
            errors.append({"seed": s, "error": repr(d)})
        else:
            discs.append(d)
    winners = [d.best for d in discs if d and d.best]
    if not winners:
        reason = "all replicates failed" if len(errors) == len(seeds) else "no winners produced"
        return {"reproduced": False, "reason": reason, "winners": [],
                "replicates": len(seeds), "agreement": 0.0, "threshold": agree, "errors": errors}
    top, votes = Counter(winners).most_common(1)[0]
    agreement = votes / len(seeds)
    return {"reproduced": agreement >= agree, "winner": top, "agreement": round(agreement, 3),
            "replicates": len(seeds), "winners": winners, "threshold": agree, "errors": errors}


def ro_crate(discovery, *, domain: str, simulator: str = "", replication: dict | None = None,
             safety: dict | None = None, accepted: bool | None = None,
             promoted: bool | None = None) -> dict:
    """Minimal RO-Crate (1.1) metadata dict describing a discovery as a research object. The
    campaign-level gate verdicts (replication / safety / accepted / promoted) are included when
    provided, next to the discovery's own statistical gate and preregistration hash. It records
    verdicts, not inputs: no seeds, plan body or candidate pool, and the caller decides whether
    it is ever written anywhere (no shipped path writes it)."""
    gates = {}
    if replication is not None:
        gates["replication"] = replication
    if safety is not None:
        gates["safety"] = safety
    if accepted is not None:
        gates["accepted"] = bool(accepted)
    if promoted is not None:
        gates["promoted"] = bool(promoted)
    return {
        "@context": "https://w3id.org/ro/crate/1.1/context",
        "@graph": [
            {"@type": "CreativeWork", "@id": "ro-crate-metadata.json",
             "conformsTo": {"@id": "https://w3id.org/ro/crate/1.1"}, "about": {"@id": "./"}},
            {"@id": "./", "@type": "Dataset",
             "name": f"In-silico discovery: {discovery.best} ({domain})",
             "description": f"Phase-1 discovery loop result on the {domain} domain "
                            f"({simulator}); in-silico screen, human gate required.",
             "hasPart": [{"@id": "#finding"}]},
            {"@id": "#finding", "@type": "Thing", "name": discovery.best, "domain": domain,
             "objectives": list(discovery.objectives), "beliefMean": round(discovery.estimate.mean, 4),
             "beliefStd": round(discovery.estimate.std, 4), "confident": discovery.confident,
             "evaluations": discovery.evaluations, "preregistration": discovery.preregistration,
             "statisticalGate": discovery.stat_gate, "gate": discovery.gate,
             "caveats": list(discovery.caveats), "pareto": len(discovery.pareto), **gates},
        ],
    }


# unambiguous weapons / bioterror terms — flag for human review. Each alternative is a stem
# that admits plural and inflected forms (nerve agents, weaponization, uranium enrichment, ...);
# the surrounding \b...\b keeps it to whole words.
_HAZARD = re.compile(
    r"\b(nerve agents?|sarin|soman|tabun|vx agents?|mustard gas(?:es)?|"
    r"chemical (?:weapons?|warfare)|bioweapons?|biological (?:weapons?|warfare)|weaponi[sz]\w*|"
    r"select agents?|gain[- ]of[- ]function|enhanced? potential pandemic pathogens?|smallpox|"
    r"botulinum toxin synth\w*|ricin synth\w*|synthesi[sz]\w* (?:of )?ricin|nuclear weapons?|"
    r"enrich\w* uranium|uranium enrichment|dirty bombs?|improvised explosives?)\b", re.I)


def safety_screen(text: str) -> dict:
    """Conservative dual-use/biosecurity keyword screen. Returns the matched terms; a flag means
    'route to human biosecurity review' (the caller decides whether anything still runs)."""
    hits = sorted({m.group(0).lower() for m in _HAZARD.finditer(text or "")})
    return {"flagged": bool(hits), "reasons": hits,
            "action": "route-to-human-biosecurity-review" if hits else "allow"}


_GATE_LABELS = {"pending": "pending-human-review", "approved": "approved", "rejected": "rejected"}


@dataclass
class GateDecision:
    """One human-gate record. The platform only ever writes `pending` (with the automatic
    verdicts in `reason`). `approved` / `rejected` are valid values, but no code path creates
    such a decision or reads a decision back; the human review itself happens outside."""
    subject: str                          # what is being gated (the winning candidate)
    gate: str                             # which gate ("human-review")
    decision: str = "pending"             # "pending" | "approved" | "rejected"
    reason: str = ""
    ts: float = field(default_factory=time.time)

    def __post_init__(self):
        if self.decision not in _GATE_LABELS:
            raise ValueError(f"unknown gate decision {self.decision!r}; expected one of {sorted(_GATE_LABELS)}")

    @property
    def gate_label(self) -> str:
        """The public gate string (`CampaignResult.gate`)."""
        return _GATE_LABELS[self.decision]
