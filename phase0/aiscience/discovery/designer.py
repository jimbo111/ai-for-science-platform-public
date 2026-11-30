"""Experiment design + execution for STRUCTURED hypotheses — the bridge from a
`Hypothesis` to an `Experiment` that the platform never had.

  parse_claim          free text "A > B on <objective> in <domain>" -> claim dict
  ExperimentDesigner   claim -> ExperimentDesign (validated against the domain registry:
                       unknown domain/objective, invalid or malformed candidates, or
                       claim replicates outside [2, 4096] -> None, never a default) and
                       pre-registered: a content hash, BEFORE any evaluation, of the plan
                       including the hypothesis id, the simulator's name and configuration
                       fingerprint, and the design's seed blocks
  ComparisonExecutor   runs every arm x replicate in one batch per domain through the
                       content-addressed ExperimentScheduler (threaded unless the simulator
                       is `cheap`) and returns a one-sided Welch-t p-value for
                       "treatment arms > control arms" (Student-t tail with Welch-
                       Satterthwaite df, like governance.statistical_gate: a normal tail
                       is anti-conservative at the 2-4 replicates the program runs)
  seed_base            design + phase -> the first seed of that design's private block:
                       sha256 of the hypothesis id picks a 2^22-seed block, and screening
                       and held-out blocks live in disjoint ranges, so a held-out
                       replication never reuses a screening measurement

The p-value feeds the ledger's stream-level BH control; promotion additionally needs a
held-out-seed replication, so the "discovery" is decided by the oracle on data it was not
selected on — the falsification-first rule. Seeds are disjoint between hypotheses only when
the caller passes `seed_bases` from `seed_base`; the legacy `seed0` path gives design i the
block seed0 + i*stride (stride >= the largest design), which is disjoint within one call but
not across calls whose seed0 values are closer than the number of designs times the stride.
"""
from __future__ import annotations

import hashlib
import json
import math
import numbers
import re
from dataclasses import dataclass, field
from typing import Optional

from ..reasoning.scheduler import Experiment, ExperimentScheduler
from .governance import _t_sf, _welch_df, preregister

_SUP = re.compile(r"^\s*(?P<a>\S+)\s*(?:>|beats|outperforms)\s*(?P<b>\S+)\s+on\s+(?P<obj>[\w\-]+)"
                  r"(?:\s+in\s+(?P<dom>[\w\-]+))?(?:\s*\([^)]*\))?\s*\.?\s*$", re.I)


def parse_claim(text: str) -> Optional[dict]:
    m = _SUP.match(text or "")
    if not m:
        return None
    return {"kind": "superiority", "domain": (m.group("dom") or "").lower() or None,
            "objective": m.group("obj").lower(), "arms": [m.group("a")], "controls": [m.group("b")]}


def claim_statement(claim: dict) -> str:
    base = (f"{' + '.join(claim['arms'])} > {' + '.join(claim['controls'])} on "
            f"{claim['objective']} in {claim['domain']}")
    reps = claim.get("replicates")
    return f"{base} (replicates={reps})" if reps else base


@dataclass
class ExperimentDesign:
    hypothesis_id: str
    domain: str
    objective: str
    arms: list[str]                    # treatment candidates
    controls: list[str]                # control candidates
    replicates: int
    kind: str = "superiority"
    design_hash: str = ""
    simulator: str = ""                                            # oracle name
    simulator_config: dict = field(default_factory=dict)           # see _sim_fingerprint

    def plan(self) -> dict:
        """What the pre-registration hash covers: the comparison, the test, the oracle's
        identity and configuration, the hypothesis id and both seed blocks."""
        return {"kind": self.kind, "domain": self.domain, "objective": self.objective,
                "arms": list(self.arms), "controls": list(self.controls), "replicates": self.replicates,
                "test": "one-sided Welch-t (treatment > control)",
                "hypothesis_id": self.hypothesis_id, "simulator": self.simulator,
                "simulator_config": dict(self.simulator_config),
                "seed_bases": {"screen": seed_base(self, "screen"), "holdout": seed_base(self, "holdout")}}


@dataclass
class TestResult:
    __test__ = False                   # not a pytest test class

    p: float
    effect: float                      # mean(treatment) - mean(control)
    n: int                             # evaluations that returned a finite number
    design_hash: str
    means: dict = field(default_factory=dict)
    seeds: set = field(default_factory=set)
    cached: int = 0
    failed: int = 0                    # evaluations that errored or returned a non-finite value
    arm_n: dict = field(default_factory=dict)      # candidate -> finite sample count
    errors: list = field(default_factory=list)     # up to 3 distinct failure messages
    arms: list = field(default_factory=list)       # treatment candidates of the design
    controls: list = field(default_factory=list)   # control candidates of the design

    @property
    def assessable(self) -> bool:
        """True when the treatment group and the control group each have >= 2 finite samples,
        i.e. `p` comes from a real Welch test rather than the (1.0, 0.0) no-evidence fallback."""
        return (sum(self.arm_n.get(c, 0) for c in self.arms) >= 2
                and sum(self.arm_n.get(c, 0) for c in self.controls) >= 2)


def _finite_number(v) -> Optional[float]:
    """`v` as a float when it is a real, finite number (not a bool); else None."""
    if isinstance(v, bool) or not isinstance(v, numbers.Real):
        return None
    f = float(v)
    return f if math.isfinite(f) else None


_SEED_PHASES = {"screen": 0, "holdout": 1}
_SEED_BLOCK_BITS = 22                  # each design owns 2^22 consecutive seeds per phase
_SEED_SLOT_HEX = 12                    # 48-bit slot from sha256 of the hypothesis identity


def seed_base(design: "ExperimentDesign", phase: str) -> int:
    """First seed (exclusive) of `design`'s private seed block for `phase` ('screen' or
    'holdout'). Stateless: the slot is the first 48 bits of sha256 of the hypothesis id (or of
    [domain, objective, arms, controls, replicates] when the id is empty), and the phase sets
    bit 71, so screening and held-out seeds can never coincide. Two hypotheses share a block
    only on a 48-bit hash collision (probability about N^2 / 2^49)."""
    if phase not in _SEED_PHASES:
        raise ValueError(f"unknown seed phase {phase!r}; choose 'screen' or 'holdout'")
    identity = design.hypothesis_id or json.dumps(
        [design.domain, design.objective, list(design.arms), list(design.controls), design.replicates])
    slot = int(hashlib.sha256(identity.encode("utf-8")).hexdigest()[:_SEED_SLOT_HEX], 16)
    return (_SEED_PHASES[phase] << (4 * _SEED_SLOT_HEX + _SEED_BLOCK_BITS + 1)) + (slot << _SEED_BLOCK_BITS)


_PRIMITIVE = (str, int, float, bool, type(None))
_MAX_REPLICATES = 4096


def _sim_fingerprint(sim) -> dict:
    """A JSON-able identity of a simulator's configuration for the pre-registration hash.

    `sim.config()` when the simulator defines it; otherwise its class name plus every instance
    attribute whose value is a str/int/float/bool/None or a list/tuple of those, and the
    __qualname__ of callable attributes, sorted by key. Dicts, locks and other objects (caches,
    loaded models) are left out, so mutable run state does not change the hash."""
    cfg = getattr(sim, "config", None)
    if callable(cfg):
        return cfg()
    out: dict = {"class": type(sim).__qualname__}
    for k, v in (getattr(sim, "__dict__", None) or {}).items():
        if k == "class":
            continue
        if isinstance(v, _PRIMITIVE):
            out[k] = v
        elif isinstance(v, (list, tuple)) and all(isinstance(x, _PRIMITIVE) for x in v):
            out[k] = list(v)
        elif callable(v):
            out[k] = getattr(v, "__qualname__", type(v).__qualname__)
    return dict(sorted(out.items()))


def _candidate_list(v) -> Optional[list]:
    """A list/tuple of non-empty strings, de-duplicated in order; None when malformed."""
    if not isinstance(v, (list, tuple)) or not v:
        return None
    out: list = []
    for x in v:
        if not isinstance(x, str) or not x:
            return None
        if x not in out:
            out.append(x)
    return out


def _replicates(v) -> Optional[int]:
    """An integer (Python or numpy, bool excluded) or integer-valued real (e.g. 8.0) in
    [2, _MAX_REPLICATES]; None otherwise."""
    if isinstance(v, bool) or not isinstance(v, numbers.Real):
        return None
    if not isinstance(v, numbers.Integral):
        fv = float(v)
        if not (math.isfinite(fv) and fv.is_integer()):
            return None
        v = fv
    n = int(v)
    return n if 2 <= n <= _MAX_REPLICATES else None


class ExperimentDesigner:
    def __init__(self, domains: dict, *, replicates: int = 3):
        self.domains = domains
        self.replicates = max(2, replicates)

    def design(self, hypothesis) -> Optional[ExperimentDesign]:
        """The pre-registered design for a structured claim, or None when it is not testable
        here. The design's `domain` is the registry key the claim named (what the executor
        looks up), not the Domain's display name."""
        claim = hypothesis.claim or parse_claim(hypothesis.statement)
        if not isinstance(claim, dict) or claim.get("kind") != "superiority":
            return None
        key = claim.get("domain") or ""
        dom = self.domains.get(key) if isinstance(key, str) else None
        if dom is None:
            return None
        sim = dom.simulator
        if claim.get("objective") not in list(sim.objectives()):
            return None
        arms, controls = _candidate_list(claim.get("arms")), _candidate_list(claim.get("controls"))
        if arms is None or controls is None or set(arms) & set(controls):
            return None
        try:
            if not all(sim.is_valid(c) for c in arms + controls):
                return None
        except Exception:                     # a crashing validity check means "not testable"
            return None
        raw = claim.get("replicates")         # refined designs ask for more
        reps = self.replicates if raw is None else _replicates(raw)
        if reps is None:
            return None
        d = ExperimentDesign(hypothesis.id or "", key, claim["objective"], arms, controls, reps,
                             simulator=str(getattr(sim, "name", type(sim).__name__)),
                             simulator_config=_sim_fingerprint(sim))
        d.design_hash = preregister(d.plan())
        return d


class ComparisonExecutor:
    def __init__(self, domains: dict, *, max_concurrent: int = 8, log=None):
        self.domains = domains
        self.log = log
        self._schedulers: dict[str, ExperimentScheduler] = {}
        self.max_concurrent = max_concurrent

    def _scheduler(self, domain: str) -> ExperimentScheduler:
        if domain not in self._schedulers:
            sim = self.domains[domain].simulator

            def runner(exp: Experiment, sim=sim) -> dict:
                p = exp.params
                return {"objective": sim.evaluate(p["candidate"], objective=p["objective"], seed=exp.seed)}
            # an in-process (`cheap`) oracle gains nothing from threads; run its batch serially
            self._schedulers[domain] = ExperimentScheduler(runner, max_concurrent=self.max_concurrent,
                                                           parallel=not getattr(sim, "cheap", False))
        return self._schedulers[domain]

    def run(self, design: ExperimentDesign, *, seed0: int = 0) -> TestResult:
        return self.run_many([design], seed0=seed0)[0]

    def run_many(self, designs: list, *, seed0: int = 0, seed_stride: int = 1000,
                 seed_bases: Optional[list] = None) -> list:
        """Run several designs through ONE scheduler batch per domain, so in-flight oracle
        calls are capped by `max_concurrent` (not designs x max_concurrent).

        With `seed_bases` (one int per design, normally `seed_base(design, phase)`), design i
        uses seeds seed_bases[i] + 1, + 2, ... Otherwise design i uses seeds
        seed0 + i*stride + 1, ... with stride = max(seed_stride, the largest design's
        (arms + controls) x replicates), so designs in one call never share a seed; separate
        calls overlap when their seed0 values are closer than len(designs) * stride."""
        if seed_bases is not None:
            seed_bases = list(seed_bases)
            if len(seed_bases) != len(designs):
                raise ValueError(f"seed_bases has {len(seed_bases)} entries for {len(designs)} designs")
        stride = max([seed_stride] + [len(d.arms + d.controls) * d.replicates for d in designs])
        exps_by_dom: dict[str, list] = {}
        per_design: list[tuple[list, dict, int]] = []   # (experiments, samples, offset in its domain batch)
        for i, design in enumerate(designs):
            sim = self.domains[design.domain].simulator
            start = seed_bases[i] if seed_bases is not None else seed0 + i * stride
            seed = start
            exps = []
            for c in design.arms + design.controls:
                for _ in range(design.replicates):
                    seed += 1
                    exps.append(Experiment(domain=design.domain, simulator_id=sim.name,
                                           params={"candidate": c, "objective": design.objective}, seed=seed))
            if self.log is not None:
                self.log.record("design", {"hash": design.design_hash, "plan": design.plan(), "seed0": start})
            batch = exps_by_dom.setdefault(design.domain, [])
            per_design.append((exps, {c: [] for c in design.arms + design.controls}, len(batch)))
            batch.extend(exps)
        # ExperimentScheduler.run returns one result per experiment in input order, so each
        # design reads its slice of its domain's batch by position. Re-hashing the experiments
        # here would raise TypeError on one the scheduler reported as 'unkeyable:<i>'.
        results: dict[str, list] = {dom: self._scheduler(dom).run(exps)
                                     for dom, exps in exps_by_dom.items()}
        out = []
        for design, (exps, samples, offset) in zip(designs, per_design):
            cached = failed = 0
            errors: list[str] = []
            for j, e in enumerate(exps):
                res = results[design.domain][offset + j]
                v = None
                if res.ok:
                    out_v = res.output.get("objective") if isinstance(res.output, dict) else None
                    v = _finite_number(out_v)
                    msg = "non-finite output"
                else:
                    msg = str(res.error)
                if v is None:                    # an error or a NaN/inf/non-number is a failure,
                    failed += 1                  # never a sample (it would make p NaN)
                    if msg not in errors and len(errors) < 3:
                        errors.append(msg)
                    continue
                samples[e.params["candidate"]].append(v)
                cached += int(res.cached)
            t = [v for c in design.arms for v in samples[c]]
            u = [v for c in design.controls for v in samples[c]]
            pv, effect = _welch_one_sided(t, u)
            out.append(TestResult(p=pv, effect=effect, n=len(t) + len(u), design_hash=design.design_hash,
                                  means={c: (sum(v) / len(v) if v else float("nan")) for c, v in samples.items()},
                                  seeds={e.seed for e in exps}, cached=cached, failed=failed,
                                  arm_n={c: len(v) for c, v in samples.items()}, errors=errors,
                                  arms=list(design.arms), controls=list(design.controls)))
        return out


def _welch_one_sided(t: list[float], u: list[float]) -> tuple[float, float]:
    """One-sided Welch-t test of "mean(t) > mean(u)": returns (p, mean(t) - mean(u)).

    Same construction as governance.statistical_gate: the standard error is floored at 0.01
    and the tail is Student-t with Welch-Satterthwaite df computed from the two standard
    errors (a normal tail gives null p-values far below uniform at 2-4 replicates). p is
    floored at 1e-12. Fewer than 2 samples in either group, a non-finite mean, variance or
    statistic (including huge finite samples whose squares overflow), returns (1.0, 0.0): no
    evidence."""
    nt, nu = len(t), len(u)
    if nt < 2 or nu < 2:
        return 1.0, 0.0
    try:
        mt, mu = sum(t) / nt, sum(u) / nu
        # x*x, not x**2: float ** raises OverflowError on a huge finite value, * gives inf
        vt = sum((x - mt) * (x - mt) for x in t) / (nt - 1)
        vu = sum((x - mu) * (x - mu) for x in u) / (nu - 1)
        if not all(math.isfinite(v) for v in (mt, mu, vt, vu)):
            return 1.0, 0.0
        sem_t, sem_u = math.sqrt(vt / nt), math.sqrt(vu / nu)
        effect = mt - mu
        z = effect / max(math.hypot(sem_t, sem_u), 0.01)
        if not (math.isfinite(z) and math.isfinite(effect)):
            return 1.0, 0.0
        df = _welch_df(sem_t, nt, sem_u, nu)    # takes standard errors (it squares them)
        if not math.isfinite(df):
            return 1.0, 0.0
        return min(1.0, max(_t_sf(z, df), 1e-12)), effect
    except (OverflowError, ZeroDivisionError):
        return 1.0, 0.0
