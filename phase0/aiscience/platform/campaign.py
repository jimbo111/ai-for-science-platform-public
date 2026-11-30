"""The cross-domain campaign orchestrator (Phase 2).

A `DiscoveryCampaign` runs the full pipeline for one domain (`run`) or a sweep of
domains (`run_cross_domain`), with the knowledge graph and the governance gates
wired in. The steps, in order:

  1. Safety screen of the goal and objectives; a flagged step runs no experiments unless
     the campaign was built with run_flagged=True.
  2. Warm start from the knowledge graph (candidates scored by graph-promoted findings for
     the same (domain, objective)).
  3. Discover with the Phase-1 loop, at a fixed budget so the statistical gate stays valid.
  4. Rank the leaderboard (order-free pairwise rating; display only, gates nothing).
  5. Independent-replication gate: replicates on seed blocks disjoint from the primary run,
     under the loop's oracle concurrency cap; the same winner must reproduce.
  6. Apply portfolio FDR (A2); its verdict and the automatic gates decide the graph label.
  7. Write the finding to the graph, and a refuted node for a winner that did not reproduce.
  8. Return an RO-Crate dict with every gate verdict and a pending GateDecision for human
     review.

The graph label: `run` writes 'promoted' only when every automatic gate passed and
the size-1 FDR test (p <= q) passed; otherwise 'unconfirmed'. In a sweep a new
finding is first written 'unconfirmed' (a finding an earlier run already promoted
keeps its label meanwhile); after the sweep's Benjamini-Hochberg step the survivors
are labelled 'promoted' and this sweep's other findings 'unconfirmed', so a sweep
that crashes midway neither promotes nor demotes anything. Only 'promoted' findings
seed warm-start. A refuted node is written only when the winner decisively failed
to reproduce; replicates that raised make the replication incomplete, not refuted.

Compounding is per (domain, objective): warm_start and the score table are keyed by
both, and the shipped domains have disjoint objective names, so a finding in one
domain never seeds another. A sweep shares one graph, nothing more.

Durability: `save` / `load_state` checkpoint the graph plus the completed steps and
their p-values, and `run_cross_domain(skip_completed=True)` skips completed steps.
Only tests call them today: Copilot.campaign builds a new DiscoveryCampaign per call
and persists kg.json alone, so no user path resumes a sweep.
"""
from __future__ import annotations

import json
import math
import numbers
import os
import stat
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..discovery.governance import benjamini_hochberg, portfolio_fdr
from ..discovery.loop import Discovery, DiscoveryLoop
from ..reasoning.belief import Estimate
from .elo import EloRanker
from .governance import GateDecision, independent_replication, ro_crate, safety_screen
from .knowledge_graph import InMemoryKG, _current_umask

# Replicate s runs with seed0 = _REPLICATE_SEED_STRIDE * s. DiscoveryLoop numbers its evaluation
# seeds consecutively from seed0 and simulator noise is a pure function of (candidate, objective,
# seed), so replicates on overlapping seed blocks re-draw the primary run's noise and are not
# independent. Blocks are disjoint as long as a run uses fewer than this many evaluation seeds.
_REPLICATE_SEED_STRIDE = 1_000_003


def _is_int(x) -> bool:
    return isinstance(x, numbers.Integral) and not isinstance(x, bool)


def _p_or_one(p) -> float:
    """A p-value to store and compare, or 1.0 ("no evidence") when it is not a finite number in
    [0, 1] — the same coercion Benjamini-Hochberg applies."""
    if isinstance(p, bool) or not isinstance(p, numbers.Real):
        return 1.0
    pf = float(p)
    return pf if math.isfinite(pf) and 0.0 <= pf <= 1.0 else 1.0


def _decisively_not_reproduced(best: str, rep: dict) -> bool:
    """True when the replication verdict is a real failure to reproduce `best`, not a gap in the
    evidence. With no replicate errors that is any run where replicates named winners and `best`
    did not reproduce. When some replicates raised, it holds only if `best` would stay below the
    agreement threshold even if every failed replicate had voted for it, and at least one completed
    replicate named a different winner; otherwise the replication is merely incomplete."""
    winners = list(rep.get("winners") or [])
    if not best or not winners or (rep.get("reproduced") and rep.get("winner") == best):
        return False
    errors = rep.get("errors") or []
    if not errors:
        return True
    n, threshold = rep.get("replicates") or 0, rep.get("threshold")
    if not n or threshold is None:
        return False
    best_votes = sum(w == best for w in winners)
    return (best_votes + len(errors)) / n < threshold and any(w != best for w in winners)


def _accepted(disc, rep: dict, safety: dict) -> bool:
    """Automatic-gate verdict (still pending human review). The reproduced winner must be the
    SAME candidate being promoted: independent_replication returns whether
    *some* winner reproduced across seeds — a run that reproduces a DIFFERENT winner each seed
    has NOT reproduced THIS discovery, so checking only `reproduced` would accept a non-replicated
    `disc.best` on the strength of an unrelated candidate's reproducibility."""
    return bool(disc.stat_gate.get("pass") and rep.get("reproduced")
                and rep.get("winner") == disc.best and not safety.get("flagged"))


@dataclass
class CampaignResult:
    domain: str
    objective: str
    discovery: object
    elo: list = field(default_factory=list)               # [(candidate, rating)] order-free pairwise rating
    elo_detailed: list = field(default_factory=list)      # always empty now (kept so old readers work)
    replication: dict = field(default_factory=dict)        # independent-replication verdict
    safety: dict = field(default_factory=dict)             # dual-use screen
    accepted: bool = False                                 # passed all automatic gates (still pending human)
    promoted: bool = False                                 # accepted and survives portfolio FDR (A2, BH)
    gate: str = "pending-human-review"                     # == decision.gate_label
    ro_crate: dict = field(default_factory=dict)
    decision: GateDecision | None = None                   # the structured human-gate record
    finding_id: str = ""                                   # KG node written for this run ("" if none)
    ran: bool = True                                       # False: safety-flagged, no experiments run


def _rank(disc) -> list:
    """Order-free pairwise rating of the leaderboard (EloRanker.rank_expected): each candidate's
    rating is its mean probability of superiority P(a > b) under the Belief estimates against
    every other candidate, on the Elo scale. It plays every pair, so shuffling the leaderboard
    does not change it, and with equal stds its order is the order of the means. Display only:
    no gate reads it. The leaderboard carries (mean, std) only, so n=1 is a placeholder — the
    comparator uses mean/std, not n. Returns [(candidate, rating)]."""
    board = list(disc.leaderboard)
    if not board:
        return []
    est = {c: Estimate(mean=m, std=s, n=1) for c, m, s in board}
    return EloRanker().rank_expected(list(est), EloRanker.belief_comparator(est))


class DiscoveryCampaign:
    def __init__(self, *, kg: InMemoryKG | None = None, log=None, build_loop=None,
                 rounds: int = 5, replicate_seeds=(1, 2, 3), warm_start: bool = True,
                 fdr_q: float = 0.05, seed0: int = 0, run_flagged: bool = False):
        """`replicate_seeds` are distinct integers >= 1 (an empty tuple skips replication, so no
        finding is accepted); replicate s runs on the seed block starting at
        _REPLICATE_SEED_STRIDE * s. `seed0` (an integer >= 0) starts the primary run's block and
        must not fall within _REPLICATE_SEED_STRIDE of a replicate's start. `fdr_q` is checked
        here (0 < q < 1) rather than at the end of a run. `run_flagged=True` runs a
        safety-flagged step anyway (its result is still never accepted)."""
        seeds = tuple(replicate_seeds)
        if not all(_is_int(s) and s >= 1 for s in seeds) or len(set(seeds)) != len(seeds):
            raise ValueError(f"replicate_seeds must be distinct integers >= 1, got {replicate_seeds!r}")
        if not _is_int(seed0) or seed0 < 0:
            raise ValueError(f"seed0 must be an integer >= 0, got {seed0!r}")
        clash = [s for s in seeds if abs(int(seed0) - _REPLICATE_SEED_STRIDE * int(s)) < _REPLICATE_SEED_STRIDE]
        if clash:
            raise ValueError(f"seed0={seed0} overlaps the seed block of replicate seed(s) {clash}: each "
                             f"block is {_REPLICATE_SEED_STRIDE} seeds long and replicate s starts at "
                             f"{_REPLICATE_SEED_STRIDE} x s (seed0=0 is always safe)")
        benjamini_hochberg([], q=fdr_q)                    # raises ValueError for q outside (0, 1)
        self.kg = kg or InMemoryKG()
        self.log = log
        self.rounds = rounds
        self.replicate_seeds = tuple(int(s) for s in seeds)
        self.seed0 = int(seed0)
        self.warm_start = warm_start
        self.fdr_q = fdr_q                                  # portfolio FDR target (A2)
        self.run_flagged = bool(run_flagged)
        self._build_loop = build_loop or (lambda sim: DiscoveryLoop(sim, replicates=2))
        self.completed: list = []                          # [(domain, objective)] steps that ran
        self._completed_p: dict = {}                       # {(domain, objective): p_bonferroni}

    def run(self, domain, *, objective: str | None = None, goal_text: str = "") -> CampaignResult:
        """Run one step. The graph label is final here: 'promoted' when every automatic gate and
        the size-1 FDR test (p <= fdr_q) passed, else 'unconfirmed'."""
        return self._run(domain, objective=objective, goal_text=goal_text, defer_promotion=False)

    def _flagged_result(self, domain, objective: str, safety: dict) -> CampaignResult:
        """A safety-flagged step that was NOT run: no warm-start, no oracle call, no graph write,
        not added to `completed`. The result and the audit log say so."""
        reasons = ", ".join(safety.get("reasons", []))
        disc = Discovery(objective=objective, best="", estimate=Estimate(0.0, 1.0, 0), confident=False,
                         rounds=0, evaluations=0, leaderboard=[], next_experiment=None,
                         objectives=[objective],
                         caveats=[f"SAFETY: flagged ({reasons}) - no experiments were run"])
        disc.stat_gate = {"pass": False, "p_bonferroni": 1.0}
        rep = {"reproduced": False, "reason": "not run: safety flag", "winners": []}
        crate = ro_crate(disc, domain=domain.name, simulator=getattr(domain.simulator, "name", ""),
                         replication=rep, safety=safety, accepted=False, promoted=False)
        decision = GateDecision(subject="", gate="human-review", decision="pending",
                                reason=f"safety=flagged ({reasons}); not run: no experiments were run "
                                       f"(run_flagged=False); automatic=not accepted")
        if self.log is not None:
            self.log.record("campaign", {
                "domain": domain.name, "objective": objective, "best": "", "ran": False,
                "stat_gate": False, "reproduced": False, "replication": "not run",
                "replication_errors": 0, "safety_flagged": True,
                "safety_reasons": list(safety.get("reasons", [])), "accepted": False,
                "promoted_single": False, "p_bonferroni": 1.0, "finding": "",
            })
            self.log.record("gate_decision", {"domain": domain.name, "objective": objective,
                                              **asdict(decision)})
        return CampaignResult(domain.name, objective, disc, replication=rep, safety=safety,
                              accepted=False, promoted=False, gate=decision.gate_label, ro_crate=crate,
                              decision=decision, finding_id="", ran=False)

    def _run(self, domain, *, objective: str | None, goal_text: str,
             defer_promotion: bool) -> CampaignResult:
        objective = objective or domain.objectives[0]
        # 1. safety / dual-use screen over everything the run is asked to optimize: the user's goal
        #    and every objective text. A flagged step runs nothing unless run_flagged=True.
        screened = " | ".join([goal_text or "", objective, *domain.objectives, f"in {domain.name}"])
        safety = safety_screen(screened)
        if safety["flagged"] and not self.run_flagged:
            return self._flagged_result(domain, objective, safety)
        # 2. warm-start from the knowledge graph: candidates scored by graph-promoted findings for
        #    this same (domain, objective)
        cands = list(dict.fromkeys(
            (self.kg.warm_start(domain.name, objective, k=8) if self.warm_start else []) + list(domain.candidates)))
        # 3. discover (Phase 1). early_stop=False is REQUIRED for a valid statistical gate:
        # an early-stopped run freezes a best-of-K winner after few observations, so on a null
        # landscape its naive standard error underflows and the gate emits p≈0, which BH always
        # rejects, so portfolio FDR control would not hold. A
        # fixed-budget run gives super-uniform-under-null p-values, restoring the A2 guarantee.
        loop = self._build_loop(domain.simulator)
        disc = loop.run(cands, objective=objective, rounds=self.rounds, seed0=self.seed0, early_stop=False)
        # 4. rank the leaders (order-free pairwise rating; display only, see _rank)
        elo = _rank(disc)
        # 5. independent-replication gate. Replicate s runs on the seed block starting at
        # _REPLICATE_SEED_STRIDE * s, disjoint from the primary block, so it draws fresh noise.
        # The replicates share the simulator: for an oracle that is not `cheap` (its scheduler
        # runs threads), split the loop's max_concurrent across the replicate threads so the
        # in-flight oracle calls stay within the cap. The replication loops write no audit log
        # (otherwise each step logs 1 real + N unlabeled discover/preregister events).
        seeds = self.replicate_seeds
        cap = getattr(getattr(loop, "scheduler", None), "max_concurrent", None)
        workers = per_loop = None
        if seeds and _is_int(cap) and not getattr(domain.simulator, "cheap", False):
            workers = max(1, min(len(seeds), int(cap)))
            per_loop = max(1, int(cap) // workers)

        def _replicate(s):
            rloop = self._build_loop(domain.simulator)
            rloop.log = None
            sched = getattr(rloop, "scheduler", None)
            if per_loop is not None and sched is not None:
                sched.max_concurrent = per_loop
            return rloop.run(cands, objective=objective, rounds=self.rounds,
                             seed0=_REPLICATE_SEED_STRIDE * s, early_stop=False)
        rep = independent_replication(_replicate, seeds=seeds, max_workers=workers)
        rep["seed0s"] = [_REPLICATE_SEED_STRIDE * s for s in seeds]
        stat_pass = bool(disc.stat_gate.get("pass"))
        reproduced = bool(rep.get("reproduced") and rep.get("winner") == disc.best)   # THIS winner
        rep_errors = len(rep.get("errors") or [])
        refuted = _decisively_not_reproduced(disc.best, rep)
        if reproduced:
            rep_label = "reproduced"
        elif rep_errors and not refuted:
            rep_label = f"replication incomplete ({rep_errors} error{'s' if rep_errors != 1 else ''})"
        elif rep_errors:
            rep_label = f"not reproduced ({rep_errors} replicate error{'s' if rep_errors != 1 else ''})"
        else:
            rep_label = "not reproduced"
        accepted = _accepted(disc, rep, safety)
        # portfolio FDR (A2): for a single run the portfolio is size 1 -> BH reduces to p<=q.
        # run_cross_domain RE-evaluates this across the whole sweep (the real A2 guarantee).
        pval = _p_or_one(disc.stat_gate.get("p_bonferroni", 1.0))
        promoted = bool(accepted and portfolio_fdr([pval], q=self.fdr_q)["rejected"][0])
        # 6. write the finding into the graph. The node is always recorded (audit / exploration
        # memory); it is 'promoted' — and seeds future warm-starts — only when it is promoted by
        # the final verdict. In a sweep (defer_promotion) that verdict comes after the sweep's BH,
        # so a new finding is written 'unconfirmed' here and relabelled by run_cross_domain. A
        # node an EARLIER run already promoted keeps that label (and its warm-start
        # contribution) until this sweep's BH has decided, so a sweep that crashes midway
        # neither promotes nor demotes anything.
        if defer_promotion:
            already = set(self.kg.findings(domain.name, status="promoted"))
            fid = self.kg.add_finding(disc, domain=domain.name, status="unconfirmed")
            if fid in already:                              # same content-addressed id: restore it
                self.kg.add_finding(disc, domain=domain.name, status="promoted")
        else:
            fid = self.kg.add_finding(disc, domain=domain.name,
                                      status="promoted" if promoted else "unconfirmed")
        # a refuted node only for a real failure to reproduce, never for missing replicates
        if refuted:
            self.kg.add_refuted(disc.best, domain=domain.name, objective=objective,
                                reason=f"did not reproduce across {rep.get('replicates')} independent "
                                       f"seeds (agreement {rep.get('agreement')}, winners {rep.get('winners')}"
                                       + (f", {rep_errors} replicate errors)" if rep_errors else ")"))
        # 7. RO-Crate dict with the campaign-level gates (replication / safety / accepted /
        # promoted) next to the discovery's own gate; run_cross_domain updates
        # `promoted` after the sweep's BH.
        crate = ro_crate(disc, domain=domain.name, simulator=domain.simulator.name,
                         replication=rep, safety=safety, accepted=accepted, promoted=promoted)
        # 8. the structured human-gate record, carrying the automatic verdicts in its reason
        verdicts = (f"stat_gate={'pass' if stat_pass else 'fail'}; "
                    f"replication={rep_label}; "
                    f"safety={'flagged' if safety['flagged'] else 'clear'}; "
                    f"automatic={'accepted' if accepted else 'not accepted'}")
        decision = GateDecision(subject=disc.best, gate="human-review", decision="pending", reason=verdicts)
        step = (domain.name, objective)
        if step not in self.completed:
            self.completed.append(step)
        self._completed_p[step] = pval
        if self.log is not None:
            # NB: `promoted_single` is the size-1 verdict; in a sweep run_cross_domain emits a
            # `portfolio_fdr` event with the final per-domain decisions.
            self.log.record("campaign", {
                "domain": domain.name, "objective": objective, "best": disc.best, "ran": True,
                "stat_gate": stat_pass, "reproduced": reproduced, "replication": rep_label,
                "replication_errors": rep_errors,
                "safety_flagged": safety["flagged"], "accepted": accepted, "promoted_single": promoted,
                "p_bonferroni": pval, "finding": fid,
            })
            self.log.record("gate_decision", {"domain": domain.name, "objective": objective,
                                              **asdict(decision)})
        return CampaignResult(domain.name, objective, disc, elo=elo,
                              replication=rep, safety=safety, accepted=accepted, promoted=promoted,
                              gate=decision.gate_label, ro_crate=crate, decision=decision, finding_id=fid)

    def run_cross_domain(self, domains, *, objectives: dict | None = None, goals: dict | None = None,
                         skip_completed: bool = True, goal_text: str = "") -> list[CampaignResult]:
        """Sweep several domains into ONE knowledge graph. Promotion to the human frontier is
        **portfolio-FDR-controlled** across the sweep (A2 / Benjamini-Hochberg) — testing M
        domains at α each would otherwise manufacture false discoveries proportional to M.
        New findings are written 'unconfirmed' during the sweep and only BH survivors are
        relabelled 'promoted' at the end, so nothing new compounds before the sweep's BH has run.
        A finding an earlier run already promoted keeps that label during the sweep and is
        relabelled 'unconfirmed' at the end if this sweep re-ran its step and it did not survive.

        Each (domain, objective) step runs at most once per call (a repeated domain is
        de-duplicated, whatever skip_completed says). `goal_text` is the sweep-wide user goal;
        `goals` ({domain: text}) overrides it per domain, so the dual-use screen sees the user's
        request. A safety-flagged step runs nothing (unless run_flagged) and is left out of the
        BH family.

        The BH family is this call's steps that ran PLUS the stored p-values of the steps it
        skipped as already completed, so skip_completed cannot shrink the family and loosen BH.
        Scope note: decisions for steps completed in earlier calls are not revisited (a skipped
        step is never promoted or demoted here), so control across several calls is not one BH
        procedure; pass the whole campaign as one sweep for a single family."""
        steps, seen = [], set()
        for dom in domains:
            obj = (objectives or {}).get(dom.name) or dom.objectives[0]
            if (dom.name, obj) in seen:
                continue
            seen.add((dom.name, obj))
            steps.append((dom, obj))
        out, skipped = [], []
        for dom, obj in steps:
            if skip_completed and (dom.name, obj) in self.completed:
                skipped.append((dom.name, obj))
                continue
            out.append(self._run(dom, objective=obj, goal_text=(goals or {}).get(dom.name) or goal_text,
                                 defer_promotion=True))
        # A2: control the false-discovery RATE across the whole portfolio of claims. BH operates
        # on every step's within-domain-corrected p-value; a step is promoted only if it passed
        # its own gates and survives the portfolio FDR procedure.
        ran = [r for r in out if r.ran]
        family = ([(r.domain, r.objective, _p_or_one(r.discovery.stat_gate.get("p_bonferroni", 1.0)), False)
                   for r in ran]
                  + [(d, o, self._completed_p.get((d, o), 1.0), True) for d, o in skipped])
        fdr = portfolio_fdr([p for _, _, p, _ in family], q=self.fdr_q)
        rejected = {(d, o): rej for (d, o, _, was_skipped), rej in zip(family, fdr["rejected"])
                    if not was_skipped}
        for r in out:
            r.promoted = bool(r.ran and r.accepted and rejected.get((r.domain, r.objective), False))
            # keep the RO-Crate consistent with the PORTFOLIO verdict — it was built in _run with
            # the size-1 (p<=q) value, which over-claims promotion once BH runs across the sweep.
            if r.ro_crate.get("@graph"):
                r.ro_crate["@graph"][-1]["promoted"] = r.promoted
            # the final graph label (same content-addressed id -> relabel): survivors are
            # promoted; a step that ran here and did not survive is unconfirmed, including a node
            # an earlier run had promoted (_run kept that label only until this verdict)
            if r.promoted:
                self.kg.add_finding(r.discovery, domain=r.domain, status="promoted")
            elif r.ran and r.finding_id and self.kg.nodes.get(r.finding_id, {}).get("status") == "promoted":
                self.kg.add_finding(r.discovery, domain=r.domain, status="unconfirmed")
        if self.log is not None and out:
            self.log.record("portfolio_fdr", {
                "n": fdr["n"], "q": fdr["q"], "threshold": fdr["threshold"],
                "n_promoted": sum(r.promoted for r in out),
                "domains": [r.domain for r in out],
                "family": [[d, o, p, was_skipped] for d, o, p, was_skipped in family],
                "decisions": [{"domain": r.domain, "objective": r.objective, "finding": r.finding_id,
                               "p": _p_or_one(r.discovery.stat_gate.get("p_bonferroni", 1.0)),
                               "ran": r.ran, "accepted": r.accepted, "promoted": r.promoted}
                              for r in out],
            })
        return out

    # ---- durability (only tests call these today; see the module docstring) ----
    def save(self, path) -> None:
        """Checkpoint the completed steps (as [domain, objective, p] rows) and the graph. The
        graph serializes itself (delimiter-safe score triples). Written atomically: serialised
        first, then a temp file in the same directory is fsynced and renamed over `path`, so a
        failure leaves the previous checkpoint intact."""
        path = Path(path)
        data = {"completed": [[d, o, self._completed_p.get((d, o), 1.0)] for d, o in self.completed],
                "kg": self.kg.to_dict()}
        s = json.dumps(data, allow_nan=False)
        try:
            mode = stat.S_IMODE(os.stat(path).st_mode)
        except FileNotFoundError:
            mode = 0o666 & ~_current_umask()
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(s)
                f.flush()
                os.fsync(f.fileno())
            os.chmod(tmp, mode)
            os.replace(tmp, path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    def load_state(self, path) -> None:
        """Restore a checkpoint written by `save`. Accepts the old 2-element [domain, objective]
        rows (their p-value is unknown, so it is stored as 1.0)."""
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        completed, ps = [], {}
        for row in data.get("completed", []):
            if not isinstance(row, (list, tuple)) or len(row) not in (2, 3):
                raise ValueError(f"{path}: malformed completed step {row!r}")
            step = (row[0], row[1])
            if step not in completed:
                completed.append(step)
            ps[step] = _p_or_one(row[2]) if len(row) == 3 else 1.0
        self.completed, self._completed_p = completed, ps
        # load_dict rebuilds the edge-dedup guard and the O(1) edge indexes on resume (without them
        # the first re-score after a resume raises KeyError in _set_edge)
        self.kg.load_dict(data.get("kg", {}))
