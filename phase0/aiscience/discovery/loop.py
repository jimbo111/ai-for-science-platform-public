"""The Phase-1 discovery loop — closing the loop the platform is built around.

  propose -> test in-silico (parallel) -> update a belief-with-uncertainty ->
  spend the next budget on the most informative candidates -> repeat, until a
  leader is confidently ahead or the round budget is spent.

It uses the two shapes the platform is built on:
  - `SimpleBelief`/`GPBelief`: each candidate's objective value with uncertainty;
                            decisions query the belief, never a results log.
  - `ExperimentScheduler`: a set of experiments run concurrently, content-
                            addressed. Each run() gets its own scheduler, so a
                            repeated run measures again instead of replaying.

Active learning: each round ranks candidates by UCB (mean + exploration·std) and
re-tests the top `batch`. For multiple objectives each round scalarizes with
deterministic low-discrepancy simplex weights (`_weights`) as a linear weighted
sum, which cannot reach concave regions of the Pareto front, and the run
reports the Pareto front; the winner is the equal-weight representative.
Multi-fidelity: the cheap fidelity screens first and the expensive fidelity
confirms the leaders.

Limits (architecture 11): the result is an in-silico screen (A1) from a parallel
search, which inflates false-discovery risk (A2). The plan is therefore
pre-registered and tested by a statistical gate, and the result waits for human
review.
"""
from __future__ import annotations

import math
import numbers
from dataclasses import dataclass, field

from ..reasoning.belief import Estimate, SimpleBelief, lead_is_confident
from ..reasoning.scheduler import Experiment, ExperimentScheduler
from .simulator import Simulator, StubSimulator, _accepts_fidelity


@dataclass
class Discovery:
    objective: str                                # primary objective (objectives[0])
    best: str
    estimate: Estimate
    confident: bool
    rounds: int
    evaluations: int
    # (candidate, primary-objective mean, std), sorted by the equal-weight scalarised mean (the
    # ranking that picks `best`), so with several objectives the primary means need not descend
    leaderboard: list[tuple[str, float, float]]
    next_experiment: str | None
    best_means: dict = field(default_factory=dict)         # {objective: belief mean of `best`} (multi-obj safe)
    generated: int = 0
    screened: int = 0                                      # wide-net candidates the surrogate screened OUT
    pool_size: int = 0
    objectives: list = field(default_factory=list)         # all objectives optimized
    pareto: list = field(default_factory=list)             # multi-obj: [(candidate, {obj:mean}, {obj:std})]
    preregistration: str = ""                              # governance: plan hash (set by app/governance)
    stat_gate: dict = field(default_factory=dict)          # governance: significance verdict
    # replicate-residual split-conformal band for `best` (Phase 1.4), or {'abstained': True, ...}
    calibrated: dict = field(default_factory=dict)
    caveats: list = field(default_factory=list)
    gate: str = "pending-human-review"


def _primes(m: int) -> list[int]:
    out: list[int] = []
    k = 2
    while len(out) < m:
        if all(k % p for p in out if p * p <= k):
            out.append(k)
        k += 1
    return out


def _weights(m: int, r: int) -> list[float]:
    """Deterministic low-discrepancy weights for round r, uniform on the simplex; the loop uses
    them in a linear weighted-sum scalarisation. Single objective -> [1.0]; round 0 -> equal
    weights. Otherwise u_i = frac(r·√p_i) (a Kronecker sequence over the first m primes) and
    w = e / Σe with e_i = −log u_i, which maps uniform points to uniform simplex points. (The
    previous frac((r+1)(i+1)φ) schedule returned exactly [1/3, 2/3] on half of all 2-objective
    rounds and never a primary weight in (1/3, 1/2).)"""
    if m <= 1:
        return [1.0]
    if r == 0:
        return [1.0 / m] * m
    e = [-math.log(max((r * math.sqrt(p)) % 1.0, 1e-12)) for p in _primes(m)]
    s = sum(e)
    return [x / s for x in e]


def _pareto(cands: list[str], vecs: dict) -> list[str]:
    """Non-dominated set (all objectives maximized)."""
    front = []
    for c in cands:
        v = vecs[c]
        dominated = any(
            all(vecs[d][i] >= v[i] for i in range(len(v))) and any(vecs[d][i] > v[i] for i in range(len(v)))
            for d in cands if d != c)
        if not dominated:
            front.append(c)
    return front


class DiscoveryLoop:
    def __init__(self, simulator: Simulator | None = None, *, replicates: int = 3,
                 max_concurrent: int = 8, exploration: float = 1.0, log=None,
                 belief_factory=None, generator=None, generate_k: int = 8, max_pool: int = 256,
                 screen_factor: int = 1, batch_diversity: float = 0.0,
                 fidelity: str | None = None, confirm_fidelity: str | None = None, confirm_top: int = 0,
                 seed_size: int = 0, max_fail_rounds: int = 2):
        from .generators import NullGenerator
        self.sim = simulator or StubSimulator()
        self.replicates = max(1, replicates)
        self.exploration = exploration
        self.log = log
        self.belief_factory = belief_factory or (lambda: SimpleBelief(exploration=exploration))
        self.generator = generator or NullGenerator()
        self.generate_k = generate_k
        self.max_pool = max_pool
        # surrogate-screened generation (Phase 1.3): propose generate_k*screen_factor candidates
        # (a wide net), score them with the belief's CHEAP predict (no oracle calls), admit only
        # the acquisition-top generate_k. Only meaningful when the belief GENERALIZES (a GP); an
        # independent belief predicts a flat prior for unseen candidates, so the loop collapses
        # the factor to 1 there (no over-generation, no false "screened" claim — see run()).
        self.screen_factor = max(1, screen_factor)
        # batch diversity (q-acquisition, doc 14 §C): >0 spreads each round's batch across
        # DISTINCT candidates via local penalization (UCB - λ·max-sim-to-already-picked) so a
        # parallel batch isn't near-duplicates. 0 (default) = pure top-batch-by-UCB. Needs a
        # feature-aware belief (GP); SimpleBelief.similarity==0 makes it an automatic no-op.
        self.batch_diversity = max(0.0, batch_diversity)
        # multi-fidelity: screen at `fidelity`; from round 1 on, run each round's top `confirm_top`
        # (by acquisition) at `confirm_fidelity`, and at the end confirm the two gate candidates
        self.fidelity = fidelity
        self.confirm_fidelity = confirm_fidelity
        self.confirm_top = confirm_top
        self._sim_takes_fidelity = _accepts_fidelity(self.sim)
        # pool-based active learning (Phase 1.5): >0 seeds only `seed_size` candidates in round 0,
        # then ACQUIRES the top-UCB UNTESTED pool candidates each round (the belief predicts unseen
        # ones) instead of testing the whole pool upfront. Far fewer oracle calls when the oracle is
        # EXPENSIVE (vina/shape) — the default (0) keeps the screen-a-pool behaviour (test all, refine).
        self.seed_size = max(0, int(seed_size))
        # bounded-retry before blacklisting: a candidate whose every eval fails in one round is not
        # immediately dead — it gets up to `max_fail_rounds` distinct rounds (fresh seeds each) before
        # exclusion, so a transiently-failing good candidate (an expensive oracle crashing on a bad
        # conformer — pool-AL's target) is retried, not lost, while a genuinely-failing one is still
        # bounded (not re-acquired every round). 1 == the old immediate-death behaviour.
        self.max_fail_rounds = max(1, int(max_fail_rounds))
        # An in-process/cheap oracle (stub, RDKit) gains no parallelism from the scheduler's thread
        # pool (GIL-bound) and only pays its overhead, so run those batches serially; keep threads for
        # an I/O/subprocess oracle (vina/shape) that advertises no `cheap` flag.
        # `self.scheduler` holds the SETTINGS only: run() builds its OWN scheduler with this one's
        # max_concurrent and parallel flag (a caller may lower max_concurrent on it, as the campaign
        # does for replicate loops) and never submits to it. A loop-lifetime cache replayed every
        # result of a repeated identical run (same seeds -> same idempotency keys) instead of
        # measuring again, and grew without bound in a long-lived process.
        self.scheduler = ExperimentScheduler(self._runner, max_concurrent=max_concurrent,
                                             parallel=not getattr(self.sim, "cheap", False))

    def _new_scheduler(self) -> ExperimentScheduler:
        """A fresh, empty-cache scheduler with `self.scheduler`'s current settings."""
        return ExperimentScheduler(self._runner, max_concurrent=self.scheduler.max_concurrent,
                                   parallel=self.scheduler.parallel)

    @staticmethod
    def _canon(canon, c: str) -> str:
        """canon(c), or c itself when the canonicaliser fails or returns nothing (never drop c)."""
        try:
            return canon(c) or c
        except Exception:  # noqa: BLE001 - a canonicaliser bug must not drop a candidate
            return c

    def _runner(self, exp: Experiment) -> dict:
        p = exp.params
        kw = {"objective": p["objective"], "seed": exp.seed}
        if p.get("fidelity") is not None and self._sim_takes_fidelity:
            v = self.sim.evaluate(p["candidate"], fidelity=p["fidelity"], **kw)
        else:
            v = self.sim.evaluate(p["candidate"], **kw)
        # Only a real number is a measurement (numpy scalars are numbers.Real). None, str, arrays
        # and bools (True is not a measurement of 1.0) raise here, inside the scheduler's
        # try/except, so they become failed evaluations instead of crashing run().
        if isinstance(v, bool) or not isinstance(v, numbers.Real):
            raise TypeError(f"simulator returned a non-numeric objective: {v!r}")
        return {"objective": float(v)}

    def _ucb(self, beliefs, objs, w, c) -> float:
        total = 0.0
        for o, wi in zip(objs, w):
            e = beliefs[o].predict(c)                      # one O(m^2) GP solve, reused for mean+std
            total += wi * (e.mean + self.exploration * e.std)
        return total

    def _ucb_map(self, beliefs, objs, w, candidates) -> dict:
        """UCB for a whole candidate set, batching each belief's predict over all of them:
        the per-candidate _ucb ran one O(m^2) GP solve each, so ranking a pool was n separate solves;
        predict_batch fuses them into two matmuls. Equal to calling _ucb per candidate up to the
        matmul reduction order (Δ ~6e-15); the acquisition argsort is unaffected."""
        totals = {c: 0.0 for c in candidates}
        if not candidates:
            return totals
        keys = list(totals)                                # de-duplicated candidate order
        for o, wi in zip(objs, w):
            means, stds = beliefs[o].predict_batch(keys)
            for c, m, s in zip(keys, means, stds):
                totals[c] += wi * (m + self.exploration * s)
        return totals

    def _smean(self, beliefs, objs, w, c) -> float:
        # mean only -> predict_mean skips the variance solve
        return sum(wi * beliefs[o].predict_mean(c) for o, wi in zip(objs, w))

    @staticmethod
    def _scal_est(beliefs, objs, obs_all, c) -> Estimate:
        """Equal-weight scalarised Estimate of `c` for the A2 gate.

        The mean is the weighted belief mean (the quantity that picks `best`). Per objective the
        std is max(belief std, empirical SEM of that objective's observations) when there are at
        least 2 observations, else the belief std: a GP's posterior std comes from its noise model,
        not the measured scatter, and statistical_gate needs a replicate standard error. For
        SimpleBelief (std == the Bessel-corrected SEM) this changes nothing. `n` is the fewest
        observations on any objective (the belief's count when some objective has none)."""
        w = 1.0 / len(objs)
        mean, var, ns, en = 0.0, 0.0, [], []
        for o in objs:
            e = beliefs[o].predict(c)
            ys = obs_all.get(o, {}).get(c, [])
            n_o = len(ys)
            std_o = e.std
            if n_o >= 2:
                m = sum(ys) / n_o
                sem = math.sqrt(sum((y - m) ** 2 for y in ys) / (n_o - 1) / n_o)
                std_o = max(e.std, sem)
            mean += w * e.mean
            var += (w * std_o) ** 2
            ns.append(n_o)
            en.append(e.n)
        return Estimate(mean, math.sqrt(var), min(ns) if all(ns) else min(en))

    def _confident(self, beliefs, objs, cands, obs_all=None) -> bool:
        """Early-stop / `Discovery.confident` heuristic about the winner the loop would report.

        One objective: that belief's confident_enough(). Several: rank the candidates measured on
        every objective by the equal-weight scalarised mean (the ranking that picks `best`) and
        apply lead_is_confident(margin=0.1, max_std=0.2, z=2) to the top two scalarised Estimates
        (`_scal_est`, the same quantities the gate reads). Per-objective leaders are never asked:
        two specialists each leading one objective say nothing about the compromise winner.
        Not the A2 gate (no best-of-k correction)."""
        if len(objs) == 1:
            return beliefs[objs[0]].confident_enough()
        tested = [c for c in cands if all(beliefs[o].count(c) > 0 for o in objs)]
        if not tested:
            return False
        we = [1.0 / len(objs)] * len(objs)
        ranked = sorted(tested, key=lambda c: self._smean(beliefs, objs, we, c), reverse=True)
        obs_all = obs_all or {}
        top = self._scal_est(beliefs, objs, obs_all, ranked[0])
        second = self._scal_est(beliefs, objs, obs_all, ranked[1]) if len(ranked) > 1 else None
        return lead_is_confident(top, second, margin=0.1, max_std=0.2, z=2.0)

    def _select_batch(self, beliefs, objs, w, candidates, batch) -> list:
        """Pick `batch` candidates by acquisition. batch_diversity=0 -> top-batch by UCB.
        >0 -> greedy LOCAL PENALIZATION (q-acquisition): each pick maximizes
        UCB(c) - λ·max similarity to the already-picked, so the batch spreads across
        distinct regions instead of clustering on near-duplicates (doc 14 §C)."""
        k = max(1, batch)
        ucb = self._ucb_map(beliefs, objs, w, candidates)      # batched predict over the whole set
        if self.batch_diversity <= 0.0:
            return sorted(candidates, key=lambda c: ucb[c], reverse=True)[:k]
        sim = beliefs[objs[0]].similarity                  # feature similarity (0 for non-GP -> no-op)
        remaining = sorted(candidates, key=lambda c: ucb[c], reverse=True)
        selected: list = []
        # running max similarity of each remaining candidate to the already-selected set, updated
        # incrementally so each pick is O(n), not O(k·n) (was an O(k²·n) max-over-selected rescan).
        maxsim = {c: 0.0 for c in remaining}
        while remaining and len(selected) < k:
            best, best_score = remaining[0], -math.inf
            for c in remaining:
                score = ucb[c] - self.batch_diversity * maxsim[c]
                if score > best_score:
                    best, best_score = c, score
            selected.append(best)
            remaining.remove(best)
            for c in remaining:                            # fold `best` into each running max — O(n)
                s = sim(c, best)
                if s > maxsim[c]:
                    maxsim[c] = s
        return selected

    def run(self, candidates, *, objective: str | None = None, objectives: list | None = None,
            rounds: int = 5, batch: int = 8, seed0: int = 0, early_stop: bool = True) -> Discovery:
        objs = list(objectives) if objectives else [objective or self.sim.objectives()[0]]
        primary = objs[0]
        # per-run scheduler (local, never bound to self: concurrent API runs share this loop). Within
        # a run every experiment has a fresh seed, so its cache only de-duplicates a batch.
        scheduler = self._new_scheduler()
        # Governance: reject an objective the simulator does not implement instead of
        # silently fabricating a full, authoritative discovery report over a nonexistent objective
        # (the stub landscape returns a value for any string). The CLI turns this ValueError into a
        # clean `error:` message + exit 2, mirroring how campaign/federated reject unknown domains.
        supported = list(self.sim.objectives())
        unknown = [o for o in objs if o not in supported]
        if unknown:
            raise ValueError(f"unknown objective(s) {unknown} for simulator '{self.sim.name}'; "
                             f"supported: {supported}")
        uniq = list(dict.fromkeys(candidates))
        # Canonicalize candidate order (sort) so the run is deterministic with respect to input order.
        # The prereg pool_hash is order-invariant (it sorts internally), but pool-AL seeding
        # (valid[:seed_size]) and the per-eval noise-seed assignment follow list order. Without the
        # sort, shuffling the candidate file would change the seed set and every noise draw (and so
        # the winner and gate outcome) under the same pre-registration hash, which is the
        # re-run-until-it-passes case pre-registration exists to prevent.
        valid = sorted(c for c in uniq if self.sim.is_valid(c))
        dropped = len(uniq) - len(valid)
        # One identity per candidate: a simulator with a `canonical()` spelling (peptides, benchmark
        # vectors, LWE configs) would otherwise see 'KLAK…', 'klak…' and ' KLAK…' as separate
        # candidates with independent noise — tying at the top, inflating the A2 multiplicity and
        # possibly reporting a winner with a stray space. The canonical key IS the candidate string
        # from here on (it is what the simulator measures); simulators without one are unaffected.
        canon = getattr(self.sim, "canonical", None)
        canon = canon if callable(canon) else None
        merged = 0
        if canon is not None:
            keys = sorted({self._canon(canon, c) for c in valid})
            merged = len(valid) - len(keys)
            valid = keys
        if not valid:
            return Discovery(primary, "", Estimate(0.0, 1.0, 0), False, 0, 0, [], None,
                             objectives=objs, caveats=["No valid candidates to evaluate."])

        beliefs = {o: self.belief_factory() for o in objs}
        for c in valid:
            for o in objs:
                beliefs[o].register(c, prior_mean=0.5, prior_std=0.5)
        # screening only makes sense with a belief that predicts UNSEEN candidates; with a
        # non-generalizing belief it would be arbitrary (and misreported), so collapse to 1.
        generalizes = getattr(beliefs[primary], "generalizes", False)
        screen = self.screen_factor if generalizes else 1
        # pool-based AL is active only for a generalizing belief with a seed smaller than the pool
        # (computed once so both the pre-registration plan and the round loop use the same value).
        pool_al = 0 < self.seed_size < len(valid) and generalizes

        # Governance: pre-register the plan (hash) before any evaluation (architecture 07/11 §A2).
        # The hash must bind every knob that materially changes acquisition, measurement, or the
        # winner — else a user can re-run with a different seed_size/fidelity/pruning until the gate
        # passes yet present the same prereg hash. All acquisition/measurement knobs
        # below are now included, and the stopping rule reflects the effective pool-AL path.
        from .governance import pool_hash, preregister, statistical_gate
        plan = {"objectives": objs, "seed_pool_hash": pool_hash(valid), "seed_pool_size": len(valid),
                # the measurement DEVICE itself: swapping AISCI_SIM=stub->rdkit (or the vina receptor)
                # changes every measurement, so it must bind the hash (i=16 extended) — the plan bound
                # every knob EXCEPT the simulator identity and early_stop.
                "simulator": self.sim.name, "domain": self.sim.domain, "early_stop": bool(early_stop),
                "replicates": self.replicates, "rounds": rounds, "batch": batch,
                "exploration": self.exploration, "surrogate": type(beliefs[primary]).__name__,
                "generator": self.generator.name, "generate_k": self.generate_k,
                "screen_factor": screen,        # EFFECTIVE value (collapsed to 1 for a non-GP belief)
                "batch_diversity": self.batch_diversity,   # raw; its no-op for a non-GP belief comes
                                                           # from similarity()==0, not a collapse
                "seed_size": self.seed_size, "pool_al": bool(pool_al),   # acquisition strategy (i=16)
                "fidelity": self.fidelity, "confirm_fidelity": self.confirm_fidelity,  # measurement (i=16)
                "confirm_top": self.confirm_top, "max_pool": self.max_pool,
                "max_fail_rounds": self.max_fail_rounds,
                "seed0": seed0,
                **({"scalarisation": "linear-kronecker-v2"} if len(objs) > 1 else {}),
                "stopping": (("pool-AL: acquire top-UCB untested until " if pool_al else "")
                             + ("scalarised " if len(objs) > 1 else "")
                             + "confident_enough(margin=0.1, max_std=0.2, z=2)"
                             + (" and no untested candidate is optimistically promising"
                                if pool_al else ""))}
        prereg = preregister(plan)
        if self.log is not None:
            self.log.record("preregister", {"hash": prereg, "plan": plan})

        # reproducibility: reset the generator's counter to seed0 (the prereg hash includes seed0),
        # so the counter-based mutation generators propose the same candidates for identical inputs
        # in any process. LLMGenerator.reset is a no-op: its proposals depend on the model.
        reset = getattr(self.generator, "reset", None)
        if callable(reset):
            reset(seed0)

        pool_set = set(valid)
        ever_tested: set = set()                      # all candidates ever screened (incl. pruned) -> n_compared
        dead: set = set()                             # candidates blacklisted after max_fail_rounds
        fail_rounds: dict[str, int] = {}              # candidate -> consecutive rounds with no primary success
        confirmed: set = set()                        # candidates with a primary eval at confirm_fidelity
        # every finite observation per objective and candidate: the gate's empirical SEM reads all
        # of them, and the primary objective's (`obs`) feeds conformal calibration
        obs_all: dict[str, dict[str, list]] = {o: {} for o in objs}
        obs = obs_all[primary]
        seed = seed0
        evaluations = 0
        failed = 0
        generated = 0                                 # DISTINCT non-seed candidates generation admitted
        ever_pooled: set = set(valid)                 # seeds + everything admitted (pruned ones can return)
        screened = 0
        rounds_run = 0
        gen_errors = 0                                # rounds whose generator.propose raised
        gen_last_error = ""
        # a generator that swallows its own failures (LLMGenerator returns [] and counts `errors`)
        # is read before and after the rounds, so its failures in THIS run are reported too
        gen_errors0 = getattr(self.generator, "errors", 0)
        # pool-based AL is active only when seed_size is set and smaller than the pool (else it's
        # the standard screen-a-pool: test everything in round 0, then refine the top-batch) and the
        # belief GENERALIZES. pool-AL "seed N, then acquire the top-UCB UNTESTED" is only coherent
        # for a belief that predicts unseen candidates from features (a GP); a non-generalizing
        # SimpleBelief returns the flat prior for untested ones, so acquisition is blind and, with
        # early_stop, can stop after the seed and MISS a better untested candidate -> a SUBOPTIMAL
        # winner. For such a belief we fall back to standard screen-a-pool (test the whole pool, then
        # refine): correct (finds the true best even outside the seed window) and no slower.
        # (`pool_al` is precomputed above the prereg plan so the plan and this loop agree.)
        for r in range(max(1, rounds)):
            w = _weights(len(objs), r)
            if r == 0:
                selected = valid[:self.seed_size] if pool_al else valid
            elif pool_al:
                # acquire the top-UCB UNTESTED candidates (the belief predicts unseen ones) rather
                # than re-testing — the sample-efficient path for an expensive oracle. Exclude DEAD
                # candidates (all evals failed) so a deterministically-failing one isn't re-acquired
                # every round.
                untested = [c for c in valid if beliefs[primary].count(c) == 0 and c not in dead]
                selected = self._select_batch(beliefs, objs, w, untested, batch) if untested else []
            else:
                selected = self._select_batch(beliefs, objs, w, [c for c in valid if c not in dead], batch)
            if not selected:
                break                                     # pool exhausted (pool-AL) -> stop
            rounds_run += 1
            # multi-fidelity: screen at the cheap fidelity; confirm the round's acquisition leaders at
            # the costly one. Not in round 0: `selected` is then the whole (sorted) pool or the seed
            # window, so its head is alphabetical, not a leader.
            confirm = (set(selected[:self.confirm_top])
                       if (self.confirm_fidelity and self.confirm_top and r > 0) else set())
            before = {c: beliefs[primary].count(c) for c in selected}   # failure accounting below
            exps: list[Experiment] = []
            for c in selected:
                fid = self.confirm_fidelity if c in confirm else self.fidelity
                for o in objs:
                    for _ in range(self.replicates):
                        seed += 1
                        exps.append(Experiment(domain=self.sim.domain, simulator_id=self.sim.name,
                                               params={"candidate": c, "objective": o, "fidelity": fid}, seed=seed))
            for res in scheduler.run(exps):
                # a NaN/inf-but-ok eval (res.ok=True, non-finite value) produced no usable signal —
                # the belief rejects it (isfinite guard) and it must not reach obs/conformal. Treat it
                # exactly like an errored eval: count it as `failed` (so the failed-evaluations
                # caveat surfaces it), not as a successful `evaluation`/comparison, keeping
                # belief/obs/n_compared consistent and the dropped eval visible.
                if res.ok and math.isfinite(res.output["objective"]):
                    c = res.experiment.params["candidate"]
                    o = res.experiment.params["objective"]
                    val = res.output["objective"]
                    beliefs[o].update(c, val)
                    evaluations += 1
                    ever_tested.add(c)
                    obs_all[o].setdefault(c, []).append(val)
                    if o == primary and c in confirm:
                        confirmed.add(c)
                else:
                    failed += 1
            # a selected candidate that gained no successful primary eval this round = all its primary
            # evals failed this round, whether or not it succeeded in an earlier one. Count its
            # CONSECUTIVE total-failure rounds (a success resets the count); blacklist only after
            # max_fail_rounds, so a transiently-failing candidate gets a fresh-seed retry, while one
            # that succeeded once and then always fails is not re-selected forever.
            for c in selected:
                if beliefs[primary].count(c) == before[c]:
                    fail_rounds[c] = fail_rounds.get(c, 0) + 1
                    if fail_rounds[c] >= self.max_fail_rounds:
                        dead.add(c)
                else:
                    fail_rounds[c] = 0
            if early_stop and self._confident(beliefs, objs, valid, obs_all):
                # pool-AL: don't stop while an UNTESTED candidate is still optimistically promising
                # (its UCB on the primary objective exceeds the best tested mean) — otherwise a
                # small seed declares "confident" and stops before exploring the pool's real optima.
                # (pool_al already implies the belief generalizes, so this UCB-on-untested is
                # meaningful; see the pool_al guard above.) When the loop keeps going it
                # falls through to generation and pruning like any other round.
                stop = True
                if pool_al:
                    bp = beliefs[primary]
                    best_mean = max((bp.predict_mean(c) for c in valid if bp.count(c) > 0), default=0.0)
                    untested = [c for c in valid if bp.count(c) == 0 and c not in dead]
                    promising = any((lambda e: e.mean + self.exploration * e.std > best_mean)(bp.predict(c))
                                    for c in untested)
                    stop = not promising                  # keep acquiring while one is promising
                if stop:
                    break
            # generation seeds from MEASURED, live leaders only (an untested prior or a dead candidate
            # is not a lead); with none, skip generation this round
            live = [c for c in valid if c not in dead and beliefs[primary].count(c) > 0]
            if r < rounds - 1 and live:
                leaders = sorted(live, key=lambda c: self._smean(beliefs, objs, w, c), reverse=True)[:5]
                # over-generate a wide net, then surrogate-screen to the acquisition-top
                propose_k = self.generate_k * screen
                try:
                    proposals = list(self.generator.propose(leaders, propose_k))
                except Exception as e:  # noqa: BLE001 - a broken generator must not abort the run
                    gen_errors += 1
                    gen_last_error = f"{type(e).__name__}: {e}"
                    proposals = []
                if canon is not None:                     # a proposal is the spelling it measures as
                    proposals = [self._canon(canon, c) for c in proposals]
                fresh = [c for c in dict.fromkeys(proposals)
                         if c not in pool_set and self.sim.is_synthesizable(c)]
                if screen > 1 and len(fresh) > self.generate_k:
                    # cheap GP predictions (no oracle calls) rank the wide net; the expensive
                    # oracle only ever sees the surrogate's top picks. predict() works on
                    # unregistered candidates (GP generalizes from features; an independent
                    # belief returns a flat prior -> screening is a harmless no-op for it).
                    ucbf = self._ucb_map(beliefs, objs, w, fresh)     # batched
                    admitted = sorted(fresh, key=lambda c: ucbf[c], reverse=True)[:self.generate_k]
                    screened += len(fresh) - len(admitted)
                else:
                    admitted = fresh
                for c in admitted:
                    for o in objs:
                        beliefs[o].register(c, prior_mean=0.5, prior_std=0.5)
                    valid.append(c)
                    pool_set.add(c)
                    if c not in ever_pooled:              # a pruned candidate proposed again is not new
                        ever_pooled.add(c)
                        generated += 1
                if len(valid) > self.max_pool:
                    we = [1.0 / len(objs)] * len(objs)
                    valid = sorted(valid, key=lambda c: self._smean(beliefs, objs, we, c),
                                   reverse=True)[:self.max_pool]
                    pool_set = set(valid)

        # a candidate is ranked only once every objective was measured — otherwise its unmeasured
        # objective would enter the ranking, Pareto front and gate as the 0.5 prior (count(): no GP solve)
        tested = [c for c in valid if all(beliefs[o].count(c) > 0 for o in objs)]
        if not tested:
            # Every evaluation failed (e.g. a misconfigured vina receptor/center), or no candidate was
            # measured on every objective: there is no basis to name a winner. Return best="" (the
            # all-invalid contract) instead of fabricating one from the flat prior.
            cav = ["In-silico estimate only — NOT experimental validation."]
            if failed:
                cav.append(f"{failed} evaluation(s) failed (simulator errors or non-finite outputs).")
            if dropped:
                cav.append(f"{dropped} invalid candidate(s) dropped by the validity gate.")
            if merged:
                cav.append(f"{merged} candidate(s) were spelling variants of another candidate and "
                           "were merged.")
            if evaluations == 0:
                cav.append("All evaluations failed — no candidate was measured; cannot name a winner. "
                           "Check the simulator config (e.g. AISCI_VINA_RECEPTOR / AISCI_VINA_CENTER).")
            else:
                cav.append(f"No candidate was measured on every objective ({', '.join(objs)}); cannot "
                           "name a winner. Check the simulator for the objective(s) that never returned.")
            disc = Discovery(primary, "", Estimate(0.5, 0.5, 0), False, rounds_run, evaluations, [], None,
                             objectives=objs, preregistration=prereg, caveats=cav)
            if self.log is not None:
                self.log.record("discover", {"objectives": objs, "best": "", "evaluations": evaluations,
                                             "failed": failed, "pool": len(valid), "all_failed": True,
                                             "preregistration": prereg})
            return disc
        # every tested candidate was measured, so it is in ever_tested (the A2 multiplicity)
        assert tested and ever_tested
        we = [1.0 / len(objs)] * len(objs)            # equal weights for the final ranking/representative
        ranked = sorted(tested, key=lambda c: self._smean(beliefs, objs, we, c), reverse=True)
        best = ranked[0]
        # multi-fidelity: the A2 gate compares the winner vs the runner-up, but the per-round
        # confirm set only covered each round's acquisition top, so either gate candidate may have
        # been screened only at the cheap (noisier/biased) fidelity. Confirm whichever of the top 2
        # is unconfirmed at confirm_fidelity, re-rank, and repeat (at most 3 batches) so the gate
        # compares candidates that both have expensive-fidelity data. NB: the
        # belief still POOLS fidelities (a multi-fidelity GP is the rigorous fix) — caveated below.
        if self.confirm_fidelity and len(ranked) > 1:
            for _ in range(3):
                todo = [c for c in ranked[:2] if c not in confirmed]
                if not todo:
                    break
                # one scheduler batch per pass so the most expensive oracle calls run concurrently
                # under max_concurrent (i=18)
                confirm_exps: list[Experiment] = []
                for c in todo:
                    for o in objs:
                        for _ in range(self.replicates):
                            seed += 1
                            confirm_exps.append(Experiment(
                                domain=self.sim.domain, simulator_id=self.sim.name,
                                params={"candidate": c, "objective": o, "fidelity": self.confirm_fidelity},
                                seed=seed))
                for res in scheduler.run(confirm_exps):
                    if res.ok and math.isfinite(res.output["objective"]):
                        c2 = res.experiment.params["candidate"]
                        o2 = res.experiment.params["objective"]
                        val = res.output["objective"]
                        beliefs[o2].update(c2, val)
                        evaluations += 1
                        obs_all[o2].setdefault(c2, []).append(val)     # reaches the gate and conformal
                        if o2 == primary:
                            confirmed.add(c2)
                    else:
                        failed += 1                                    # errored or non-finite
                ranked = sorted(tested, key=lambda c: self._smean(beliefs, objs, we, c), reverse=True)
                best = ranked[0]
        board = []
        for c in ranked[:10]:                                      # one predict per entry (GP: O(m^2) each)
            e = beliefs[primary].predict(c)
            board.append((c, round(e.mean, 4), round(e.std, 4)))
        pareto = []
        if len(objs) > 1:
            # compute the front on the same rounded means we report (self-consistent non-domination);
            # one predict per (candidate, objective) — mean and std read from the same Estimate
            rest = {c: {o: beliefs[o].predict(c) for o in objs} for c in tested}
            rmean = {c: {o: round(rest[c][o].mean, 4) for o in objs} for c in tested}
            vecs = {c: tuple(rmean[c][o] for o in objs) for c in tested}
            for c in _pareto(tested, vecs):
                pareto.append((c, rmean[c], {o: round(rest[c][o].std, 4) for o in objs}))
            pareto.sort(key=lambda t: -self._smean(beliefs, objs, we, t[0]))

        # Governance: gate the same scalarized quantity used to pick `best` (so the
        # verdict describes the reported winner, not a different one), and count all
        # candidates ever screened (incl. pruned) so the Bonferroni correction isn't
        # under-counted at scale (`ranked[0]` == best).
        gate = statistical_gate(
            self._scal_est(beliefs, objs, obs_all, ranked[0]),
            self._scal_est(beliefs, objs, obs_all, ranked[1]) if len(ranked) > 1 else None,
            n_compared=len(ever_tested))

        # CONFORMAL CALIBRATION (Phase 1.4) — a measurement-repeatability band for `best`: the
        # split-conformal quantile of held-out replicate residuals |y_last - mean(y_rest)| of the
        # OTHER (non-leader) candidates, centred on the winner's reported estimate. It is a
        # model-free error scale for one more measurement of a NON-selected candidate; `best` is the
        # selected argmax (and, when fidelity settings are used, fidelities are pooled), so it is
        # not a coverage guarantee for the winner's true value. When the band is clipped to the
        # objective's value_range it no longer spans ±half_width (the caveat says so). (The old
        # band took a train-fold predictor's width and, on SimpleBelief, measured the pool's
        # distance from the 0.5 prior rather than the winner.)
        from .conformal import calibrate_belief, calibrate_replicates
        alpha = 0.1
        leaders = ranked[:2]
        cal = calibrate_replicates(obs, alpha=alpha, exclude=leaders)
        band_clipped = False                          # the displayed band was cut to value_range
        if math.isfinite(cal.quantile):
            e = beliefs[primary].predict(best)
            half = cal.half_width()
            point = e.mean
            lo, hi = point - half, point + half
            # Clamp the DISPLAYED band and the point to the objective's physical support (a [0,1]
            # score is never reported as [0.09, 1.72]); clipping both endpoints keeps lo <= point <= hi.
            vr = getattr(self.sim, "value_range", None)
            rng = vr(primary) if callable(vr) else None
            if rng is not None:
                band_clipped = lo < rng[0] or hi > rng[1]
                lo = min(max(rng[0], lo), rng[1])
                hi = min(max(rng[0], hi), rng[1])
                point = min(max(rng[0], point), rng[1])
            calibrated: dict = {"best": best, "point": round(point, 4),
                                "interval": [round(lo, 4), round(hi, 4)], "half_width": round(half, 4),
                                "value_range": list(rng) if rng is not None else None,
                                **cal.to_dict()}
        else:
            need = math.ceil(1 / alpha) - 1
            calibrated = {"abstained": True,
                          "reason": f"{cal.n_calib} non-leader candidate(s) with >=2 replicates; "
                                    f"need >= {need}",
                          "need": need, **cal.to_dict()}
        if generalizes:
            # diagnostic only: the generalizing surrogate's held-out split-conformal fit (both leaders
            # held out of training). It gives no interval for the winner (see conformal.py).
            cc = calibrate_belief(self.belief_factory, obs, alpha=alpha, query=leaders)
            if cc is not None and math.isfinite(cc[0].quantile):
                calibrated["surrogate_heldout"] = cc[0].to_dict()

        confident = self._confident(beliefs, objs, valid, obs_all)
        # Report the multiplicity the A2 gate corrects for (candidates the oracle tested), not the
        # pool size: in pool-AL and early-stopped runs these differ widely.
        n_cmp = len(ever_tested)
        caveats = [
            "In-silico estimate only — NOT experimental validation.",
            f"{n_cmp} candidate(s) oracle-tested over the run (the multiplicity the statistical gate "
            f"corrects for); {len(valid)} remain in the live pool. Treat the margin as a screen, not "
            "proof — parallel search inflates false-discovery risk.",
        ]
        if len(tested) > 1:
            # The winner is argmax over the tested pool, so the point estimate + the
            # leaderboard 'mean ± std' carry an upward selection (winner's-curse) bias the raw std
            # does not capture. The A2 gate's corrected p-value is the selection-adjusted signal.
            caveats.append("Winner is the argmax over the tested pool: the point estimate and "
                           "leaderboard 'mean ± std' are within-candidate measurement noise, NOT "
                           "selection-adjusted — the corrected gate p-value is the selection-aware signal.")
        if self.seed_size > 0 and not pool_al:
            # seed_size only enables pool-based AL for a generalizing surrogate with a
            # seed smaller than the pool; otherwise the whole pool is screened and no oracle calls
            # are saved. Say so instead of silently ignoring the knob the user set to save cost.
            reason = ("the independent surrogate cannot acquire untested candidates — set "
                      "AISCI_SURROGATE=gp for pool-based AL" if not generalizes
                      else f"seed_size ≥ the {len(valid)}-candidate pool")
            caveats.append(f"seed_size={self.seed_size} did NOT enable pool-based AL ({reason}); the "
                           "whole pool was screened, so no oracle calls were saved.")
        if not generalizes:
            # the sibling knobs: screening collapses to 1 and diversity's similarity() is 0 for a
            # non-generalizing surrogate, so neither changed what ran — say so
            if self.screen_factor > 1:
                caveats.append(f"screen_factor={self.screen_factor} was ignored: surrogate screening "
                               "needs a generalizing surrogate (AISCI_SURROGATE=gp|ensemble).")
            if self.batch_diversity > 0:
                caveats.append(f"batch_diversity={self.batch_diversity:g} was ignored: diverse batches "
                               "need a generalizing surrogate's similarity (AISCI_SURROGATE=gp|ensemble).")
        try:
            if not self.sim.is_synthesizable(best):
                # Generated candidates are synth-filtered before entering the pool, but a
                # SEED candidate is not — so an un-makeable seed can be reported as the winner with no
                # flag. Re-gate the reported winner and caveat if it fails.
                caveats.append(f"Winner '{best}' FAILS the synthesizability gate (seed candidates are "
                               "not synth-filtered); needs manual synthesis review before it is a lead.")
        except Exception:   # noqa: BLE001 - a chemistry-dep hiccup must not crash reporting the winner
            pass
        if len(objs) > 1:
            caveats.append(f"Multi-objective ({', '.join(objs)}): the Pareto front lists the non-dominated "
                           "trade-offs; 'best' is the equal-weight representative.")
        if (self.fidelity or self.confirm_fidelity) and not getattr(self.sim, "supports_fidelity", True):
            # the oracle accepts `fidelity` but ignores it (e.g. vina): no evaluation differed
            caveats.append(f"fidelity settings were ignored: the {self.sim.name} oracle has a single "
                           "fidelity.")
        elif self.confirm_fidelity and not self._sim_takes_fidelity:
            caveats.append(f"Multi-fidelity requested but simulator {self.sim.name} has no fidelity "
                           "parameter; every evaluation ran at its default fidelity.")
        elif self.confirm_fidelity and len(ranked) >= 2:
            if set(ranked[:2]) <= confirmed:
                caveats.append(f"Multi-fidelity: the top-2 gate candidates were confirmed at "
                               f"'{self.confirm_fidelity}' fidelity; the belief still pools fidelities "
                               "(a multi-fidelity surrogate is the rigorous fix).")
            else:
                missing = ", ".join(f"'{c}'" for c in ranked[:2] if c not in confirmed)
                caveats.append(f"⚠ Multi-fidelity: gate candidate(s) {missing} have no successful "
                               f"'{self.confirm_fidelity}'-fidelity evaluation, so the gate compares "
                               "mixed fidelities.")
        if dropped:
            caveats.append(f"{dropped} invalid candidate(s) dropped by the validity gate.")
        if merged:
            caveats.append(f"{merged} candidate(s) were spelling variants of another candidate and "
                           "were merged.")
        if failed:
            caveats.append(f"{failed} evaluation(s) failed (simulator errors or non-finite outputs) "
                           "and were skipped — affected candidates may be under-tested.")
        swallowed = getattr(self.generator, "errors", 0) - gen_errors0
        swallowed = swallowed if isinstance(swallowed, int) and swallowed > 0 else 0
        if gen_errors or swallowed:
            last = gen_last_error or str(getattr(self.generator, "last_error", "") or "unknown error")
            caveats.append(f"Generator {self.generator.name} failed on {gen_errors + swallowed} call(s) "
                           f"(last: {last}); those rounds admitted no proposals.")
        if best in dead:
            caveats.append(f"⚠ Winner '{best}' failed every {primary} evaluation in its last {fail_rounds.get(best, 0)} "
                           f"round(s) and was excluded from further testing; its estimate rests on "
                           f"{beliefs[primary].count(best)} earlier evaluation(s).")
        if generated:
            screen_note = (f" ({screened} more were over-generated and surrogate-screened OUT before any "
                           "evaluation)" if screened else "")
            caveats.append(f"{generated} candidate(s) proposed by guided search ({self.generator.name}){screen_note}; "
                           "the best may be a generated molecule needing extra validity/synthesis review.")
        if not gate.get("pass"):
            if gate.get("reason"):
                caveats.append(f"⚠ statistical gate NOT passed ({gate['reason']}): the lead over the "
                               "runner-up was not tested for significance, so it is not a discovery. "
                               "Add replicates / an independent test before claiming one.")
            else:
                caveats.append("⚠ statistical gate NOT passed: the lead over the runner-up is not "
                               "significant after multiple-comparison correction — likely a screening "
                               "artifact. Confirm with more replicates / an independent test before "
                               "claiming a discovery.")
        if not calibrated.get("abstained"):
            lo_i, hi_i = calibrated["interval"]
            rng = calibrated.get("value_range")
            # When the band spans most of the objective's plausible range it doesn't bound
            # a single measurement usefully — say so instead of printing a wide interval as if precise.
            span_note = ""
            if rng is not None and (rng[1] - rng[0]) > 0 and (hi_i - lo_i) > 0.5 * (rng[1] - rng[0]):
                span_note = (" NOTE: this band spans most of the objective's range — one measurement "
                             "barely constrains the value at this noise level.")
            # fidelities are pooled only when a fidelity setting made evaluations differ
            pooled = " and fidelities are pooled" if (self.fidelity or self.confirm_fidelity) else ""
            # a band cut to the objective's range no longer holds ±half_width around the estimate,
            # and a single measurement can land outside that range
            clip_note = (f" The band is clipped to the objective's range {list(rng)}, so a repeat "
                         "measurement can fall outside it." if band_clipped and rng is not None else "")
            caveats.append(
                f"Measurement repeatability: a repeat measurement of '{best}' is expected within "
                f"±{calibrated['half_width']} of its estimate {calibrated['point']} (band "
                f"{calibrated['interval']}; split-conformal over held-out replicates of "
                f"{calibrated['n_calib']} other candidates; "
                f"{int(round(calibrated['coverage'] * 100))}% marginal coverage for a non-selected "
                f"candidate with exchangeable noise). 'best' is selected{pooled}, so this is an "
                "error scale, not a coverage guarantee for its true value."
                + clip_note + span_note)
        else:
            advice = ("test more distinct candidates"
                      + (" and use replicates >= 2 (each calibration candidate needs 2 measurements)"
                         if self.replicates == 1 else " (more replicates per candidate do not count)"))
            caveats.append(
                f"Calibrated uncertainty: ABSTAINED — {calibrated['n_calib']} non-leader candidate(s) "
                f"with >= 2 replicates, need at least {calibrated['need']} for a "
                f"{int(round(calibrated['coverage'] * 100))}% distribution-free band; {advice}.")
        disc = Discovery(
            objective=primary, best=best, estimate=beliefs[primary].predict(best),
            confident=confident, rounds=rounds_run, evaluations=evaluations,
            leaderboard=board,
            # not a dead one, and only a candidate still in the live pool — the belief keeps every
            # key it was ever asked about, including ones pruned to `max_pool`.
            next_experiment=beliefs[primary].most_informative_next(pool=valid, exclude=dead),
            best_means={o: round(beliefs[o].predict_mean(best), 4) for o in objs},
            generated=generated, screened=screened, pool_size=len(valid), objectives=objs, pareto=pareto,
            preregistration=prereg, stat_gate=gate, calibrated=calibrated, caveats=caveats,
        )
        if self.log is not None:
            self.log.record("discover", {
                "objectives": objs, "best": best, "primary_mean": round(disc.estimate.mean, 4),
                "primary_std": round(disc.estimate.std, 4), "confident": confident, "rounds": rounds_run,
                "evaluations": evaluations, "failed": failed, "pool": len(valid),
                "generated": generated, "screened": screened, "dropped": dropped, "merged": merged,
                "pareto": len(pareto), "surrogate": type(beliefs[primary]).__name__,
                "generator": self.generator.name, "simulator": self.sim.name,
                "fidelity": self.fidelity, "confirm_fidelity": self.confirm_fidelity,
                "preregistration": prereg, "stat_gate_pass": gate.get("pass"),
                "stat_gate_p": gate.get("p_bonferroni"),
                "calibrated_interval": calibrated.get("interval"),
                "calibrated_abstained": bool(calibrated.get("abstained")),
                "calibrated_method": calibrated.get("method"),
                **({} if calibrated.get("abstained") else {"calibrated_coverage": calibrated.get("coverage")}),
                # GPBelief only (None otherwise): the observation-noise std its last fit used (the
                # replicate estimate or the prior) and the diagonal escalation it needed
                "fit_noise": getattr(beliefs[primary], "fit_noise", None),
                "fit_jitter_scale": getattr(beliefs[primary], "fit_jitter_scale", None),
            })
        return disc
