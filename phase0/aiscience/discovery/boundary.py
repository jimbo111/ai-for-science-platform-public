"""Level-set active learning: MAP the crack/safe boundary, not maximize a score.

`DiscoveryLoop` hunts the single best candidate (UCB acquisition). Mapping the frontier
between "AI cracks it" and "safe" is a DIFFERENT objective — level-set estimation: spend
evaluations where the crack PROBABILITY is most uncertain and nearest the threshold (the
0.5 contour), not where it is highest. This module implements **straddle** acquisition
(Bryan et al. 2005) over per-config Beta posteriors, then extracts the (dimension n ->
critical Hamming weight h) frontier for LWE.

Each evaluation is a Bernoulli trial: `sim.evaluate(...) >= crack_at` (default 0.5) counts as
a crack; a non-finite score or a raising backend is recorded as a failed evaluation, never as a
non-crack. The
randomness comes from the instance seed, so NEAR the boundary a config genuinely cracks
on some seeds and not others — a real probability to estimate; far from it, every trial
agrees. Use with a REAL attack backend (`lwe_instance.baseline_attack_backend`); the
placeholder proxy in `lwe.py` has no meaningful boundary.

HONESTY (architecture/11 A1/A2): the result is an EMPIRICAL frontier under the eval budget
and this specific attack — never a security proof. A crack is verified; a non-crack is only
"not cracked at this budget". Report the boundary as a measured capability edge.
"""
from __future__ import annotations

import math
import numbers
from dataclasses import dataclass, field

from .conformal import fit_split_conformal
from .governance import benjamini_hochberg
from .lwe import _DEFAULTS as _LWE_DEFAULTS
from .lwe import parse_config
from .simulator import _accepts_fidelity


def binom_p_value_ge(x: int, k: int, theta: float) -> float:
    """One-sided p-value for H0: p_crack <= theta  vs  H1: p_crack > theta.
    = P(X >= x) for X ~ Binomial(k, theta). Small => the config cracks significantly more
    often than the threshold would predict, i.e. it is (evidence for) crackable.

    Summed in log space (lgamma terms, log-sum-exp), so no scipy dependency and no overflow:
    straddle can put hundreds of trials on one config, and the old float sum over math.comb
    raised OverflowError from k = 1030. Agrees with the exact sum to ~1e-12."""
    k = int(k)
    if k <= 0:
        return 1.0
    x = max(0, min(int(x), k))
    if x <= 0:
        return 1.0                                    # P(X >= 0) = 1 exactly
    if theta <= 0.0:
        return 0.0                                    # X = 0 surely, and x >= 1
    if theta >= 1.0:
        return 1.0                                    # X = k surely, and x <= k
    lt, l1t = math.log(theta), math.log1p(-theta)
    logs = [math.lgamma(k + 1) - math.lgamma(j + 1) - math.lgamma(k - j + 1) + j * lt + (k - j) * l1t
            for j in range(x, k + 1)]
    top = max(logs)
    p = math.exp(top) * sum(math.exp(v - top) for v in logs)
    return min(1.0, max(0.0, p))


_DEPENDENCE = ("independent", "arbitrary")


def _check_dependence(dependence: str) -> None:
    if dependence not in _DEPENDENCE:
        raise ValueError(f"dependence must be one of {_DEPENDENCE}, got {dependence!r}")


@dataclass
class ConfigStat:
    """Per-config Bernoulli tally + Beta(1+cracks, 1+fails) posterior summary."""
    candidate: str
    trials: int = 0
    cracks: int = 0
    pvalue: float | None = None       # H0: p_crack <= threshold (set by the FDR pass)
    significant: bool = False         # FDR-controlled verdict: declared crackable
    cp_lo: float | None = None        # conformal band on the difficulty proxy vs measured rate
    cp_hi: float | None = None
    errors: int = 0                   # evaluations that failed (backend raised / non-finite score)
    confirm_trials: int = 0           # trials in this config's one fixed-size confirmation block
    confirm_cracks: int = 0           # cracks in that block (map() computes the p-value from these only)
    confirmed: bool = False           # a confirmation block was started (it is never run twice)
    gp_mean: float | None = None      # GP-surrogate predicted crack rate (surrogate="gp")
    gp_std: float | None = None

    def mean_std(self) -> tuple[float, float]:
        """(mean, std) of the Beta(a, b) posterior, from one read of the tallies. The mapper's
        bookkeeping needs both for every config on every round, so it reads them together."""
        a, b = 1.0 + self.cracks, 1.0 + (self.trials - self.cracks)   # Beta prior = uniform
        return a / (a + b), math.sqrt(a * b / ((a + b) ** 2 * (a + b + 1.0)))

    @property
    def mean(self) -> float:
        a, b = 1.0 + self.cracks, 1.0 + (self.trials - self.cracks)   # (mean_std() without the sqrt)
        return a / (a + b)

    @property
    def std(self) -> float:
        return self.mean_std()[1]

    def interval(self, z: float = 1.96) -> tuple[float, float]:
        """Approximate credible interval (mean +/- z*std, clipped to [0,1])."""
        m, s = self.mean_std()
        return (max(0.0, m - z * s), min(1.0, m + z * s))


def _check_fdr_args(q, dependence: str) -> None:
    """Raise ValueError unless the FDR step will accept (q, dependence): the dependence check
    here, then benjamini_hochberg's own validation of q (a real number in (0, 1), not a bool,
    NaN, str, Decimal or array), run on an empty family so nothing is computed."""
    _check_dependence(dependence)
    benjamini_hochberg([], q=q, dependence=dependence)


def apply_fdr(stats, threshold: float, *, q: float = 0.1, dependence: str = "independent",
              confirmation_only: bool = False) -> dict:
    """False-discovery control over the 'crackable' positives (architecture/11 A2).

    Each config is a hypothesis H0: p_crack <= threshold; declaring it crackable is a positive.
    Benjamini-Hochberg over the per-config p-values holds the expected false-discovery rate among
    the declared-crackable configs at <= q, so sweeping many settings cannot manufacture a spurious
    'crackable' just by multiplicity. Mutates each ConfigStat (sets pvalue, significant) and returns
    an audit dict. `dependence` must be 'independent' (BH) or 'arbitrary' (Benjamini-Yekutieli).

    Each p-value comes from the config's confirmation block (confirm_trials / confirm_cracks) when it
    has one, else from all its trials (hand-built tallies). With confirmation_only=True (what map()
    uses) a config without a confirmation block gets p = 1: the adaptive exploration trials chose
    which configs to confirm, so a p-value over them would be sample-until-significant. Every config
    still counts in the BH multiplicity m.

    The audit's `p_threshold` is the largest p-value declared significant (unrounded), or None
    when nothing is significant."""
    _check_fdr_args(q, dependence)

    def _p(st):
        if st.confirm_trials > 0:
            return binom_p_value_ge(st.confirm_cracks, st.confirm_trials, threshold)
        return 1.0 if confirmation_only else binom_p_value_ge(st.cracks, st.trials, threshold)

    pvals = [_p(st) for st in stats]
    rejected = benjamini_hochberg(pvals, q=q, dependence=dependence)
    for st, pv, rej in zip(stats, pvals, rejected):
        st.pvalue, st.significant = pv, bool(rej)
    passing = [pv for pv, r in zip(pvals, rejected) if r]
    return {
        "q": float(q), "dependence": dependence, "theta": threshold,
        "n_tested": len(stats), "n_significant": sum(rejected),
        "p_threshold": max(passing) if passing else None,
        "method": ("Benjamini-Yekutieli" if dependence == "arbitrary" else "Benjamini-Hochberg"),
        "pvalue_source": ("confirmation block only" if confirmation_only
                          else "confirmation block, else all trials"),
        "n_confirmed": sum(1 for st in stats if st.confirm_trials > 0),
    }


def conformalize_boundary(bmap, predict, *, alpha: float = 0.1, min_trials: int = 3) -> dict:
    """Distribution-free calibration of the cheap difficulty proxy against measured crack rates.

    The proxy `predict(candidate) -> p̂` (e.g. the estimator/placeholder `true_value`) is an a-priori
    function, not fit on the measured outcomes. Split-conformal over the scores |measured_rate - p̂|
    gives a band p̂ ± q̂ (architecture/20). Sets each ConfigStat's (cp_lo, cp_hi) and returns the
    calibrator audit dict. With too few calibration points, q̂ = +inf -> [0,1] (abstaining) bands.

    The nominal 1-alpha coverage is NOT guaranteed here: only configs with >= min_trials trials are
    calibration points, and under straddle those are the configs the mapper chose to retest (an
    adaptively selected, non-exchangeable set); and each score uses the noisy measured rate
    cracks/trials, not the true rate. In simulation the finite bands covered the true crack rate in
    0.49 / 0.63 / 0.83 of configs at budgets 120 / 130 / 150, and in all of them at budget 400."""
    calib = [(st.candidate, st.cracks / st.trials) for st in bmap.stats if st.trials >= min_trials]
    cal = fit_split_conformal(lambda c: (predict(c), 1.0), calib, alpha=alpha, normalized=False)
    for st in bmap.stats:
        lo, hi = cal.interval(predict(st.candidate))
        st.cp_lo, st.cp_hi = max(0.0, lo), min(1.0, hi)
    hw = cal.half_width()
    return {**cal.to_dict(), "alpha": alpha, "min_trials": min_trials, "n_calib": cal.n_calib,
            "half_width": (None if math.isinf(hw) else round(hw, 4))}


@dataclass
class BoundaryMap:
    threshold: float
    evaluations: int
    stats: list[ConfigStat]
    # (n, h_crit, h_last_crack, h_first_safe) for rows with status bracketed / all-crack / all-safe;
    # two tuples can share n when the pool mixes other parameters (see frontier_rows[i]["group"]).
    frontier: list[tuple] = field(default_factory=list)
    frontier_rows: list[dict] = field(default_factory=list)  # one per config group, every status
    fdr: dict = field(default_factory=dict)               # false-discovery-controlled crackable verdict
    conformal: dict = field(default_factory=dict)         # split-conformal calibration of the proxy
    gp: object = None                                     # fitted BoundaryGP (surrogate="gp") or None
    failed: int = 0                                       # evaluations that failed (counted in evaluations)
    stopped_early: bool = False                           # map() stopped before spending its budget
    settled_safe: list[str] = field(default_factory=list)  # tested, whole z-band below the threshold
    settled_at_threshold: list[str] = field(default_factory=list)  # settled by a narrow band that
    #                                                       still contains the threshold: undetermined
    confirm_block: int = 0                                # trials in each confirmation block (map())
    first_error: str | None = None                        # repr of the first failed evaluation's error

    def crackable(self) -> list[str]:
        """Configs we can assert are crackable at the controlled false-discovery rate."""
        return [st.candidate for st in self.stats if st.significant]

    def predict(self, n: float, h: float) -> tuple | None:
        """GP-surrogate (crack rate, std) for ANY config, tested or not; None if no GP was fit."""
        return None if self.gp is None else self.gp.predict(n, h)

    def summary(self) -> str:
        if self.evaluations == 0:
            return f"boundary map @ threshold={self.threshold:.2f}  (no trials run)"
        lines = [f"boundary map @ threshold={self.threshold:.2f}  ({self.evaluations} evaluations)",
                 "  config".ljust(30) + "trials  p_crack   95% band    p_H0   crackable?"]
        for st in sorted(self.stats, key=lambda s: (-s.mean, -s.trials)):
            lo, hi = st.interval()
            pv = "  -  " if st.pvalue is None else f"{st.pvalue:5.3f}"
            sig = "YES" if st.significant else " · "
            lines.append(f"  {st.candidate:<28}{st.trials:>5}   {st.mean:5.2f}   "
                         f"[{lo:4.2f},{hi:4.2f}]  {pv}    {sig}")
        if self.fdr:
            f = self.fdr
            lines.append(f"  FDR ({f['method']}, q={f['q']}): {f['n_significant']}/{f['n_tested']} "
                         f"configs significantly crackable (p_crack > {f['theta']:.2f}) at "
                         f"false-discovery rate <= {f['q']}; not significant means unsupported, "
                         f"not safe")
            if self.confirm_block:
                lines.append(f"  p-values come only from each config's single confirmation block of "
                             f"{self.confirm_block} fresh trials (size fixed in advance, never "
                             f"extended); {f.get('n_confirmed', 0)} config(s) confirmed, the rest p=1")
            undetermined = [st for st in self.stats
                            if st.trials > 0 and st.mean > self.threshold and not st.significant]
            if undetermined:
                block = self.confirm_block or _trials_to_assert(
                    f['q'], f['n_tested'], self.threshold, f.get('dependence', 'independent'))
                lines.append(f"  {len(undetermined)} config(s) undetermined: mean above the threshold "
                             f"but not confirmed (not enough budget for a confirmation block of {block} "
                             f"trials, or the block did not clear the FDR level, e.g. a rate at the "
                             f"threshold)")
            if self.settled_at_threshold:
                lines.append(f"  {len(self.settled_at_threshold)} config(s) at the threshold: band "
                             f"narrower than settle_eps but still containing it; undetermined")
            lines.append(f"  {len(self.settled_safe)} config(s) with crack rate measured below the "
                         f"threshold at this budget (whole band below it), not proven safe")
        if self.conformal:
            c = self.conformal
            hw = "abstain (∞)" if c.get("half_width") is None else f"±{c['half_width']}"
            lines.append(f"  Conformal (split, coverage {c.get('coverage', 1 - c.get('alpha', 0.1)):.0%}, "
                         f"n_calib={c.get('n_calib', 0)}): difficulty proxy calibrated to {hw} of the "
                         f"measured crack rate")
        if self.stopped_early:
            lines.append(f"  stopped early after {self.evaluations} evaluations: nothing left worth "
                         f"retesting (every config settled, confirmed, or failing)")
        if self.failed:
            lines.append(f"  {self.failed} of {self.evaluations} evaluations FAILED (backend raised or "
                         f"returned a non-finite score); they count toward the budget, not as trials"
                         + (f"; first error: {self.first_error}" if self.first_error else ""))
        if self.frontier_rows:
            lines.append("  frontier (per config group: n -> critical h, bracketed by last-crack / first-safe):")
            for row in self.frontier_rows:
                lines.append(f"    {_group_label(row['group']):<26}{_row_text(row)}")
        return "\n".join(lines)


def _bh_factor(m: int, dependence: str) -> float:
    """The Benjamini-Yekutieli factor sum_{k<=m} 1/k under arbitrary dependence, else 1 (BH)."""
    return sum(1.0 / k for k in range(1, m + 1)) if dependence == "arbitrary" else 1.0


def _trials_to_assert(q: float, m: int, theta: float, dependence: str = "independent") -> int:
    """Trials an all-crack config needs so its p-value theta**k clears the strictest BH level
    q / (m * c): ceil(log(q / (m c)) / log(theta))."""
    level = q / (max(1, m) * _bh_factor(max(1, m), dependence))
    return max(1, math.ceil(math.log(level) / math.log(theta)))


def _group_label(group: tuple) -> str:
    """'n=32' plus every non-h parameter that differs from the LWE default (e.g. 'n=32,beta=60')."""
    d = dict(group)
    parts = [f"n={d['n']:g}"] if "n" in d else []
    for k, v in group:
        if k != "n" and _LWE_DEFAULTS.get(k) != v:
            parts.append(f"{k}={v:g}" if isinstance(v, float) else f"{k}={v}")
    return ",".join(parts)


def _row_text(row: dict) -> str:
    st = row["status"]
    if st == "bracketed":
        txt = f"h*≈{row['h_crit']:.1f} in ({row['h_last_crack']:g}, {row['h_first_safe']:g})"
    elif st == "all-crack":
        txt = (f"every tested h is at or above the threshold (up to h={row['h_last_crack']:g}); "
               f"crossing not reached")
    elif st == "all-safe":
        txt = (f"no tested h reaches the threshold (from h={row['h_first_safe']:g}); "
               f"crossing not reached")
    elif st == "non-monotone":
        pts = row["crossings"]
        sw = [f"{a:g}-{b:g}" for (a, pa), (b, pb) in zip(pts, pts[1:])
              if (pa >= row["threshold"]) != (pb >= row["threshold"])]
        txt = f"non-monotone (crossings at h={', '.join(sw)}); no single critical h"
    else:
        txt = "untested"
    if row["n_untested"] and st != "untested":
        txt += f"; {row['n_untested']} config(s) untested"
    return txt


class BoundaryMapper:
    """Adaptively allocate a fixed evaluation budget to trace a crack/safe boundary.

    Straddle acquisition: score(config) = z*std - |mean - threshold|, over the configs not yet
    SETTLED. A config is settled once tested and its interval mean ± z*std excludes the threshold or
    z*std < settle_eps; without that rule a config whose true rate sits at the threshold never scored
    low and absorbed the budget (86% of 600 in simulation) while easy configs stayed at their 2
    warm-up trials, too few to ever be significant.

    The crackable verdict is NOT computed from these adaptive trials. A config earns a p-value only
    from one confirmation block: K = confirm_mult * ceil(log(q/(m c)) / log(threshold)) fresh trials
    (the fewest with which an all-crack block clears the strictest BH level q/(m c); c is the
    Benjamini-Yekutieli factor under dependence='arbitrary', else 1), run once, its size fixed before
    any of its outcomes are seen and never extended (only the budget, or 3 consecutive failed
    evaluations, can cut it short; the partial block is then the evidence). The exploration data only
    choose WHICH configs to confirm, which leaves each block's binomial p-value valid. Configs never
    confirmed get p = 1 and still count in the BH multiplicity m.

    Order per round: (1) confirm settled configs whose whole band is above the threshold (highest
    mean first); (2) else unsettled configs by straddle; (3) else confirm the remaining unconfirmed
    configs with mean > threshold; (4) else stop early (BoundaryMap.stopped_early; evaluations <
    budget). A larger confirm_mult raises power for configs that crack often but not always (with
    K = 8 at threshold 0.5 and m = 20, one non-crack in the block already costs the top BH rank) at
    the price of more budget per config.
    """

    MAX_CONSECUTIVE_ERRORS = 3        # a config that fails this many times in a row leaves acquisition

    def __init__(self, simulator, *, threshold: float = 0.5, warmup: int = 2, z: float = 1.96,
                 surrogate: str = "beta", crack_at: float = 0.5, settle_eps: float = 0.1,
                 confirm_mult: int = 1):
        self.sim = simulator
        if not (0.0 < threshold < 1.0):
            raise ValueError(f"threshold must be in (0, 1), got {threshold!r}")
        if isinstance(z, bool) or not isinstance(z, numbers.Real) or not (math.isfinite(z) and z > 0):
            raise ValueError(f"z must be a finite number > 0, got {z!r}")
        if isinstance(confirm_mult, bool) or not isinstance(confirm_mult, int) or confirm_mult < 1:
            raise ValueError(f"confirm_mult must be an int >= 1, got {confirm_mult!r}")
        self.confirm_mult = confirm_mult
        if not (0.0 < crack_at <= 1.0):
            raise ValueError(f"crack_at must be in (0, 1], got {crack_at!r}")
        if not (0.0 <= settle_eps < 1.0):
            raise ValueError(f"settle_eps must be in [0, 1), got {settle_eps!r}")
        self.threshold = threshold
        self.crack_at = crack_at
        self.settle_eps = settle_eps
        self.warmup = max(1, warmup)
        self.z = z
        if surrogate not in ("beta", "gp"):
            raise ValueError(f"surrogate must be 'beta' or 'gp', got {surrogate!r}")
        self.surrogate = surrogate
        self._pass_fidelity = _accepts_fidelity(simulator)

    def _band(self, st: ConfigStat) -> tuple[float, float]:
        return st.interval(self.z)

    def _settled(self, st: ConfigStat) -> bool:
        """Tested, and its band either excludes the threshold or is narrower than settle_eps."""
        if st.trials <= 0:
            return False
        m, s = st.mean_std()
        lo, hi = max(0.0, m - self.z * s), min(1.0, m + self.z * s)     # == st.interval(self.z)
        return lo > self.threshold or hi < self.threshold or self.z * s < self.settle_eps

    def _straddle(self, st: ConfigStat) -> float:
        m, s = st.mean_std()
        return self.z * s - abs(m - self.threshold)

    def _rank(self, pool, stats) -> list:
        """Order the pool by acquisition value (most boundary-informative first).

        surrogate='beta' (default): straddle over each config's independent Beta posterior.
        surrogate='gp': straddle over the GP mean/std at each config, the GP fit on every tested
        config with per-config noise from its trial count (boundary_gp.fit_boundary_gp), so a config
        neighbours already pin down scores lower. A candidate parse_config rejects keeps its Beta
        straddle. Falls back to Beta straddle while fewer than 3 configs are tested."""
        if self.surrogate == "gp":
            from .boundary_gp import fit_boundary_gp
            gp = fit_boundary_gp(list(stats.values()), min_trials=1)
            if gp is not None:
                cfgs = [parse_config(c) for c in pool]
                idx = [i for i, cfg in enumerate(cfgs) if cfg is not None]
                score = {c: self._straddle(stats[c]) for c in pool}
                if idx:
                    means, stds = gp.predict_many([[cfgs[i]["n"], cfgs[i]["h"]] for i in idx])
                    for i, m, s in zip(idx, means, stds):
                        score[pool[i]] = self.z * float(s) - abs(float(m) - self.threshold)
                return sorted(pool, key=lambda c: score[c], reverse=True)
        return sorted(pool, key=lambda c: self._straddle(stats[c]), reverse=True)

    def _trial(self, candidate: str, objective: str, seed: int) -> int:
        kw = {"fidelity": "high"} if self._pass_fidelity else {}
        v = float(self.sim.evaluate(candidate, objective=objective, seed=seed, **kw))
        if not math.isfinite(v):
            # a NaN would compare False and silently read as "not cracked" -> a broken backend
            # would yield a 'safe everywhere' frontier. Fail the evaluation instead.
            raise ValueError(f"non-finite attack score {v!r} for {candidate!r}")
        return 1 if v >= self.crack_at else 0             # Bernoulli: crack / no-crack

    def map(self, pool, *, budget: int, objective: str = "crack", batch: int = 1,
            seed0: int = 0, fdr_q: float = 0.1, dependence: str = "independent",
            conformal_alpha: float = 0.1) -> BoundaryMap:
        _check_fdr_args(fdr_q, dependence)                # before any budget is spent
        # only keep candidates the simulator deems valid (bad configs would just score 0 forever)
        pool = [c for c in dict.fromkeys(pool) if self.sim.is_valid(c)]
        canon = getattr(self.sim, "canonical", None)
        if callable(canon):
            # one entry per config: different spellings of one config would otherwise be separate
            # hypotheses (inflating the BH multiplicity) with independent noise. Keep the first.
            seen: dict = {}
            for c in pool:
                try:
                    key = canon(c) or c
                except Exception:
                    key = c                               # a canonicalizer bug must not drop the config
                seen.setdefault(key, c)
            pool = list(seen.values())
        if not pool or budget <= 0:
            # no valid candidates or no budget -> empty map (guard: the acquisition loop below would
            # otherwise spin forever, since nothing increments `evals` when there is nothing to test).
            return BoundaryMap(self.threshold, 0, [])
        stats = {c: ConfigStat(c) for c in pool}
        evals = 0
        failed = 0
        seed = seed0
        streak = {c: 0 for c in pool}                     # consecutive failed evaluations per config
        first_error = None

        def run_one(cand: str):
            nonlocal evals, failed, seed, first_error
            st = stats[cand]
            try:
                x = self._trial(cand, objective, seed)
            except Exception as exc:
                # A raising backend must not lose the whole run after its budget is spent: count
                # the evaluation (so the loop terminates), record the failure, add no trial.
                x = None
                if first_error is None:
                    first_error = repr(exc)[:200]
            seed += 1
            evals += 1
            if x is None:
                failed += 1
                st.errors += 1
                streak[cand] += 1
                return None
            streak[cand] = 0
            st.trials += 1
            st.cracks += x
            return x

        # One confirmation block per config, size fixed here before any trial runs.
        block = self.confirm_mult * _trials_to_assert(fdr_q, len(pool), self.threshold, dependence)

        def confirm(cand: str):
            st = stats[cand]
            st.confirmed = True                           # exactly once, whatever the block shows
            while (st.confirm_trials < block and evals < budget
                   and streak[cand] < self.MAX_CONSECUTIVE_ERRORS):
                x = run_one(cand)
                if x is not None:
                    st.confirm_trials += 1
                    st.confirm_cracks += x

        def active():
            return [c for c in pool if streak[c] < self.MAX_CONSECUTIVE_ERRORS]

        # warm-up: a few trials per config so straddle has a non-degenerate estimate to rank on
        for cand in pool:
            for _ in range(self.warmup):
                if evals >= budget:
                    break
                run_one(cand)
            if evals >= budget:
                break

        # acquisition rounds. Confirmation never looks at a p-value: a config is chosen for its one
        # fixed-size block from its exploration band/mean, and the block is then run to its size.
        def by_mean(cs):
            return sorted(cs, key=lambda c: (-stats[c].mean, stats[c].trials))

        stopped_early = False
        while evals < budget:
            live = active()
            unconfirmed = [c for c in live if not stats[c].confirmed]
            clear = [c for c in unconfirmed
                     if stats[c].trials > 0 and self._band(stats[c])[0] > self.threshold]
            if clear:                                     # (1) clearly above: confirm it now
                confirm(by_mean(clear)[0])
                continue
            open_ = [c for c in live if not self._settled(stats[c])]
            if open_:                                     # (2) straddle over unsettled configs
                for cand in self._rank(open_, stats)[:max(1, batch)]:
                    if evals >= budget:
                        break
                    run_one(cand)
                continue
            rest = [c for c in unconfirmed if stats[c].trials > 0 and stats[c].mean > self.threshold]
            if rest:                                      # (3) settled near the threshold, mean above
                confirm(by_mean(rest)[0])
                continue
            stopped_early = True                          # (4) nothing left worth an evaluation
            break

        tested = [c for c in pool if stats[c].trials > 0]
        result = BoundaryMap(
            self.threshold, evals, list(stats.values()), failed=failed, stopped_early=stopped_early,
            settled_safe=[c for c in tested if self._band(stats[c])[1] < self.threshold],
            settled_at_threshold=[c for c in tested if self._settled(stats[c])
                                  and self._band(stats[c])[0] <= self.threshold
                                  <= self._band(stats[c])[1]],
            confirm_block=block, first_error=first_error)
        result.frontier_rows = self._frontier_rows(result.stats)
        result.frontier = [(r["n"], r["h_crit"], r["h_last_crack"], r["h_first_safe"])
                           for r in result.frontier_rows
                           if r["status"] in ("bracketed", "all-crack", "all-safe")]
        result.fdr = apply_fdr(result.stats, self.threshold, q=fdr_q, dependence=dependence,
                               confirmation_only=True)
        # Conformal calibration of the cheap difficulty proxy (true_value) against measured rates.
        result.conformal = conformalize_boundary(
            result, lambda c: self.sim.true_value(c, objective), alpha=conformal_alpha)
        # GP surrogate: a smooth (n, h) crack-rate surface that interpolates to untested configs; an
        # uncalibrated screen (conformalize_boundary above calibrates the proxy, not this GP).
        if self.surrogate == "gp":
            from .boundary_gp import fit_boundary_gp
            result.gp = fit_boundary_gp(result.stats, min_trials=1)
            if result.gp is not None:
                for st in result.stats:
                    cfg = parse_config(st.candidate)
                    if cfg is not None:
                        st.gp_mean, st.gp_std = result.gp.predict(cfg["n"], cfg["h"])
        return result

    def _frontier_rows(self, stats: list[ConfigStat]) -> list[dict]:
        """One row per config group, where a group is every non-h parameter (n, q, secret, beta), so
        configs that differ only in, say, beta are never merged into one row.

        Only tested configs (trials > 0) are classified; untested ones are counted in n_untested (an
        untested config has the prior mean 0.5 and must not read as a crack). Tallies of the same
        (group, h) are summed first. Each tested h is a crack when its Beta posterior mean is >= the
        threshold, else safe; status is 'all-crack', 'all-safe', 'bracketed' (every crack h is below
        every safe h: h_crit is linearly interpolated between the last crack and the first safe h),
        'non-monotone' (no h_crit), or 'untested' (a group with no tested config). Returns [] when
        nothing was tested at all.

        Row keys: group (sorted (param, value) pairs), n, status, h_crit, h_last_crack, h_first_safe,
        n_untested, crossings (the tested (h, posterior mean) points, sorted by h), threshold."""
        groups: dict[tuple, dict] = {}
        any_tested = False
        for st in stats:
            cfg = parse_config(st.candidate)
            if cfg is None:
                continue
            key = tuple(sorted((k, v) for k, v in cfg.items() if k != "h"))
            g = groups.setdefault(key, {"n": cfg["n"], "tally": {}, "untested": 0})
            if st.trials <= 0:
                g["untested"] += 1
                continue
            any_tested = True
            t = g["tally"].setdefault(cfg["h"], [0, 0])
            t[0] += st.trials
            t[1] += st.cracks
        if not any_tested:
            return []
        rows = []
        for key, g in sorted(groups.items(), key=lambda kv: (kv[1]["n"], kv[0])):
            pts = sorted((h, (1.0 + c) / (2.0 + t)) for h, (t, c) in g["tally"].items())
            crack_h = [h for h, p in pts if p >= self.threshold]
            safe_h = [h for h, p in pts if p < self.threshold]
            h_crack = max(crack_h, default=None)
            h_safe = min(safe_h, default=None)
            h_crit = None
            if not pts:
                status = "untested"
            elif h_safe is None:
                status, h_safe = "all-crack", float("inf")
            elif h_crack is None:
                status, h_crack = "all-safe", float("-inf")
            elif h_crack < h_safe:
                status = "bracketed"
                p_lo = dict(pts)[h_crack]
                p_hi = dict(pts)[h_safe]
                frac = (p_lo - self.threshold) / (p_lo - p_hi) if p_lo != p_hi else 0.5
                h_crit = h_crack + frac * (h_safe - h_crack)
            else:
                status = "non-monotone"
            rows.append({"group": key, "n": g["n"], "status": status, "h_crit": h_crit,
                         "h_last_crack": h_crack, "h_first_safe": h_safe,
                         "n_untested": g["untested"], "crossings": pts, "threshold": self.threshold})
        return rows
