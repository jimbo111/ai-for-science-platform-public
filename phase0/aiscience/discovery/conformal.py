"""Split-conformal calibration of a Belief's predictive uncertainty (Phase 1.4).

A GP/independent `Belief` reports a posterior std, but nothing validates that std: with a fixed,
unfit kernel it is mis-scaled (measured on this codebase: ~4x too wide on unseen candidates,
near-constant on tested ones, carrying almost no per-candidate information). Yet UCB exploration,
`confident_enough`, and the A2 significance gate all consume that std as if it were real
predictive uncertainty, so without calibration the platform reports an uncertainty it cannot
vouch for.

Split conformal prediction (Vovk et al.; Lei, G'Sell, Rinaldo, Tibshirani & Wasserman 2018) gives
a distribution-free, finite-sample coverage guarantee that does not depend on the model:

  split the data into a proper-training fold and a calibration fold; fit the predictor on training
  only; let q̂ be the ⌈(n+1)(1−α)⌉-th smallest of the n calibration nonconformity scores. Then for
  an exchangeable query the interval mean ± q̂(·σ) satisfies P(y ∈ interval) ≥ 1−α, however
  mis-scaled the model's own σ is.

Two score types:
  - normalized (Mondrian)  s = |y − μ(x)| / σ(x): keeps the model's relative uncertainty shape
    (wider where it is unsure) while calibrating the scale. Best when σ is the right shape, wrong
    scale (this codebase's GP).
  - absolute               s = |y − μ(x)|: fully model-free; fixed-width band. The fallback when
    σ carries no usable shape.

Scope: the guarantee is marginal coverage for a fresh, exchangeable query that was not selected.
The discovery loop's `best` is the argmax of the tested pool (selected, A2), measured with a
different replicate count and possibly at pooled fidelities, so no band here is a coverage guarantee
for the winner's true value. The loop reports `calibrate_replicates`: a measurement-repeatability
scale (how far a repeat measurement falls from a candidate's mean), calibrated on held-out replicates
of the other candidates (eval/benchmark_conformal.py Part 2 measures it for `best`). `calibrate_belief`
stays as a library function; the loop records its result for a generalizing surrogate only as the
`surrogate_heldout` diagnostic, which gives no interval for the winner. numpy/stdlib only (keyless).
"""
from __future__ import annotations

import hashlib
import math
import numbers
from dataclasses import dataclass


@dataclass
class ConformalCalibrator:
    """A fitted split-conformal calibrator: turns a point prediction (and optional σ) into an
    interval via the calibrated quantile q̂. The interval covers a fresh exchangeable query with
    probability ≥ 1−α (marginally); it says nothing about a query selected for its value."""
    quantile: float            # q̂ — the calibrated (1−α) nonconformity quantile
    normalized: bool           # True: half-width = q̂·σ (Mondrian); False: half-width = q̂ (absolute)
    n_calib: int               # calibration-fold size (the guarantee's finite-sample n)
    alpha: float               # miscoverage level (coverage target = 1−α)
    label: str = ""            # overrides to_dict()['method'] when set (e.g. the replicate band)

    def half_width(self, std: float | None = None) -> float:
        if not self.normalized:
            return self.quantile
        if std is None:
            # A normalized (Mondrian) calibrator's q̂ is the quantile of |y-μ|/σ, so a valid band is
            # q̂·σ(query). Silently substituting σ=1.0 returns a number with no coverage guarantee,
            # indistinguishable from a calibrated one. Abstain (∞) instead of faking calibration.
            return math.inf
        return self.quantile * std

    def interval(self, mean: float, std: float | None = None) -> tuple[float, float]:
        h = self.half_width(std)
        return (mean - h, mean + h)

    @property
    def coverage(self) -> float:
        return 1.0 - self.alpha

    def to_dict(self) -> dict:
        q = self.quantile
        return {"quantile": (None if math.isinf(q) else round(q, 6)), "normalized": self.normalized,
                "n_calib": self.n_calib, "coverage": round(self.coverage, 4),
                "method": self.label or (("normalized (Mondrian) " if self.normalized else "absolute ")
                                         + "split-conformal")}


def _check_alpha(alpha) -> float:
    """`alpha` as a float when it is a real number (a numpy scalar included, a bool not) with
    0 < alpha < 1; ValueError otherwise (alpha >= 1 made the rank <= 0 and wrapped to the largest
    score)."""
    if isinstance(alpha, bool) or not isinstance(alpha, numbers.Real) or not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must be a number in (0, 1), got {alpha!r}")
    return float(alpha)


def _conformal_quantile(scores, alpha: float) -> tuple[float, int]:
    """(q̂, n): the ⌈(n+1)(1−α)⌉-th smallest of the FINITE scores (non-finite ones are dropped and
    not counted in n), or +inf when that rank exceeds n — an abstaining band, never a falsely
    narrow one."""
    alpha = _check_alpha(alpha)
    vals = sorted(float(x) for x in scores if math.isfinite(x))
    n = len(vals)
    if n == 0:
        return math.inf, 0
    rank = math.ceil((n + 1) * (1.0 - alpha))          # finite-sample conformal rank (1-based)
    return (vals[rank - 1] if rank <= n else math.inf), n


def fit_split_conformal(predict, calib, *, alpha: float = 0.1, normalized: bool = True,
                        eps: float = 1e-9) -> ConformalCalibrator:
    """Fit a split-conformal calibrator.

    `predict(c) -> (mean, std)` is the point predictor (fit on the proper-training fold, never on
    `calib`). `calib` is an iterable of (candidate, observed_value) held-out pairs. Returns a
    `ConformalCalibrator` whose interval covers a fresh exchangeable y with prob ≥ 1−α.

    q̂ uses the finite-sample conformal rank ⌈(n+1)(1−α)⌉: if that exceeds n (too few calibration
    points to promise 1−α) the quantile is +∞, so the interval is infinite (the calibrator
    abstains) rather than falsely narrow. `alpha` must lie in (0, 1) (ValueError otherwise). A
    calibration point whose score is not finite (NaN/inf target or prediction), or, when
    normalized, whose σ is not finite or ≤ 0, is skipped and not counted in n_calib."""
    alpha = _check_alpha(alpha)
    scores: list[float] = []
    for c, y in calib:
        mu, sd = predict(c)
        s = abs(float(y) - float(mu))
        if normalized:
            sd = float(sd)
            if not math.isfinite(sd) or sd <= 0.0:
                continue
            s /= max(sd, eps)
        scores.append(s)
    q, n = _conformal_quantile(scores, alpha)
    return ConformalCalibrator(quantile=q, normalized=normalized, n_calib=n, alpha=alpha)


REPLICATE_METHOD = "absolute split-conformal over held-out replicates"


def calibrate_replicates(observations, *, alpha: float = 0.1, exclude=()) -> ConformalCalibrator:
    """Measurement-repeatability band from replicate residuals (what the discovery loop reports).

    `observations`: dict candidate -> list of replicate values. For each candidate (in sorted
    order) not in `exclude` with at least 2 replicates, the score is |y_last − mean(y_others)|:
    how far one more measurement lands from the mean of the earlier ones. q̂ is the conformal
    quantile of those scores (absolute, model-free), so a fresh measurement of a NON-selected
    candidate with exchangeable noise lands within q̂ of the mean of its earlier replicates with
    probability ≥ 1−α (marginally; a mean over more replicates only tightens this). The caller excludes
    the candidates it reports on (the leaders), so they are not calibrated on their own residuals.
    Selection (A2) and pooled fidelities are outside the guarantee. With fewer than
    ⌈1/α⌉−1 scoring candidates q̂ is +inf (abstain); replicates beyond 2 per candidate do not add
    calibration points."""
    excl = set(exclude or ())
    scores: list[float] = []
    for c in sorted(observations):
        ys = observations[c]
        if c in excl or len(ys) < 2:
            continue
        rest = ys[:-1]
        scores.append(abs(float(ys[-1]) - sum(rest) / len(rest)))
    q, n = _conformal_quantile(scores, alpha)
    return ConformalCalibrator(quantile=q, normalized=False, n_calib=n, alpha=_check_alpha(alpha),
                               label=REPLICATE_METHOD)


def _calib_fold(candidate: str) -> float:
    """Stable [0,1) hash of a candidate id — deterministic (hashseed-independent) train/calib split
    for `calibrate_belief`: the first 32 bits of its sha256 over 2**32, so the largest prefix
    ('ffffffff') maps to 1 - 2**-32, never 1.0."""
    return int(hashlib.sha256(str(candidate).encode("utf-8")).hexdigest()[:8], 16) / 2 ** 32


def calibrate_belief(belief_factory, observations, *, alpha: float = 0.1,
                     normalized: bool | None = None, calib_frac: float = 0.4,
                     query: "str | list | None" = None):
    """Split-conformal calibration of a Belief from per-candidate observations.

    `observations`: dict candidate -> list of observed replicate values. The candidates are split
    DETERMINISTICALLY (stable hash, hashseed-independent) into a proper-training fold and a
    calibration fold; a FRESH belief (from `belief_factory`) is fit on the training fold only, then
    calibrated on the held-out fold's per-candidate means. Returns `(calibrator, predict)` where
    `predict(c) -> (mean, std)` is the train-fold belief — the SAME predictor that produced the
    calibration scores, so the coverage guarantee holds. Returns `None` when the proper-training
    fold is empty (no predictor can be fit); an empty calibration fold instead returns an abstaining
    calibrator (q̂ = +inf).

    `query` (one id or an iterable, e.g. a winner and runner-up) is FORCED into the calibration
    fold, i.e. held OUT of training, and excluded from the score set, so its σ is the held-out
    (generalization) scale q̂ was calibrated on rather than a tiny trained σ. The band is valid for a
    fresh, NON-selected candidate (eval/benchmark_conformal.py Part 1 measures 89.8% (GP, normalized)
    and 90.4% (independent, absolute) coverage of fresh 3-replicate means at a 90% target, without a
    `query`); it is NOT valid for a query chosen as the argmax of the pool, which also differs in
    replicate count and may pool fidelities. The discovery loop therefore reports
    `calibrate_replicates` for the winner and records this result only as the held-out-surrogate
    diagnostic.

    `normalized` defaults to whether the belief GENERALIZES: a GP has a meaningful per-candidate σ
    shape (normalize the scale), an independent belief does not (use the model-free absolute band)."""
    cands = [c for c, ys in observations.items() if ys]
    calib_ids = [c for c in cands if _calib_fold(c) < calib_frac]
    train_ids = [c for c in cands if _calib_fold(c) >= calib_frac]
    queries = ([query] if isinstance(query, str) else list(query)) if query else []
    report_set = {q for q in queries if q in cands}     # the reported candidate(s): winner (+ runner-up)
    # A reported candidate is held OUT of TRAINING (so predict(q)'s σ is the generalization /
    # calibrated scale, not a tiny trained σ) and excluded from the q̂ score set (so the band is not
    # calibrated on the reported point's OWN nonconformity score — textbook split conformal treats the
    # query as a fresh held-out test point; including it self-inflated q̂).
    train_ids = [c for c in train_ids if c not in report_set]
    score_ids = [c for c in calib_ids if c not in report_set]
    if not train_ids:
        return None                                    # no proper-training fold -> can't fit a predictor
    # NB: an empty score_ids is not None — it flows through to fit_split_conformal, which returns an
    # ABSTAINING calibrator (q̂=inf), so a caller can tell "too few calibration points" apart from
    # "could not fit a predictor at all" (None).
    belief = belief_factory()
    for c in cands:
        belief.register(c, prior_mean=0.5, prior_std=0.5)   # all get the prior...
    for c in train_ids:
        for y in observations[c]:
            belief.update(c, y)                        # ...only the training fold is observed
    if normalized is None:
        normalized = bool(getattr(belief, "generalizes", False))

    def predict(c):
        # register-on-demand so an UNSEEN candidate is treated identically to the calibration
        # ones (a consistent prior) — otherwise an independent belief returns a different default
        # for unregistered candidates, breaking the exchangeability the guarantee rests on. A GP
        # ignores registration for prediction (it generalizes from features), so this is a no-op
        # there. `register` uses setdefault, so an already-observed candidate is untouched.
        belief.register(c, prior_mean=0.5, prior_std=0.5)
        e = belief.predict(c)
        return (e.mean, e.std)

    calib = [(c, sum(observations[c]) / len(observations[c])) for c in score_ids]
    return fit_split_conformal(predict, calib, alpha=alpha, normalized=normalized), predict
