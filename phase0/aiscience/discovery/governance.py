"""Phase-1 governance — pre-registration + a statistical gate (architecture 07/11).

The platform's standing limit A2: screening K candidates in parallel inflates
false-discovery risk — the apparent winner is the max of K noisy estimates, so a
naive "best" is biased upward. Two guardrails, both non-negotiable for Phase 1:

  - **Pre-registration** — record the plan (objectives, candidate pool, acquisition,
    stopping rule) as a content hash *before* any evaluation, so the objective and
    stopping criterion can't be cherry-picked after seeing results.
  - **Statistical gate** — before calling something a discovery, test that the lead
    over the runner-up is significant *after* correcting for having compared K
    candidates (Bonferroni on best-of-K). If it doesn't pass, the lead is likely a
    screening artifact, and the discovery is flagged accordingly.
  - **Portfolio FDR (A2)** — the per-run gate controls *within-run* multiplicity, but
    NOT across many concurrent runs: promote M independent "winners" at α each and the
    false-discovery rate scales with M (architecture 11 §A2). `benjamini_hochberg`
    controls the **false-discovery RATE across a portfolio** of claims, gating promotion
    from the parallel pool to the human frontier (Phase-2 campaign).

Stdlib only (math.erfc and math.lgamma for the normal and Student-t tails) — no scipy, keyless.
"""
from __future__ import annotations

import hashlib
import json
import math
import numbers

from ..reasoning.scheduler import canonicalize


def preregister(plan: dict) -> str:
    """Deterministic content hash of the run plan (recorded before evaluating).

    Non-JSON values go through `scheduler.canonicalize` (type-tagged, never str()), so two
    distinct plans cannot share a hash; a value canonicalize does not know raises TypeError."""
    blob = json.dumps(plan, sort_keys=True, default=canonicalize).encode("utf-8")
    return "preg:" + hashlib.sha256(blob).hexdigest()[:16]


def pool_hash(candidates) -> str:
    blob = "\n".join(sorted(map(str, candidates))).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def _normal_sf(z: float) -> float:
    """One-sided upper tail P(Z > z) for a standard normal."""
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta (Lentz; Numerical Recipes §6.4)."""
    FPMIN = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < FPMIN:
        d = FPMIN
    d = 1.0 / d
    h = d
    for m in range(1, 201):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        de = d * c
        h *= de
        if abs(de - 1.0) < 3e-16:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    """Regularised incomplete beta I_x(a, b) — keyless (no scipy)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    bt = math.exp(lbeta + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _t_sf(t: float, df: float) -> float:
    """One-sided upper tail P(T > t) for Student's t with `df` degrees of freedom."""
    if df <= 0 or not math.isfinite(t):
        return _normal_sf(t)
    x = df / (df + t * t)
    ib = 0.5 * _betai(df / 2.0, 0.5, x)
    return ib if t > 0 else 1.0 - ib


def _welch_df(s1: float, n1: int, s2: float, n2: int) -> float:
    """Welch–Satterthwaite degrees of freedom for the difference of two means.
    With as few as 2 observations per arm this is ~1-2, giving the heavy tails the
    normal approximation ignored (the cause of the federated-FDR breach)."""
    if n1 < 2 or n2 < 2:
        return 1.0
    v1, v2 = s1 * s1, s2 * s2
    den = v1 * v1 / (n1 - 1) + v2 * v2 / (n2 - 1)
    if den <= 0:
        return float(n1 + n2 - 2)
    return max(1.0, (v1 + v2) ** 2 / den)


def statistical_gate(top1, top2, n_compared: int, alpha: float = 0.05) -> dict:
    """Is the winner significantly better than the runner-up, after Bonferroni
    correction for best-of-`n_compared` selection? `top1`/`top2` are Estimates whose
    `std` must be a standard error of the mean derived from replicate data and whose `n`
    is the number of replicates behind it.

    The tail is Student-t with Welch–Satterthwaite df from the replicate counts, not a
    normal tail: with few replicates the SEM-based statistic has heavy t-tails. The df is
    only meaningful when `std` really is a replicate SEM over `n` replicates; a GP posterior
    std (its noise model falls back to a fixed prior when there are too few replicate degrees
    of freedom) can understate the scatter and make the gate anti-conservative, which is why
    DiscoveryLoop passes max(belief std, empirical SEM). designer._welch_one_sided uses the
    same Student-t/Welch construction.

    Refuses (pass False, with a `reason`) when either estimate is missing, when a mean or std
    is non-finite, and when either leader has fewer than 2 measurements, since one
    measurement carries no estimate of the noise."""
    if top1 is None or top2 is None:
        return {"pass": False, "reason": "need >= 2 tested candidates", "alpha": alpha}
    if not all(isinstance(v, numbers.Real) and math.isfinite(v)
               for v in (top1.mean, top1.std, top2.mean, top2.std)):
        return {"pass": False, "reason": "non-finite estimate", "alpha": alpha}
    k = max(1, int(n_compared))
    if top1.n < 2 or top2.n < 2:
        return {"pass": False, "reason": "need >= 2 measurements per leader to estimate noise",
                "alpha": alpha, "n_compared": k}
    # floor the combined standard error: an overconfident belief (e.g. a GP whose
    # posterior std collapses) with a trivially small lead must NOT yield z=inf and
    # a false-positive discovery — you can't be more certain than a noisy screen.
    se = max(math.sqrt(top1.std ** 2 + top2.std ** 2), 0.01)
    z = (top1.mean - top2.mean) / se
    df = _welch_df(top1.std, top1.n, top2.std, top2.n)
    p_raw = _t_sf(z, df)
    # Bonferroni for best-of-k, floored strictly > 0: a p that rounds to exactly 0 would make
    # BH / LORD++ reject it unconditionally (an artifact, not evidence).
    p_corr = min(1.0, max(p_raw * k, 1e-12))
    return {
        "pass": bool(p_corr < alpha and top1.mean > top2.mean),
        "z": round(z, 3) if math.isfinite(z) else "inf", "df": round(df, 2),
        "p_raw": round(p_raw, 9), "p_bonferroni": round(p_corr, 12),
        "alpha": alpha, "n_compared": k, "margin": round(top1.mean - top2.mean, 4),
        "method": "one-sided Welch-t vs runner-up, Bonferroni(best-of-k)",
    }


_BH_DEPENDENCE = ("independent", "arbitrary")


def _coerce_p(p) -> float:
    """A p-value BH can sort on, or 1.0 ("no evidence") when the input is not one.

    Anything that is not a real number (None, str, bytes, Python and numpy booleans, arbitrary
    objects), NaN/inf, and values outside [0, 1] all map to 1.0, so a malformed p can neither
    corrupt the sort order nor reject anything. Exact 0.0 is kept: `boundary.binom_p_value_ge`
    can legitimately underflow to 0. The type test is numbers.Real, not float, because numpy
    float32/float16 and integer scalars are registered Reals without being Python-float
    subclasses; numpy.bool_ is not a Real, and Python bool is excluded explicitly."""
    if isinstance(p, bool) or not isinstance(p, numbers.Real):
        return 1.0
    try:
        pf = float(p)
    except (TypeError, ValueError):
        return 1.0
    if not math.isfinite(pf) or pf < 0.0 or pf > 1.0:
        return 1.0
    return pf


def _validate_bh_args(q, dependence) -> None:
    if dependence not in _BH_DEPENDENCE:
        raise ValueError(f"unknown dependence={dependence!r}; choose 'independent' or 'arbitrary' (BY).")
    if (isinstance(q, bool) or not isinstance(q, numbers.Real)
            or not math.isfinite(float(q)) or not 0.0 < float(q) < 1.0):
        raise ValueError(f"q must be a real number with 0 < q < 1, got {q!r}")


def benjamini_hochberg(pvalues, q: float = 0.05, dependence: str = "independent") -> list:
    """Benjamini-Hochberg step-up FDR control (architecture 11 §A2). Returns a boolean
    per input p-value: True = reject the null (promote the discovery) while holding the
    expected false-discovery rate among rejections at <= q. Order-independent.

    Procedure: sort p ascending; find the largest rank i (1-based) with p_(i) <= i·q/(n·c)
    (with a 1e-12 relative tolerance, so a p exactly on the boundary is not lost to float
    rounding of the bound); reject all hypotheses with p <= p_(i). Less conservative than
    Bonferroni (which would test p <= q/n), so it recovers more true effects at the same
    controlled error rate.

    `dependence`: "independent" (or PRDS) uses c=1 — classic BH. "arbitrary" uses the
    Benjamini-Yekutieli factor c = sum_{k=1..n} 1/k, which controls FDR under ANY
    dependence structure (the honest default once claims across sites/domains may be
    correlated) at the cost of some power.

    Raises ValueError for any other `dependence` or for q outside (0, 1) (including NaN and
    booleans), so a typo cannot silently change the error rate. Invalid p-values are coerced
    to 1.0 by `_coerce_p`."""
    _validate_bh_args(q, dependence)
    q = float(q)
    n = len(pvalues)
    if n == 0:
        return []
    pvalues = [_coerce_p(p) for p in pvalues]
    c = sum(1.0 / k for k in range(1, n + 1)) if dependence == "arbitrary" else 1.0
    order = sorted(range(n), key=lambda i: pvalues[i])     # indices by ascending p
    cutoff_rank = -1
    for rank, idx in enumerate(order, start=1):            # rank = 1..n
        p, bound = pvalues[idx], rank * q / (n * c)
        if p <= bound or math.isclose(p, bound, rel_tol=1e-12, abs_tol=0.0):
            cutoff_rank = rank                              # step UP: keep the largest passing rank
    rejected = [False] * n
    if cutoff_rank > 0:
        thresh = pvalues[order[cutoff_rank - 1]]
        for i in range(n):
            if pvalues[i] <= thresh:
                rejected[i] = True
    return rejected


def portfolio_fdr(pvalues, q: float = 0.05) -> dict:
    """Portfolio-level FDR verdict over a set of claim p-values (one per parallel run).
    Wraps `benjamini_hochberg` with the threshold + counts surfaced for the audit log.
    'threshold' is the largest rejected (coerced) p-value, unrounded, or None when nothing
    is rejected."""
    rejected = benjamini_hochberg(pvalues, q)
    passing = [_coerce_p(p) for p, r in zip(pvalues, rejected) if r]
    return {
        "rejected": rejected, "q": q, "n": len(pvalues),
        "n_promoted": sum(rejected),
        "threshold": max(passing) if passing else None,
        "method": "Benjamini-Hochberg step-up FDR control",
    }
