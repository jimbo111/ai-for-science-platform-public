"""Privacy primitives for federated aggregate sharing — a differential-privacy
accountant and a secure-aggregation skeleton.

Nothing in the federated pipeline calls these functions: a federated run sends exact
p-values and scores in its records and keeps no ε state. They are standalone primitives,
used by tests and one benchmark section, for the case where sites share *aggregate
statistics* (e.g. "mean QED of my accepted leads") rather than records.

  - `laplace_mean`: the Laplace mechanism for a bounded mean. Each value is clamped to a
    known range (lo, hi); noise has scale (hi-lo)/(n·ε). This is ε-DP only for
    replace-one neighbouring datasets with n public (adding or removing a value changes n
    and is not covered). The sampler is the plain double-precision inverse CDF of
    whatever `rng` is passed (no secure randomness, no floating-point side-channel
    defence), and the uniform draw is clamped to [1e-12, 1-1e-12], which truncates the
    noise at about 26.9 scale units.
  - `DPAccountant`: ONE in-memory ε budget under basic sequential composition (ε's add).
    It has no site key and no persistence, so a "per-site budget" means one accountant
    per site, kept alive by the caller. Every input is validated before any ε is spent;
    NaN/inf budgets and spends are refused (a NaN used to disable it for good).
  - `secure_sum`: additive pairwise masking (a simplified Bonawitz-style aggregation):
    masks cancel in the total and offset each share. It is simulated in one process that
    holds every raw value, the masks are uniform reals in ±1e6 (not a modular field), so a
    value far above the mask range shows through its share (for 1e13 the share is about
    1e13), and cancellation is exact only up to floating-point rounding.

Scope: a protocol skeleton, not a hardened cryptographic implementation; a
deployment needs real secure channels, a crypto library (or HE) and a persistent,
per-site accountant. stdlib only — keyless.
"""
from __future__ import annotations

import math
import numbers
from collections.abc import Sized


class PrivacyBudgetExceeded(RuntimeError):
    pass


def _is_finite_real(x) -> bool:
    return isinstance(x, numbers.Real) and not isinstance(x, bool) and math.isfinite(x)


def _validate_query(values, epsilon, bounds, rng) -> tuple[list[float], float, float]:
    """Check a Laplace-mean query and return (values as a list, lo, hi); raise ValueError unless
    `values` is a non-empty sized collection (list, tuple, array; not a str/bytes/dict or a one-shot
    iterator) of finite real numbers, `bounds` is exactly two finite reals with hi >= lo, `epsilon`
    is a finite real > 0 and `rng` has a callable `.random`."""
    if not _is_finite_real(epsilon) or epsilon <= 0:
        raise ValueError(f"epsilon must be a finite real number > 0; got {epsilon!r}")
    if isinstance(values, (str, bytes, bytearray, dict)) or not isinstance(values, Sized):
        raise ValueError("values must be a sized collection of numbers (list, tuple or array); "
                         f"got {type(values).__name__}")
    vals = list(values)
    if not vals:
        raise ValueError("laplace_mean needs at least one value")
    for v in vals:
        if not _is_finite_real(v):
            raise ValueError(f"every value must be a finite real number; got {v!r}")
    if isinstance(bounds, (str, bytes)) or not isinstance(bounds, Sized) or len(bounds) != 2:
        raise ValueError(f"bounds must be a pair (lo, hi); got {bounds!r}")
    lo, hi = bounds
    if not (_is_finite_real(lo) and _is_finite_real(hi)):
        raise ValueError(f"bounds must be two finite real numbers; got {tuple(bounds)!r}")
    if hi < lo:
        raise ValueError(f"bounds must have hi >= lo, got ({lo}, {hi})")
    if not callable(getattr(rng, "random", None)):
        raise ValueError(f"rng must have a callable .random(); got {rng!r}")
    return [float(v) for v in vals], float(lo), float(hi)


def _laplace(scale: float, rng) -> float:
    """Sample Laplace(0, scale) by inverse-CDF from a uniform draw. The draw is clamped away
    from the boundary so that 1 - 2|u| > 0: an exact 0.0/1.0 from rng would give log(0) = -inf
    and replace the release with infinite noise without an error. The clamp caps |noise|
    at scale·ln(1/2e-12) ≈ 26.9·scale."""
    u = min(max(rng.random(), 1e-12), 1.0 - 1e-12) - 0.5
    return -scale * math.copysign(1.0, u) * math.log(1.0 - 2.0 * abs(u))


def laplace_mean(values, epsilon: float, bounds: tuple[float, float], rng) -> float:
    """Laplace-mechanism mean of `values`: ε-DP for replace-one neighbours with n public. Each
    value is clamped into `bounds=(lo, hi)` first, so the mean's L1 sensitivity is (hi-lo)/n
    regardless of outliers; noise scale = sensitivity / ε. Malformed input raises ValueError
    (see `_validate_query`)."""
    vals, lo, hi = _validate_query(values, epsilon, bounds, rng)
    n = len(vals)
    clamped = [min(hi, max(lo, v)) for v in vals]
    mean = sum(clamped) / n
    sensitivity = (hi - lo) / n
    return mean + _laplace(sensitivity / epsilon, rng)


def secure_sum(values, rng):
    """Return (total, masked_shares) where each share is its value plus pairwise masks.

    Additive pairwise masking: for each pair (i, j) draw a mask uniform in ±1e6; party i adds it,
    party j subtracts it. Masks cancel in the total, so sum(masked) == sum(values) *up to
    floating-point rounding* (large real masks lose low-order bits — a fixed-point/modular
    field would make cancellation exact and give information-theoretic hiding, which uniform
    real masks do not). The whole exchange runs in this one process, which sees every raw value,
    and a value far above the mask range is visible in its share. Requires >= 2 parties."""
    n = len(values)
    if n < 2:
        raise ValueError("secure_sum needs at least two parties to hide individual values")
    R = 1.0e6                                          # mask magnitude >> typical values
    masked = list(map(float, values))
    for i in range(n):
        for j in range(i + 1, n):
            m = rng.uniform(-R, R)
            masked[i] += m                             # party i adds the shared mask
            masked[j] -= m                             # party j subtracts it -> cancels in the sum
    return sum(masked), masked


class DPAccountant:
    """One in-memory ε budget under basic sequential composition. No site key, no persistence:
    a per-site budget is one accountant per site, kept by the caller for the site's lifetime."""

    def __init__(self, epsilon_budget: float):
        if not _is_finite_real(epsilon_budget) or epsilon_budget < 0:
            raise ValueError(f"epsilon_budget must be a finite real number >= 0; got {epsilon_budget!r}")
        self.epsilon_budget = float(epsilon_budget)
        self.spent = 0.0

    def remaining(self) -> float:
        return self.epsilon_budget - self.spent

    def spend(self, epsilon: float) -> None:
        """Debit ε, or raise PrivacyBudgetExceeded when it does not fit. ε must be a finite real
        >= 0 (a NaN used to set spent=nan, after which every later spend passed). The slack is
        relative (1e-9 of the budget) so float rounding in a sum of spends that exactly fills the
        budget is not refused, while a zero budget admits nothing."""
        if not _is_finite_real(epsilon) or epsilon < 0:
            raise ValueError(f"epsilon must be a finite real number >= 0; got {epsilon!r}")
        if self.spent + epsilon > self.epsilon_budget * (1.0 + 1e-9):
            raise PrivacyBudgetExceeded(
                f"query needs ε={epsilon}, only {self.remaining():.4f} of the budget remains")
        self.spent += float(epsilon)

    def release_mean(self, values, epsilon: float, bounds, rng) -> float:
        """Release the Laplace-noised mean, debiting ε — but only for a VALID, affordable query:
        the whole query is validated first (`_validate_query`, ValueError), then ε is spent
        (PrivacyBudgetExceeded), then the noise is drawn from the validated values, so a malformed
        or unaffordable query burns nothing."""
        vals, lo, hi = _validate_query(values, epsilon, bounds, rng)
        self.spend(epsilon)                              # raises on budget before releasing
        return laplace_mean(vals, epsilon, (lo, hi), rng)
