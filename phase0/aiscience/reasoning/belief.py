"""The Belief / world-model "shape": what the discovery loop optimizes against — a
belief about each candidate **with uncertainty**, not a log of past results.

`Belief` is the Protocol; `SimpleBelief` (per-candidate running mean/variance + UCB)
is the default belief of the Phase 1-3 loops. The generalizing implementations,
`GPBelief` and `EnsembleGPBelief`, live in `discovery/surrogate.py`. The loop also
reads a `generalizes` class attribute (True for the GP beliefs, False here) to decide
whether screening and pool-based acquisition are allowed; that attribute is not part
of the Protocol.

The litmus test: to decide what to do next, callers query a belief-with-uncertainty
here — never eyeball a list of past results.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Optional, Protocol


@dataclass(frozen=True)
class Estimate:
    mean: float
    std: float                 # uncertainty — the whole point
    n: int                     # observations so far


def lead_is_confident(top: Estimate, second: Optional[Estimate], *, margin: float = 0.1,
                      max_std: float = 0.2, z: float = 2.0) -> bool:
    """Early-stop rule shared by every belief: is `top` clearly and certainly ahead of `second`?

    False when top's mean or std is non-finite or its std exceeds `max_std`. With no runner-up
    (`second` None) it needs one observation of top. Otherwise the lead (top.mean - second.mean)
    must be at least `margin` AND at least `z` combined standard deviations,
    z*sqrt(top.std**2 + second.std**2), so an uncertain runner-up blocks the verdict.

    A heuristic for stopping the loop, NOT the A2 statistical gate: it applies no best-of-k
    correction and takes the belief's std at face value, so a confident run can still fail
    the gate."""
    if not (math.isfinite(top.mean) and math.isfinite(top.std)) or top.std > max_std:
        return False
    if second is None:
        return top.n > 0
    if not (math.isfinite(second.mean) and math.isfinite(second.std)):
        return False
    lead = top.mean - second.mean
    return lead >= margin and lead >= z * math.sqrt(top.std ** 2 + second.std ** 2)


class Belief(Protocol):
    def register(self, candidate: str, *, prior_mean: float = 0.0, prior_std: float = 1.0) -> None: ...
    def predict(self, candidate: str) -> Estimate: ...
    def predict_mean(self, candidate: str) -> float: ...     # posterior mean only (cheap; no variance solve)
    def predict_batch(self, candidates: list[str]) -> tuple[list[float], list[float]]: ...  # (means, stds), batched
    def count(self, candidate: str) -> int: ...              # observations so far (no GP solve)
    def similarity(self, a: str, b: str) -> float: ...       # feature similarity in [0,1] (batch diversity)
    def update(self, candidate: str, value: float) -> None: ...
    def most_informative_next(self, *, pool: Optional[Iterable[str]] = None, exclude=()) -> Optional[str]: ...
    def confident_enough(self, *, margin: float = 0.1, max_std: float = 0.2) -> bool: ...


@dataclass
class _State:
    prior_mean: float
    prior_std: float
    n: int = 0
    mean: float = 0.0          # running mean (Welford)
    m2: float = 0.0            # running sum of squared deviations from the mean


@dataclass
class SimpleBelief:
    """Per-candidate Normal belief, no information shared between candidates.

    Before any observation predict() returns the registered prior. From the first
    observation the mean is the sample mean (the prior mean is discarded); the std is
    prior_std/sqrt(2) at n=1 and the sample standard error s/sqrt(n) afterwards.

    `most_informative_next` is a plain UCB argmax (mean + exploration·std) over the
    pool, with no filter on uncertainty, so it can return a well-measured leader."""
    generalizes = False                # per-candidate: predicts a flat prior for UNSEEN candidates
    exploration: float = 1.0
    _c: dict[str, _State] = field(default_factory=dict)

    def register(self, candidate: str, *, prior_mean: float = 0.0, prior_std: float = 1.0) -> None:
        self._c.setdefault(candidate, _State(prior_mean=prior_mean, prior_std=max(prior_std, 1e-6)))

    def predict(self, candidate: str) -> Estimate:
        s = self._c.get(candidate)
        if s is None:
            return Estimate(0.0, 1.0, 0)
        if s.n == 0:
            return Estimate(s.prior_mean, s.prior_std, 0)
        # SEM = s/√n with Bessel-corrected s² = m2/(n-1), i.e. √(m2/(n-1)/n). The plug-in
        # √(popvar/n) understated SE by √((n-1)/n), inflating the A2 gate's t-statistic.
        # m2 is accumulated with Welford's update, so it does not cancel for large offsets or
        # low noise (sumsq/n - mean² gave std 0 for [1e8+1, 1e8+2, 1e8+3]) or overflow.
        # n==1: no sample spread exists yet, so fall back to a shrunk prior SE (prior_std/√2).
        std = math.sqrt(max(s.m2, 0.0) / (s.n - 1) / s.n) if s.n > 1 else s.prior_std / math.sqrt(s.n + 1)
        return Estimate(s.mean, std, s.n)

    def predict_mean(self, candidate: str) -> float:
        return self.predict(candidate).mean        # already O(1); kept for interface parity

    def predict_batch(self, candidates: list[str]) -> tuple[list[float], list[float]]:
        # per-candidate predict is already O(1) here; provide the batched signature for Protocol
        # parity so a caller can rank any Belief through one call (GPBelief batches into matmuls).
        es = [self.predict(c) for c in candidates]
        return [e.mean for e in es], [e.std for e in es]

    def count(self, candidate: str) -> int:
        s = self._c.get(candidate)
        return s.n if s else 0

    def similarity(self, a: str, b: str) -> float:
        return 0.0                                 # no feature space -> diversity is an automatic no-op

    def update(self, candidate: str, value: float) -> None:
        value = float(value)
        if not math.isfinite(value):
            return                                  # reject a poisoned (NaN/inf) observation
        s = self._c.setdefault(candidate, _State(prior_mean=value, prior_std=1.0))
        s.n += 1
        d = value - s.mean
        s.mean += d / s.n
        s.m2 += d * (value - s.mean)

    def most_informative_next(self, *, pool: Optional[Iterable[str]] = None, exclude=()) -> Optional[str]:
        """Highest-UCB candidate: argmax of mean + exploration*std over the pool.
        A still-uncertain candidate outranks a confidently-known one of equal mean,
        but there is no uncertainty filter: a leader whose mean dominates is
        returned even when it is already well measured. `pool` restricts the
        ranking to the caller's live candidates — the belief remembers every key it
        was ever asked about, including ones the loop has since pruned. `exclude`
        skips blacklisted (dead) candidates."""
        best, best_ucb = None, -math.inf
        for cand in (self._c if pool is None else pool):
            if cand in exclude:
                continue
            e = self.predict(cand)
            ucb = e.mean + self.exploration * e.std
            if ucb > best_ucb:
                best, best_ucb = cand, ucb
        return best

    def confident_enough(self, *, margin: float = 0.1, max_std: float = 0.2) -> bool:
        """`lead_is_confident` over the two best TESTED candidates (n>0; an untested prior
        never decides). An early-stop heuristic, not the A2 statistical gate."""
        ranked = sorted([c for c in self._c if self._c[c].n > 0],
                        key=lambda c: self.predict(c).mean, reverse=True)
        if not ranked:
            return False
        return lead_is_confident(self.predict(ranked[0]),
                                 self.predict(ranked[1]) if len(ranked) > 1 else None,
                                 margin=margin, max_std=max_std)
