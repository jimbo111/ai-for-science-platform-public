"""Online FDR control via LORD++ (Ramdas, Yang, Wainwright & Jordan, 2017) — the
irrevocable-promotion upgrade to the snapshot BH ledger.

`CumulativeFDRLedger` re-computes Benjamini-Hochberg over the whole accumulated family,
so its promoted set is a SNAPSHOT that can change as the family grows (a claim promoted
at time t can drop out at t+1). That is statistically valid for a *re-computed view*, but
a federated consortium that announces a discovery to a human CANNOT retract it.

LORD++ tests each claim ONCE, in stream order, at a data-dependent level α_t, and makes an
IRREVOCABLE reject (= promote) decision — while still controlling the FDR of the online
stream. It is an "alpha-investing" rule: it starts with wealth W0 ≤ α, spends α_t on each
test, and earns α back on each rejection, so a run of discoveries funds more sensitive
future tests.

  α_t = γ_t·W0 + (α − W0)·γ_{t−τ1} + α·Σ_{j≥2, τj<t} γ_{t−τj}

where τ1 < τ2 < … are the times of past rejections and {γ_j} is a fixed non-negative
sequence summing to 1 (here γ_j ∝ j^−1.6, normalised). Reject claim t iff p_t ≤ α_t.

Controls FDR ≤ α for INDEPENDENT p-values only; LORD++ carries no guarantee under
positive dependence (PRDS) or arbitrary dependence, which is why `FederatedFrontier` refuses
online=True with dependence='arbitrary'. Promotions are monotone (the set only grows).
stdlib only — keyless.

Persistence: `to_dict`/`from_dict` (and the `save`/`load` file wrappers, used directly only by
tests/test_online_fdr.py) carry alpha, w0, the clock t, the rejection times and the claims;
`from_dict` refuses a state `submit` cannot produce (a reset clock, a promotion above its level).
The product path persists through `FederatedFrontier.save`, which writes {t, rejections, w0}
under "online_state" and rebuilds the ledger with `from_dict` (w0 = alpha/2 when an older file
has none).
"""
from __future__ import annotations

import json
import math
from itertools import pairwise

from ._persist import atomic_write_json
from .ledger import _check_level, _is_real

# γ_j ∝ j^-1.6, normalised so Σ_{j=1}^∞ γ_j = 1. Z = ζ(1.6); approximate by a long partial
# sum plus the integral tail (∫_N^∞ x^-1.6 dx = N^-0.6/0.6), erring slightly LARGE so the
# γ's are if anything conservative (smaller test levels -> FDR stays controlled).
_S = 1.6
_N = 100_000
_Z = sum(1.0 / j ** _S for j in range(1, _N + 1)) + (_N ** -(_S - 1.0)) / (_S - 1.0)


def _gamma(j: int) -> float:
    """The LORD++ discount weight for lag j (γ_j for j>=1, 0 for j<=0)."""
    return (j ** -_S) / _Z if j >= 1 else 0.0


def _clean(p) -> float:
    """Coerce into (0, 1]. An INVALID p — non-finite OR p<=0 — maps to 1.0 ('no evidence'); a p<=0
    floored to 1e-12 would still be an unconditional promotion. A valid tiny p stays strong, floored
    off exact-0 for safety — matches statistical_gate + the snapshot ledger."""
    p = float(p)
    if not math.isfinite(p) or p <= 0.0:
        return 1.0
    return min(1.0, max(1e-12, p))


class OnlineFDRLedger:
    def __init__(self, alpha: float = 0.05, w0: float | None = None):
        _check_level("alpha", alpha)                    # an out-of-range level voids FDR control
        self.alpha = alpha
        # initial wealth 0 < W0 <= alpha; alpha/2 is the standard, robust default.
        if w0 is not None and not _is_real(w0):
            raise ValueError(f"w0 must be a real number in (0, alpha]; got {w0!r}")
        self.w0 = (alpha / 2.0) if w0 is None else float(w0)
        if not (0.0 < self.w0 <= alpha):                # W0>alpha makes alpha_t exceed alpha -> over-rejects
            raise ValueError(f"w0 must be in (0, alpha]={alpha}; got {self.w0!r}")
        self.t = 0                                  # number of tests run (the online clock)
        self.rejections: list[int] = []            # rejection times τ_1 < τ_2 < … (1-based)
        self.claims: dict[str, dict] = {}          # claim_id -> {t, pvalue, alpha_t, promoted, **meta}

    def _alpha_t(self, t: int) -> float:
        """LORD++ test level at time t given the past rejection times."""
        a, w0, rej = self.alpha, self.w0, self.rejections
        level = _gamma(t) * w0
        if rej:
            level += (a - w0) * _gamma(t - rej[0])
            level += a * sum(_gamma(t - tau) for tau in rej[1:])
        return level

    def submit(self, claim_id: str, pvalue: float, **meta) -> bool:
        """Test one claim in stream order and IRREVOCABLY decide. Returns whether it was
        promoted. Re-submitting an already-seen claim_id is a no-op that returns its prior
        decision (the online decision can't be retaken)."""
        if claim_id in self.claims:
            return self.claims[claim_id]["promoted"]
        self.t += 1
        t = self.t
        p = _clean(pvalue)
        level = self._alpha_t(t)
        promoted = p <= level
        if promoted:
            self.rejections.append(t)
        self.claims[claim_id] = {**meta, "t": t, "pvalue": p,
                                 "alpha_t": level, "promoted": promoted}
        return promoted

    def promoted(self) -> set:
        return {c for c, e in self.claims.items() if e["promoted"]}

    def verdict(self) -> dict:
        promoted = sorted(self.promoted())
        return {"n": self.t, "alpha": self.alpha, "w0": self.w0,
                "n_promoted": len(promoted), "promoted": promoted,
                "n_rejections": len(self.rejections),
                "method": "LORD++ online FDR control (irrevocable promotion)"}

    # ---- durability ----
    def to_dict(self) -> dict:
        return {"alpha": self.alpha, "w0": self.w0, "t": self.t,
                "rejections": self.rejections, "claims": self.claims}

    @classmethod
    def from_dict(cls, data) -> "OnlineFDRLedger":
        """Rebuild a ledger from `to_dict()` output (w0 may be absent or None: alpha/2), refusing a
        state `submit` cannot produce. A clock reset to 0 used to load silently and re-open the
        large early test levels (alpha_1 instead of the honest level after t tests)."""
        if not isinstance(data, dict):
            raise ValueError(f"online ledger state must be a JSON object; got {type(data).__name__}")
        for key in ("alpha", "t", "rejections", "claims"):
            if key not in data:
                raise ValueError(f"online ledger state has no {key!r}")
        led = cls(alpha=data["alpha"], w0=data.get("w0"))
        t, rej, claims = data["t"], data["rejections"], data["claims"]
        if not isinstance(claims, dict):
            raise ValueError(f"online ledger 'claims' must be a JSON object; got {type(claims).__name__}")
        if not isinstance(rej, list):
            raise ValueError(f"online ledger 'rejections' must be a list; got {type(rej).__name__}")
        led.t, led.rejections, led.claims = t, list(rej), claims
        led._validate()
        return led

    def _validate(self) -> None:
        """Raise ValueError unless: t is an int >= the number of claims; every claim has a distinct
        int 't' in [1, t], a finite pvalue in (0, 1], a finite alpha_t in (0, alpha] and a bool
        `promoted` equal to (pvalue <= alpha_t); and `rejections` is strictly increasing and equals
        the sorted 't' of the promoted claims."""
        t = self.t
        if not isinstance(t, int) or isinstance(t, bool) or t < len(self.claims):
            raise ValueError(f"online clock 't' must be an integer >= the number of claims "
                             f"({len(self.claims)}); got {t!r}")
        seen: set[int] = set()
        promoted_ts = []
        for cid, e in self.claims.items():
            def bad(field, why, cid=cid):
                return ValueError(f"online ledger claim {cid!r}: field {field!r} {why}")
            if not isinstance(e, dict):
                raise bad("(entry)", f"must be a JSON object; got {type(e).__name__}")
            ct = e.get("t")
            if not isinstance(ct, int) or isinstance(ct, bool) or not (1 <= ct <= t) or ct in seen:
                raise bad("t", f"must be a distinct integer in [1, {t}]; got {ct!r}")
            seen.add(ct)
            p, lvl, prom = e.get("pvalue"), e.get("alpha_t"), e.get("promoted")
            if not _is_real(p) or not math.isfinite(p) or not (0.0 < p <= 1.0):
                raise bad("pvalue", f"must be a finite real number in (0, 1]; got {p!r}")
            if not _is_real(lvl) or not math.isfinite(lvl) or not (0.0 < lvl <= self.alpha):
                raise bad("alpha_t", f"must be a finite real number in (0, alpha={self.alpha}]; "
                                     f"got {lvl!r}")
            if not isinstance(prom, bool) or prom != (p <= lvl):
                raise bad("promoted", f"must equal (pvalue <= alpha_t) = {p <= lvl}; got {prom!r}")
            if prom:
                promoted_ts.append(ct)
        rej = self.rejections
        if any(not isinstance(r, int) or isinstance(r, bool) for r in rej) \
                or any(a >= b for a, b in pairwise(rej)):
            raise ValueError(f"online 'rejections' must be strictly increasing integers; got {rej!r}")
        if rej != sorted(promoted_ts):
            raise ValueError(f"online 'rejections' {rej!r} must equal the times of the promoted "
                             f"claims {sorted(promoted_ts)!r}")

    def save(self, path) -> None:
        atomic_write_json(path, self.to_dict())

    @classmethod
    def load(cls, path) -> "OnlineFDRLedger":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)
