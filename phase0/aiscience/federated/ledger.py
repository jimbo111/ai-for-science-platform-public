"""Cumulative cross-site / cross-sweep FDR control (the deferred A2 durability item).

Phase-2 `portfolio_fdr` controls the false-discovery rate within one sweep. A
federation pools asserted discoveries from many sites across many sessions — testing
M sites × K sweeps at the per-sweep rate manufactures false discoveries in proportion
to the cumulative count (item A2 in architecture/11). The `CumulativeFDRLedger` is the
persistent FDR family: every tested claim's within-site-corrected p-value is
accumulated, and Benjamini-Hochberg (or Benjamini-Yekutieli for dependence='arbitrary')
is applied over the whole family of distinct claims.

Semantics: the promoted set is BH recomputed over the full accumulated family, a
*snapshot*, so a claim's membership can change as the family grows
(BH rejections are not monotone under accrual). Irrevocable online promotion is the
separate `online_fdr.OnlineFDRLedger` (LORD++), used by `FederatedFrontier(online=True)`
and `cli federated --online`.

Re-discovery of the same claim at another site is one hypothesis (corroboration), not
two comparisons. `submit` stores {min_p, sum_lnp, count, pvalue} per claim and combines
the per-site p-values by the ledger's `dependence`:
  - 'independent' (default): Fisher's method, X = −2·Σ ln p_i ~ χ²(2R) under the null.
    Corroboration strengthens a claim (more confirming sites → smaller combined p).
    Fisher's p is valid only when the per-site tests of one claim are independent. That is
    a precondition the caller must guarantee; nothing here checks it. With duplicated
    evidence it fails badly: P(Fisher(p, p, p) <= 0.05) = 0.122 for a uniform null p.
    (FederatedCampaign gives each in-process site its own seed blocks so the keyless
    simulation does not reuse one noise draw across sites; real sites that share an
    assay, a protocol or an oracle are the dependent case.)
  - 'arbitrary': per-claim Bonferroni, min(1, R·min p_i), valid under any dependence
    between a claim's site reports, and BY across claims. Corroboration cannot make a
    claim stronger than its best report (power drops for truly independent sites).
BH (or BY) over the distinct-claim family then controls FDR <= q when every claim's
combined p is valid. Non-finite or non-positive p-values are coerced to 1.0 ("no
evidence") on entry, so a NaN can never poison a claim_id. Loading (`from_dict` / `load`)
validates every claim, refuses a state `submit` cannot produce (see `_validate`) and, for
'arbitrary' files, recomputes each corroborated claim's p with the Bonferroni rule.
Saving is atomic. stdlib only — keyless.
"""
from __future__ import annotations

import json
import math
import numbers

from ..discovery.governance import benjamini_hochberg
from ._persist import atomic_write_json


def _is_real(x) -> bool:
    """A real number that is not a bool and not a numeric string."""
    return isinstance(x, numbers.Real) and not isinstance(x, bool)


def _check_level(name: str, v) -> None:
    """An FDR level must be a real number in (0, 1): a string such as '0.05' used to pass
    float(v) here and then fail inside BH, after every site had already run."""
    if not _is_real(v):
        raise ValueError(f"{name} must be a real number in (0,1); got {v!r}")
    if not (0.0 < float(v) < 1.0):              # an out-of-range target voids FDR control
        raise ValueError(f"{name} must be in (0,1); got {v!r}")


def _fisher_combined_p(sum_lnp: float, count: int) -> float:
    """Fisher's method: combined p for `count` INDEPENDENT tests of one claim.
    X = −2·Σ ln p_i ~ χ²(2·count) under H0; the survival function P(χ²(2k) > X) has an exact closed
    form for the even df=2k: e^{−X/2}·Σ_{i=0}^{k−1} (X/2)^i / i!. count=1 returns the single p
    unchanged. Computed in log-space for numerical stability, floored to [1e-12, 1] (matches _clean)."""
    if count <= 1:
        return min(1.0, max(1e-12, math.exp(sum_lnp)))       # exp(ln p) == p
    half = -sum_lnp                                          # X/2 = −Σ ln p_i ≥ 0
    if half <= 0.0:
        return 1.0                                           # all p_i == 1 -> no evidence
    log_half = math.log(half)
    log_terms = []
    log_fact = 0.0
    for i in range(count):
        if i > 0:
            log_fact += math.log(i)
        log_terms.append(i * log_half - log_fact)
    m = max(log_terms)
    log_sum = m + math.log(sum(math.exp(lt - m) for lt in log_terms))
    return min(1.0, max(1e-12, math.exp(-half + log_sum)))


def _clean(p) -> float:
    """Coerce a p-value into (0, 1]. An invalid p (non-finite, or p<=0, since a real p-value is
    strictly positive) maps to 1.0 ('no evidence'). Flooring p<=0 to 1e-12 instead would leave it
    below (1/n)·q for any realistic family, an unconditional BH promotion from a buggy or hostile
    input. A valid tiny p (e.g. 1e-15) is kept strong and floored off exact 0 only for BH safety,
    matching statistical_gate's floor."""
    p = float(p)
    if not math.isfinite(p) or p <= 0.0:
        return 1.0
    return min(1.0, max(1e-12, p))


class CumulativeFDRLedger:
    def __init__(self, q: float = 0.05, dependence: str = "independent"):
        _check_level("q", q)
        if dependence not in ("independent", "arbitrary"):
            raise ValueError(
                f"unknown dependence={dependence!r}; choose 'independent' or 'arbitrary' (BY).")
        self.q = q
        self.dependence = dependence
        # claim_id -> {"min_p", "sum_lnp", "count", "pvalue", **meta}; pvalue is the combined p:
        # Fisher for 'independent', Bonferroni (count * min_p) for 'arbitrary' (see _combine).
        self.claims: dict[str, dict] = {}

    def _combine(self, sum_lnp: float, min_p: float, count: int) -> float:
        """The combined p of a claim reported `count` (>= 2) times: Fisher's method under
        'independent' (valid only for independent per-site tests), per-claim Bonferroni
        min(1, count * min_p) under 'arbitrary' (valid under any dependence)."""
        if self.dependence == "arbitrary":
            return min(1.0, count * min_p)
        return _fisher_combined_p(sum_lnp, count)

    def submit(self, claim_id: str, pvalue: float, **meta) -> None:
        """Add (or corroborate) a tested claim into the cumulative family. Re-submitting an existing
        claim_id counts it once: sum_lnp, min_p and count accumulate in both modes, and the combined
        p is Fisher's (dependence='independent': corroboration strengthens the claim, valid only for
        independent per-site tests) or Bonferroni count * min_p (dependence='arbitrary': valid under
        any dependence, corroboration never makes the claim stronger than its best report)."""
        prev = self.claims.get(claim_id)
        p = _clean(pvalue)
        ln_p = math.log(p)
        # accumulate Σ ln p_i for Fisher; reconstruct a best-effort sum for a pre-Fisher loaded claim.
        prev_sum = prev.get("sum_lnp", math.log(prev["min_p"])) if prev else 0.0
        sum_lnp = prev_sum + ln_p
        min_p = min(p, prev["min_p"]) if prev else p
        count = (prev["count"] + 1) if prev else 1
        # a single submission stores its own (cleaned) p exactly — no exp(ln p) round-trip error.
        combined = p if count == 1 else self._combine(sum_lnp, min_p, count)
        base = dict(prev or {})
        base.update(meta)
        base.update({"min_p": min_p, "sum_lnp": sum_lnp, "count": count, "pvalue": combined})
        self.claims[claim_id] = base

    def _decide(self):
        ids = list(self.claims)
        pvals = [self.claims[c]["pvalue"] for c in ids]
        rejected = benjamini_hochberg(pvals, self.q, dependence=self.dependence)
        return ids, pvals, rejected

    def promoted(self) -> set:
        """Claim ids the cumulative FDR procedure currently rejects (= shared frontier)."""
        ids, _, rejected = self._decide()
        return {c for c, r in zip(ids, rejected) if r}

    def verdict(self) -> dict:
        ids, pvals, rejected = self._decide()
        promoted = [c for c, r in zip(ids, rejected) if r]
        # the largest promoted p, unrounded (rounding printed any threshold below 5e-7 as 0.0, the
        # old "nothing promoted" value); None when nothing is promoted
        thr = max((self.claims[c]["pvalue"] for c in promoted), default=None)
        if self.dependence == "arbitrary":
            method = ("Benjamini-Yekutieli (arbitrary dependence) cumulative step-up FDR over the "
                      "federated family, per-claim Bonferroni (R x min p) combination")
        else:
            method = ("Benjamini-Hochberg cumulative step-up FDR over the federated family, "
                      "per-claim Fisher combination (independent site tests)")
        return {
            "n": len(ids), "q": self.q, "dependence": self.dependence,
            "n_promoted": len(promoted), "promoted": sorted(promoted),
            "threshold": thr, "method": method,
        }

    # ---- durability (this IS the durability layer the A2 caveat deferred to) ----
    def to_dict(self) -> dict:
        return {"q": self.q, "dependence": self.dependence, "claims": self.claims}

    @classmethod
    def from_dict(cls, data) -> "CumulativeFDRLedger":
        """Rebuild a ledger from `to_dict()` output, refusing a state `submit` cannot produce. The
        claim entries are copied. For dependence='arbitrary' every claim with count > 1 gets
        pvalue = min(1, count * min_p), so a file written while that mode still used Fisher is
        brought to the Bonferroni rule."""
        if not isinstance(data, dict):
            raise ValueError(f"ledger state must be a JSON object; got {type(data).__name__}")
        if "q" not in data:
            raise ValueError("ledger state has no 'q'")
        claims = data.get("claims", {})
        if not isinstance(claims, dict):
            raise ValueError(f"ledger 'claims' must be a JSON object; got {type(claims).__name__}")
        led = cls(q=data["q"], dependence=data.get("dependence", "independent"))
        led.claims = claims
        led._validate()
        led.claims = {c: dict(e) for c, e in claims.items()}
        if led.dependence == "arbitrary":
            for e in led.claims.values():
                if e["count"] > 1:
                    e["pvalue"] = min(1.0, e["count"] * e["min_p"])
        return led

    def _validate(self) -> None:
        """Raise ValueError naming the claim and field unless every claim is a state `submit` can
        reach: pvalue and min_p finite reals in (0, 1]; count an int >= 1; a single submission
        stores pvalue == min_p; sum_lnp (absent in pre-Fisher files, which stay valid) lies between
        count*ln(min_p) and ln(min_p), and, for dependence='independent', the stored pvalue is not
        smaller than the Fisher p that (sum_lnp, count) imply. ('arbitrary' needs no such check:
        from_dict recomputes its pvalue from count and min_p.) A stored p of -0.5 or a forged
        sum_lnp used to load and promote."""
        for cid, e in self.claims.items():
            def bad(field, why, cid=cid):
                return ValueError(f"ledger claim {cid!r}: field {field!r} {why}")
            if not isinstance(e, dict):
                raise bad("(entry)", f"must be a JSON object; got {type(e).__name__}")
            for field in ("pvalue", "min_p"):
                if field not in e:
                    raise bad(field, "is missing")
                v = e[field]
                if not _is_real(v) or not math.isfinite(v) or not (0.0 < v <= 1.0):
                    raise bad(field, f"must be a finite real number in (0, 1]; got {v!r}")
            count = e.get("count")
            if not isinstance(count, int) or isinstance(count, bool) or count < 1:
                raise bad("count", f"must be an integer >= 1; got {count!r}")
            if count == 1 and e["pvalue"] != e["min_p"]:
                raise bad("pvalue", f"must equal min_p={e['min_p']!r} for a single submission; "
                                    f"got {e['pvalue']!r}")
            if "sum_lnp" in e:
                s, ln_min = e["sum_lnp"], math.log(e["min_p"])
                if not _is_real(s) or not math.isfinite(s) or not (
                        count * ln_min - 1e-9 <= s <= ln_min + 1e-9):
                    raise bad("sum_lnp", f"must lie in [count*ln(min_p), ln(min_p)] = "
                                         f"[{count * ln_min!r}, {ln_min!r}]; got {s!r}")
                if count >= 2 and self.dependence == "independent":
                    implied = _fisher_combined_p(s, count)
                    if e["pvalue"] < implied * (1.0 - 1e-6):
                        raise bad("pvalue", f"is smaller than the Fisher p {implied!r} its "
                                            f"sum_lnp and count imply; got {e['pvalue']!r}")

    def save(self, path) -> None:
        atomic_write_json(path, self.to_dict())

    @classmethod
    def load(cls, path) -> "CumulativeFDRLedger":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)
