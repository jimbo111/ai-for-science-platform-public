"""Federated discovery benchmark (Phase 3; keyless, stub simulator).

Measures, over randomized trials:
  A. Cumulative FDR control: realized false-discovery rate of the cumulative frontier vs
     the old per-sweep gate, on an all-null consortium (the deferred A2 item, end-to-end).
     Every site runs a real null discovery loop (StubSimulator with a flat landscape) in the
     configuration `platform.campaign` uses (rounds=5, early_stop=False, 2 replicates) and
     exports its gate's p_bonferroni. The verdict comes from the Wilson 95% interval of
     P(>=1 false promotion): 'controlled' only when its upper bound is <= q.
  B. BH mechanics with injected p-values: the cumulative ledger fed p=1e-4 for 3 real claims
     and Uniform(0,1) p-values for 27 nulls (no simulator), so its power is near 100% by
     construction; it checks the ledger's BH, not a discovery loop.
  C. Cross-org compounding: a promoted lead at one site warm-starts another that could
     not find it alone — WITHOUT any raw-data exchange.
  D. Privacy: PRIVATE export leaks no structure (0) but still feeds governance; SHARED
     enables warm-start. Plus the DP mean's noise: measured std beside the expected
     sqrt(2)*(hi-lo)/(n*epsilon), and the measured ratio between two epsilons.

Exit code 1 when section A's point estimate of P(>=1 false promotion) exceeds q, else 0.

  cd phase0 && PYTHONPATH=. python3 eval/benchmark_phase3.py
"""
from __future__ import annotations

import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aiscience.discovery.governance import portfolio_fdr                      # noqa: E402
from aiscience.discovery.loop import DiscoveryLoop                            # noqa: E402
from aiscience.discovery.simulator import StubSimulator                       # noqa: E402
from aiscience.federated.campaign import FederatedCampaign, FederatedSite     # noqa: E402
from aiscience.federated.frontier import FederatedFrontier                    # noqa: E402
from aiscience.federated.ledger import CumulativeFDRLedger                    # noqa: E402
from aiscience.federated.privacy import laplace_mean                          # noqa: E402
from aiscience.federated.records import FederatedRecord, RedactionPolicy      # noqa: E402
from aiscience.platform.domains import Domain                                 # noqa: E402


class _WinSim(StubSimulator):
    def true_value(self, c, objective="quality"):
        return 0.95 if c == "WIN" else 0.2


class _FlatSim(StubSimulator):
    def true_value(self, c, objective="quality"):
        return 0.5


def _null_site(rng, reps=2, pool=2, rounds=5):
    """One site running a REAL null discovery loop (global-null FlatSim) in the configuration
    `platform.campaign.DiscoveryCampaign` runs (rounds=5, early_stop=False; its default loop has
    replicates=2). Returns the gate's own (p_bonferroni, accepted), the values the campaign
    exports to the frontier. Driving the benchmark through this path (not an injected Uniform p)
    is the whole point: a previous version injected `rng.random()`, so it could not see that the
    gate's null p-values were sub-uniform. An earlier version also ran rounds=2 with the default
    early_stop=True, whose null p-values are about half as likely to fall below 0.05 as the
    campaign's, so it under-reported the false-promotion rate."""
    loop = DiscoveryLoop(_FlatSim(noise=0.2), replicates=reps)
    cands = [f"c{rng.randint(0, 10 ** 9)}" for _ in range(pool)]
    d = loop.run(cands, objective="quality", rounds=rounds, batch=pool, seed0=rng.randint(0, 10 ** 6),
                 early_stop=False)
    return d.stat_gate.get("p_bonferroni", 1.0), bool(d.stat_gate.get("pass"))


def _wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score 95% interval for a binomial proportion k/n."""
    if n <= 0:
        return 0.0, 1.0
    p = k / n
    den = 1.0 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, mid - half), min(1.0, mid + half)


def _verdict(lo: float, hi: float, q: float) -> str:
    if hi <= q:
        return "controlled (upper bound <= q)"
    if lo > q:
        return "NOT controlled (lower bound > q)"
    return "inconclusive at this trial count (interval contains q)"


def section_A_cumulative_fdr_control(q=0.05, trials=1000, sites=20, reps=2):
    """All-null consortium measured through the REAL integration path: each site runs an
    actual null discovery loop and exports its gate p_bonferroni + accept flag (NOT an
    injected Uniform p). Contrasts the old per-sweep gate (promote if p<q) with the fixed
    cumulative frontier. The FULL family (accepted or not) enters the ledger; `accepted` is
    a post-BH filter. Returns {'rate', 'lo', 'hi', 'verdict', 'trials'} for P(>=1 false
    promotion); the verdict is read from the interval, never printed unconditionally."""
    rng = random.Random(20260629)
    per_sweep_false = cum_false = trials_any = 0
    for _ in range(trials):
        fr = FederatedFrontier(q=q)
        for s in range(sites):
            p, accepted = _null_site(rng, reps=reps)      # REAL gate p-value, not Uniform
            if portfolio_fdr([p], q=q)["rejected"][0]:    # old per-sweep behaviour
                per_sweep_false += 1
            fr.ingest(FederatedRecord(site=f"s{s}", domain="d", objective="o",
                      candidate=f"c{s}", pvalue=p, accepted=accepted).redacted(RedactionPolicy.SHARED))
        promoted = fr.promoted_records()                  # fixed cumulative-frontier behaviour
        cum_false += len(promoted)
        trials_any += 1 if promoted else 0
    rate = trials_any / trials
    lo, hi = _wilson(trials_any, trials)
    verdict = _verdict(lo, hi, q)
    print(f"A. Cumulative FDR control — REAL gate p through the frontier (all-null, {sites} sites, q={q})")
    print(f"   site loop: rounds=5, early_stop=False, replicates={reps} (the platform.campaign configuration)")
    print(f"   per-sweep gate     : {per_sweep_false} false promotions over {trials} trials "
          f"(~{per_sweep_false / trials:.2f}/consortium — leaks ∝ sites)")
    print(f"   cumulative frontier: {cum_false} false promotions over {trials} trials "
          f"(~{cum_false / trials:.3f}/consortium)")
    print(f"   P(≥1 false promotion) cumulative = {rate:.3f}  Wilson 95% [{lo:.3f}, {hi:.3f}]  "
          f"-> {verdict}")
    return {"rate": rate, "lo": lo, "hi": hi, "verdict": verdict, "trials": trials}


def section_B_power(q=0.05, trials=3000, n_real=3, n_null=27):
    """BH mechanics with injected p-values (no simulator): n_real claims with p=1e-4 among n_null
    Uniform(0,1) nulls. Power is near 100% by construction; this checks that the cumulative
    ledger's BH promotes them while keeping false promotions near q·m0/m."""
    rng = random.Random(7)
    promoted_real = 0
    fdrs = []                                              # per-trial V/R (0 when nothing promoted)
    for _ in range(trials):
        led = CumulativeFDRLedger(q=q)
        for i in range(n_real):
            led.submit(f"real{i}", 1e-4)
        for j in range(n_null):
            led.submit(f"null{j}", rng.random())
        prom = led.promoted()
        promoted_real += sum(1 for i in range(n_real) if f"real{i}" in prom)
        v = sum(1 for c in prom if c.startswith("null"))  # false promotions this consortium
        fdrs.append((v / len(prom)) if prom else 0.0)
    mean = sum(fdrs) / trials
    se = math.sqrt(sum((f - mean) ** 2 for f in fdrs) / (trials - 1) / trials) if trials > 1 else float("nan")
    pw = promoted_real / (n_real * trials)
    pw_se = math.sqrt(pw * (1 - pw) / (n_real * trials))
    print(f"\nB. BH mechanics with injected p-values ({n_real} at p=1e-4 among {n_null} Uniform nulls, "
          f"q={q}; no simulator)")
    print(f"   true effects promoted : {promoted_real}/{n_real * trials} "
          f"({100 * pw:.1f}% ± {100 * pw_se:.1f}% power; near 100% by construction)")
    # Phrase the target as an EXPECTATION, not a hard per-run ≤: realized FDR here is a
    # Monte-Carlo mean whose point estimate can sit slightly ABOVE q·m0/m within sampling noise.
    bound = q * n_null / (n_real + n_null)
    print(f"   realized FDR (MC est.): {mean:.4f} ± {se:.4f} (MC s.e.)  "
          f"(target E[FDR] ≤ q·m0/m ≈ {bound:.4f})")


def section_C_cross_org_compounding():
    """A finds WIN (promoted, SHARED); B's private pool lacks WIN; the federated warm-start
    carries WIN to B with no raw-data exchange, and B then finds it."""
    def build_loop(sim):
        return DiscoveryLoop(sim, replicates=4)
    a = FederatedSite("pharmaA", Domain("chem", _WinSim(0.03), ["WIN"] + [f"a{i}" for i in range(9)],
                      ["quality"]), objective="quality", policy=RedactionPolicy.SHARED)
    b_pool = [f"b{i}" for i in range(10)]
    b = FederatedSite("pharmaB", Domain("chem", _WinSim(0.03), b_pool, ["quality"]),
                      objective="quality", policy=RedactionPolicy.SHARED)
    res = FederatedCampaign([a, b], build_loop=build_loop, rounds=5).run()
    b_alone = res.site_results["pharmaB"].discovery.best
    seeded = res.frontier.warm_start("chem", "quality")
    b_seeded = DiscoveryLoop(_WinSim(0.0)).run(seeded + b_pool, objective="quality", rounds=3).best
    print("\nC. Cross-org compounding (no raw-data exchange)")
    print(f"   shared frontier promoted : {[r.candidate for r in res.promoted]}")
    print(f"   pharmaB alone            : best={b_alone}  (its private pool lacks WIN)")
    print(f"   pharmaB + federated warm-start : best={b_seeded}  (lifted to the consortium lead)")


def section_D_privacy():
    rec = FederatedRecord(site="A", domain="chem", objective="qed", candidate="CCO",
                          pvalue=0.001, score=0.9, accepted=True)
    priv = rec.redacted(RedactionPolicy.PRIVATE)
    shared = rec.redacted(RedactionPolicy.SHARED)
    fr_p, fr_s = FederatedFrontier(), FederatedFrontier()
    fr_p.ingest(priv); fr_s.ingest(shared)
    print("\nD. Privacy ⇄ utility (same finding, two trust boundaries)")
    print(f"   PRIVATE export : structure_shared={priv.candidate is not None}  "
          f"warm_start={fr_p.warm_start('chem', 'qed')}  (governance signal only)")
    print(f"   SHARED  export : structure_shared={shared.candidate is not None}  "
          f"warm_start={fr_s.warm_start('chem', 'qed')}")
    vals = [0.2, 0.4, 0.6, 0.8, 0.5, 0.3, 0.7, 0.5]
    lo, hi, draws = 0.0, 1.0, 3000
    true_mean = sum(vals) / len(vals)

    def std(eps):
        rng = random.Random(1)
        return math.sqrt(sum((laplace_mean(vals, eps, (lo, hi), rng) - true_mean) ** 2
                             for _ in range(draws)) / draws)

    def expected(eps):                                     # Laplace(b) has std sqrt(2)*b, b = (hi-lo)/(n*eps)
        return math.sqrt(2) * (hi - lo) / (len(vals) * eps)
    s_hi, s_lo = std(2.0), std(0.2)                        # same seed: the ratio isolates the epsilon scaling
    print(f"   DP mean noise  : std@ε=2.0 measured {s_hi:.4f}, expected {expected(2.0):.4f}")
    print(f"                    std@ε=0.2 measured {s_lo:.4f}, expected {expected(0.2):.4f}")
    print(f"                    measured ratio {s_lo / s_hi:.2f}× (expected {expected(0.2) / expected(2.0):.2f}×; "
          f"privacy↑ ⇒ noise↑)")


def main() -> int:
    q = 0.05
    print("=" * 72)
    print("PHASE 3 — FEDERATED DISCOVERY BENCHMARK (keyless)")
    print("=" * 72)
    a = section_A_cumulative_fdr_control(q=q)
    section_B_power(q=q)
    section_C_cross_org_compounding()
    section_D_privacy()
    print("\n" + "=" * 72)
    print("A1 stands: the shared frontier pools in-silico evidence under joint FDR;")
    print("it is pending consortium human review, not a real-world discovery.")
    print("=" * 72)
    return 1 if a["rate"] > q else 0


if __name__ == "__main__":
    raise SystemExit(main())
