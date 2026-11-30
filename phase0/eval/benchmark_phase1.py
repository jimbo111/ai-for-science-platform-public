"""Phase 1 benchmark of the discovery loop.

Measures, over many randomized trials (keyless, StubSimulator landscapes):
  A. Sample efficiency: active-learning loop vs uniform allocation (simple regret + hit rate).
  B. Surrogate ablation: independent belief vs GP.
  C. Generation: rank-only vs guided search (best true value found).
  D. Governance: the A2 gate's per-run Type I rate on NULL landscapes (12-candidate pools, where
     Bonferroni saturates it, and a 2-candidate pool with 2 replicates per leader, where the tail
     approximation matters), its power on a clear winner, and the portfolio false-promotion rate
     of the real campaign path.
  E. Multi-objective: Pareto-front size + hypervolume vs a random baseline.
  F-H. Structured-oracle regret, surrogate-screened generation and batch diversity.

Arms are paired (same pool per trial); comparisons print the paired mean difference ± 1.96 SE
across trials, and rates print a 95% Wilson interval.

  PYTHONPATH=. python3 eval/benchmark_phase1.py
"""
from __future__ import annotations

import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aiscience.discovery.loop import DiscoveryLoop                         # noqa: E402
from aiscience.discovery.simulator import StubSimulator                    # noqa: E402
from aiscience.discovery.surrogate import GPBelief, HashFeaturizer         # noqa: E402


def _gp():
    return GPBelief(HashFeaturizer(128), noise=0.05)


def wilson(k, n, z=1.96):
    """95% Wilson score interval (lo, hi) for k successes out of n."""
    if n <= 0:
        return (math.nan, math.nan)
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, mid - half), min(1.0, mid + half))


def rate(k, n):
    lo, hi = wilson(k, n)
    return f"{k / n:.1%} [95% CI {lo:.1%}, {hi:.1%}]"


def paired(a, b):
    """'mean(a - b) ± 1.96 SE' over paired per-trial values (a and b from the same pools)."""
    d = [x - y for x, y in zip(a, b)]
    n = len(d)
    m = sum(d) / n
    se = math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1) / n) if n > 1 else math.inf
    ties = sum(1 for x in d if abs(x) < 1e-12)
    return f"{m:+.4f} ± {1.96 * se:.4f} (n={n}, {ties} exact ties)"


def uniform_allocation(sim, pool, budget, replicates):
    """Baseline: spend `budget` evaluations spread uniformly over the pool, `replicates` at a time,
    cycling through it in the order given (nothing shuffles it; the pools here are generated in an
    order unrelated to value). Best by observed mean."""
    obs, n, seed = {}, 0, 0
    order = list(pool)
    i = 0
    while n < budget:
        c = order[i % len(order)]; i += 1            # cycle in the given (generation) order
        vals = obs.setdefault(c, [])
        for _ in range(replicates):
            seed += 1
            vals.append(sim.evaluate(c, objective="quality", seed=seed)); n += 1
            if n >= budget:
                break
    return max(obs, key=lambda c: sum(obs[c]) / len(obs[c]))


def regret(sim, pool, best):
    tb = max(sim.true_value(c, "quality") for c in pool)
    return tb - sim.true_value(best, "quality"), (sim.true_value(best, "quality") == tb)


def section_A_B(trials=40, M=24):
    print("== A/B. Sample efficiency + surrogate (regret@budget, hit-rate; lower regret = better) ==")
    rng = random.Random(0)
    agg = {"uniform": [], "loop-independent": [], "loop-gp": []}
    hits = {k: 0 for k in agg}
    for t in range(trials):
        pool = [f"t{t}-c{rng.randint(0,99999)}" for _ in range(M)]
        sim = StubSimulator(noise=0.12)
        d = DiscoveryLoop(sim, replicates=2).run(list(pool), objective="quality",
                                                 rounds=5, batch=6, seed0=0, early_stop=False)
        budget = d.evaluations
        r, hit = regret(sim, pool, d.best); agg["loop-independent"].append(r); hits["loop-independent"] += hit
        dg = DiscoveryLoop(sim, replicates=2, belief_factory=_gp).run(
            list(pool), objective="quality", rounds=5, batch=6, seed0=0, early_stop=False)
        r, hit = regret(sim, pool, dg.best); agg["loop-gp"].append(r); hits["loop-gp"] += hit
        rb = uniform_allocation(sim, pool, budget, 2)
        r, hit = regret(sim, pool, rb); agg["uniform"].append(r); hits["uniform"] += hit
    for k in ("uniform", "loop-independent", "loop-gp"):
        a = agg[k]
        print(f"   {k:18} mean regret={sum(a)/len(a):.4f}  hit-rate={rate(hits[k], trials)}")
    print("   paired regret difference (negative = first arm better):")
    print(f"     loop-independent - uniform   {paired(agg['loop-independent'], agg['uniform'])}")
    print(f"     loop-gp - uniform            {paired(agg['loop-gp'], agg['uniform'])}")
    print(f"     loop-gp - loop-independent   {paired(agg['loop-gp'], agg['loop-independent'])}")


def section_C(trials=30, seed_M=6):
    print("\n== C. Generation: rank-only vs guided search (best TRUE value found; higher = better) ==")
    from aiscience.discovery.generators import StringMutationGenerator
    rng = random.Random(1)
    none_b, gen_b = [], []
    for t in range(trials):
        pool = [f"g{t}-s{rng.randint(0,99999)}" for _ in range(seed_M)]
        sim = StubSimulator(noise=0.05)
        d0 = DiscoveryLoop(sim, replicates=2).run(list(pool), objective="quality",
                                                  rounds=5, batch=5, early_stop=False)
        d1 = DiscoveryLoop(sim, replicates=2, generator=StringMutationGenerator(), generate_k=8).run(
            list(pool), objective="quality", rounds=5, batch=5, early_stop=False)
        none_b.append(sim.true_value(d0.best, "quality")); gen_b.append(sim.true_value(d1.best, "quality"))
    print(f"   rank-only       best true value (avg)={sum(none_b)/len(none_b):.4f}")
    print(f"   +guided search  best true value (avg)={sum(gen_b)/len(gen_b):.4f}  "
          f"(improved in {sum(1 for a,b in zip(none_b,gen_b) if b>a+1e-9)}/{trials} trials)")


class _FlatNull(StubSimulator):
    def true_value(self, c, objective="quality"):
        return 0.5


def small_pool_null_hits(trials=2000, seed=4):
    """Small-pool null arm: count runs with p_bonferroni <= 0.05 on a flat landscape with 2
    candidates and 2 replicates each. rounds=1 keeps exactly 2 measurements per leader, so the
    Welch df is ~1-2, Bonferroni(k=2) does not saturate the gate, and the t-vs-normal tail matters:
    the rate is ~0.19 with a normal tail and at or below 0.05 with the Student-t tail. (With more
    rounds both candidates are re-measured every round, reach 10 replicates, and the tail
    approximation barely shows.)"""
    rng = random.Random(seed)
    hits = 0
    for t in range(trials):
        pool = [f"z{t}-{rng.randint(0, 99999)}" for _ in range(2)]
        d = DiscoveryLoop(_FlatNull(noise=0.12), replicates=2).run(pool, objective="quality",
                                                                   rounds=1, early_stop=False)
        hits += d.stat_gate.get("p_bonferroni", 1.0) <= 0.05
    return hits


def section_D(null_trials=80, spike_trials=40, small_trials=2000):
    print("\n== D. Governance: the A2 gate's Type I rate and power ==")
    class Flat(StubSimulator):
        def true_value(self, c, objective="quality"): return 0.5
    class Spike(StubSimulator):
        def true_value(self, c, objective="quality"): return 0.95 if c.endswith("WIN") else 0.2
    rng = random.Random(2)
    rejected = 0                                            # each all-null run makes ONE claim
    for t in range(null_trials):
        pool = [f"n{t}-{rng.randint(0,99999)}" for _ in range(12)]
        d = DiscoveryLoop(Flat(noise=0.12), replicates=2).run(list(pool), objective="quality",
                                                              rounds=4, early_stop=False)
        rejected += (not d.stat_gate["pass"])
    passed = 0
    for t in range(spike_trials):
        pool = [f"s{t}-{rng.randint(0,99999)}" for _ in range(11)] + [f"s{t}-WIN"]
        d = DiscoveryLoop(Spike(noise=0.04), replicates=4).run(list(pool), objective="quality",
                                                              rounds=5, early_stop=False)
        passed += d.stat_gate["pass"] and d.best.endswith("WIN")
    small_hits = small_pool_null_hits(small_trials)
    print(f"   null false-pass rate (Type I / FWER), 12 candidates x 2 replicates, 4 rounds = "
          f"{rate(null_trials - rejected, null_trials)}")
    print("     (one claim per run; Bonferroni over 12 candidates saturates this arm, so it cannot "
          "show\n      a mis-calibrated tail)")
    print(f"   null P(p_bonferroni <= 0.05), 2 candidates x 2 replicates, 1 round = "
          f"{rate(small_hits, small_trials)}")
    print("     (want <= 5%; a normal tail instead of Student-t gives ~19% here)")
    print(f"   clear winner    gate-pass rate (power) = {rate(passed, spike_trials)}")

    # PORTFOLIO FDR (A2 / Benjamini-Hochberg) — measured on the REAL campaign path
    # (DiscoveryCampaign.run_cross_domain), not synthetic p-values: across MANY concurrent
    # domains, promoting each at alpha would yield false discoveries ~ alpha*M; BH targets a
    # portfolio FDR <= q. The campaign runs every loop with early_stop=False, so this measures
    # that configuration. Each domain's gate already applies Bonferroni over its 10 candidates
    # (the 12-candidate arm above shows that saturates a null run), so 0 false promotions here is
    # expected and does not by itself test BH.
    from aiscience.discovery.simulator import StubSimulator as _Stub
    from aiscience.platform.campaign import DiscoveryCampaign
    from aiscience.platform.domains import Domain

    class _Flat(_Stub):
        def true_value(self, c, objective="quality"): return 0.5

    class _SpikePF(_Stub):
        def true_value(self, c, objective="quality"): return 0.95 if c == "WIN" else 0.2

    rng2 = random.Random(11)
    null_portfolios, mixed_portfolios, M, q = 60, 40, 10, 0.05
    null_false = 0                                          # portfolios with >=1 false promotion
    for p in range(null_portfolios):
        doms = [Domain(f"f{p}-{i}", _Flat(noise=0.12),
                       [f"{p}-{i}-{rng2.randint(0,99999)}" for _ in range(10)], ["quality"]) for i in range(M)]
        res = DiscoveryCampaign(build_loop=lambda s: DiscoveryLoop(s, replicates=2), rounds=4
                                ).run_cross_domain(doms, objectives={d.name: "quality" for d in doms})
        null_false += any(r.promoted for r in res)
    promoted_real = promoted_false = 0                     # power + FDR on mixed portfolios (1 real + nulls)
    for p in range(mixed_portfolios):
        doms = [Domain(f"win{p}", _SpikePF(noise=0.03), ["WIN"] + [f"w{p}-{i}" for i in range(9)], ["quality"])]
        doms += [Domain(f"n{p}-{i}", _Flat(noise=0.12),
                        [f"m{p}-{i}-{rng2.randint(0,99999)}" for _ in range(10)], ["quality"]) for i in range(M - 1)]
        res = DiscoveryCampaign(build_loop=lambda s: DiscoveryLoop(s, replicates=4), rounds=5
                                ).run_cross_domain(doms, objectives={d.name: "quality" for d in doms})
        promoted_real += any(r.promoted for r in res if r.domain.startswith("win"))
        promoted_false += sum(1 for r in res if r.promoted and r.domain.startswith("n"))
    print(f"   portfolio FDR (BH q={q}, REAL campaign path):")
    print(f"     all-null sweeps with >=1 false promotion = {rate(null_false, null_portfolios)}  "
          f"(want <= {q:.0%})")
    print(f"     mixed sweeps: real winner promoted (power) = {rate(promoted_real, mixed_portfolios)}  "
          f"| false promotions = {promoted_false} total over {mixed_portfolios} sweeps")


def section_E(M=24):
    print("\n== E. Multi-objective: Pareto coverage vs random ==")
    # the stub must DECLARE the objectives it will be asked to optimize — the loop validates
    # requested objectives against sim.objectives(), so a multi-objective
    # benchmark run has to construct the oracle with both axes, not just the default "quality".
    sim = StubSimulator(noise=0.03, objectives=("o1", "o2"))
    pool = [f"mo-{i}" for i in range(M)]
    d = DiscoveryLoop(sim, replicates=3).run(list(pool), objectives=["o1", "o2"], rounds=5, early_stop=False)

    def hv(points):  # 2-D hypervolume vs ref (0,0)
        pts = sorted(points, reverse=True); area = 0.0; prev_y = 0.0
        for x, y in pts:
            if y > prev_y:
                area += x * (y - prev_y); prev_y = y
        return area
    loop_pts = [(sim.true_value(c, "o1"), sim.true_value(c, "o2")) for c, _, _ in d.pareto]
    rnd = random.Random(3)
    rand_sel = rnd.sample(pool, min(len(d.pareto), M))
    rand_pts = [(sim.true_value(c, "o1"), sim.true_value(c, "o2")) for c in rand_sel]
    print(f"   Pareto front size={len(d.pareto)}  hypervolume(loop)={hv(loop_pts):.3f}  "
          f"vs random-subset hypervolume={hv(rand_pts):.3f}")


def section_F(trials=50, M=24):
    """Sample efficiency where the surrogate generalizes: a structured
    (feature-smooth) landscape, the regime cheap/unstructured oracles under-demonstrate.
    Equal-budget regret (fair: the loop tests all seeds in round 0, so 'evals-to-target'
    on a tiny pool penalizes it, so compare at equal budget)."""
    print("\n== F. Sample efficiency on a STRUCTURED oracle (equal budget; lower regret = better) ==")
    rng = random.Random(5)
    gp_r, unif_r = [], []
    for t in range(trials):
        pool = [f"f{t}-{rng.randint(0,99999):05d}" for _ in range(M)]
        sim = StubSimulator(noise=0.05, landscape="structured")
        opt = max(sim.true_value(c, "quality") for c in pool)
        d = DiscoveryLoop(sim, replicates=2, belief_factory=_gp).run(
            list(pool), objective="quality", rounds=5, batch=6, seed0=0, early_stop=False)
        gp_r.append(opt - sim.true_value(d.best, "quality"))
        unif_r.append(opt - sim.true_value(uniform_allocation(sim, pool, d.evaluations, 2), "quality"))
    g, r = sum(gp_r) / trials, sum(unif_r) / trials
    print(f"   loop-gp regret={g:.4f}   uniform-allocation regret={r:.4f}   (n={trials})")
    print(f"   paired loop-gp - uniform = {paired(gp_r, unif_r)}")


def section_G(trials=50, M=8):
    """Surrogate-screened generation (Phase 1.3): over-generate -> cheap GP filter ->
    evaluate only the surrogate's top. Equal oracle budget across arms; the GP's
    predict-unseen is what lets screening pay off (an independent belief can't filter)."""
    print("\n== G. Surrogate-screened generation (best TRUE value at equal budget; higher = better) ==")
    from aiscience.discovery.generators import StringMutationGenerator
    from aiscience.discovery.surrogate import GPBelief, HashFeaturizer
    rng = random.Random(7)

    def arm(pool, gen, sf, gp):
        sim = StubSimulator(noise=0.04, landscape="structured")
        bf = (lambda: GPBelief(HashFeaturizer(128), noise=0.05)) if gp else None
        d = DiscoveryLoop(sim, replicates=2, generator=gen, generate_k=6, screen_factor=sf,
                          belief_factory=bf).run(list(pool), objective="quality", rounds=6,
                                                 batch=6, seed0=0, early_stop=False)
        return sim.true_value(d.best, "quality"), d.evaluations

    rank, unscr, scr, budg = [], [], [], set()
    for s in range(trials):
        # ONE pool per trial, shared by all arms (paired / common-random-numbers): the
        # old code drew a fresh rng pool inside each arm, so the arms were compared on DISJOINT pools
        # (and the first arm() call was dead). Paired pools isolate the treatment effect from pool luck.
        pool = [f"g{s}-{rng.randint(0, 99999):05d}" for _ in range(M)]
        rank_only, b0 = arm(pool, None, 1, True)
        u, b2 = arm(pool, StringMutationGenerator(), 1, True)
        v, b3 = arm(pool, StringMutationGenerator(), 8, True)
        rank.append(rank_only); unscr.append(u); scr.append(v); budg.update({b0, b2, b3})
    print(f"   rank-only (no gen)        best={sum(rank)/trials:.4f}")
    print(f"   gen, unscreened (GP)      best={sum(unscr)/trials:.4f}")
    print(f"   gen, GP-SCREENED (8x)     best={sum(scr)/trials:.4f}   "
          f"(equal oracle budget {sorted(budg)}; n={trials})")
    print("   paired best-value difference (positive = first arm better):")
    print(f"     unscreened - rank-only   {paired(unscr, rank)}")
    print(f"     screened - unscreened    {paired(scr, unscr)}")


def section_H(trials=15, M=10):
    """Batch diversity (q-acquisition): on a MULTIMODAL landscape (several distinct peaks),
    a pure-UCB batch clusters on one region; local penalization spreads it -> more distinct
    peaks explored per round (peak coverage). The best single value is not necessarily higher;
    what this section measures is the number of distinct peaks explored."""
    print("\n== H. Batch diversity on a MULTIMODAL landscape (peak COVERAGE; best value secondary) ==")
    from aiscience.discovery.generators import StringMutationGenerator
    from aiscience.discovery.simulator import _MM_ANCHORS, _features
    from aiscience.discovery.surrogate import GPBelief, HashFeaturizer
    import numpy as np
    rng = random.Random(9)
    anchors_f = [_features(a, 64) for a in _MM_ANCHORS]

    def nearest_peak(c):
        f = _features(c, 64)
        sims = [float(np.dot(f, af) / (np.dot(f, f) + np.dot(af, af) - np.dot(f, af) + 1e-9)) for af in anchors_f]
        return int(np.argmax(sims)) if max(sims) > 0.35 else -1

    def run(pool, div):
        sim = StubSimulator(noise=0.03, landscape="multimodal")
        d = DiscoveryLoop(sim, replicates=2, generator=StringMutationGenerator(), generate_k=6,
                          batch_diversity=div, belief_factory=lambda: GPBelief(HashFeaturizer(128), noise=0.05)
                          ).run(list(pool), objective="quality", rounds=5, batch=6, seed0=0, early_stop=False)
        peaks = {nearest_peak(c) for c, _, _ in d.leaderboard if nearest_peak(c) >= 0}
        return sim.true_value(d.best, "quality"), len(peaks), d.evaluations

    pure_b, div_b, pure_p, div_p, budg = [], [], [], [], set()
    for s in range(trials):
        # ONE seeded pool per trial, shared by both arms (paired): seed a few members
        # near EACH peak so both methods CAN find any peak, then compare on the identical pool.
        pool = []
        for a in _MM_ANCHORS:
            for _ in range(2):
                i = rng.randrange(len(a)); pool.append(a[:i] + rng.choice("amz5AMZ") + a[i + 1:])
        b0, p0, e0 = run(pool, 0.0); b1, p1, e1 = run(pool, 0.8)
        pure_b.append(b0); div_b.append(b1); pure_p.append(p0); div_p.append(p1); budg.update({e0, e1})
    print(f"   pure-UCB     best={sum(pure_b)/trials:.4f}  distinct peaks on board={sum(pure_p)/trials:.2f}")
    print(f"   +diversity   best={sum(div_b)/trials:.4f}  distinct peaks on board={sum(div_p)/trials:.2f}  "
          f"(equal budget {sorted(budg)}; n={trials})")
    print(f"   paired diversity - pure: peaks {paired(div_p, pure_p)}")
    print(f"                            best  {paired(div_b, pure_b)}")


if __name__ == "__main__":
    print("Phase 1 benchmark (StubSimulator, keyless)\n" + "=" * 60)
    section_A_B()
    section_C()
    section_D()
    section_E()
    section_F()
    section_G()
    section_H()
    print("\n(real-chemistry QED metrics: run with AISCI_SIM=rdkit in a venv)")
    print("CAVEAT: the 'structured'/'multimodal' stub landscapes are smooth in the SAME "
          "hashed-n-gram\nbasis the GP surrogate features on, so the GP gains in sections F-H "
          "above are an UPPER BOUND —\nan oracle whose smoothness lies in a different basis than the "
          "featurizer would show a smaller gain.")
