"""Keyless benchmark of the Research Program (architecture/23).

Questions it answers with ground truth (the stub oracle's noiseless `true_value`):
  1. FDR   — of the claims the program PROMOTES, what fraction are false? Reported pooled over
     seeds (total false / total promoted), as the mean over runs of the per-run V/R with its
     standard error (a run with no promotions counts as 0), and as 'bhFDR', the mean over runs of
     the per-run false fraction among entries that reached held-out replication, i.e. were
     BH-supported at some round (a run with no such entries counts as 0). On the structured
     landscape nearly every false claim has a strongly negative effect, so this FDR stays far
     below q even with BH and the held-out replication both removed (measured: max pooled FDR
     0.028); it cannot catch a broken procedure on its own.
  2. NULL arm — an all-null landscape (every candidate has the same true value), where every
     promotion is false: P(>=1 promoted per run) with its Wilson 95% interval, target <= q.
     This is the check that bites: with stream BH replaced by a per-test p <= q cut it rises
     above q.
  3. Power — of the true superiority pairs among the tested ones, how many were found?
  4. Scaling — do more rounds (test-time compute) yield more promoted true claims while
     FDR stays controlled? (the co-scientist "Elo rises with compute" claim, but anchored
     to ground truth instead of a self-judged rating)
  5. Baseline — the same stream judged by naive per-test p<0.05 with NO stream-level BH and
     NO held-out replication: how many false "discoveries" would have been claimed?
  6. --permuted (report only, no effect on the exit code) — each structured run is repeated
     with the oracle itself replaced by one whose values are permuted across the candidates, so
     the BH tests and the held-out replication also run on the permuted values. That arm promotes
     claims that are true under the permuted values; judged against the TRUE values, roughly half
     of them are true by chance, so its yield falls below the true-label arm's by construction.
     The separation of the two yields is expected and does not isolate the proposer's or the
     feedback's contribution.

The seed only renames the candidates (M<seed>-<i>). At rounds=1 every seed tests the same index
pairs; from round 2 on the pairs diverge between seeds, because the generator's EVOLVE step
builds on the claims each seed supported. The structured landscape's values depend on the names,
so seeds also differ in values and noise.

Exit code 1 when the null arm's P(>=1 promoted) point estimate exceeds q or any structured
row's pooled FDR exceeds q; a run that stops for any reason other than its round limit aborts.
--null-only runs only the null arm.

Run: cd phase0 && PYTHONPATH=. python3 eval/benchmark_program.py
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aiscience.discovery.claims import DomainHypothesisGenerator          # noqa: E402
from aiscience.discovery.designer import parse_claim                     # noqa: E402
from aiscience.discovery.simulator import StubSimulator                  # noqa: E402
from aiscience.platform.domains import Domain                            # noqa: E402
from aiscience.platform.program import Budget, ResearchProgram           # noqa: E402


class _FlatSim(StubSimulator):
    """All-null landscape: every candidate has the same true value, so every claim is false."""

    def true_value(self, candidate, objective="quality"):
        return 0.5


class _PermutedSim(StubSimulator):
    """The structured landscape with its values permuted across `cands`: candidate c reports the
    true value of perm[c]. Noise is drawn as usual, keyed on c."""

    def __init__(self, cands, seed: int, **kw):
        super().__init__(**kw)
        shuffled = list(cands)
        random.Random(seed).shuffle(shuffled)
        self._perm = dict(zip(cands, shuffled))

    def true_value(self, candidate, objective="quality"):
        return super().true_value(self._perm.get(candidate, candidate), objective)


def _truth(sim, statement: str) -> bool:
    c = parse_claim(statement)
    return sim.true_value(c["arms"][0], c["objective"]) > sim.true_value(c["controls"][0], c["objective"])


def _program(sim, cands, *, q: float, k: int, reps: int) -> ResearchProgram:
    dom = Domain("chemistry", sim, cands, list(sim.objectives()), "stub")
    return ResearchProgram({"chemistry": dom}, generators=[DomainHypothesisGenerator(dom)], q=q,
                           replicates=reps, k_per_round=k, budget=Budget(evaluations=10 ** 7, seconds=600))


def _run(prog: ResearchProgram, rounds: int):
    res = prog.run("benchmark", rounds=rounds)
    if res.stopped_reason != "rounds":       # a budget/oracle stop would make the rows incomparable
        raise SystemExit(f"benchmark run stopped early: stopped_reason={res.stopped_reason!r} "
                         f"{res.budget_kind or ''} after {res.rounds_run}/{rounds} rounds")
    return res


def run_once(*, seed: int, rounds: int, noise: float, n_cands: int, q: float, k: int, reps: int,
             permute: bool = False) -> dict:
    truth_sim = StubSimulator(noise=noise, landscape="structured")
    cands = [f"M{seed}-{i}" for i in range(n_cands)]                 # the seed only renames candidates
    oracle = _PermutedSim(cands, seed, noise=noise, landscape="structured") if permute else truth_sim
    prog = _program(oracle, cands, q=q, k=k, reps=reps)
    t0 = time.time()
    res = _run(prog, rounds)
    entries = [e for e in prog.ledger.entries.values() if e.p is not None]
    truths = {e.id: _truth(truth_sim, e.statement) for e in entries}  # judged against the TRUE values
    promoted = [e for e in entries if e.status == "promoted"]
    fp = sum(1 for e in promoted if not truths[e.id])
    bh = [e for e in entries if e.holdout_p is not None]             # BH-supported at some round
    bh_fp = sum(1 for e in bh if not truths[e.id])
    true_tested = [e for e in entries if truths[e.id]]
    naive = [e for e in entries if e.p < 0.05]                        # per-test, no BH, no replication
    naive_fp = sum(1 for e in naive if not truths[e.id])
    return {
        "seed": seed, "tested": len(entries), "evaluations": res.evaluations, "seconds": round(time.time() - t0, 2),
        "promoted": len(promoted), "false_promoted": fp, "true_promoted": len(promoted) - fp,
        "fdr": fp / len(promoted) if promoted else 0.0,
        "bh_fdr": bh_fp / len(bh) if bh else 0.0,
        "power": (len(promoted) - fp) / len(true_tested) if true_tested else 0.0,
        "naive_claimed": len(naive), "naive_false": naive_fp,
        "naive_fdr": naive_fp / len(naive) if naive else 0.0,
        "per_1k_evals": 1000.0 * (len(promoted) - fp) / max(1, res.evaluations),
    }


def run_null(seed: int, rounds: int, noise: float, n_cands: int, q: float, k: int, reps: int) -> bool:
    """One research program on the all-null landscape; True when it promoted anything (every
    promotion there is false)."""
    prog = _program(_FlatSim(noise=noise), [f"N{seed}-{i}" for i in range(n_cands)], q=q, k=k, reps=reps)
    _run(prog, rounds)
    return any(e.status == "promoted" for e in prog.ledger.entries.values())


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score 95% interval for a binomial proportion k/n."""
    if n <= 0:
        return 0.0, 1.0
    p = k / n
    den = 1.0 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, mid - half), min(1.0, mid + half)


def null_arm(*, seeds: int, rounds: int, noise: float, n_cands: int, q: float, k: int, reps: int) -> dict:
    hits = sum(run_null(s, rounds, noise, n_cands, q, k, reps) for s in range(seeds))
    lo, hi = wilson(hits, seeds)
    return {"runs": seeds, "rounds": rounds, "any_promoted": hits, "rate": hits / max(1, seeds),
            "wilson_lo": lo, "wilson_hi": hi}


def _mean_se(xs) -> tuple[float, float | None]:
    """Mean and its standard error; the s.e. is None (JSON null) when there is only one value."""
    m = statistics.mean(xs)
    se = statistics.stdev(xs) / math.sqrt(len(xs)) if len(xs) > 1 else None
    return m, se


def _pm(m: float, se: float | None, width: int = 7, dec: int = 3) -> str:
    """'mean±se' for the tables, with 'n/a' for an undefined s.e."""
    return f"{m:>{width}.{dec}f}±{'n/a' if se is None else f'{se:.{dec}f}':<6}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--rounds", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--noise", type=float, default=0.12)
    ap.add_argument("--cands", type=int, default=12)
    ap.add_argument("--q", type=float, default=0.1)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--null-seeds", type=int, default=200, help="runs of the all-null arm (0 skips it)")
    ap.add_argument("--null-rounds", type=int, default=4, help="rounds per all-null run")
    ap.add_argument("--null-only", action="store_true", help="run only the all-null arm")
    ap.add_argument("--permuted", action="store_true",
                    help="also run each structured seed with the oracle's values permuted (report only)")
    ap.add_argument("--json", default="")
    a = ap.parse_args(argv)
    if a.seeds < 1 or a.null_seeds < 0 or a.null_rounds < 1:
        ap.error("--seeds and --null-rounds must be >= 1 and --null-seeds >= 0")
    if a.null_only and a.null_seeds < 1:
        ap.error("--null-only needs --null-seeds >= 1")
    out: dict = {}
    worst = 0.0
    if not a.null_only:
        print(f"Research Program benchmark — structured stub, noise={a.noise}, {a.cands} candidates, "
              f"q={a.q}, k={a.k}/round, replicates={a.reps}, seeds={a.seeds}\n")
        print(f"{'rounds':>6} {'tested':>7} {'evals':>6} {'promoted':>8} {'FDR':>6} {'V/R mean±se':>13} "
              f"{'bhFDR':>6} {'power':>6} {'naive p<.05':>11} {'naiveFDR':>8} {'true/1k ev':>10}")
        permuted = {}
        for r in a.rounds:
            runs = [run_once(seed=s, rounds=r, noise=a.noise, n_cands=a.cands, q=a.q, k=a.k, reps=a.reps)
                    for s in range(a.seeds)]
            agg = {key: statistics.mean(x[key] for x in runs) for key in runs[0] if key != "seed"}
            agg["fdr_mean"], agg["fdr_se"] = _mean_se([x["fdr"] for x in runs])
            agg["fdr_max"] = max(x["fdr"] for x in runs)
            agg["total_promoted"] = sum(x["promoted"] for x in runs)
            agg["total_false"] = sum(x["false_promoted"] for x in runs)
            agg["pooled_fdr"] = agg["total_false"] / max(1, agg["total_promoted"])
            out[r] = agg
            print(f"{r:>6} {agg['tested']:>7.1f} {agg['evaluations']:>6.0f} {agg['promoted']:>8.1f} "
                  f"{agg['pooled_fdr']:>6.3f} {_pm(agg['fdr_mean'], agg['fdr_se'], 6)} "
                  f"{agg['bh_fdr']:>6.3f} {agg['power']:>6.2f} {agg['naive_claimed']:>11.1f} "
                  f"{agg['naive_fdr']:>8.3f} {agg['per_1k_evals']:>10.1f}")
            if a.permuted:
                pruns = [run_once(seed=s, rounds=r, noise=a.noise, n_cands=a.cands, q=a.q, k=a.k, reps=a.reps,
                                  permute=True) for s in range(a.seeds)]
                permuted[r] = {
                    "true_promoted": _mean_se([x["true_promoted"] for x in runs]),
                    "permuted_true_promoted": _mean_se([x["true_promoted"] for x in pruns]),
                    "permuted_promoted": statistics.mean(x["promoted"] for x in pruns),
                }
        print("\nFDR = false promotions / promotions pooled over seeds (target <= q); V/R = the mean over runs "
              "of the per-run false fraction among promotions (a run with no promotions counts as 0); "
              "bhFDR = the mean over runs of the per-run false fraction among entries that reached held-out "
              "replication (a run with no such entries counts as 0). naive = same stream judged per-test "
              "p<0.05 with no BH and no held-out replication.")
        worst = max(v["pooled_fdr"] for v in out.values())
        if a.permuted:
            print("\nPermuted-oracle control (report only, no exit-code effect): the oracle itself is permuted, "
                  "so the BH tests and the held-out replication also run on the permuted values; the permuted "
                  "arm's promotions are judged against the real values, about half of them true by chance, so "
                  "the gap is expected by construction and does not show that the proposer or the feedback "
                  "adds signal. Promoted claims TRUE under the real values, per run (mean ± s.e.):")
            print(f"{'rounds':>6} {'true labels':>14} {'permuted':>14} {'permuted promoted':>18}")
            for r, v in permuted.items():
                (tm, ts), (pm, ps) = v["true_promoted"], v["permuted_true_promoted"]
                print(f"{r:>6} {_pm(tm, ts, dec=2)} {_pm(pm, ps, dec=2)} {v['permuted_promoted']:>18.2f}")
            out["permuted"] = {str(r): v for r, v in permuted.items()}
    null = None
    if a.null_seeds:
        null = null_arm(seeds=a.null_seeds, rounds=a.null_rounds, noise=a.noise, n_cands=a.cands, q=a.q,
                        k=a.k, reps=a.reps)
        out["null"] = null
        print(f"\nNULL arm ({null['runs']} all-null runs, {null['rounds']} rounds each): P(>=1 promoted) = "
              f"{null['any_promoted']}/{null['runs']} = {null['rate']:.3f} "
              f"[Wilson 95% {null['wilson_lo']:.3f}, {null['wilson_hi']:.3f}] "
              f"(every promotion is false; target <= q={a.q})")
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=2, allow_nan=False))
    failed = worst > a.q or (null is not None and null["rate"] > a.q)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
