"""Conformal calibration benchmark (Phase 1.4; keyless, stub simulator).

Part 1 (library, `calibrate_belief`), by Monte-Carlo over a known smooth landscape:
  A. the belief's RAW posterior-std band is mis-calibrated — its nominal 90% band does not cover ~90%;
  B. the split-conformal interval is scored against the quantity split conformal guarantees: a
     FRESH 3-replicate noisy mean of an exchangeable test candidate (the calibration targets are
     3-replicate noisy means too). Coverage of the noiseless true value is reported as a second
     column; it is not what the guarantee covers;
  C. the calibration is model-agnostic — it also calibrates the independent belief (wider, because
     that belief cannot generalize).
  Every coverage is a mean over trials ± 1.96 standard errors across trials, and trials skipped
  because no calibrator could be fit are counted. Test candidates come from a later index range
  of the same generator than the training/calibration candidates (`M00160-…` onward).

Part 2 (what the discovery loop reports): `DiscoveryLoop.run` on clear-winner, flat and
random truth tables. The loop's band for `best` is the replicate-residual split-conformal scale
(`calibrate_replicates` over the non-leader candidates). Printed per cell: abstentions, how often a
FRESH measurement of `best` falls in the reported interval (which is clamped to [0, 1]) and within
half-width of the mean of `best`'s replicates, how often the interval contains `best`'s true value,
and the mean half-width divided by the measurement noise sd.

  PYTHONPATH=. python3 eval/benchmark_conformal.py
"""
from __future__ import annotations

import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from aiscience.discovery.conformal import calibrate_belief  # noqa: E402
from aiscience.discovery.loop import DiscoveryLoop  # noqa: E402
from aiscience.discovery.simulator import StubSimulator  # noqa: E402
from aiscience.discovery.surrogate import GPBelief, HashFeaturizer  # noqa: E402
from aiscience.reasoning.belief import SimpleBelief  # noqa: E402

NOISE = 0.05
REPS = 3                       # replicates behind every calibration target and every fresh test mean
TRIALS = 200


def _landscape(seed):
    feat = HashFeaturizer(dim=64, ngram=3)
    w = np.random.RandomState(seed).randn(64)
    rng = random.Random(seed + 1)

    def cand(i):
        return f"M{i:05d}-" + "".join(rng.choice("ABCDEFGH") for _ in range(6))

    def truth(c):
        x = feat.featurize(c)
        x = x / (np.linalg.norm(x) + 1e-9)
        return 1.0 / (1.0 + math.exp(-(x @ w)))
    return feat, truth, cand, rng


def _mean_ci(xs):
    """(mean, 1.96 * standard error) over a list of per-trial values."""
    n = len(xs)
    if n == 0:
        return math.nan, math.nan
    m = sum(xs) / n
    if n < 2:
        return m, math.inf
    var = sum((x - m) ** 2 for x in xs) / (n - 1)
    return m, 1.96 * math.sqrt(var / n)


def _coverage(factory, normalized, trials=TRIALS, n_train=160, n_test=80, z=1.6448536):
    """Per-trial 90% coverage on fresh test candidates.

    Returns a dict of per-trial lists: 'raw' (raw-std band vs a fresh 3-replicate mean),
    'conf' (conformal interval vs a fresh 3-replicate mean: the exchangeable target),
    'conf_truth' (conformal interval vs the noiseless true value), 'raw_w' and 'conf_w' (mean
    half-widths), plus 'skipped' (trials where no finite calibrator could be fit)."""
    out = {"raw": [], "conf": [], "conf_truth": [], "raw_w": [], "conf_w": [], "skipped": 0}
    for t in range(trials):
        feat, truth, cand, rng = _landscape(1000 + t)
        pool = [cand(i) for i in range(n_train + n_test)]
        obs = {}
        for c in pool[:n_train]:
            tv = truth(c)                                   # noiseless and rng-free: once per candidate
            obs[c] = [tv + rng.gauss(0, NOISE) for _ in range(REPS)]
        fit = calibrate_belief(factory(feat), obs, alpha=0.10, normalized=normalized)
        if fit is None or not math.isfinite(fit[0].quantile):
            out["skipped"] += 1
            continue
        cal, predict = fit
        raw_c = conf_c = truth_c = 0
        raw_w = conf_w = 0.0
        for c in pool[n_train:]:
            mu, sd = predict(c)
            tv = truth(c)
            fresh = sum(tv + rng.gauss(0, NOISE) for _ in range(REPS)) / REPS
            lo, hi = cal.interval(mu, sd)
            conf_c += lo <= fresh <= hi
            truth_c += lo <= tv <= hi
            conf_w += (hi - lo) / 2.0
            raw_c += (mu - z * sd) <= fresh <= (mu + z * sd)     # raw-std nominal-90% band
            raw_w += z * sd
        out["raw"].append(raw_c / n_test)
        out["conf"].append(conf_c / n_test)
        out["conf_truth"].append(truth_c / n_test)
        out["raw_w"].append(raw_w / n_test)
        out["conf_w"].append(conf_w / n_test)
    return out


# ---------------------------------------------------------------- part 2: the loop's band

def _truth_table(kind: str, pool: list[str], rng: random.Random) -> dict:
    if kind == "clear-winner":
        t = {c: rng.uniform(0.0, 0.4) for c in pool}
        t[pool[-1]] = 0.95
        return t
    if kind == "flat":
        return {c: 0.5 for c in pool}
    return {c: rng.uniform(0.0, 1.0) for c in pool}          # "random"


class _TableSim(StubSimulator):
    """StubSimulator whose true values come from a fixed table (noise as in the stub). It records
    every measurement it returns, so the benchmark can recompute the mean of `best`'s replicates."""

    def __init__(self, table: dict, noise: float):
        super().__init__(noise=noise)
        self._table = table
        self.seen: dict = {}

    def true_value(self, candidate, objective="quality"):
        return self._table[candidate]

    def evaluate(self, candidate, *, objective="quality", seed=0, fidelity=None):
        v = super().evaluate(candidate, objective=objective, seed=seed, fidelity=fidelity)
        self.seen.setdefault(candidate, []).append(v)
        return v


def loop_band(kind: str, noise: float, runs: int = 60, M: int = 16, replicates: int = 3):
    """Run the loop `runs` times on one truth-table kind; score its reported band for `best`."""
    rng = random.Random(f"{kind}-{noise}")
    fresh_hit = mean_hit = truth_hit = abst = 0
    widths = []
    for r in range(runs):
        pool = [f"{kind[:2]}{r}-{i:02d}" for i in range(M)]
        sim = _TableSim(_truth_table(kind, pool, rng), noise)
        d = DiscoveryLoop(sim, replicates=replicates).run(pool, objective="quality", rounds=3,
                                                          batch=4, seed0=r, early_stop=False)
        cal = d.calibrated
        if cal.get("abstained") or "interval" not in cal:
            abst += 1
            continue
        lo, hi = cal["interval"]
        ys = list(sim.seen[d.best])
        fresh = sim.evaluate(d.best, objective="quality", seed=10 ** 6 + r)   # never used by the loop
        fresh_hit += lo <= fresh <= hi
        mean_hit += abs(fresh - sum(ys) / len(ys)) <= cal["half_width"]
        truth_hit += lo <= sim.true_value(d.best) <= hi
        widths.append(cal["half_width"])
    n = runs - abst
    return {"runs": runs, "abstained": abst,
            "fresh": fresh_hit / n if n else math.nan,
            "fresh_vs_mean": mean_hit / n if n else math.nan,
            "truth": truth_hit / n if n else math.nan,
            "hw_over_noise": (sum(widths) / n) / noise if n else math.nan}


def _pct(m, h):
    return f"{m:6.1%} ±{h:5.1%}"


if __name__ == "__main__":
    print("=" * 78)
    print("PHASE 1.4 — CONFORMAL CALIBRATION BENCHMARK (keyless)")
    print("=" * 78)
    print(f"Part 1: calibrate_belief, {TRIALS} trials, 160 training/calibration + 80 test candidates "
          "per trial.")
    print(f"Target coverage 90%. Calibration targets and test targets are {REPS}-replicate noisy means "
          f"(noise sd {NOISE});")
    print("'raw' = the belief's own posterior-std band (unvalidated); 'conformal' = split-conformal "
          "interval.\nCoverage = mean over trials ± 1.96 SE across trials.\n")
    hdr = (f"{'belief':<19}{'raw cov (fresh)':>17}{'conf cov (fresh)':>18}{'conf cov (truth)':>18}"
           f"{'raw half-w':>11}{'conf half-w':>12}{'skipped':>9}")
    print(hdr)
    res = {}
    for name, factory, norm in (("GP (normalized)", lambda f: (lambda: GPBelief(f)), True),
                                ("independent (abs)", lambda f: (lambda: SimpleBelief()), False)):
        o = _coverage(factory, normalized=norm)
        res[name] = o
        rw, cw = _mean_ci(o["raw_w"])[0], _mean_ci(o["conf_w"])[0]
        print(f"{name:<19}{_pct(*_mean_ci(o['raw'])):>17}{_pct(*_mean_ci(o['conf'])):>18}"
              f"{_pct(*_mean_ci(o['conf_truth'])):>18}{rw:>11.3f}{cw:>12.3f}"
              f"{o['skipped']:>5}/{TRIALS}")
    print("\nReading:")
    for name, o in res.items():
        rc, cc = _mean_ci(o["raw"])[0], _mean_ci(o["conf"])
        rw, cw = _mean_ci(o["raw_w"])[0], _mean_ci(o["conf_w"])[0]
        tighter = (1 - cw / rw) if rw > 0 else math.nan
        print(f"  • {name}: raw band covers {rc:.1%} against a nominal 90%; the conformal interval "
              f"covers\n    {cc[0]:.1%} ± {cc[1]:.1%} of fresh {REPS}-replicate means and is "
              f"{tighter:.0%} tighter than the raw band.")
    print("  • The 'truth' column scores the same interval against the noiseless value; the "
          "guarantee is\n    for the noisy exchangeable target, so a gap between the columns is "
          "expected, not a failure.")
    print("\nScope: marginal coverage for an EXCHANGEABLE candidate. Test candidates are drawn from a "
          "later\nindex range of the same generator than the calibration candidates. The loop's "
          "argmax `best`\nis a selected point (the standing A2 selection caveat); part 2 measures "
          "what the loop reports for it.")

    print("\n" + "-" * 78)
    print("Part 2: DiscoveryLoop's reported band for `best` (replicate-residual split-conformal, 90%)")
    print("16 candidates, 3 replicates, 3 rounds, batch 4, independent belief, 60 runs per cell.")
    print("fresh: a new measurement of `best` falls in the reported (clamped to [0, 1]) interval;")
    print("fresh vs mean: it falls within half-width of the mean of `best`'s replicates (the caveat's "
          "claim);")
    print("truth: the reported interval contains `best`'s true value.\n")
    print(f"{'truth table':<14}{'noise':>7}{'abstained':>11}{'fresh':>9}{'fresh vs mean':>15}"
          f"{'truth':>9}{'half-w / noise':>16}")
    for kind in ("clear-winner", "flat", "random"):
        for noise in (0.05, 0.2):
            b = loop_band(kind, noise)
            print(f"{kind:<14}{noise:>7.2f}{b['abstained']:>7}/{b['runs']:<3}{b['fresh']:>9.1%}"
                  f"{b['fresh_vs_mean']:>15.1%}{b['truth']:>9.1%}{b['hw_over_noise']:>16.2f}")
    print("\nThe band is a single-measurement repeatability scale: half-w / noise stays roughly "
          "constant\nacross truth tables, i.e. it tracks the noise, not the landscape. Where `best` "
          "sits near 1.0\n(clear-winner, random) the reported interval and point are clamped to the "
          "objective's [0, 1]\nrange while a stub measurement is not, so 'fresh' falls below "
          "'fresh vs mean'. `best` is\nselected (A2), so no column is a coverage guarantee for the "
          "winner; 60 runs give about\n±8 points of Monte-Carlo error at 90%.")
    print("=" * 78)
