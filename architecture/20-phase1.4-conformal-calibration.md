# 20 — Phase 1.4: conformal calibration of the belief's uncertainty

Status: design document written 2026-06-30; last revised 2026-11-26. Implemented in
`phase0/aiscience/discovery/conformal.py` and wired into `discovery/loop.py` (`Discovery.calibrated`) and
the CLI; the loop now reports a replicate-residual band for its winner rather than the belief
calibration this note first described. The code is the source of truth.

Limit [11 §A3](11-open-problems-and-limits.md) requires calibrated uncertainty for surrogate
predictions instead of a model-internal standard deviation that nothing checks. This note describes the
split-conformal layer that addresses it and how its use in the discovery loop changed.

## The problem

The discovery loop's `Belief` (independent or GP) reports a posterior standard deviation, and nothing
validated it. Measured on 2026-06-30 on the `GPBelief` of that time (fixed, unfitted Tanimoto kernel,
noise 0.08, signal variance 0.25):

- on unseen candidates the nominal 95% band covered 100%, about 4 times too wide (kernel similarity
  between hashed candidates is low, so the posterior variance stays near the prior);
- on tested candidates the standard deviation was nearly constant at about 0.046 whatever the actual
  error, so it carried almost no information per candidate.

Three decision points consume that standard deviation: UCB acquisition (mean + κ · std), the
`confident_enough` early-stop rule (std ≤ max_std), and the A2 significance gate. The gate's floor of
0.01 on the combined standard error was a stopgap for the same problem. (The gate has since moved to
the larger of the belief's standard deviation and the empirical replicate SEM; see
[18](18-phase1-cost-asymmetric-oracle.md).)

## Split conformal prediction

`phase0/aiscience/discovery/conformal.py` implements split conformal prediction (Vovk et al.; Lei,
G'Sell, Rinaldo, Tibshirani and Wasserman 2018), which gives a distribution-free, finite-sample coverage
guarantee with no assumption on the model:

1. split the tested candidates into a proper-training fold and a calibration fold (a deterministic
   split on a stable hash of the candidate id, so it is the same in every process);
2. fit a fresh belief on the training fold only;
3. let q̂ be the ⌈(n+1)(1−α)⌉-th smallest of the n calibration nonconformity scores;
4. the interval μ(x) ± q̂ (times σ(x) for normalized scores) covers a fresh exchangeable y with
   probability at least 1−α, however mis-scaled the model's own σ is.

There are two score types. Normalized scores, |y − μ| / σ, keep the model's relative uncertainty and
calibrate its scale (used for a generalizing GP). Absolute scores, |y − μ|, are fully model-free (used
for the independent belief, whose σ has no useful shape). With too few calibration points q̂ = +∞: the
calibrator abstains with an infinite interval rather than reporting a falsely narrow one.

The calibration and query candidates must be treated identically. An independent belief returned a
different default for unregistered candidates (mean 0.0) than for registered ones (prior 0.5), which
broke exchangeability and coverage (about 31%). The predictor now registers each candidate on demand so
every candidate gets the same prior; for a GP this changes nothing.

`calibrate_belief(belief_factory, observations, alpha=..., query=...)` returns the calibrator and the
train-fold predictor. A `query` (one id or several) is forced out of the training fold and out of the
score set, so its σ is on the held-out scale that q̂ was calibrated on.

## Evidence

`PYTHONPATH=. python3 eval/benchmark_conformal.py`, part 1, run on 2026-11-26: 200 trials, each with 160
training and calibration candidates and 80 test candidates drawn from a later index range of the same
generator; target coverage 90%. Calibration and test targets are 3-replicate noisy means (noise sd
0.05), and coverage is scored against a fresh 3-replicate mean of each test candidate, the quantity the
guarantee covers. Coverage is the mean over trials ± 1.96 standard errors.

| Belief | Raw-std 90% band | Conformal, fresh mean | Conformal, true value | Raw half-width | Conformal half-width |
|---|---|---|---|---|---|
| GP (normalized scores) | 100.0% ± 0.0% | 89.8% ± 0.8% | 91.7% ± 0.7% | 0.622 | 0.160 (74% narrower) |
| Independent (absolute scores) | 100.0% ± 0.0% | 90.4% ± 0.8% | 91.2% ± 0.8% | 0.822 | 0.337 (59% narrower) |

No trial was skipped. The raw band over-covers at a width that is of little use; the conformal interval
lands on its 90% target for both beliefs and is much narrower. The "true value" column scores the same
interval against the noiseless value, which the guarantee does not cover, so a gap between the two
coverage columns is expected.

Superseded (2026-11-26): the table first published here gave 90.4% (GP) and 88.8% (independent) with
half-widths 0.162 and 0.339, scored against the noiseless value. The benchmark now scores against a fresh
replicate mean, and the GP featurizer has changed since.

## What the loop reports

The loop does not report `calibrate_belief` for its winner. `best` is the argmax of the tested pool, a
selected point, measured with a different replicate count than the calibration candidates and possibly at
pooled fidelities, so a band calibrated on non-selected candidates is not a coverage guarantee for it.
Two earlier versions of the wiring failed on exactly this:

- The band was about 9 times too narrow. q̂ was computed from train-fold scores, but the half-width used
  the full belief's σ for the winner, which for a heavily tested GP winner is near zero (measured coverage
  0.53 against a nominal 0.90). The fix took σ from the train fold.
- The winner could land in the training fold, where the GP's σ collapsed again (per-winner coverage
  0.84–1.00 depending on the hash). The fix forced the winner and runner-up out of training. A
  `lead_is_real` verdict compared their two bands.

Both fixes still applied a band calibrated on other candidates to the selected winner, and on the
default independent belief the band measured mostly the pool's distance from the 0.5 prior rather than
anything about the winner. The loop now reports a measurement-repeatability band instead
(`calibrate_replicates`):

- For every candidate except the two leaders that has at least 2 replicates, the score is
  |y_last − mean(earlier replicates)|, how far one more measurement lands from the mean of the earlier
  ones. q̂ is the absolute split-conformal quantile of these scores at α = 0.1.
- The band is the winner's belief mean ± q̂, clipped (with the point) to the objective's value range
  when the simulator declares one.
- With fewer than ⌈1/α⌉ − 1 = 9 such candidates it abstains. More replicates per candidate do not add
  calibration points.

`Discovery.calibrated` then holds `best`, `point`, `interval`, `half_width`, `value_range`, `quantile`,
`normalized`, `n_calib`, `coverage` and `method` ("absolute split-conformal over held-out replicates"). On
abstention it holds `abstained`, `reason`, `need`, `quantile`, `normalized`, `n_calib`, `coverage` and
`method`. For a generalizing belief the loop also stores the held-out `calibrate_belief` fit under
`surrogate_heldout` as a diagnostic, with no interval for the winner. `lead_is_real` no longer exists.
The CLI prints the band as "calibrated interval" and says when it was clipped; a caveat calls it an error
scale for one more measurement, not a coverage guarantee for the winner's true value; the run log
records `calibrated_interval`, `calibrated_abstained`, `calibrated_method` and, when not abstained,
`calibrated_coverage`. With the bundled 16-molecule library and 3 replicates the loop has 14 calibration
candidates and reports a band (`tests/test_conformal.py::test_default_library_now_gets_an_interval`).

Part 2 of the same benchmark run (2026-11-26) measures this band for `best`: 16 candidates, 3 replicates,
3 rounds, batch 4, independent belief, 60 runs per cell. "Fresh" is how often a new measurement of `best`
falls in the reported (clipped) interval; "fresh vs mean" is how often it falls within the half-width of
the mean of `best`'s replicates; "truth" is how often the interval contains `best`'s true value.

| Truth table | Noise | Abstained | Fresh | Fresh vs mean | Truth | Half-width / noise |
|---|---|---|---|---|---|---|
| Clear winner | 0.05 | 0/60 | 76.7% | 98.3% | 100.0% | 2.49 |
| Clear winner | 0.20 | 0/60 | 58.3% | 93.3% | 100.0% | 2.33 |
| Flat | 0.05 | 0/60 | 88.3% | 88.3% | 100.0% | 2.24 |
| Flat | 0.20 | 0/60 | 88.3% | 88.3% | 100.0% | 2.24 |
| Random | 0.05 | 0/60 | 70.0% | 95.0% | 100.0% | 2.53 |
| Random | 0.20 | 0/60 | 70.0% | 93.3% | 100.0% | 2.45 |

The half-width stays at about 2.2–2.5 times the noise across truth tables, so it tracks measurement
noise, not the landscape. Where `best` sits near 1.0 (clear winner, random) the interval and point are
clipped to [0, 1] while a stub measurement is not, so "fresh" falls below "fresh vs mean". With 60 runs
each cell carries about ±8 points of Monte Carlo error at 90%.

## Scope

- The library guarantee is marginal coverage for a fresh, exchangeable, non-selected candidate. No band
  the loop reports is a coverage guarantee for the selected winner (the A2 selection caveat).
- It calibrates the in-silico oracle's measurement error or the surrogate's predictive error, not
  reality; A1 stands.
- Extensions not implemented: Mahalanobis or conformalized quantile regression, Mondrian conformal by
  region, conformal prediction adjusted for selection (for example a calibrated top-k guarantee), and
  routing low-confidence candidates to a more expensive oracle ([11 §A3](11-open-problems-and-limits.md)).
  The multi-fidelity residual is a separate open problem.

## Files

- `aiscience/discovery/conformal.py`: `ConformalCalibrator`, `fit_split_conformal`, `calibrate_belief`,
  `calibrate_replicates`.
- `aiscience/discovery/loop.py`: the replicate band for `best`, the `surrogate_heldout` diagnostic, the
  caveat and the run-log fields.
- `aiscience/cli.py`: the "calibrated interval" line.
- `tests/test_conformal.py`: Monte Carlo coverage (including a wrong σ), normalized adaptivity,
  abstention, the non-generalizing-belief regression, end-to-end loop runs, independence from the hash
  seed, and the replicate band.
- `eval/benchmark_conformal.py`: both tables above.
