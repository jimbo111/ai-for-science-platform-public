# Phase 1 benchmark: the discovery loop on stub and RDKit oracles

Measured on 2026-11-26 with:

```bash
cd phase0
PYTHONPATH=. python3 eval/benchmark_phase1.py
```

The script needs no key or network and took about 21 s of wall time. Every section draws its pools
from a fixed seed, so a re-run prints the same numbers (a second run on this date printed identical
output). The loop under test is `aiscience/discovery/loop.py`; the oracles are
`StubSimulator` and `RDKitSimulator` in `aiscience/discovery/simulator.py`.

## Method

A `StubSimulator` candidate is a string with a hidden true value in [0, 1]; each evaluation adds
seed-deterministic Gaussian noise. The landscape is `random` (no structure a surrogate could
use) unless a section says `structured` or `multimodal`. Within a section, all arms run on the same
pools (paired trials). Differences are printed as the paired mean difference plus or minus 1.96
standard errors across trials, with the number of exact ties; rates are printed with a 95% Wilson
interval. Regret is the best true value in the pool minus the true value of the candidate the arm
picked; the hit rate is the share of trials in which the arm picked the true best.

Everything here is in silico: a good score from an oracle is not an experimental result
(limit A1 in `architecture/11`).

## A and B. Sample efficiency and surrogate

40 trials, pools of 24 candidates, noise 0.12, 2 replicates per evaluation, 5 rounds of 6
candidates. The uniform-allocation baseline spends the same number of evaluations as the loop,
cycling through the pool.

| Arm | Mean regret | Hit rate (95% CI) |
|---|---|---|
| uniform allocation | 0.0185 | 55.0% (39.8% to 69.3%) |
| loop, independent belief | 0.0053 | 80.0% (65.2% to 89.5%) |
| loop, GP surrogate | 0.0099 | 57.5% (42.2% to 71.5%) |

| Paired regret difference | Mean ± 1.96 SE | Exact ties |
|---|---|---|
| independent minus uniform | -0.0131 ± 0.0089 | 25 of 40 |
| GP minus uniform | -0.0085 ± 0.0097 | 22 of 40 |
| GP minus independent | +0.0046 ± 0.0054 | 28 of 40 |

The independent-belief loop has lower regret than uniform allocation, and the interval excludes
zero. The GP loop's advantage over uniform allocation is not distinguishable from zero at n = 40,
and neither is the difference between the GP and the independent belief. On the `random`
landscape the GP has nothing to generalize over; section F is the structured case.

## C. Generation

30 trials, seed pools of 6 candidates, noise 0.05, 5 rounds of 5. The guided arm adds 8 candidates
per round from `StringMutationGenerator`.

| Arm | Mean best true value |
|---|---|
| rank only (seed pool) | 0.8482 |
| with guided generation | 0.9510 |

Generation found a better candidate in 23 of 30 trials. The script prints no paired interval for
this section.

## D. Governance: Type I rate and power of the gate

These arms test the statistical gate that guards against false discoveries from parallel search
(limit A2 in `architecture/11`).

| Arm | Setting | Runs | Result (95% CI) |
|---|---|---|---|
| null, large pool | flat landscape, 12 candidates, 2 replicates, 4 rounds, noise 0.12 | 80 | false-pass rate 0.0% (0.0% to 4.6%) |
| null, small pool | flat landscape, 2 candidates, 2 replicates, 1 round, noise 0.12 | 2,000 | P(p_bonferroni ≤ 0.05) = 2.1% (1.6% to 2.9%) |
| clear winner | one candidate at 0.95, eleven at 0.2, 4 replicates, 5 rounds, noise 0.04 | 40 | gate passed on the true winner 100.0% (91.2% to 100.0%) |
| portfolio, all null | `DiscoveryCampaign.run_cross_domain`, BH at q = 0.05, 10 flat domains of 10 candidates | 60 sweeps | sweeps with at least one false promotion 0.0% (0.0% to 6.0%) |
| portfolio, mixed | 1 domain with a clear winner and 9 flat domains | 40 sweeps | winner promoted 100.0% (91.2% to 100.0%); 0 false promotions |

Each arm has a limit that bounds what its result shows. In the large null pool, Bonferroni
over 12 candidates saturates the gate, so the arm would print 0% even with a mis-calibrated tail;
the 2-candidate arm is the one that exercises the Student-t tail, and its rate is below the 5%
target. The clear-winner arm tests a separation of 0.75 at noise 0.04, far from the decision
boundary, so it says nothing about power for moderate effects. In the portfolio arms each domain's
own gate already applies Bonferroni over its 10 candidates, so zero false promotions is expected
and does not by itself test the Benjamini-Hochberg step.

## E. Multi-objective

One run, 24 candidates, two objectives (`o1`, `o2`), noise 0.03, 3 replicates, 5 rounds. The
loop's Pareto front holds 5 candidates with hypervolume 0.940 (reference point (0, 0)); 5 candidates
drawn at random from the same pool give 0.684. A single run carries no interval.

## F, G and H. Structured and multimodal landscapes

| Section | Setting | Result | Paired difference (± 1.96 SE) |
|---|---|---|---|
| F. Sample efficiency | `structured`, 50 trials, 24 candidates, noise 0.05, equal budget | regret 0.0006 (GP loop) vs 0.0041 (uniform) | -0.0035 ± 0.0035, 41 of 50 ties |
| G. Screened generation | `structured`, 50 trials, seed pools of 8, 76 oracle evaluations in every arm | best true value 0.7193 rank only, 0.9118 generation, 0.9319 generation with 8x GP screening | generation minus rank only +0.1925 ± 0.0384; screened minus unscreened +0.0201 ± 0.0119 |
| H. Batch diversity | `multimodal`, 15 trials, budgets of 62 or 64 evaluations | distinct peaks on the leaderboard 1.20 (pure UCB) vs 2.07 (diversity 0.8); best value 0.9789 vs 0.9606 | peaks +0.87 ± 0.32; best value -0.0184 ± 0.0149 |

In F, the GP loop's regret is lower, but the interval (-0.0035 ± 0.0035) reaches zero, and 41 of 50
trials are ties. In G, generation raises the best value found, and screening the generated
candidates through the GP adds a smaller gain. In H, the diversity penalty spreads each batch over
more peaks (2.07 against 1.20) and lowers the best value found by 0.018.

The `structured` and `multimodal` stub landscapes are smooth in the same hashed n-gram basis the GP
uses as features, so the GP gains in F to H are an upper bound. An oracle whose smoothness lies in
a different basis would show a smaller gain.

## RDKit QED

`benchmark_phase1.py` has no chemistry section. The chemistry check below is three runs of the CLI
on the RDKit oracle (RDKit 2026.09.1, `chem` extra), each screening the built-in 16-molecule
library (`aiscience/discovery/library.py`) in 5 rounds, 144 evaluations, oracle noise 0.05:

```bash
cd phase0
AISCI_SIM=rdkit PYTHONPATH=. python3 -m aiscience.cli discover qed
AISCI_SIM=rdkit AISCI_SURROGATE=gp PYTHONPATH=. python3 -m aiscience.cli discover qed
AISCI_SIM=rdkit AISCI_SURROGATE=gp AISCI_GENERATE=mutate PYTHONPATH=. python3 -m aiscience.cli discover qed
```

| Run | Candidates tested | Leader (score ± std, 15 evaluations) | Runner-up | Gate |
|---|---|---|---|---|
| independent belief | 16 | naproxen 0.877 ± 0.018 | ibuprofen 0.833 | not passed: z = 2.108, p_bonferroni = 0.373 |
| GP surrogate | 16 | naproxen 0.877 ± 0.014 | ibuprofen 0.833 | not passed: z = 1.942, p_bonferroni = 0.505 |
| GP surrogate, SELFIES mutation | 34 (18 generated) | naproxen 0.893 ± 0.013 | ibuprofen 0.842 | not passed: z = 2.259, p_bonferroni = 0.565 |

Naproxen's computed QED, 0.881, is the library maximum, and ibuprofen's is 0.822. All three runs
rank the library's best molecule first, but at this replicate count its lead is not significant
after correcting for the candidates tested, and the CLI reports each result as a screening ranking.
No generated molecule overtook naproxen; the best one, at 0.838, placed third.

## Superseded numbers (version of 2026-06-28)

The version of this file written on 2026-06-28 reported three results from an earlier state of the
code: a GP advantage over the independent belief (regret 0.0109 against 0.0134), "100% FDR control
and 100% power across 120 trials", and RDKit runs with a GP surrogate and with a GP plus SELFIES
generation that passed the gate. The current code gives the numbers above (re-measured 2026-11-26): the GP does
not beat the independent belief on the random landscape, the null arms bound a Type I rate under
the stub's noise model rather than establish FDR control in general, and none of the three RDKit
runs passes the gate.
