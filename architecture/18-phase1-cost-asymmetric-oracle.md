# 18 — Phase 1: cost-asymmetric oracle and sample efficiency

Status: design document written 2026-06-29; last revised 2026-11-26. The oracles are implemented in
`phase0/aiscience/discovery/oracles.py` (`AISCI_SIM=shape|vina`), the test landscapes in
`discovery/simulator.py`, and screening and batch diversity in `discovery/loop.py`; the Vina adapter has
not been run against a real receptor. The code is the source of truth.

Phase 1 claims that active learning with a generalizing surrogate reaches the optimum in fewer
expensive evaluations than brute-force screening. Until this note the claim had been shown only on
cheap, unstructured oracles. `StubSimulator`'s default landscape hashes the whole candidate string, so
candidates with similar features have unrelated values and a GP cannot generalize; `RDKitSimulator`
computes QED, logP and molecular weight instantly. The surrogate's value was therefore
under-demonstrated. This note adds a structured, expensive oracle and a sample-efficiency test that runs
in CI.

## Scope

This measures in-silico sample efficiency and nothing more; limit A1 (in-silico is not reality) stands.
`ShapeScreenSimulator` is a ligand-based 3D virtual screen next to docking, not receptor docking;
`VinaSimulator` is the docking path. The claim is evaluations saved on an expensive in-silico oracle,
never real binding affinity.

## The oracles (`phase0/aiscience/discovery/oracles.py`)

Both implement the existing `Simulator` protocol, so they drop into the loop unchanged. `AISCI_SIM`
selects them.

| Oracle | `AISCI_SIM` | What it computes | Cost per evaluation | Status |
|---|---|---|---|---|
| `ShapeScreenSimulator` | `shape` | 3D shape and pharmacophore overlap (RDKit Crippen O3A) between a candidate's conformers and a bundled reference active (ibuprofen) | Tens to hundreds of milliseconds, depending on the molecule and the number of conformers | Runs with the `chem` extra |
| `VinaSimulator` | `vina` | AutoDock Vina receptor docking: SMILES to 3D, Meeko to PDBQT, dock, affinity mapped to [0, 1] | Minutes | Adapter written and unit-tested with mocks; not verified against a real receptor |

The shape oracle fits the purpose. It is structured (similar molecules have similar 3D overlap and so
similar scores), so a fingerprint GP can generalize, and it costs orders of magnitude more than
closed-form QED because conformer generation and alignment dominate. It needs only `rdkit`, unlike the
Vina stack (vina, meeko, OpenBabel; none of them declared in `pyproject.toml`, and meeko is
LGPL-2.1-or-later). Multiple fidelities come naturally: `fidelity="low"` uses half the conformers and
doubles the noise.

Shape overlap depends on atom order, so every input and the reference are canonicalized before
embedding; otherwise two spellings of one molecule would get two scores. RDKit's `GetCrippenO3A` needs
the Crippen contributions passed explicitly, computed from the same molecule object; without them it
raises a misleading `ValueError: Bad Conformer Id`.

Re-measured on 2026-11-26 with rdkit 2026.09.1, 8 conformers, no noise (`ShapeScreenSimulator(noise=0.0,
conformers=8).true_value(smiles)`):

| Molecule | Score | Time for the first evaluation |
|---|---|---|
| Ibuprofen (the reference) | 1.000 | 146 ms |
| Naproxen (an arylpropionic NSAID like ibuprofen) | 0.799 | 148 ms |
| Benzene | 0.400 | 18 ms |

The June 2026 measurement (rdkit 2025.09.3) gave the same scores (1.0, 0.80, 0.40) at about 101 ms per
evaluation. Repeated evaluations of a molecule reuse the cached 3D score
([17 §R2](17-bottleneck-audit.md)).

On the bundled 16-molecule library, `AISCI_SIM=shape PYTHONPATH=. python3 -m aiscience.cli discover
shape` (2026-11-26, default settings, 48 evaluations) ranks ibuprofen first (1.013 ± 0.013 over 3
evaluations) ahead of naproxen (0.793), but the statistical gate does not pass (p_bonferroni = 0.202
over 16 candidates with 3 replicates each), so the CLI reports no discovery.

## Sample efficiency on a structured landscape

`StubSimulator(landscape="structured")` (also `AISCI_SIM_LANDSCAPE=structured`) makes the true value a
smooth, deterministic function of the candidate's hashed features, so a GP can generalize without RDKit
and the comparison can run in CI.

- Test: `tests/test_discovery.py::test_gp_loop_is_more_sample_efficient_than_random_on_structured_oracle`
  runs the GP loop and random search at the same evaluation budget on 6 seeded pools of 24 candidates
  and asserts that the GP loop's mean regret is lower than random search's and below 0.10.
- Benchmark section F, `PYTHONPATH=. python3 eval/benchmark_phase1.py`, run on 2026-11-26 (50 trials of
  24 candidates, 2 replicates, 5 rounds, noise sd 0.05; the baseline spends the same number of
  evaluations spread uniformly over the pool):

| Arm | Mean regret |
|---|---|
| Discovery loop with GP belief | 0.0006 |
| Uniform allocation, same budget | 0.0041 |
| Paired difference (GP minus uniform) | −0.0035 ± 0.0035 (95% interval; 41 of 50 trials tied exactly) |

In 41 of 50 trials both arms picked the same candidate; the mean difference lies at the edge of its 95%
interval. Equal-budget regret is the fair comparison: the loop evaluates every seed candidate in round
0, so counting evaluations to reach a target on a small pool would penalize it.

Superseded (2026-11-26): this section earlier reported "94% lower regret" (0.0004 against 0.0063 for
random search, n = 20). The benchmark now uses 50 trials and a uniform-allocation baseline, and the GP
featurizer changed since; the table above replaces the old figures.

Two limits on this result. First, the structured and multimodal stub landscapes are smooth in the same
hashed n-gram basis the GP uses as features, so the gains in sections F to H are an upper bound; an
oracle whose smoothness lies in a different basis would show less. Second, on the default unstructured
landscape (sections A and B of the same run, 40 trials) the GP loop did not beat the independent belief:
mean regret 0.0099 for the GP against 0.0053 for the independent belief, paired difference
+0.0046 ± 0.0054.

The statistical gate these runs report has changed since June 2026: it now uses the empirical
replicate standard error (the larger of the belief's standard deviation and the measured SEM), a
one-sided Welch t-test, and refuses to pass when either leader has fewer than 2 measurements
(`discovery/governance.py::statistical_gate`, `DiscoveryLoop._scal_est`).

## Usage

```bash
# keyless: the structured-landscape benchmark (section F) and the rest of the Phase-1 benchmark
PYTHONPATH=. python3 eval/benchmark_phase1.py
# shape screening (needs the chem extra)
AISCI_SIM=shape PYTHONPATH=. python3 -m aiscience.cli discover shape
# docking (needs vina and meeko, a prepared receptor, and a box center on the pocket).
# AISCI_VINA_CENTER has no default: a box at the origin would dock into empty space, so the oracle
# refuses to run without it. Optional: AISCI_VINA_BOX_SIZE (default 20,20,20),
# AISCI_VINA_EXHAUSTIVENESS (default 8).
AISCI_SIM=vina AISCI_VINA_RECEPTOR=receptor.pdbqt AISCI_VINA_CENTER=x,y,z \
  PYTHONPATH=. python3 -m aiscience.cli discover affinity
```

## Surrogate-screened generation (Phase 1.3)

Section F measures an allocation effect: active learning spends its budget on better candidates. The
surrogate's other value, predicting unseen candidates, is used by surrogate-screened generation
(`AISCI_SCREEN_FACTOR`, `DiscoveryLoop(screen_factor=F)`). Each generating round proposes
`generate_k × F` candidates, scores them with the belief's cheap prediction (no oracle calls), and admits
only the acquisition top `generate_k` into the expensive pool, so the oracle sees only candidates the
surrogate selected. This pays off only when the belief generalizes: a `GPBelief` predicts an unseen
candidate from its features, while a `SimpleBelief` returns a flat prior for unseen candidates. For a
non-generalizing belief the loop sets the effective factor to 1 and says so in a caveat. The default
`screen_factor=1` keeps the earlier behavior, and the number of candidates screened out is reported in
`Discovery.screened`, the caveats and the run log.

Test: `tests/test_discovery.py::test_screened_generation_beats_unscreened_at_equal_budget` (asserts on
the mean over seeds; single seeds are noisy). Benchmark section G of the same 2026-11-26 run (50 paired
trials of 8 seed candidates on the structured landscape, equal oracle budget of 76 evaluations, best
true value found; higher is better):

| Arm | Mean best true value |
|---|---|
| Rank only (no generation) | 0.7193 |
| Generation, unscreened (GP) | 0.9118 |
| Generation, GP-screened (8×) | 0.9319 |
| Paired: unscreened minus rank only | +0.1925 ± 0.0384 |
| Paired: screened minus unscreened | +0.0201 ± 0.0119 |

Generation adds most of the gain; screening adds a smaller one whose 95% interval excludes zero.
Superseded (2026-11-26): the June figures were 0.77, 0.92 and 0.94 on unpaired pools.

## Batch-diversity acquisition (q-batch)

This was the last item of [14 §C](14-phase1-bottleneck-and-roadmap.md) ("better acquisition"). Each
round used to select the top `batch` candidates by UCB, which on a structured landscape fills with
near-duplicate mutants of one leader and spends the parallel budget on one region. `batch_diversity`
(`AISCI_BATCH_DIVERSITY`, `DiscoveryLoop(batch_diversity=λ)`) adds local penalization: each batch member
is picked greedily by UCB(c) − λ · (maximum similarity to the members already picked). Similarity comes
from `Belief.similarity`: Tanimoto similarity of features for the GP beliefs; `SimpleBelief` has none, so
for it the setting is ignored with a caveat. The default λ = 0 keeps the plain top-`batch` selection.

The gain is coverage, a more diverse set of leads, not a higher single best value. Test:
`tests/test_discovery.py::test_batch_diversity_selects_less_redundant_batch` (a diversified batch is less
redundant and covers more clusters). Benchmark section H of the same run uses
`landscape="multimodal"` (several peaks of different heights, one global best), 15 paired trials, budgets
of 62 and 64 evaluations, λ = 0.8:

| Arm | Distinct peaks on the leaderboard | Mean best value |
|---|---|---|
| Pure UCB | 1.20 | 0.9789 |
| With diversity | 2.07 | 0.9606 |
| Paired difference | +0.87 ± 0.32 peaks | −0.018 ± 0.015 |

Diversity roughly doubles the number of peaks represented and costs a small amount of best value (its
interval excludes zero). Superseded (2026-11-26): the June figures were 1.33 and 2.07 peaks with
"comparable best value".

The setting has no effect when the pool is already diverse or small enough that the budget evaluates
all of it: in June 2026 a 9-molecule pool on the shape oracle was fully covered either way. It matters
when generation grows the pool past the budget and selection has to choose a representative subset. In
medicinal chemistry terms, a set of distinct scaffolds spreads risk better than many near-duplicates.

## Still deferred

Docking verification against a real receptor; retrosynthesis or SA scoring as a generation gate
([14](14-phase1-bottleneck-and-roadmap.md)); an acquisition function other than UCB (EI or qEI) for
screening and for the diversity penalty; measuring the screening and diversity gains on the shape
oracle with a large, clustered pool.
