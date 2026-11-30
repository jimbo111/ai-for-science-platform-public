# LWE boundary mapping: reproduction runbook

Written 2026-07-05; revised 2026-11-26. Commands for the LWE oracle, the baseline attack and the boundary
mapper in `phase0/aiscience/discovery/`. The question they were built for, and what they can and cannot
show, are in [`../pqc-ml-lattice-cryptanalysis.md`](../pqc-ml-lattice-cryptanalysis.md).

Sections 1 to 5 need only the `aiscience` package with numpy (no network, no GPU, no corpus) and were run
on 2026-11-26 with the outputs shown. Section 6 lists steps that depend on external software; none of them
was run against this code.

All commands are run from `phase0/`.

## 1. Tests

```bash
PYTHONPATH=. python3 -m pytest tests/test_lwe_oracle.py tests/test_lwe_instance.py \
  tests/test_boundary.py tests/test_boundary_gp.py tests/test_estimator_proxy.py -q -p no:cacheprovider
```

| File | Tests | Covers |
|---|---|---|
| `tests/test_lwe_oracle.py` | 16 | config parsing and canonical spelling, the placeholder proxy, `evaluate` fidelity routing |
| `tests/test_lwe_instance.py` | 11 | instance generation, the sparse search, `baseline_attack_backend` |
| `tests/test_boundary.py` | 31 | `BoundaryMapper`: acquisition, confirmation blocks, FDR, conformal band, frontier rows |
| `tests/test_boundary_gp.py` | 11 | the GP surrogate |
| `tests/test_estimator_proxy.py` | 13 | `EstimatorProxy` script generation, parsing, caching and fallback |

Result on 2026-11-26: 81 passed, 1 skipped in 25 s. The skipped test is
`test_estimator_proxy.py::test_real_estimator_bits_are_sane`, which runs only when the external Sage
environment of section 6.1 is present.

## 2. The default oracle in a discovery loop

`AISCI_SIM=lwe` builds `LWEAttackSimulator()` with no attack backend, so `evaluate` returns the placeholder
`true_value` plus Gaussian noise (standard deviation 0.06). `aiscience discover` does not run this
simulator: it has no built-in pool of attack configs and exits with an error. Drive the loop from Python:

```bash
PYTHONPATH=. python3 -c "
from aiscience.discovery.lwe import LWEAttackSimulator
from aiscience.discovery.loop import DiscoveryLoop
sim = LWEAttackSimulator()
pool = ['n=40,h=1,beta=40','n=64,h=3,beta=30','n=128,h=6,beta=25','n=400,h=40,beta=20']
d = DiscoveryLoop(simulator=sim, replicates=2).run(pool, objective='crack', rounds=3, batch=2)
print('leader (most crackable):', d.best)
print('leaderboard:', [(c, round(m,3)) for c,m,_ in d.leaderboard])
"
```

Output:

```
leader (most crackable): n=40,h=1,beta=40
leaderboard: [('n=40,h=1,beta=40', 0.897), ('n=64,h=3,beta=30', 0.718), ('n=128,h=6,beta=25', 0.064), ('n=400,h=40', -0.028)]
```

The noise is not clipped, so a mean can fall slightly below 0. `n=400,h=40` is the canonical spelling of
`n=400,h=40,beta=20` (default values are dropped). Maximizing this objective finds the easiest config in
the pool, not the boundary; section 4 maps the boundary.

## 3. The baseline attack

`baseline_attack_backend` generates an instance from the config and a seed, enumerates binary or ternary
secrets of weight 0 to `h` with a budget of 5,000 × `beta` candidate checks, and returns 1.0 if the
recovered secret equals the generated one, else 0.0.

```bash
PYTHONPATH=. python3 -c "
from aiscience.discovery.lwe_instance import baseline_attack_backend
from aiscience.discovery.lwe import LWEAttackSimulator
from aiscience.discovery.loop import DiscoveryLoop
sim = LWEAttackSimulator(attack_backend=baseline_attack_backend)
pool = ['n=24,h=1,beta=30','n=48,h=2,beta=30','n=96,h=8,beta=2','n=128,h=10,beta=2']
d = DiscoveryLoop(simulator=sim, replicates=1).run(pool, objective='crack', rounds=2, batch=2)
print('crack/safe map:', [(c, round(m,2)) for c,m,_ in d.leaderboard])
"
```

Output:

```
crack/safe map: [('n=24,h=1,beta=30', 1.0), ('n=48,h=2,beta=30', 1.0), ('n=128,h=10,beta=2', 0.0), ('n=96,h=8,beta=2', 0.0)]
```

Whether a config cracks is predictable before running it: compare
`lwe_instance.search_space_size(n, h, secret)` with 5,000 × `beta`.

The search is told the true `h` and stops there, and Gaussian secrets are not handled (they score 0.0).

At small `q`, a non-crack can come from the acceptance test rather than the budget. `sparse_search_attack`
accepts the first candidate whose residual `b - A·s'` is within the error band [-2, 2]. That test is
necessary but not sufficient, and for small `q` it accepts wrong secrets: at n=16, h=2 over 40 seeds the
search returned a wrong secret 40 times at q=5, 5 times at q=6 and never from q=7 up (2026-11-26). The
backend therefore compares the result with the generated secret and scores a wrong acceptance 0.0. That
comparison uses the generated secret, which only a test setup has.

## 4. Map the boundary

`BoundaryMapper` spends up to a fixed budget of evaluations on the configs whose crack probability is most
uncertain near the threshold (straddle acquisition over per-config Beta posteriors; it stops early once
every config is settled or confirmed). It then reports a crack/safe frontier for each group of configs
that share `n`, `q`, `secret` and `beta`.

```bash
PYTHONPATH=. python3 -c "
from aiscience.discovery.lwe import LWEAttackSimulator
from aiscience.discovery.lwe_instance import baseline_attack_backend
from aiscience.discovery.boundary import BoundaryMapper
sim = LWEAttackSimulator(attack_backend=baseline_attack_backend)
pool = [f'n={n},h={h},beta=5' for n in (24,32,48) for h in (1,2,3,4,5)]
print(BoundaryMapper(sim, threshold=0.5, warmup=2).map(pool, budget=180, batch=3).summary())
"
```

This took 17 s on 4 CPU cores. The summary ends with:

```
  FDR (Benjamini-Hochberg, q=0.1): 10/15 configs significantly crackable (p_crack > 0.50) at false-discovery rate <= 0.1; not significant means unsupported, not safe
  p-values come only from each config's single confirmation block of 8 fresh trials (size fixed in advance, never extended); 10 config(s) confirmed, the rest p=1
  3 config(s) with crack rate measured below the threshold at this budget (whole band below it), not proven safe
  Conformal (split, coverage 90%, n_calib=15): difficulty proxy calibrated to ±0.6436 of the measured crack rate
  frontier (per config group: n -> critical h, bracketed by last-crack / first-safe):
    n=24,beta=5               h*≈4.7 in (4, 5)
    n=32,beta=5               h*≈3.9 in (3, 4)
    n=48,beta=5               h*≈3.6 in (3, 4)
```

How to read it:

- A config is declared crackable only from its one confirmation block, whose size is fixed before any of
  its trials run. The exploration trials choose which configs to confirm and do not enter the p-values.
  Benjamini-Hochberg runs over all configs in the pool; pass `dependence="arbitrary"` to `map()` for
  Benjamini-Yekutieli.
- A config that is not declared crackable is unsupported at this budget, not safe.
- The conformal line calibrates `true_value` against the measured crack rates. The "coverage 90%" is the
  nominal level; it is not guaranteed here because the calibration configs are chosen adaptively (the
  docstring of `boundary.conformalize_boundary` gives simulated coverage). A band of ±0.64 means the
  placeholder does not predict the baseline.

## 5. GP surrogate

`surrogate="gp"` fits an RBF Gaussian process over (`n`, `h`) and can predict untested configs:

```bash
PYTHONPATH=. python3 -c "
from aiscience.discovery.lwe import LWEAttackSimulator
from aiscience.discovery.lwe_instance import baseline_attack_backend
from aiscience.discovery.boundary import BoundaryMapper
sim = LWEAttackSimulator(attack_backend=baseline_attack_backend)
pool = [f'n={n},h={h},beta=5' for n in (24,48) for h in (1,2,3,4,5)]
res = BoundaryMapper(sim, surrogate='gp').map(pool, budget=120, batch=3)
print('untested n=32,h=4 ->', tuple(round(x,2) for x in res.predict(32,4)))
"
```

Output: `untested n=32,h=4 -> (0.72, 0.26)` (mean, standard deviation). The run stopped early after 98 of
the 120 evaluations because every config was settled or confirmed. For comparison, section 4 measured
n=32, h=4 directly at a posterior mean of 0.46 over 24 trials. The GP has fixed hyperparameters and its
standard deviation is not calibrated. Use its predictions to choose which configs to test next, not as
measurements.

## 6. External steps (not run against this code)

These need external software. This repository does not depend on it and has not reviewed its licenses;
check them before use.

### 6.1 Lattice Estimator as the cheap tier

[`estimator_proxy.py`](../../phase0/aiscience/discovery/estimator_proxy.py) runs the Lattice Estimator
(a SageMath library) in a subprocess with `conda run -n <env> sage -c <script>` and reads the primal attack
cost in bits for each config. It needs:

- `conda` on `PATH`;
- a conda environment with SageMath, named by `AISCI_LWE_SAGE_ENV` (default `pqc-sage`);
- a checkout of the Lattice Estimator, given by `AISCI_LWE_ESTIMATOR_DIR`. Set this variable; the
  built-in default is a directory under the home folder that will not exist on another machine.

```python
from aiscience.discovery.estimator_proxy import EstimatorProxy
from aiscience.discovery.lwe import LWEAttackSimulator
pool = [f'n={n},h={h},beta=5' for n in (24, 32, 48) for h in (1, 2, 3, 4, 5)]
ep = EstimatorProxy()
ep.warm(pool)            # one Sage start-up for the whole pool instead of one per config
sim = LWEAttackSimulator(difficulty_fn=ep.difficulty_fn())
```

Without Sage, `crack_proxy` falls back to the placeholder and records it in `ep.summary()["sources"]`;
`EstimatorProxy(strict=True)` raises instead. The estimator cost does not depend on `beta`, and it measures
a classical lattice attack, not the ML or brute-force attack. `EstimatorProxy.available()` decides whether
`test_real_estimator_bits_are_sane` runs.

### 6.2 An ML attack as the backend

Any callable with this signature can replace `baseline_attack_backend`:

```python
def attack(config: dict, *, seed: int) -> float:
    """config holds n, h, q, beta (floats) and secret ('binary' | 'ternary' | 'gaussian').
    Return a recovery score in [0, 1]; BoundaryMapper counts a score >= crack_at (0.5) as a crack."""

sim = LWEAttackSimulator(attack_backend=attack)
```

`evaluate(..., fidelity="low")` always uses `true_value`; `fidelity="high"` or `None` calls the backend.
`BoundaryMapper` always asks for `"high"` and runs evaluations one at a time. `DiscoveryLoop` runs a batch
serially only when the simulator reports `cheap`. The simulator reports `cheap` only when no
`difficulty_fn` is set and the backend is absent or has `cheap = True` (`LWEAttackSimulator.__init__`). An
estimator-backed `difficulty_fn` starts Sage, so the simulator is then never cheap. Set `cheap = True` on
an in-process backend. Leave it unset on a backend that starts a subprocess or uses a GPU, so that the
loop's scheduler runs the batch in parallel threads. `BoundaryMapper` records an evaluation
whose backend raises or returns a non-finite score as a failed evaluation, not as a non-crack.

Upstream projects that implement the published ML attacks or their preprocessing include
facebookresearch/LWE-benchmarking (SALSA and related attacks), fpylll (LLL and BKZ lattice reduction) and
the TAPAS datasets (arXiv 2510.08797). None of them has been connected to this code or tested with it.

## Reporting rules

- A crack counts only when the recovered secret equals the generated one; a non-crack means "not cracked by
  this attack at this budget".
- Each config is a hypothesis; use the crackable set from `BoundaryMap.crackable()`, which is the
  false-discovery-controlled one, not the configs with a high mean.
- Report a frontier as a measurement of a stated attack, budget and parameter range, not as a statement
  about deployed schemes (limit A1 in [`architecture/11`](../../architecture/11-open-problems-and-limits.md)).
