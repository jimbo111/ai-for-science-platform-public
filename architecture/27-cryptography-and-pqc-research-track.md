# 27 — The cryptography and post-quantum research track

Status: written 2026-12-12. In code: the `cryptography` domain and the built-in configuration pool
(`phase0/aiscience/platform/domains.py`), the attack-reach margin
(`phase0/aiscience/discovery/margin.py`), the `boundary` command (`phase0/aiscience/cli.py`,
`Copilot.boundary` in `phase0/aiscience/app.py`), the configuration mutation generator
(`phase0/aiscience/discovery/generators.py`) and corpus category `35_post-quantum-cryptography`
(`collect_papers.py`). The LWE oracle, the boundary mapper, the GP surrogate and the Lattice
Estimator bridge predate this document (`phase0/aiscience/discovery/lwe.py`, `lwe_instance.py`,
`boundary.py`, `boundary_gp.py`, `estimator_proxy.py`). The code is the source of truth.

## Why this track exists

People ask whether AI is going to break encryption, and whether post-quantum cryptography survives
it. It is a question about a measurable thing — how far an attack reaches over a parameter space —
and it is asked almost entirely without measurement.

The platform already held most of what is needed to study it. What it did not have was a way in.
`AISCI_SIM=lwe` raised a `ValueError` from the domain registry and from `Copilot.discover`, because
the only built-in candidate pool was the molecule library; `BoundaryMapper` had no command and no
route; the corpus held 26 titles mentioning post-quantum and none mentioning ML-KEM, ML-DSA or
cryptanalysis. Everything in [`../discoveries/pqc-research/SETUP.md`](../discoveries/pqc-research/SETUP.md)
was a `python3 -c` snippet. The capability existed and was unreachable.

## What was built

### A domain, not a subsystem

`cryptography` is a fourth entry in `build_domains()`, beside `chemistry`, `optimization` and
`biology`. That one entry is the whole integration: `campaign`, `research`, `federated`, the
`/domains` route, the Knowledge screen and the CLI help all enumerate that registry, so a crypto
claim is proposed, tested, replicated and promoted by exactly the rules that govern a chemistry
claim — the per-run gate, Benjamini-Hochberg over the ledger stream, and held-out replication
([23](23-multiagent-research-program.md)). A parallel subsystem would have had to restate all of
that, and a crypto finding would then not be comparable with any other finding on the platform.

The registry rule changed with it. The configured oracle is now placed in the slot that owns its
problem class (`_SIM_DOMAIN_HOME`): a chemistry or generic oracle takes `chemistry` over the
molecule library, a cryptanalysis oracle takes `cryptography` over the LWE pool. With
`AISCI_SIM=lwe` no `chemistry` domain is registered, because no oracle present can score a
molecule. An oracle whose problem class ships no pool still raises, through one message shared by
the registry and `discover`.

Two smaller consequences. `LWEAttackSimulator` had no `kind`, so the UI and CLI printed "unknown
oracle kind"; it now declares `cryptanalysis`, with a label that says what the number is. And
`AISCI_GENERATE=mutate` fell through to `StringMutationGenerator`, whose random character edits
practically never parse as `n=..,h=..`; a `cryptanalysis` branch now moves one field of a
configuration at a time along a fixed ladder, clamped into `lwe._BOUNDS` with `h <= n`, so every
proposal is a configuration the oracle can score.

### `aiscience boundary`

`DiscoveryLoop` maximises, which on this objective finds the *most* crackable configuration — the
easiest corner, not the edge. The question here is where the edge is, which is what `BoundaryMapper`
computes: straddle acquisition over per-configuration Beta posteriors, a confirmation block whose
size is fixed before any of its trials run, Benjamini-Hochberg over the pool, and a split-conformal
band on the proxy. The command exposes it with the pool given as an `--n` x `--h` sweep or an
explicit `--pool`, and `--attack` choosing the tier that runs:

| `--attack` | what runs | what a frontier from it measures |
|---|---|---|
| `proxy` (default) | `lwe._crack_probability`, a logistic function of `n`, `h`, the secret type and `beta` | the formula. No attack runs. |
| `baseline` | `lwe_instance.baseline_attack_backend`: generate an instance, search sparse secrets under a budget of 5000·`beta`, and count a crack only when the recovered secret equals the generated one | that search, at that budget, on those instances |

Naming the tier on every run is deliberate. The two differ by what they are evidence of, and a
frontier printed without saying which one produced it is unreadable.

### The attack-reach margin

A frontier answers "where does this attack stop?". The question people actually ask is the next one:
does it reach anything real, and if not, by how much does it miss.
[`margin.py`](../phase0/aiscience/discovery/margin.py) answers that as arithmetic over two stated
quantities, and reports **two gaps** per reference parameter set:

- **dimension** — the reference lattice dimension over the largest dimension the attack cracked;
- **secret weight** — the expected Hamming weight of the reference secret over the weight reached.

Both, because they are not interchangeable, and this is the substantive point of the whole module.
The published machine-learning attacks on LWE work on *sparse* secrets: a few non-zero coefficients
out of `n`. ML-KEM draws every coefficient of its secret from a centred binomial distribution, so
the expected number of non-zero coefficients is 0.625·n at η=2 and 0.6875·n at η=3 — the secret is
not sparse at all. Closing the dimension gap alone would therefore not bring an ML-KEM secret within
reach of a sparse-secret attack. The secret-weight gap is not a harder instance of the same problem;
it says the standardised sets are a different problem for this attack class. Telling a defender
*which of the two would have to move* is the part of this that is worth anything.

Reference parameters come from the standards, with the expected weight computed from η rather than
asserted, and the two standards need different arithmetic. ML-KEM's secret is centred binomial
(FIPS 203), so P(coefficient = 0) = C(2η,η)/2^(2η). ML-DSA's is **not**: FIPS 204 Algorithm 31
samples "coefficients in [−η, η] computed via rejection sampling", so each coefficient is uniform on
that interval and P(coefficient = 0) = 1/(2η+1) — a denser secret than ML-KEM's, by about a quarter.
Using the binomial formula for both would have understated ML-DSA's secret weight by that much. Its
dimension is 256ℓ, the secret `s1` the public key is built from (FIPS 204 Table 1: (k,ℓ) = (4,4),
(6,5), (8,7) and η = 2, 4, 2), matching the convention used for ML-KEM. The one sparse-secret entry
is the regime where sparse secrets are actually deployed — bootstrapping in CKKS, BFV and BGV —
because that is where this attack class genuinely bites.

The envelope the gaps are measured from is the **confirmed** one: `BoundaryMap.crackable()`, the
configurations that cleared the threshold under Benjamini-Hochberg over the pool. Reading it off the
posterior means instead would let one lucky run extend the reported reach, which is exactly the
failure mode A2 describes. A run that confirms nothing therefore reports no envelope and no gap
factors, rather than a number that reads as progress.

### The corpus

Category `35_post-quantum-cryptography` was added for cryptography proper, with 26 built-in queries
and a 44-item branch-query file covering standards and parameters, hardness estimates, lattice
reduction, sparse-secret and machine-learning attacks, neural cryptanalysis, quantum attack cost,
side channels and faults, implementation and formal-verification defences, hybrid key exchange,
crypto agility, migration and the harvest-now-decrypt-later threat model. Category 21 keeps the
different literature it had accumulated — machine learning for software and AI-system security — and
its scope line now says so.

Thirteen curated landmark papers were seeded for the new category, which had none: the LWE problem
and its concrete hardness, BKZ 2.0, the three standardised schemes, the SALSA line of attacks, the
sparse-secret regime, and a masking countermeasure. Nine were new records and four were already in
the corpus under category 21.

The networked collection that fills the category has not been run. Measured on 2026-12-12 with stub
models on the public, title-only copy, `eval/run_coverage_probe.py` scores the four PQC questions at
4.3, 7.1, 3.8 and one below the relevance floor. That is the honest state of the literature side
until a collection runs.

## Limits

[11](11-open-problems-and-limits.md) A1, A2 and B1 all apply, and A1 applies with unusual force here,
because the gap between an in-silico result and the world is the entire subject:

- **A1.** A frontier is a measurement of one attack at one evaluation budget on instances this code
  generated. It is not a hardness estimate and says nothing about the security of any deployed
  scheme. Every surface that prints a frontier or a margin prints this.
- **A2.** Each configuration in a pool is a hypothesis, so a pool is a multiple-comparisons problem.
  The crackable verdict comes only from `BoundaryMap.crackable()`, which is the
  false-discovery-controlled one, never from the configurations with a high mean.
- **B1.** Calibrated uncertainty is defined here because a configuration is a point in a fixed
  parametric space. It does not extend to open-ended questions about a scheme's design.
- A configuration that was not declared crackable is **unsupported at that budget**, not safe. In
  code, output and docs this follows the project's usage: "unsupported" for a claim not yet
  significant, "refuted" for one whose held-out replication failed.
- The conformal band calibrates the placeholder proxy against measured crack rates. Its nominal
  coverage is not guaranteed, because the calibration configurations are chosen adaptively
  (`boundary.conformalize_boundary`).
- The shipped attack is a brute-force search that succeeds only on toy parameters. Nothing in this
  track reproduces a published machine-learning attack. `estimator_proxy.py` can back the cheap tier
  with the real Lattice Estimator, which measures a classical lattice attack and needs SageMath.

## Dual use

This track measures where attacks stop so that the people choosing parameters can see the distance,
and it tracks the defensive literature — masking, constant-time implementation, formal verification,
hybrid key exchange, migration — as a first-class part of the subject rather than an appendix. It
adds no attack capability: the only attack that ships is the brute-force search that was already
here, bounded to toy parameters, and the margin report exists to state plainly how far that is from
anything deployed. Work that would extend reach rather than measure it — connecting a real
machine-learning attack as a backend, for instance — is described as an interface in
[`../discoveries/pqc-research/SETUP.md`](../discoveries/pqc-research/SETUP.md) section 6.2 and is
not implemented here.

The same rule as the rest of the platform applies to anything this track produces: report a result
as a measurement of a stated attack, budget and parameter range, never as a statement about a
deployed scheme.
