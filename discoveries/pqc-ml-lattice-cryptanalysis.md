# Worked example: machine-learning attacks on sparse-secret LWE

Written 2026-07-05; revised 2026-11-26. This is a record of using the platform on one research question,
from a literature search to a runnable boundary-mapping loop. It contains no cryptanalytic result.

## Scope and limits

The question was: as the dimension `n` and the secret's Hamming weight `h` grow, where do machine-learning
attacks on Learning With Errors (LWE) with sparse secrets stop recovering the secret? The platform was used
for two things: retrieving and citing the relevant papers from the corpus, and running an active-learning
loop that maps a crack/safe boundary over attack configurations.

Nothing below says anything about the security of ML-KEM, ML-DSA or any deployed parameter set. The code
that exists has two tiers, and neither is a real attack on real parameters. The cheap tier,
`LWEAttackSimulator.true_value`, is an analytic placeholder (a logistic function of `n`, `h`, the secret type
and an effort knob `beta`) and is not a hardness estimate. The only shipped attack is a brute-force search
over sparse secrets with a candidate budget, which succeeds only on toy parameters. A boundary mapped with it
is a measurement of that search under that budget (limit A1 in
[`architecture/11`](../architecture/11-open-problems-and-limits.md)).

## Literature step

The three queries below were run on 2026-07-05 and again on 2026-11-26, both times with the default stub
models (keyless, offline). Commands are run from `phase0/`.

```bash
PYTHONPATH=. python3 -m aiscience.cli ask "How well do machine-learning and transformer-based attacks recover secrets from Learning-With-Errors (LWE) lattice cryptography, and what are their current limitations on realistic NIST parameters?" -k 6
PYTHONPATH=. python3 -m aiscience.cli ask "Machine-learning side-channel attacks on lattice-based signature and KEM implementations (Dilithium, Kyber, BLISS): what leakage is exploited and what defenses exist?" -k 6
PYTHONPATH=. python3 -m aiscience.cli hypothesize "post-quantum cryptography: where can machine learning and AI-driven methods open new researchable directions in lattice-based PQC security, cryptanalysis, and side-channel resistance" -n 5
```

Conditions of the two runs:

| | 2026-07-05 | 2026-11-26 |
|---|---|---|
| Corpus | 4,839 papers, 19 categories | 67,708 papers, 34 categories, with abstracts (the public copy omits abstracts; see below) |
| Models | stub (`llm=stub embed=stub verify=stub`) | stub, same |

With stub models, `ask` answers by extracting sentences from the retrieved abstracts, and the reported
relevance is word overlap. In the 2026-11-26 run the first query scored a top relevance of 5.0/10 and the
second 5.6/10, and both printed the "possibly off-topic" warning (fewer than 70% of the question's words
appear in any cited passage). The `hypothesize` output in stub mode restates a retrieved sentence as
"Test whether ... can advance: <goal>"; its five hypotheses were not research questions. We formulated the
question in this document by reading the retrieved papers; none of it comes from the `hypothesize` output.

The public copy of the corpus ships titles and other metadata without abstracts (see
[`papers/DATA-NOTICE.md`](../papers/DATA-NOTICE.md)). On that copy, stub retrieval matches titles only,
and these queries return different passages until the abstracts are rebuilt locally.

### Papers retrieved

Each paper is listed with a one-line summary of its abstract. Papers marked with an asterisk were cited by
the 2026-11-26 `ask` runs; the rest were cited by the 2026-07-05 runs or appear in the `hypothesize` support
lists.

| arXiv id | Title (year) | Summary |
|---|---|---|
| 2207.04785* | SALSA: Attacking Lattice Cryptography with Transformers (2022) | Transformers trained on modular arithmetic, combined with statistical cryptanalysis, recover sparse binary secrets for small-to-mid-size LWE instances. |
| 2303.04178* | SALSA PICANTE: a machine learning attack on LWE with binary secrets (2023) | Describes SALSA's reach as n up to 128 and h up to 4; adds a preprocessing step and reports recovery up to n = 350 with h up to about n/10, from 4n samples. States that it does not threaten the NIST LWE standards. |
| 2306.11641* | SALSA VERDE: a machine learning attack on Learning With Errors with sparse small secrets (2023) | Extends the attack to sparse ternary and narrow Gaussian secrets and to n = 512. |
| 2402.01082* | Salsa Fresca: Angular Embeddings and Pre-Training for ML Attacks on Learning With Errors (2024) | Faster preprocessing, angular embeddings and pre-training; reports sparse binary secret recovery at n = 1024. |
| 2510.02162* | NoMod: A Non-modular Attack on Module Learning With Errors (2025) | Treats modular wrap-around as noise and recovers the secret by robust linear estimation; reports sparse-secret recovery in CRYSTALS-Kyber module settings (n, k) = (128, 3) and (256, 2). |
| 2604.03903* | Improving ML Attacks on LWE with Data Repetition and Stepwise Regression (2026) | Larger training sets with repeated examples recover denser secrets than earlier ML attacks. |
| 2510.08797 | TAPAS: Datasets for Learning the Learning with Errors Problem (2025) | Released LWE datasets and attack baselines for ML work on LWE. |
| 2606.22843 | When the Learning With Errors Problem Meets the Coherent Ising Machine: A Penalty-Free Algorithm-Hardware Co-Design (2026) | Maps LWE to a QUBO problem for Ising-machine hardware. |
| 2502.07284 | VLWE: Variety-based Learning with Errors for Vector Encryption through Algebraic Geometry (2025) | Proposes a new structured LWE variant over multivariate polynomial rings. |
| 2603.06969* | Securing Cryptography in the Age of Quantum Computing and AI: Threats, Implementations, and Strategic Response (2026) | Review; notes that ML-KEM and ML-DSA implementations need care to avoid side-channel leakage. |
| 2109.09461* | Machine-Learning Side-Channel Attacks on the GALACTICS Constant-Time Implementation of BLISS (2021) | Three power side-channel attacks on a constant-time BLISS implementation. |
| 2505.11058* | Side Channel Analysis in Homomorphic Encryption (2025) | Survey of side-channel weaknesses in FHE implementations. |
| 1910.13063* | MaskedNet: The First Hardware Inference Engine Aiming Power Side-Channel Protection (2019) | Applies differential power analysis to neural-network model extraction and proposes a masked hardware defense. |
| 2601.13399 | QERS: Quantum Encryption Resilience Score for Post-Quantum Cryptography in Computer, IoT, and IIoT Systems (2026) | A readiness score for post-quantum deployments. |

The side-channel query also cited 2309.05610 (Privacy Side Channels in Machine Learning Systems) and
2310.06257 (SCAR: Power Side-Channel Analysis at RTL-Level), which are about side channels in general rather
than lattice schemes. The summaries were written from the abstracts stored in the corpus and were not
checked against the arXiv records. Check a paper at arXiv before citing it.

Superseded (2026-11-26): the 2026-07-05 version of this document described ML attacks as reaching n ≤ 128,
h ≤ 4, and treated everything beyond that as untested. That figure is SALSA's original reach as summarized
by PICANTE. Later papers in the same retrieved set report recovery at n = 350 (PICANTE), n = 512 (VERDE)
and n = 1024 for sparse binary secrets (Salsa Fresca), so the boundary the question asks about is not
where the earlier version placed it.

## From the question to code

The question became an oracle for the discovery loop, a level-set mapper and a reference attack. All of it
is in `phase0/aiscience/discovery/`.

| Module | Purpose |
|---|---|
| [`lwe.py`](../phase0/aiscience/discovery/lwe.py) | `LWEAttackSimulator`, the oracle selected with `AISCI_SIM=lwe` |
| [`lwe_instance.py`](../phase0/aiscience/discovery/lwe_instance.py) | toy LWE instances and the budget-capped baseline attack |
| [`boundary.py`](../phase0/aiscience/discovery/boundary.py) | `BoundaryMapper`, which maps the crack/safe boundary with false-discovery control |
| [`boundary_gp.py`](../phase0/aiscience/discovery/boundary_gp.py) | a Gaussian-process surrogate that predicts untested configs |
| [`estimator_proxy.py`](../phase0/aiscience/discovery/estimator_proxy.py) | the Lattice Estimator as an optional replacement for the placeholder |

`lwe.py`. A candidate is a config string such as `n=80,h=3,q=3329,secret=binary,beta=30` (`n` and `h`
required; defaults `q=3329`, `secret=binary`, `beta=20`). `true_value` is the cheap tier; `evaluate` calls
an `attack_backend` if one is given, else returns `true_value` plus Gaussian noise. `true_value` is a
placeholder, not a hardness estimate, and maximizing it finds the easiest corner (`n=2,h=0,beta=120` scores
1.0), not the boundary.

`lwe_instance.py`. `generate_lwe` builds `b = A·s + e mod q` with `m = min(max(2n, 40), 256)` rows, errors
uniform in [-2, 2] and a secret of exactly weight `h`. `sparse_search_attack` enumerates secrets of weight 0
to `h`. `baseline_attack_backend` runs it with a budget of 5,000 × `beta` candidate checks and returns 1.0
only if the recovered secret equals the generated one. It has four limits: it works on toy parameters
only, the search is told the true `h`, Gaussian secrets score 0.0, and the equality check uses the
generated secret, which a real attacker does not have.

`boundary.py`. `BoundaryMapper` treats each evaluation as a Bernoulli trial and spends its budget by
straddle acquisition over per-config Beta posteriors. A config is declared crackable only from one
fixed-size confirmation block, with Benjamini-Hochberg (or Benjamini-Yekutieli) over all configs. It also
fits a split-conformal band on `true_value` against measured crack rates and extracts an `n` to critical-`h`
frontier. A non-crack means "not cracked at this budget", and the band's nominal coverage is not guaranteed
because the calibration configs are chosen adaptively.

`boundary_gp.py`. `surrogate="gp"` fits an RBF Gaussian process over (`n`, `h`) and predicts a crack rate
and standard deviation for untested configs. Its hyperparameters are fixed, its standard deviation is not
calibrated, and `q`, `secret` and `beta` are not features.

`estimator_proxy.py`. `EstimatorProxy().difficulty_fn()` replaces the placeholder with the cost in bits of
the primal attack, computed by the Lattice Estimator in an external Sage environment. That cost measures a
classical lattice attack, not the ML or brute-force attack, and the mapping from bits to [0, 1] is a modeling
choice. Without Sage it falls back to the placeholder unless `strict=True`.

`aiscience discover` does not accept `AISCI_SIM=lwe`: it has no built-in pool of attack configs and exits
with an error. The loop is driven from Python; the commands and their outputs are in sections 2 to 6 of
[`pqc-research/SETUP.md`](pqc-research/SETUP.md).

## What a boundary map from the baseline shows

On 2026-11-26, `BoundaryMapper` with the baseline backend over `n` in {24, 32, 48}, `h` in 1 to 5,
`beta=5`, threshold 0.5 and a budget of 180 evaluations (the command is in SETUP.md; 17 s on 4 CPU cores)
reported:

```
  FDR (Benjamini-Hochberg, q=0.1): 10/15 configs significantly crackable (p_crack > 0.50) at false-discovery rate <= 0.1; not significant means unsupported, not safe
  ...
  frontier (per config group: n -> critical h, bracketed by last-crack / first-safe):
    n=24,beta=5               h*≈4.7 in (4, 5)
    n=32,beta=5               h*≈3.9 in (3, 4)
    n=48,beta=5               h*≈3.6 in (3, 4)
```

This frontier follows from arithmetic. With `beta=5` the search may try 25,000 candidates. The number of
binary secrets of weight at most `h` (`search_space_size` in `lwe_instance.py`) is 12,951 for n=24, h=4 and
55,455 for n=24, h=5; 5,489 for n=32, h=3 and 41,449 for n=32, h=4; 18,473 for n=48, h=3 and 213,053 for
n=48, h=4. The crackable side of each bracket is where the whole space fits in the budget. The run shows
that the mapper, the confirmation blocks and the false-discovery control work end to end on an oracle whose
answer is known in advance. It does not show anything about ML attacks.

The conformal step reported a band of ±0.64 around `true_value`, which says the placeholder does not predict
the baseline: it gives 0.475 for n=24, h=4 (posterior mean crack rate 0.93 after 12 trials) and 0.24 for
n=48, h=4 (0.17 after 4 trials, none cracked).

## Not done

No ML attack backend exists in this repository. Plugging one in and replacing the placeholder with the
Lattice Estimator are external steps listed in [`pqc-research/SETUP.md`](pqc-research/SETUP.md); none of
them has been run against this code. A boundary measured with an ML backend would still be a capability
frontier for that attack and budget, and each config tested is a hypothesis subject to the false-discovery
control in `boundary.py` (limit A2 in `architecture/11`).
