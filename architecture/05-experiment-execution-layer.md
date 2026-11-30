# 05 — Experiment and In-Silico Execution Layer

Status: design document written 2026-06-28; last revised 2026-11-26. The code in `phase0/aiscience` is the source of truth.

Implemented in `phase0/aiscience`: the `Simulator` protocol with fixed in-process oracles in `discovery/`, selected by `AISCI_SIM`: stub and RDKit QED (`simulator.py`), shape screening and AutoDock Vina docking (`oracles.py`), and an LWE attack oracle (`lwe.py`). The discovery loop and the research program run them through the content-addressed `ExperimentScheduler` in `reasoning/scheduler.py`; the level-set boundary mapper in `discovery/boundary.py` calls its oracle directly.

Not implemented: the sandbox, the workflow engine, the artifact store, the tracking server, and the simulator packages listed here.

This plane is the testing environment. It takes an `Experiment` struct from the Reasoning plane, runs it
safely as a numerical simulation or an ML surrogate, and returns the results with full provenance. It
is the most security-sensitive plane, because it runs generated code, and it is where cross-domain
support happens, through simulator plugins.

Reference architecture: FermiLink (arXiv 2604.03460, checked 2026-06-26; see
[09](09-sources-and-corpus-map.md)) shows the same separation, a four-layer "progressive disclosure"
from knowledge base to workflow template to execution adapter to HPC dispatch, covering about 50
packages in 9 domains (56.1% figure reproduction on its benchmark). This design adopts its core idea, a
uniform experiment contract over heterogeneous simulators.

---

## 1. The `Experiment` abstraction

The only contract between the agent loop and the infrastructure:

```python
Experiment = {
  "run_id": str, "iteration": int, "domain": str,
  "simulator_id": str,            # which plugin
  "params": dict,                 # domain parameters
  "seed": int,                    # mandatory; deterministic launcher wraps seedless sims
  "resource_caps": {"wall_s": int, "mem_gb": int, "cpus": int, "gpus": int},
  "idempotency_key": str,         # content hash of the FULL prepared input_dir + pinned container digest + seed
                                  #   (NOT just params — most sims read input files: structures, meshes,
                                  #    force-fields, pseudopotentials; hashing params alone = silent wrong cache hits)
  "metric_spec": dict,            # LOCKED at pre-registration; agent cannot mutate
}
```

```
Agent → Experiment → Workflow engine (schedule/retry) → Sandbox (isolate) →
        Simulator plugin (prepare→run→parse) → Result store (outputs + provenance_id)
```

Each plugin implements three calls: `prepare(params)` returns an input directory, `run(input_dir)`
returns an output directory, and `parse(output_dir)` returns a `Result`. The workflow engine calls the
three, the sandbox wraps them, and nothing else crosses the boundary. New domains, and later a robotic
backend, are added without changing anything else.

The interface is typed, not a free-form dict ([11 §C3](11-open-problems-and-limits.md)). `params` and
`Result` are not one universal `dict`: MD trajectories, flux-balance fluxes and PDE fields are
structurally incompatible. Each `simulator_id` ships a pydantic input schema, validated before dispatch
so that an LLM-populated experiment fails fast rather than at run time, and maps to one of a small set
of typed `Result` variants. The contract is narrow in shape (prepare, run, parse) and strict in type.

In the shipped code, `Experiment` (`phase0/aiscience/reasoning/scheduler.py`) has the fields `domain`,
`simulator_id`, `params`, `seed`, `env_digest`, `inputs` and `resource_caps`. Its idempotency key is the
SHA-256 of a canonical form of all fields except `resource_caps`. `env_digest` is a constant that no
caller sets, so the key does not yet cover a container or environment digest. Simulators implement
`is_valid` and `evaluate` (`discovery/simulator.py`), not prepare, run and parse.

---

## 2. Sandboxing generated code

| Choice | Use for | Reason |
|---|---|---|
| Microsandbox (libkrun microVMs, Apache-2.0) | Default for all generated code | Hardware isolation, about 320 ms boot, snapshot and fork for checkpointing, a single self-hostable binary, cgroup-v2 caps, VFIO GPU passthrough (checked 2026-06-26) |
| gVisor (Apache-2.0) | Low-risk, read-only surrogate inference | Lighter syscall interception; experimental NVIDIA GPU support through `nvproxy` for selected GPUs and drivers; check that the GPU and driver are covered |
| Kata Containers (Apache-2.0, CNCF) | Production default for code that writes | Mature, Kubernetes-native VM isolation with GPU passthrough; the hardened alternative to pre-1.0 Microsandbox ([11 §C1](11-open-problems-and-limits.md)) |
| Warm container pool | Sub-second surrogate calls (single-point FNO or MACE) | Skips microVM boot where the threat model is low (read-only inference) |
| Raw Docker | Never for generated code | Container escape through kernel CVEs is a real threat |

The sandbox default was later changed to Kata Containers; see [13 §U1](13-findings-review-and-updates.md)
and ADR-07 in [02](02-architecture-options-and-adrs.md).

Controls: no default network (network access is an explicitly granted, bounded tool call); hard
wall-time, memory and CPU caps at the VM; a watchdog that kills orphaned VMs; and a static pre-screen
of generated code (Bandit for Python, Semgrep rules) before dispatch, so that obviously unsafe code is
rejected before it reaches the sandbox. Multi-GPU HPC jobs run on the cluster scheduler outside the
microVM, with weaker isolation that has to be documented and accepted.

See [07](07-evaluation-safety-guardrails.md) for the documented AI Scientist sandbox-escape incident.
That document also explains why two controls are mandatory: no default network, and an external,
immutable audit log.

---

## 3. Simulator and surrogate plugins

Licenses in the tables of this section are as recorded on 2026-06-28 and were not re-checked on
2026-11-26.

| Domain | Simulators | ML surrogates | Licenses |
|---|---|---|---|
| Molecular dynamics | OpenMM, LAMMPS | MACE, NequIP/Allegro (through OpenMM-ML or LAMMPS pair styles) | MIT / GPL-2; MIT |
| Quantum chemistry | PySCF, Psi4 | None | Apache-2.0 / LGPL-3 |
| Materials | pymatgen, ASE (calculators over Quantum ESPRESSO and others) | MACE, GNoME-style models | MIT / LGPL-3 |
| Systems biology | COBRApy (flux balance), Tellurium/libRoadRunner (ODE/SBML) | None | LGPL / Apache-2.0 |
| PDE / physics | FEniCSx, FiPy | FNO (neuraloperator), DeepXDE / PINNs | LGPL-3 / BSD; MIT / Apache-2.0 |
| Agent-based | Mesa | None | Apache-2.0 |

Three plugin types ([13 §U3](13-findings-review-and-updates.md)): the execution interface accepts a
simulator, an ML surrogate or a domain foundation model. Domain foundation models are often the
cheapest and most accurate "experiment" in their domain and form their own fidelity tier:

| Domain | Predictive foundation model (execution tier) | License | Note |
|---|---|---|---|
| Protein structure and interaction | Boltz-2 (structure and binding affinity), ESMFold / ESM-2 | MIT | Its authors report binding-affinity estimates approaching those of free-energy perturbation (FEP) at a cost at least 1000x lower (bioRxiv `10.1101/2025.06.14.659707`, in the corpus); the MIT license permits commercial use |
| Avoid for a product | AlphaFold3 | CC-BY-NC-SA with gated weights | Non-commercial only; substitute Boltz-2 |
| Materials | MatterSim (property simulation) | MIT | Pairs with MatterGen (generative, below) |

Generative foundation models (MatterGen for materials, RFdiffusion for proteins, Boltz design) belong
to the hypothesis step as candidate proposers; see [03 §4](03-knowledge-and-hypothesis-layer.md).

Surrogate strategy: ML surrogates (MACE for atomistic forces, FNO for PDE operators, PINNs for
physics-constrained fields) and domain foundation models are far cheaper per evaluation than full
simulation, which is why the loop screens with them first; a full simulation per iteration is often
too slow or expensive. The pattern is to screen broadly with a surrogate or foundation model and then
validate promising candidates with the full simulator. These methods are in the corpus: MACE `2206.07697`, FNO
`2010.08895`, PINNs `10.1016/j.jcp.2018.10.045`, graph-network simulation `2002.09405`; domain
foundation models in category 06: AlphaFold `10.1038/s41586-021-03819-2`, ESM-2 `10.1126/science.ade2574`,
MatterGen `2312.03687`.

Licensing cautions: LAMMPS and Quantum ESPRESSO are GPL-2 (fine for internal use, not relicensable);
VASP is commercial (an optional plugin only, never a default); audit Quantum ESPRESSO pseudopotential
dependencies for proprietary components.

---

## 4. Driving the loop with active learning and Bayesian optimization

The outer search decides what to try next.

- Ax / BoTorch (MIT, Meta) is the primary choice: batch BO, multiple objectives, noisy observations, and
  JSON-serializable experiment state (needed for Temporal resumability). It has been used in autonomous
  materials labs (A-Lab). Cap expensive regions through the `GenerationStrategy` and set a global
  `max_trials`.
- Optuna (MIT) suits simpler hyperparameter-style sweeps (ML training experiments).
- Use BO for expensive black-box experiments (small N, multiple objectives) and Optuna for cheap sweeps
  with many trials.

This step connects a single experiment to a closed loop, and the corpus's experiment-design work
(self-driving labs `10.1038/s44160-022-00231-0`, closed-loop battery optimization
`10.1038/s41586-020-1994-5`) describes how it is done in practice.

The shipped loop does not use Ax or BoTorch. `phase0/aiscience/discovery/loop.py` keeps a belief with
uncertainty per candidate (`reasoning/belief.py`, or a Gaussian-process belief in
`discovery/surrogate.py`) and spends each round's budget on the candidates with the highest upper
confidence bound; see [18](18-phase1-cost-asymmetric-oracle.md) and
[20](20-phase1.4-conformal-calibration.md).

---

## 5. Reproducibility, provenance and tracking

| Concern | Mechanism |
|---|---|
| Determinism | A mandatory seed in every `Experiment`; pinned thread count; for GPU surrogates set `CUBLAS_WORKSPACE_CONFIG=:4096:8` and `torch.use_deterministic_algorithms(True)`; classical MD (OpenMM, LAMMPS) is reproducible given seed and thread count |
| Immutable artifacts | Content-addressed storage (MinIO, S3-compatible) keyed by `hash(full prepared input_dir + container digest + seed)`, not by parameters alone. Keying by parameters alone causes silent wrong cache hits. A version string is not enough, because GPU non-determinism (§6) means the same key can produce different bytes. Re-running the same key is a cache hit. |
| Workflow and provenance graph | Covalent (MVP, Apache-2.0), then AiiDA (scale and HPC, MIT; immutable input and output provenance, native SLURM/PBS) |
| ML metrics | A self-hosted MLflow tracking server (Apache-2.0); ClearML for a single interface; DVC for dataset lineage |
| Standard record | A Workflow-Run RO-Crate per run (inputs, code, parameters, outputs, environment); see [07](07-evaluation-safety-guardrails.md) |

MinIO is AGPL-3.0 (as checked in November 2026), and its official Docker image may no longer pull.

---

## 6. Failure modes and mitigations

| Failure mode | Mitigation |
|---|---|
| Sandbox escape | VM isolation, a patched host kernel and seccomp; no default network; gVisor as an extra layer where applicable; periodic adversarial penetration tests of the sandbox |
| GPU and MD non-determinism | The deterministic flags above; pinned seeds and threads; exact versions recorded |
| Multi-GPU isolation gap | HPC jobs run outside the VM through the scheduler, with documented weaker isolation; keep those jobs read-only on data where possible |
| Simulator licensing creep | Audit full dependency trees; flag GPL-2 (LAMMPS, Quantum ESPRESSO) and commercial (VASP) explicitly |
| Runaway compute | Per-experiment wall-time caps and a global `max_trials`; BO budget at the `GenerationStrategy`; AiiDA pause and resume for human inspection |
| Cold-start latency in tight surrogate loops | A warm container pool for sub-second read-only inference; microVMs reserved for code that writes |
| AiiDA operations overhead (RabbitMQ, Postgres, daemon) | Start with Covalent or Snakemake; adopt AiiDA only when HPC provenance depth is needed |
| Silent, undocumented data transforms (seen in Sakana's and Agent Laboratory's systems) | Require data-provenance logging before execution; check dataset checksums against pre-registered hashes; treat undocumented transforms as a pipeline failure |

Papers in the corpus behind this plane: FNO `2010.08895`, MACE `2206.07697`, PINNs
`10.1016/j.jcp.2018.10.045`, graph-network simulation `2002.09405`, SINDy `10.1073/pnas.1517384113`, AI
Feynman `1905.11481`, FunSearch `10.1038/s41586-023-06924-6`, self-driving labs
`10.1038/s44160-022-00231-0`.
