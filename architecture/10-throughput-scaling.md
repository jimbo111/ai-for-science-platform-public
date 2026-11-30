# 10 — Throughput Scaling of In-Silico Evaluation

Status: design document written 2026-06-27; last revised 2026-11-26. The code in `phase0/aiscience` is the source of truth.

Implemented in `phase0/aiscience`: a belief with uncertainty (`reasoning/belief.py`) and Gaussian-process beliefs (`discovery/surrogate.py`); the parallel content-addressed scheduler (`reasoning/scheduler.py`); a two-level fidelity option (`discovery/loop.py`); split-conformal intervals (`discovery/conformal.py`); a hypothesis ledger with deduplication and stream-level Benjamini-Hochberg (`reasoning/ledger.py`); the budgeted research program (`platform/program.py`).

Not implemented: the portfolio search controller over hundreds of branches, parallel verification by diverse verifiers, the learned search policy, and speculative execution.

The first architecture ([01](01-reference-architecture.md)) follows the strongest existing
autonomous-science systems (AI Scientist, AI co-scientist, Coscientist). Each of those runs one loop at a
time, which limits the gain to a constant factor of roughly 10x over a person doing the same steps. This
document describes the design changes aimed at larger throughput gains and the limits that bound them.

Scope of every estimate below: the gains are computable only where a problem has a defined coordinate
space and a cheap, accurate surrogate, that is, low-dimensional, parametric, surrogate-rich problems
(limit B1 in [11](11-open-problems-and-limits.md)). For open-ended mechanism discovery, or in domains
without a cheap surrogate, there is no calibrated belief model to optimize against, and the gain falls
back to that of a fast assistant with a good Bayesian-optimization loop. Parallel search also inflates
false discoveries unless promotion is gated by portfolio-level false-discovery control (limit A2), and
agreement between simulators is not physical truth (limit A1).

---

## 1. The ceiling of a serial loop

The first design is a serial, single-fidelity loop with a human in every cycle: one hypothesis, one
experiment, analysis, then the next. The time a research question takes is roughly

> time ≈ (experiments on the critical path) × (time per experiment) + (human serial latency)

The first term dominates: a long serial chain of experiments, each informing the next, in a regime where
most experiments are uninformative or fail. A serial loop cannot shorten that chain however fast each
step is, so all three terms have to be reduced together.

---

## 2. Three levers

| Lever | Mechanism | Estimated gain (unmeasured) | Term it reduces |
|---|---|---|---|
| Fewer experiments | Choose the most informative next experiment (Bayesian optimal design); never repeat known work | 10–100x | Critical-path length |
| Parallel experiments | Run hundreds to thousands of hypothesis branches at once, breaking the serial dependency | 100–1000x | Serial latency |
| Cheaper experiments | A fidelity ladder (ML surrogate, then reduced simulation, then full simulation) with most of the search at the cheap tier | 10²–10⁶x | Time per experiment |

None of these factors has been measured in this project; the ranges are order-of-magnitude design
estimates. If they were independent they would multiply (for example 10 × 100 × 100),
but §5 lists the reasons they do not multiply cleanly. The rest of this document is about realizing the
three levers while reducing the limits in §5, within the scope stated above.

---

## 3. Discovery as a search problem

The design change is to stop automating the researcher's steps one by one and to build a parallel,
self-pruning search over hypothesis space, driven by a belief model that is updated by every result.

The first version follows one path. The second searches a tree, breadth-first and in parallel, pruning
aggressively, guided by an explicit model of what it believes and how uncertain it is.

---

## 4. Architectural changes, by plane

### 4.1 Portfolio search controller (Reasoning plane)

Replace the single loop with a controller that manages a population of hundreds of concurrent
hypothesis-and-experiment branches. It allocates compute across them like a multi-armed bandit,
balancing exploration and exploitation, and prunes losing branches continuously. Sakana v2's tree search
is an early form of this; the design extends it to a full portfolio search with a value function.

- Implementation: the LangGraph loop becomes a fan-out scheduler over branches, each branch an instance
  of the first loop, and a bandit policy (for example successive halving or Thompson sampling) governs
  the budget.
- Termination is global: stop when the value of the best unexplored branch falls below a threshold, or
  when the world model's uncertainty about the goal is resolved, not on per-branch iteration caps.

### 4.2 Multi-fidelity ladder (Execution plane)

The Execution plane runs simulations; the change is to organize them as a cost hierarchy:

```
ultra-cheap ML surrogate  → screens thousands   (seconds each)
reduced / coarse sim      → confirms hundreds    (minutes each)
full high-fidelity sim    → validates dozens     (hours each)
[human / wet-lab]         → confirms a few        (out of band)
```

This is successive halving (Hyperband) applied to experiments: a candidate climbs the ladder only if it
survives the tier below, so full-price evaluations are rare. How much cost this saves depends on the
surrogate's price and accuracy in the domain; no figure was measured here. The surrogate tier is where
the corpus's methods (MACE, FNO, PINN-class models) become the cheap screen.

Surrogate out-of-distribution hazard ([11 §A3](11-open-problems-and-limits.md)): the hypothesis engine
looks for novel, out-of-distribution regions, which is exactly where ML surrogates are least accurate and
least calibrated. "Survives the cheap tier" can therefore mean "the surrogate was confidently wrong".
Every surrogate call must report uncertainty (conformal or deep-ensemble), and an out-of-distribution
flag must send the candidate to the full simulator instead of screening it out cheaply. A cheap tier
without uncertainty quantification promotes artifacts and skips the full simulation on the most
interesting cases. Cheap surrogates also do not exist in every domain (none is listed for quantum
chemistry or systems biology in [05 §3](05-experiment-execution-layer.md), and a CS/ML "experiment" is
itself the training run), so any saving is specific to a domain.

The shipped loop has a two-level version: it can screen at one fidelity and confirm each round's leaders
at another (`fidelity` and `confirm_fidelity` in `phase0/aiscience/discovery/loop.py`; the LWE oracle in
`discovery/lwe.py` accepts both), and `discovery/conformal.py` provides split-conformal intervals for
the winner ([20](20-phase1.4-conformal-calibration.md)).

### 4.3 Probabilistic world model (Knowledge plane)

In the first design, findings are re-indexed into search, which builds a growing set of facts. The change is
to maintain a quantitative belief model: a Bayesian or causal model of the domain in which every experiment
updates the posterior over mechanisms and parameters. The rest of the design depends on it:

- it supplies the uncertainty that information-optimal selection (§4.4) needs;
- it tells the system when it is confident enough to stop, so experiments are not wasted;
- it accumulates a model of the domain that sharpens with each result, rather than a folder of results.

Concretely, maintain per goal a structured model (a Gaussian process, a Bayesian network, or a learned
surrogate of surrogates) over the variables in play. A per-goal domain dataset provides the prior, the
experiments provide the likelihood, and the search controller optimizes against the posterior. Without a
belief model the controller has no basis for choosing which branch to fund.

Two limits apply ([11 §B1, §B5](11-open-problems-and-limits.md)). First, a calibrated posterior and
information gain require a defined coordinate space and a likelihood. These exist for parametric goals
(the Ax/BoTorch regime), not for coordinate-free mechanism discovery (Swanson, KG-CoI or LLM-proposed
hypotheses), where the world model is heuristic guidance rather than Bayesian inference and the §2
arithmetic does not apply. Second, the prior is not the paper corpus. The AI-for-science corpus (4,839
papers when this was written) teaches the pipeline; it is not data about domain mechanisms. The prior
has to be an explicit per-goal domain dataset (for example Materials Project or an assay set), ingested
per project.

In the shipped code the belief is `SimpleBelief` (per-candidate mean and variance) in
`phase0/aiscience/reasoning/belief.py`, or `GPBelief` and `EnsembleGPBelief` over candidate features in
`discovery/surrogate.py`.

### 4.4 Information-optimal experiment selection (Reasoning plane)

Choose each experiment to maximize expected information gain per unit of compute against the world
model's current uncertainty (Bayesian experimental design). Bayesian experimental design can cut the
number of experiments needed by a large factor on parametric problems; the size of the reduction
depends on the problem and was not measured here. Combined with the ladder, the objective is information
gain per unit of cost, not information gain alone. The Bayesian-optimization step of the first design
is a weak, single-objective version of this; the change makes it the organizing principle of the whole
search.

The shipped loop selects by upper confidence bound (mean plus an exploration weight times the standard
deviation) in `phase0/aiscience/discovery/loop.py`, not by expected information gain.

### 4.5 Parallel verification and frontier gating (Governance plane)

Amdahl's law applies: if generation runs 1000x faster but verification stays human and serial,
verification becomes the bottleneck. Verification therefore has to scale with generation:

- Every surviving finding is re-derived by N verifiers chosen to be diverse: a different model family
  and prompt, plus non-LLM checks such as statistical tests and symbolic checks. Agreement between
  copies of the same base model counts as one vote, not N ([11 §B3](11-open-problems-and-limits.md)).
- Replication means re-derivation on a different fidelity tier or simulator. Re-running
  `hash(params+sim_version+seed)` is a cache hit that reproduces the result by construction and catches
  nothing.
- A portfolio-level false-discovery procedure (Benjamini-Hochberg, q-values) gates promotion to the
  frontier; at the scale of 1,000 branches, reproducibility does not imply statistical validity
  ([11 §A2](11-open-problems-and-limits.md)).
- Humans review the frontier at milestones (for example "5 survivors out of 10,000, each re-derived
  across fidelities, with dissent and the false-discovery rate logged"), not every loop.

The design relies on diverse, cross-fidelity verification with false-discovery control; agreement among
copies of one model is not counted as independent evidence. The hard human gates of
[07](07-evaluation-safety-guardrails.md) stay at the frontier and for biosecurity and irreversible
actions.

In the shipped research program, a claim is promoted only if it is significant under Benjamini-Hochberg
over the whole ledger and then reproduces on held-out seeds (`phase0/aiscience/platform/program.py`; see
[23](23-multiagent-research-program.md)). The held-out run uses the same oracle with new seeds, not a
different fidelity tier.

### 4.6 Experiment ledger and learned search policy (Execution and Knowledge planes)

- Ledger: content-address every experiment, result and dead end so that work is never repeated within a
  tenant. This extends the first design's cache key, which covers the full prepared input and the
  container digest ([05 §1](05-experiment-execution-layer.md)). The ledger is tenant-scoped by default,
  and cross-tenant sharing is opt-in only: a global ledger across users would leak proprietary results
  and contradicts the single-organization, air-gapped model ([11 §C4](11-open-problems-and-limits.md)).
  Store dead ends with their goal context, since a dead end is relative to a goal and threshold and may
  be live for another project.
- Learned policy: a bandit over cheaply measurable proxies (realized information gain, survival of
  verification) gradually improves which branches get budget. It is not AlphaZero-style learning, because
  there is no cheap, reliable reward for "this discovery paid off"
  ([11 §B6](11-open-problems-and-limits.md)); that signal is sparse, delayed and partly human-judged.

### 4.7 Speculative execution (advanced)

Where experiment N+1 depends on the result of N, launch the likely next experiments for each plausible
outcome of N in parallel and keep the branch that the result confirms, as CPUs do with branch
prediction. This trades compute for latency on the critical path. It is expensive, so use it only on
high-value serial bottlenecks.

---

## 5. Limits on the speedup

- Compute. Some high-fidelity simulations are irreducibly expensive and cannot all be replaced by
  surrogates. The gain holds where cheap surrogates and parallel search dominate and fails where every
  experiment needs an expensive solver or a wet lab. This differs by domain; it is not a universal claim.
- Verification (Amdahl). Generating hypotheses faster than they can be verified has negative value.
  Verification has to scale one-to-one with generation, or it becomes the bottleneck.
- Correctness and novelty. LLMs generate ideas that are more novel but less valid (Si et al.,
  `2409.04109`, in the corpus). Fan-out without a strong world model and value function produces
  plausible errors faster. Speed multiplies the base hit rate, so the hit rate has to be fixed first.
- Redefinition of the space. The search space is bounded by the literature it is built from. The design
  speeds up thorough, laborious exploration of a defined space; it does not reliably produce the new idea
  that redefines the space.

These limits remove much of the raw throughput the levers would give. Any speedup applies to a chosen
subset of problems, and none has been measured here.

---

## 6. Where the gain is largest, by domain

| Where the throughput gain is largest | Where it stays compute-bound |
|---|---|
| Cheap, accurate surrogates exist (ML potentials, neural operators): molecular screening, materials property prediction, PDE design spaces | Problems needing irreducible high-fidelity simulation (large-scale DFT or CFD, full MD of large systems) at every step |
| Large combinatorial spaces where most of the cost is search, not any single run | Few experiments, each extremely expensive |
| Hypotheses that computation can decide | Hypotheses that ultimately need wet-lab confirmation |
| Domains with rich literature priors to seed the world model | Frontier areas with little prior data |

Start with problems in the first column. For problems in the second, the platform helps prioritize
expensive experiments rather than replacing them.

---

## 7. The scaled design

```
                ┌──────────── World model (Bayesian belief over the domain) ───────────────────┐
                │   prior = per-goal domain dataset · likelihood = experiments                 │
                │   posterior drives the controller                                            │
                │                                                                              │
 Search         │   spawns 100s of branches ──┬─ surrogate screen (1000s, sec)  ─┐             │
 controller ────┼─────────────────────────────┼─ reduced sim     (100s,  min)  ─┼─ promote     │
 (bandit over   │   value = information gain  └─ full sim        (dozens, hr)  ─┘              │
  hypotheses)   │   per unit of cost                                                           │
                │                                                                              │
                │   Parallel verification: N diverse verifiers + replication                   │
                └───────────────────────────────────────┬──────────────────────────────────────┘
                                                        ▼
                      [human reviews the frontier and biosecurity items, not each loop]
                                                        │
              Tenant-scoped ledger (every result and dead end) · learned policy improves
```

The first version automates the steps of one loop; the scaled version replaces the serial sequence of
experiments with a parallel search driven by uncertainty.

---

## 8. Decisions to make early

Most of the scaled design belongs to Phase 2 or later, but two decisions have to be made early or they
become rewrites:

1. Make the world model, the belief state, a first-class object from Phase 1, even as a crude Bayesian
   surrogate over the goal's key variables. Information-optimal selection, knowing when to stop and
   accumulating results all depend on it; adding a belief model later to a set of findings is a redesign.
2. Make experiments parallel and content-addressed from the start. The `Experiment` struct and its
   `idempotency_key` ([05](05-experiment-execution-layer.md)) extend into a fan-out scheduler and a
   ledger interface, even if Phase 1 runs only a few experiments concurrently. Adding parallelism to a
   serial loop later is a rewrite.

Both were built in the discovery loop: its decisions query a `Belief`
(`phase0/aiscience/reasoning/belief.py`), and its oracle calls, like those of the research program's
designer (`discovery/designer.py`), go through the parallel, content-addressed `ExperimentScheduler`
(`phase0/aiscience/reasoning/scheduler.py`). The level-set boundary mapper in `discovery/boundary.py`
calls its simulator directly.

Everything else (the full portfolio search, the upper tiers of the fidelity ladder, parallel
verification, the learned policy) can be added incrementally behind those two interfaces.

The search controller, world model and fidelity ladder also appear in the reference architecture, in
[01 §2.5](01-reference-architecture.md); this document gives the reasoning and the arithmetic.
