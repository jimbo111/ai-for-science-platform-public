# 11 — Open problems and limits

Status: design document written 2026-06-27; last revised 2026-11-26. The A2 false-discovery gates
exist in code (`phase0/aiscience/discovery/governance.py`, `phase0/aiscience/platform/campaign.py`,
`phase0/aiscience/federated/`), and the other items are design decisions or stated limits with no code
of their own. The code is the source of truth.

This is the register of the weaknesses found when docs 00–10 were reviewed adversarially from three
angles: ML engineering, software operations, and scientific validity. It exists so that nobody builds
on this architecture believing it has no gaps. Code docstrings cite its item ids (`architecture/11 A1`,
`A2`, `B1`), so the ids are stable.

Each item gives a severity, the problem, the fix or mitigation, and a status:

| Status | Meaning |
|---|---|
| `FIXED` | The design documents were corrected. This does not mean the fix exists in code; where it does, the item says so. |
| `SCOPED` | A constraint is now stated plainly. It bounds the product; it is not a bug. |
| `CLOSED` | Implemented and measured in code. |
| `OPEN` | An unsolved problem that has to be decided before or during the build. |

---

## A. Scientific validity

### A1 · critical · In-silico results are not reality, and the loop can compound artifacts · `OPEN`
The loop treats simulation results as ground truth and writes "validated" findings back into the world
model. "Validated" means that a result passed in-silico statistics and a human reviewed in-silico
output; it does not mean the result was confirmed against physical reality. If a surrogate or simulator
is wrong in the region being explored, iteration 1's artifact becomes iteration 2's prior, and the world
model grows more confident while growing more wrong. Re-running the same in-silico computation checks
reproducibility, not physical validity.

Mitigation, partly in place: every result the code reports carries the caveat "In-silico estimate only
— NOT experimental validation" (`discovery/loop.py`), and promoted findings are marked pending human
review in the campaign and the federated frontier. Not implemented: a declared validity domain per
simulator, a flag when the world model drifts outside literature-grounded or training-distribution
regions, and a required out-of-band check (held-out experimental data or a wet-lab result) before
anything is called a discovery. The reality-grounding policy has to be decided per domain; the
architecture cannot supply it.

### A2 · critical · Parallel search inflates false discoveries · `CLOSED` for the in-silico portfolio
The per-experiment statistical gate ([07](07-evaluation-safety-guardrails.md)) corrects for comparisons
within one experiment. It does nothing across many concurrent branches: test 1,000 null hypotheses at
p < 0.05 and about 50 pass by chance. Doc 10's lever ("more parallel branches, faster progress")
therefore produces false discoveries in proportion to parallelism. Pruning branches by world-model
uncertainty saves compute but not validity, because the world model is built from the same in-silico
results. The fix is an explicit false-discovery-rate (FDR) procedure (Benjamini-Hochberg) that gates
promotion from the parallel pool to the human frontier and the knowledge base, plus pre-registration
and held-out validation of survivors.

What the code does today:

- **Per-run gate.** `discovery/governance.py::statistical_gate` tests the winner against the runner-up
  with a one-sided Welch t-test on replicate standard errors and a Bonferroni correction over every
  candidate the oracle tested. It refuses to pass when either leader has fewer than 2 measurements.
- **Per-sweep gate.** `benjamini_hochberg` and `portfolio_fdr` (checked against the Benjamini and
  Hochberg 1995 worked example in `tests/test_phase1_finish.py`) run in the Phase-2 campaign:
  `run_cross_domain` applies BH across every domain step's corrected p-value, and
  `CampaignResult.promoted` is true only when the step passed its own gates and survives BH. Only
  promoted findings seed warm-start, so the knowledge graph does not build on unpromoted results.
- **Cumulative gate across sites and sessions.** `federated.CumulativeFDRLedger` keeps every
  within-site-corrected p-value in one persistent family and applies BH (or Benjamini-Yekutieli with
  `--dependence arbitrary`) over the whole family. `federated/online_fdr.py::OnlineFDRLedger` adds
  LORD++ (Ramdas et al. 2017) for irrevocable online promotion; its FDR guarantee holds for
  independent p-values only. See [19](19-phase3-federated.md).

A breach was found and fixed before this item was closed. The campaign first gated an early-stopped run. On a
null landscape, early stopping freezes a best-of-K winner after few observations. The winner's standard error
underflows, the gate emits p ≈ 0, and BH always rejects p = 0, so FDR control failed: with every hypothesis
null, the probability of at least one false promotion was measured at 0.06–0.14 against q = 0.05 in June 2026.
The first benchmark had used synthetic uniform p-values and a test path the campaign never ran. The campaign
now gates and replicates with `early_stop=False` (`platform/campaign.py`), and the benchmark measures the real
`run_cross_domain` path.

Measurements on 2026-11-26 (keyless, stub oracles):

| Gate | Command | Result |
|---|---|---|
| Per-run, null | `PYTHONPATH=. python3 eval/benchmark_phase1.py` (section D) | P(p_bonferroni ≤ 0.05) = 2.1% [95% CI 1.6%, 2.9%] for 2 candidates × 2 replicates, 1 round |
| Per-sweep, all-null | same, section D | sweeps with ≥ 1 false promotion: 0.0% [95% CI 0.0%, 6.0%] |
| Per-sweep, mixed | same, section D | real winner promoted in 100.0% [91.2%, 100.0%] of sweeps; 0 false promotions over 40 sweeps |
| Cumulative, all-null, 20 sites, q = 0.05 | `PYTHONPATH=. python3 eval/benchmark_phase3.py` (section A) | per-sweep gate: 961 false promotions over 1,000 trials; cumulative ledger: 46 (about 21 times fewer); P(≥ 1 false promotion) = 0.043, Wilson 95% [0.032, 0.057] |
| Online LORD++, all-null, α = 0.10 | the setting of `tests/test_online_fdr.py::test_controls_realized_fdr_under_the_null` (300 streams of 60 uniform p-values) | 8 of 300 streams (0.027) had ≥ 1 promotion; a per-test gate at p ≤ 0.10 makes about 6 false promotions per stream |

The cumulative interval contains q, so 1,000 trials cannot distinguish the realized rate from q; the
benchmark prints "inconclusive at this trial count".

Superseded (2026-11-26): this item earlier quoted the cumulative ledger at P(≥ 1 false promotion) =
0.048 with "about 30 times fewer false promotions", and LORD++ at 0.052. The first figure came from an
older version of the benchmark; no script in the repository produces the second. The table above
replaces both.

Scope: this controls statistical false discovery across the in-silico portfolio. It does not make an
in-silico screen real (A1). Transport between real sites (mTLS) is deployment work.

### A3 · critical · Surrogates are least reliable where the hypothesis engine looks · `SCOPED`; conformal calibration implemented, OOD escalation not
The hypothesis engine is designed to explore novel, out-of-distribution (OOD) regions (Swanson ABC, SciMON
novelty boost), which is where ML surrogates (MACE, FNO, PINN) are least accurate and least calibrated.
The fidelity ladder promotes survivors of the cheap tier, so a confidently wrong surrogate prediction in
a novel region can promote an artifact and skip the full simulation on the most interesting cases. The
fix is uncertainty quantification (conformal prediction or deep ensembles) on every surrogate call, and
an OOD flag that escalates the candidate to the full simulator instead of screening it out.

Implemented ([20](20-phase1.4-conformal-calibration.md)): `discovery/conformal.py::calibrate_belief`
gives split-conformal intervals for a fresh, non-selected candidate. On 2026-11-26,
`PYTHONPATH=. python3 eval/benchmark_conformal.py` measured the GP belief's raw 90% band at 100.0%
coverage (too wide), while the conformal interval covered 89.8% ± 0.8% of fresh 3-replicate means and
was 74% narrower. For its winner the discovery loop reports a different quantity: a
measurement-repeatability band from held-out replicate residuals of the other candidates, which is not
a coverage guarantee for the selected winner. Not implemented: routing low-confidence candidates to a
more expensive oracle.

### A4 · major · Knowledge-graph hypotheses are associations, not mechanisms · `SCOPED`
The knowledge graph is built by relation extraction from text (co-occurrence and stated correlations). A
Swanson path from A through B to C says nothing about whether A causes C, or whether A, B and C share an
unmeasured common cause. Feeding such paths into a "causal world model" and updating posteriors over
mechanisms claims more than the data supports. Fix: hypotheses distinguish "association suggested by
literature" from "proposed causal mechanism"; the pre-registration schema gains a causal-identification field
(confounders, implied counterfactual); interventional in-silico tests are preferred over purely predictive
ones.

### A5 · major · The compounding loop amplifies publication bias · `SCOPED`
The literature over-represents positive results, and the corpus is a further-curated slice. That prior
seeds the world model, and the loop adds back only in-silico positive findings, so the prior drifts
further positive in directions already explored. An in-silico null is not a real null; it may only mean
that the surrogate predicted no effect. Fix: acknowledge the inherited bias, weight in-silico nulls
explicitly as evidence against literature-positive priors, and use bias-aware priors where possible.

---

## B. ML capability

### B1 · critical · The world model is well defined only for parametric optimization · `SCOPED`
A Bayesian or GP posterior and expected information gain need a fixed, enumerated variable space with a
likelihood p(result | hypothesis). That is the Ax/BoTorch regime, the laborious exploration of a defined space
that doc 10 §5 already concedes. The discovery stack (Swanson paths, KG chain-of-ideas, free-text LLM
proposals) produces discrete mechanism candidates with no coordinates, no likelihood and no metric, and a
calibrated posterior over "the space of all mechanisms" does not exist. Doc 10 §2's headline multiplication
(10 × 100 × 100 = 10⁵) runs through information-optimal selection that is computable only inside the
optimization regime.

Consequence: the large speed-ups claimed in doc 10 hold only for low-dimensional parametric goals.
Outside that regime the system is a literature assistant plus a Bayesian-optimization loop, and "world
model" and "information gain" are heuristics, not calibrated quantities. This is the most important
correction in the register: build and price the parametric regime, and treat the general search engine
as a later goal. The code follows this split: the discovery loop and its gates work on enumerated
candidate pools with an oracle; the literature copilot makes no posterior claims.

### B2 · major · Open-model reliability is measured per call, but long runs need it per trajectory · `SCOPED`
"About 0% tool-call failure at 32B" is a single-call figure. A run of 4 agents × 20 iterations × 5 calls
has 400 or more steps, and even at 99% per step only about 1.8% of runs finish without an error.
Constrained decoding fixes the shape of JSON output, not its meaning (a wrong `simulator_id`, a wrong
metric reference), and retries repeat a wrong but valid call. Fix: report mean steps between human
interventions instead of "autonomy between gates", expect frequent halts in the near term, and keep the
halt-and-notify boundaries. Unattended multi-day operation is a later milestone, not a Phase-1
capability.

### B3 · major · Verifier agents share errors, and "replication" was a cache hit · `FIXED` in doc 10 §4.5
With an open-model-first stack serving about two model families, N skeptic agents on a shared base
reduce variance, not bias: they agree on the same misreading. "Auto-replicate from provenance" re-ran
`hash(params + sim_version + seed)`, which is defined as a cache hit, so it reproduced the result by
construction. Fix: diverse model families and prompts across verifiers, non-LLM verifiers (statistical
tests, a re-run on a different fidelity tier or simulator), and replication redefined as cross-fidelity
re-derivation. Same-base agreement counts as one vote. In code, the campaign's replication gate
(`platform/governance.py::independent_replication`) re-runs the loop on seed blocks disjoint from the
primary run, so a replicate is a fresh measurement, not a cache hit.

### B4 · major · LLM-as-judge decides ranking but is declared unreliable for verification · `SCOPED`
Elo debate and LLM-judged feasibility decide what gets pursued, while doc 07 says an LLM judge is not a
substitute for verification, and the CiteGuard verifier is itself an LLM agent at 68.1% on CiteME (doc
03). A ranking judge is non-circular only if the verifier is stronger. Fix: present Elo and feasibility
scores strictly as inputs to human triage, never as a correctness signal, and ground ranking in cheap
experimental signal where possible. In code, the campaign's Elo rating is built from oracle-derived
belief estimates (`platform/elo.py::belief_comparator`), is displayed only, and gates nothing.

### B5 · major · The corpus is the wrong kind of prior · `FIXED` (scoping) in doc 10
The corpus at the time of this review (4,839 papers) is AI-for-science method and meta literature. It
teaches the system how to build the pipeline; it is not domain-mechanism data that could seed a
Bayesian prior over a materials or biology problem (that would need, for example, the Materials Project
or the MACE training set). Corpus precision was also imperfect (the most-cited items included NumPy and
the FAIR principles). The corpus has since grown to 67,708 papers in 34 categories, which does not
change the point. Fix: separate the platform corpus from a per-goal domain prior ingested per project,
and do not claim that the world-model prior comes for free.

### B6 · minor · An AlphaZero-style learned policy needs a reward that does not exist · `FIXED` in doc 10 §4.6
AlphaZero has a cheap, exact, automatable reward (win or loss). "Did this discovery pay off" is sparse,
delayed and partly human-judged. Fix: drop the AlphaZero framing; use a bandit over cheaply measurable
proxies only (realized information gain, survival of verification).

### B7 · minor · "Swanson linking has zero hallucination" overclaims · `FIXED` in doc 03
The Cypher query is deterministic, but its input edges carry 15–30% extraction noise. A deterministic
query over noisy input is not free of hallucination. The wording in doc 03 was corrected.

---

## C. Buildability and operations

### C1 · critical · The only sandbox was pre-1.0, and GPU jobs ran outside it · `FIXED` (design): Kata Containers by default ([13 §U1](13-findings-review-and-updates.md))
Microsandbox is pre-1.0 and was the only self-hostable sandbox for arbitrary agent code, while sandbox
escape is one of the top three risks to the product. Multi-GPU HPC jobs ran outside the microVM, so the
most expensive jobs had the least containment. (gVisor has experimental GPU support through `nvproxy`,
but only for selected GPUs and drivers.) Fix: Kata Containers as the production sandbox or a hard
contingency; GPU jobs on an isolated node pool with no mounted secrets and an egress firewall; a
security engineer and recurring sandbox penetration tests in the budget. The current code runs no
model-generated code, so it contains no sandbox yet.

### C2 · critical · Temporal and LangGraph both want to own control flow · `SCOPED`
Both frameworks want to own control flow and durability. Reconciling them imposes constraints that leak into
application code: deterministic-only workflow nodes, serializable-only state, `InMemorySaver`, async-only
edges, and the open question of where stochastic Ax/BoTorch code runs. The integration is new on both sides,
and durability, a main differentiator, would rest on young glue code. Fix: Phase 0/1 on the Postgres
checkpointer or DBOS (as the docs already say); evaluate Temporal alone before committing; pin versions and
add conformance tests.

### C3 · critical/major · The `Experiment` interface was untyped and its cache key unsound · `FIXED` in doc 05
`params: dict` and `metric_spec: dict` hide structurally incompatible simulator I/O (an MD trajectory, a
flux-balance-analysis (FBA) flux vector, a PDE field); one `Result` schema cannot hold them, and LLM-populated
dicts fail at run time. Worse, `idempotency_key = hash(params + sim_version + seed)` omitted input files
(structures, meshes, force fields, pseudopotentials), which gives silently wrong cache hits. Fix: a pydantic
schema per `simulator_id` validated before dispatch, a small set of typed result variants, and a cache key
that is the content hash of the fully prepared input directory plus a pinned container digest. In code, the
`ExperimentScheduler` (`reasoning/scheduler.py`) keys each experiment by a SHA-256 over its domain, simulator
id, parameters, prepared inputs and seed, and never caches a failed one. The container-digest part is not
wired: no caller sets `env_digest`.

### C4 · major · A global cross-user experiment ledger contradicts tenant isolation · `FIXED` in doc 10 §4.6
Doc 10 described the ledger as shared across all runs and users, which contradicted "single
organization; tenancy is Phase 2" (doc 00) and the tenant isolation in doc 06; a global ledger leaks
proprietary results in an air-gapped pharma deployment. A dead end is also relative to a goal and a
threshold, so storing it as globally true prunes branches that are still live for another project. Fix:
a tenant-scoped ledger with opt-in sharing only, and nulls stored with their goal context.

### C5 · major · About 20 stateful systems is too much for a small team and for customer IT · `SCOPED`
The Phase-2 stateful systems (Temporal, Qdrant, Neo4j, a Microsandbox pool, AiiDA with RabbitMQ,
vLLM/SGLang, LiteLLM, TEI, MinIO, Postgres, Langfuse with ClickHouse, Phoenix, Vault, Harbor with
Postgres and Redis, MLflow, DVC, Graphiti with its own graph database, Prometheus/Grafana/Loki,
Kubernetes, ArgoCD) number about 20, each air-gapped with its own backup, upgrades and secret rotation.
Customer IT in research organizations cannot operate air-gapped Kubernetes with the GPU operator, Vault
and Temporal. Fix: ship Phase 0/1 as a single-node Docker Compose appliance or VM, price the Kubernetes
platform as co-operated professional services, use one observability stack (Langfuse or Phoenix), and
plan for a dedicated platform engineer in Phase 2 (a team of about 6–8).

### C6 · major · There was no cost model · `FIXED` (framing) in doc 08
GPU servers (2–8 H100s) cost money around the clock regardless of per-token cost, tree search "can
exceed $500 per run", and doc 10 proposed hundreds to thousands of branches with a 235B judge per
debate. There was no throughput, GPU-hour or per-branch arithmetic, so the cluster could not be sized
and the product could not be priced. Fix: a cost model of branches × iterations × calls × tokens ÷
tokens per GPU-second, wall-clock time per fidelity tier, and a hard global GPU-hour budget at the
search controller. Speed-up claims need this denominator.

### C7 · minor · Graphiti memory pulls the deferred knowledge graph into Phase 1 · `FIXED` in docs 04 and 08
Graphiti requires Neo4j or FalkorDB, so Phase-1 episodic memory would pull in the Neo4j deferred to
Phase 2 (doc 01 §8) or the FalkorDB rejected for its SSPLv1 license. Fix: Phase-1 memory on Postgres
with pgvector (or Mem0); Graphiti with Neo4j only in Phase 2. (The current code keeps its knowledge
graph in memory and persists it to JSON: `platform/knowledge_graph.py`.)

### C8 · minor · The biosecurity classifier is mandatory but unspecified · `SCOPED`
No open-source, air-gappable, production biosecurity classifier exists off the shelf. Fix: scope it as an
ontology and keyword screen (pathogen, toxin and transmissibility terms) plus mandatory routing to a
human; the human routing is the control. In code, `platform/governance.py::safety_screen` is such a
keyword screen, and a flagged campaign step runs no experiments unless the campaign is built with
`run_flagged=True`.

### C9 · minor · Whole categories of build work are unspecified · `OPEN`
Missing from the design: the gate-review UI (it has to render and diff a frozen checkpoint, not a summary),
schema migrations across Postgres, Qdrant and Neo4j, backup and disaster recovery for about 20 systems
(write-once-read-many audit storage complicates restores), a test strategy for non-deterministic agents
(Temporal's deterministic replay helps here), and CI/CD beyond "ArgoCD exists". An engineering-practices
document should come before the Phase-1 build.

---

## D. Claims and positioning

### D1 · major · The system is most valuable where scientific need is lowest · `SCOPED`
The system's value is highest on well-mapped combinatorial spaces with cheap surrogates, which is where
the scientific need is lowest. For the hardest problems (poorly characterized disease, emergent
phenomena, new classes of materials) the space is ill defined and surrogates do not exist. The
per-domain map in doc 10 §6 says so but was buried. Fix: state the constraint up front (README and doc
10 §2), and bind doc 10 §2's multiplicative arithmetic to the parametric, surrogate-rich regime.

### D2 · major · Air-gapped citation and novelty checks degrade silently · `FIXED` (design): local OpenAlex/Crossref snapshot ([13 §U2](13-findings-review-and-updates.md))
Gate-3 citation verification resolves DOIs against Crossref or Semantic Scholar, which needs the network or a
full local Crossref mirror (the corpus is not Crossref). In an air-gapped deployment, citation verification
would silently degrade to "verifiable only within the local corpus", and novelty checks would report more
false novelty. Fix: state what verification covers offline and online, ship a local DOI and metadata store,
and flag "citation or novelty unverifiable: outside the local corpus" instead of passing silently. In code,
the copilot cites only passages retrieved from the local corpus and checks each claim against its cited
passage (`knowledge/citations.py`); the local DOI store is not implemented.

---

## How to read this register

- `FIXED` items are corrected in the linked design documents. Unless the item says otherwise, the fix is
  a design decision, not code.
- `SCOPED` items bound the product; they are not bugs.
- `CLOSED` items are implemented and measured; A2 is the only one.
- `OPEN` items (A1 reality grounding, C9 unspecified build work) have to be decided before or during the
  build. The architecture does not resolve them.

The architecture holds as an engineering plan for a literature-grounded research assistant with a
Bayesian-optimization loop in surrogate-rich, parametric domains. Three limits bound everything beyond
that, and no amount of engineering removes them: simulators are not reality (A1), parallel search
inflates false discovery (A2), and a belief model needs coordinates (B1).
