# 14 — Phase 1 bottleneck and roadmap

Status: design document written 2026-06-28; last revised 2026-11-26. Roadmap steps 1.1, 1.2 and 1.4
are implemented in `phase0/aiscience/discovery/` (`generators.py`, `surrogate.py`, `oracles.py`) and step
1.3 in part (`loop.py`: scalarized multi-objective search, fidelity settings, batch diversity; no
BoTorch). The code is the source of truth.

How the Phase-1 discovery loop ([`phase0/aiscience/discovery/`](../phase0/aiscience/discovery/)) was
limited in June 2026, what addresses those limits, and the order in which to build. The analysis came
from a research pass over the corpus at the time (3,533 papers), run through the platform itself with
real models (`nomic-embed-text` embeddings and a DeepSeek model for synthesis). Every arXiv id and DOI
cited below was checked again on 2026-11-26 and is present in the current corpus shards
(`papers/papers-0001.json` to `papers-0007.json`).

## The bottleneck (June 2026)

Phase 1 ran selection over a fixed candidate pool with an independent belief per candidate (a running
mean and variance with UCB acquisition). That gave two coupled limits:

1. No search. The loop ranked a list it was given and could not propose new candidates. Chemical space
   is estimated at around 10⁶⁰ molecules, so any fixed library is a tiny sample of it.
2. No generalization. Each candidate's belief was independent, so evaluating A said nothing about B.
   Unseen candidates could not be scored, and the number of evaluations grew linearly with pool size.

The loop was an efficient ranker, not a search procedure. The architecture had anticipated the fix: the
`Belief` protocol (`reasoning/belief.py`) was designed to be swapped for a Gaussian process without
changing its callers, and the loop had a place for a proposal step. Both changes fill existing seams.

## What the corpus says

| Sub-problem | Evidence (arXiv id or DOI) | Takeaway |
|---|---|---|
| Sample-efficient surrogate BO | Ranking-based BO `2410.09290`; Bayesian GNN surrogate `2012.02089`; foundation-model surrogates `2603.12567` | A generalizing surrogate with uncertainty is the main lever |
| Generative de novo design | Generative chemistry survey `2008.09000`; equivariant graph and 3D generation `2304.12436`; evaluation pitfalls `2501.05457` | Generation works, but library size confounds evaluation; measure carefully |
| Latent-space (VAE) optimization | MolGenSurvey `2203.14500`; active-learning generative design `2103.00608` | Continuous latent BO avoids enumerating a discrete space |
| Acquisition, batches, self-driving labs | Multi-fidelity AL with GFlowNets `2306.11715`; multi-stage BO `2512.15483`; self-driving-lab review `10.1038/s44160-022-00231-0` | Batch diversity and multiple fidelities make active learning pay off |
| Multiple objectives and synthesizability | Reaction-template GFlowNet (RxnFlow) `2410.04542`; TANGO synthesizability reward `2410.11527`; BO against generative AI benchmark `2511.00070` | Synthesizability is required; BO with a surrogate often beats pure generation for constrained multi-objective design |

The strategic finding is from `2511.00070`: Bayesian optimization with a good surrogate generally
outperforms purely generative models on practical constrained multi-objective design. So the surrogate
and the acquisition come before any heavy generator.

## The fix: four changes

**A. A generalizing surrogate.** Replace the independent `SimpleBelief` with a model over candidate
features (Morgan/ECFP fingerprints through RDKit, or learned embeddings such as ChemBERTa or Uni-Mol,
`2603.12567`) that predicts a mean and standard deviation for unseen candidates: a GP with a Tanimoto
kernel, or a Bayesian GNN (`2012.02089`). In code this is a new `Belief` implementation behind the
existing protocol; the loop already calls `predict`, `update` and the acquisition.

**B. Candidate proposal.** Turn ranking into search with a step that generates new candidates each
round. Start cheap: genetic-algorithm or SELFIES mutation (GraphGA, STONED; pure RDKit, no training; the
corpus has BoGA, `2603.02753`, for protein design) over the current leaders, behind a synthesizability
gate (an RDKit SA score, or generation from building blocks and reaction templates, `2410.04542`,
`2410.11527`). Heavier options later: GFlowNets, latent-space BO, or edits proposed by the self-hosted
LLM.

**C. Better acquisition.** Batch diversity (q-acquisition, local penalization or DPPs) so a batch is not
a set of near-duplicates; multi-objective acquisition (Pareto front, hypervolume, qEHVI); multiple
fidelities (`2306.11715`), screening with a cheap surrogate and confirming with the expensive oracle,
mapped onto the scheduler's resource caps.

**D. Higher-fidelity oracles** (the A1 axis, independent of A to C). RDKit property calculation, then
docking (AutoDock Vina), ML property predictors, MD or DFT surrogates. Each is a new `Simulator`.

## Roadmap and what was built

| Step | What | Code change | Status (2026-11-26) |
|---|---|---|---|
| 1.1 | GA/SELFIES proposal with a synthesizability gate | proposal step in `DiscoveryLoop`; new `generators.py` | Implemented. `StringMutationGenerator`, `SelfiesMutationGenerator` and `LLMGenerator` (`AISCI_GENERATE=none\|mutate\|llm`); the loop admits only proposals that pass the oracle's `is_synthesizable`. For the RDKit oracle that check is a proxy (common organic elements, no formal charges, drug-like mass), not an SA score. |
| 1.2 | GP surrogate over fingerprints | new `Belief` implementation | Implemented. `GPBelief` and `EnsembleGPBelief` (`AISCI_SURROGATE=gp\|ensemble`; the default stays `independent`): Tanimoto kernel over hashed n-gram counts or Morgan fingerprints, numpy only. |
| 1.3 | Multi-objective and multi-fidelity acquisition | acquisition and fidelity tiers | Partly implemented. Several objectives are scalarized with a reported Pareto front; oracles that support it take a `fidelity` setting and the loop can re-confirm leaders at a higher fidelity; batch diversity by local penalization ([18](18-phase1-cost-asymmetric-oracle.md)). No qEHVI, no BoTorch. |
| 1.4 | Higher-fidelity oracles | new `Simulator`s | Implemented. `ShapeScreenSimulator` (RDKit 3D shape overlap) and a `VinaSimulator` adapter for AutoDock Vina ([18](18-phase1-cost-asymmetric-oracle.md)). |

All dependencies are permissive and self-hostable (RDKit, BSD-3-Clause; selfies, Apache-2.0; numpy,
BSD-3-Clause), and none needs an external API.

The recommendation was to build 1.1 and 1.2 together: a generator proposes candidates, the GP predicts
their value before an expensive evaluation, and acquisition tests the most informative ones. This turns
ranking a list into a guided search. [18](18-phase1-cost-asymmetric-oracle.md) measures what that pair
gains on keyless test landscapes.

## Comparison with AutoResearch

AutoResearch (<https://github.com/karpathy/autoresearch>, March 2026) is an automated hill-climber for
ML research: a human writes `program.md` (direction, baseline, guardrails), an LLM agent edits
`train.py`, and a loop proposes a change, trains for five minutes, evaluates `val_bpb`, and keeps the
change if it improved or reverts it otherwise. It is a specialization of the Phase-1 loop:

| Phase-1 loop | AutoResearch |
|---|---|
| Candidate: a molecule | Candidate: a version of `train.py` |
| Oracle: an RDKit property or another simulator | Oracle: run training, measure `val_bpb` |
| Generator: mutation or an LLM | Generator: an LLM coding agent |
| Belief with uncertainty, UCB acquisition | Greedy ratchet (keep if improved) |
| Human gate: objective and caveats | `program.md` |
| Fixed scheduler and objective | Fixed `prepare.py` |

Its documentation (as read in June 2026) notes two limits that the uncertainty-first design addresses.
First, overfitting to one evaluation set ("running 100 experiments against the same validation set
carries an overfitting risk"), which is limit A2 here; the loop's answer is replicates and a
significance gate corrected for every candidate tested. Second, greedy local search with no backward
steps; UCB acquisition explores uncertain candidates by construction.

Adopted: the `LLMGenerator`, the LLM as a proposer behind the generator interface. Its proposals are
validity- and synthesizability-gated like any other.

Not implemented: a `CodeSimulator` (candidate = a code or configuration variant; evaluation = run a
training or evaluation script and read a metric) that would make AutoResearch-style self-improvement one
domain of the loop. It runs model-generated code, so it needs the sandboxed execution plane
([05](05-experiment-execution-layer.md), [06](06-infrastructure-selfhost-security.md), and the sandbox
decision in [13](13-findings-review-and-updates.md)) and real compute.

## Caveats

- The research pass ran through the platform, so it inherits the platform's limits. At the time every
  load-bearing citation resolved to a corpus paper, and the trust layer flagged no unverified claims.
- The corpus is strongest in chemistry and ML methods. Targeting materials or biology changes the
  surrogate and generator choices.
- Synthesizability and evaluation design (`2501.05457`: library size as a confounder) are where naive
  implementations fail quietly, so both belong in step 1.1. Limits A1 (in-silico is not reality) and A2
  (parallel search inflates false discoveries) remain, and the human gate stays.
