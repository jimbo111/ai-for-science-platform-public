# 15 — Phase 2: the platform layer

Status: design document written 2026-06-27; last revised 2026-11-26. Implemented in
`phase0/aiscience/platform/` (`domains.py`, `knowledge_graph.py`, `elo.py`, `governance.py`,
`campaign.py`) and run by `aiscience campaign`; the production infrastructure in "Deferred" below is
not implemented. The code is the source of truth.

What Phase 2 of [doc 08](08-tech-stack-and-roadmap.md) ("platform: durable, cross-domain,
self-hostable") became as code, what was left to the deployment layer, and how it maps to the doc-08
exit criteria. A review of the Phase-1 loop came first.

## Phase-1 review

A review of the discovery loop found four bugs, each fixed with a test that failed before the fix:

- **H1.** `confident_enough` could declare confidence about an untested generated candidate whose GP
  posterior standard deviation had collapsed. It now considers tested candidates only
  (`discovery/surrogate.py`).
- **H2.** With several objectives, the statistical gate ranked candidates by the scalarized average but
  tested significance on the primary objective alone, so multi-objective runs failed spuriously. The
  June fix ranked the top two on the primary objective. Superseded (2026-11-26): `discovery/loop.py` now
  gates the equal-weight scalarized estimate of the top two candidates, the same quantity that selects
  `best`, so the verdict describes the reported winner. The test named for H2
  (`tests/test_phase1_finish.py::test_h2_multiobjective_gate_uses_primary_ranking`) now checks only that
  the margin is positive, which holds by construction for that ranking.
- **H3.** When the combined standard error went to zero, the gate computed z = inf and reported a
  discovery for an overconfident belief. The combined standard error is floored at 0.01
  (`discovery/governance.py::statistical_gate`). Since then the gate has also moved to a one-sided Welch
  t-test on replicate standard errors and refuses to pass when either leader has fewer than 2
  measurements.
- **M2.** Failed evaluations were dropped silently and errors were cached forever. Failures are now
  counted and reported in the caveats, and the scheduler never caches a failure, so a transient error
  is retried (`reasoning/scheduler.py`).

## What was built

| Theme | Module | What it does |
|---|---|---|
| Several domains | `platform/domains.py` | A `Domain` registry with two oracles beyond Phase-1 chemistry: optimization (Ackley, Rastrigin and Sphere benchmark functions over numeric vectors) and biology (peptide design scored by heuristic hydrophobicity, charge and helix propensity). The same Phase-1 loop runs unchanged on each. |
| Compounding feedback | `platform/knowledge_graph.py` | `InMemoryKG`, an in-memory graph persisted to JSON (`kg.json` in the data directory). Findings are written back with `add_finding`; `warm_start(domain, objective)` seeds the next run with the best candidates from findings that are currently promoted. Scores are kept per (domain, objective), and the shipped domains have disjoint objective names, so a finding in one domain never seeds another. There is no storage interface behind the class, so swapping in Neo4j means writing one. |
| Pairwise ranking | `platform/elo.py` | `EloRanker`. The campaign uses `rank_expected` with `belief_comparator`: each candidate's rating is its mean probability of superiority, P(a > b) from the two candidates' oracle-derived belief estimates, against every other candidate, mapped to the Elo scale. The rating is displayed only and gates nothing. `rank` also accepts an LLM-judge comparator for hypothesis text; such a ranking is self-judged. |
| Governance | `platform/governance.py` | `independent_replication` accepts a winner only if the same candidate wins at least 66% of replicate runs (the campaign uses three seeds on evaluation-seed blocks disjoint from the primary run); `ro_crate` writes RO-Crate 1.1 metadata as a dict; `safety_screen` is a keyword screen for dual-use and biosecurity terms that routes matches to human review. |
| Portfolio FDR (A2) | `discovery/governance.py` | `benjamini_hochberg` and `portfolio_fdr` across the campaign's per-domain p-values. Promotion to the human frontier is controlled for false-discovery rate; testing M domains at level α each would otherwise produce false discoveries in proportion to M. `CampaignResult.promoted` gates the frontier. See [11 §A2](11-open-problems-and-limits.md) for the measurements. |
| Orchestrator | `platform/campaign.py` | `DiscoveryCampaign` runs one pipeline per domain: safety screen, knowledge-graph warm-start, discovery loop (fixed budget, `early_stop=False`, so the statistical gate stays valid), Elo display ranking, replication gate, write-back to the graph, portfolio FDR, RO-Crate, and a pending decision for the human gate. `run_cross_domain` sweeps several domains into one graph. |

`Copilot.campaign` and `aiscience campaign` run it. On 2026-11-26 `PYTHONPATH=. python3 -m aiscience.cli
campaign` (stub models, default settings) promoted 1 of 3 domain steps for human review: biology (best
`VLVLVLVLVL`, statistical gate passed, reproduced in all replicates). Chemistry and optimization
reproduced but were not significant at the statistical gate, and the CLI reports them as "unsupported,
not refuted". Every promotion stays pending human review.

Durability is partial. `DiscoveryCampaign.save` and `load_state` checkpoint the graph, the completed steps
and their p-values, and `run_cross_domain(skip_completed=True)` skips completed steps, but only tests
call them: `Copilot.campaign` builds a new campaign for each call and persists `kg.json` alone, so no
user-facing path resumes a sweep.

## Deferred to the deployment layer

Per doc 08, Phase 2 in production is operations work the architecture already specifies. The code above
is the self-hostable logic:

- A durability cluster (Temporal, or LangGraph with a Postgres checkpointer) for multi-day runs.
- A knowledge-graph server (Neo4j).
- Serving and infrastructure: Kubernetes with Helm, multi-GPU SGLang, Vault or OpenBao, Harbor, an
  air-gapped install path.
- Verification services: the claim-level citation check of Phase 0 exists
  ([16](16-real-models-and-trust-layer.md)); a full citation-verification service, an RO-Crate registry
  and replication infrastructure are deployment work.

## Exit criteria from doc 08

- "Runs unattended across ≥ 3 domains": one `campaign` command runs three domains with all gates.
  "For days in a customer VPC, with a security review of the sandbox and audit trail" belongs to the
  deployment layer (Temporal, Kubernetes, the sandbox), and resuming an interrupted sweep is not wired
  to a user path (see above).
- The Phase-1 finding stands: easy oracles under-demonstrate optimization gains. A cost-asymmetric,
  higher-fidelity oracle is what lets multiple fidelities and the surrogate pay off; see
  [18](18-phase1-cost-asymmetric-oracle.md).
