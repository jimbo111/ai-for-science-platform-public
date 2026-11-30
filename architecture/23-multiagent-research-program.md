# 23 — The research program: a budgeted propose-test-replicate loop with false-discovery control

Status: design document written 2026-10-23; last revised 2026-11-26. The research program exists in code: the orchestrator in `phase0/aiscience/platform/program.py`, the hypothesis ledger in `reasoning/ledger.py`, the experiment designer and executor in `discovery/designer.py`, the domain-claim generator in `discovery/claims.py`, and the benchmark in `phase0/eval/benchmark_program.py`; it runs as `aiscience research` and `POST /research`. The code is the source of truth.

The platform's intended loop is to ground a question in the literature, propose hypotheses, test them in
silico, critique the results and iterate. A code review of `phase0/aiscience` on 2026-10-23 found two
disconnected pipelines instead of one loop: `hypothesize` produced literature-grounded text, `discover` and
`campaign` screened candidate strings through an oracle, and the two shared only the run log. No
`Hypothesis` was turned into an `Experiment` and no result fed back into a hypothesis. There was no critic,
and the Elo ranking, feasibility score and knowledge graph did not affect any decision (section 1).

This document also surveys the 2024 to October 2026 literature on multi-agent scientific-discovery systems
(section 2). The survey found that the reported gains come from external verifiers, from feeding results back
into the next round of ideation, from a shared structured state, from cheap-then-expensive evaluation
funnels and from compute-matched parallelism, and not from role-play, same-model self-critique or debate.
It found no system that controls false discovery across its whole stream of hypotheses.

This document records the review, the evidence, and what was built in response: a budgeted, centralized
orchestrator over a persisted hypothesis ledger, an experiment designer that turns a structured claim into a
pre-registered oracle experiment, Benjamini-Hochberg control over the entire stream, and replication on
held-out seeds before any claim is promoted.

> The federated cumulative-FDR ledger ([19](19-phase3-federated.md)) controls false discovery over
> cross-site findings. This document's ledger controls it over the hypotheses inside one program. The two are
> separate today; unifying them is future work.

## Scope

Everything here is in silico (limit A1 in [11](11-open-problems-and-limits.md)). "Promoted" means that a
superiority claim survived stream-level false-discovery control and a replication on held-out seeds on the
oracle. It is a screening result awaiting human review, not a discovery. The claims the keyless loop tests
are superiority comparisons between candidates, not mechanisms (section 6).

## 1. The code on 2026-10-23

Paths are relative to `phase0/aiscience/`, and line numbers refer to the code on that date. "Status" is
measured against the agent roles planned in [04](04-agent-orchestration-and-loop.md) sections 1 and 2.

| Planned role or stage | Implementation | Status | Evidence |
|---|---|---|---|
| Orchestrator | `platform/campaign.py` `DiscoveryCampaign.run` | stub | a linear 7-step script (51–81); no goal decomposition, no budget; `gate` a constant string (36); `accepted` computed (72) and never acted on |
| Literature agent | `knowledge/retrieval.py` `Retriever` | implemented | hybrid RRF, RCS, title promotion and attribution checks (46–176); never consulted by the discovery side |
| Hypothesis generator | `reasoning/hypotheses.py` | partial | the stub emitted "Test whether the approach in ⟨title⟩ can advance the goal" (53–64); the LLM path (65–82) was untested; nothing consumed the output |
| Critic | none | missing | no critique code |
| Ranker (Elo) | `platform/elo.py` | stub | `rank_by_value` was a deterministic comparator over leaderboard means (campaign.py:61–62); ignored std; unused in acceptance |
| Experiment designer | none | missing | simulator fixed at construction (`app.py:43`, `campaign.py:59`); `DiscoveryLoop.run` took strings (loop.py:121), never a `Hypothesis` |
| Simulation dispatch | `reasoning/scheduler.py` and `loop.py:_runner` | implemented | parallel, content-addressed, failures not cached (scheduler.py:84–101) |
| Statistical gate | `discovery/governance.py` | implemented | Welch z with Bonferroni over best-of-k and a standard-error floor (40–60); pre-registration hash logged but never checked afterwards |
| Analyzer | `loop.py:201–228` | partial | leaderboard, Pareto front and gate only; no null or anomaly detection |
| Falsifier | none | missing | |
| Scribe | `platform/governance.py:ro_crate` | stub | a metadata dict (34–53); `papers=` never passed (campaign.py:69), so no evidence chain |
| Memory and meta-review | none | missing | the knowledge graph stored only the best value per (domain, objective) (knowledge_graph.py:47–54); nothing refuted, no lessons |
| Human gates | none | stub | `gate="pending-human-review"` literals (loop.py:52, campaign.py:36); nothing paused or recorded approval |
| Safety screen | `governance.py:safety_screen` | unreachable | a regex (57–68); the shipped path screened the fixed string `"qed in chemistry"` (campaign.py:54) |
| Feedback to the knowledge plane | `knowledge_graph.py` | partial | `add_finding` and `warm_start` moved candidate strings; `hypothesize` never queried it; the CLI never saved it (cli.py:142–148) |
| Termination | `loop.py:184` | partial | `confident_enough` early stop only; no regenerate-on-critical-flaw edge; no budget |

> Superseded (2026-11-26): `statistical_gate` now uses a one-sided Welch t test (Student-t tail with
> Welch-Satterthwaite degrees of freedom) with Bonferroni over best-of-k, and `designer._welch_one_sided`
> uses the same construction (`discovery/governance.py`, `discovery/designer.py`).

### Structural weaknesses, most limiting first

1. No bridge from hypothesis to experiment. `hypothesize` registered statements into `Copilot.belief`
   (hypotheses.py:94–97), which nothing read; `DiscoveryLoop.run` built fresh beliefs (loop.py:132). The system
   could not test what it hypothesized.
2. No critique or reflection, so the loop never changed course. The only iteration was UCB re-batching
   inside a fixed objective (loop.py:161–199).
3. The knowledge graph was mostly written and rarely read, and it accumulated the wrong things. `warm_start`
   returned strings only; `add_finding` ran whatever the gate said (campaign.py:69); multi-objective runs wrote
   the primary mean under every objective key (knowledge_graph.py:49–55); the graph lived in process memory and
   was never saved.
4. Hypothesis scoring was degenerate. The "evidence count" in `_feasibility` was the summary's word count
   (hypotheses.py:62), so grounding was always 1.0; `_MEASURABLE` matched nearly any abstract; novelty embedded
   the indexed title verbatim, so shorter titles scored as more novel; `kind="mechanism"` was set whenever the
   word appeared (81).
5. The Elo ranking carried no information and was unused: a re-sort of a sorted list that ignored std,
   ranked SMILES strings rather than hypotheses, and played no part in acceptance.
6. The dual-use screen could not fire: `Copilot.campaign` (app.py:108–131) took no goal and the CLI had no
   `--goal`.
7. A round-0 screen of the whole pool and serial replication defeated the cost-asymmetric oracle
   (loop.py:164; campaign.py:64–67, four times the cost).
8. `most_informative_next` ranked pruned and untested candidates, and nothing consumed it (belief.py:74–81,
   loop.py:254, cli.py:67–68).
9. Gates and acceptance were strings, not control flow: write-back and RO-Crate happened whatever the verdict.
10. No memory, lessons or budget across runs; the only cross-run state was the list of completed steps.

Performance costs seen by reading: three full predict-sorts per round with no memo of GP predictions
(O(3·|pool|·m²)); replicate rows duplicating GP features, so m grew with replicates; serial replication and
domain sweeps; serial verifier calls during attribution; 30 RCS calls per `hypothesize` to use the top few.

## 2. What the 2024–2026 literature reports

Citations were checked against their arXiv or publisher pages when this document was written, except the
items listed at the end of 2.3 as not independently checked. The figures are the papers' own.

### 2.1 Findings that shaped the design

| Finding | Source | Consequence here |
|---|---|---|
| Same-model self-critique lowers accuracy; gains need an external verifier (GPT-4 on GSM8K from 95.5 to 89.0 over two self-correction rounds) | Huang et al. ICLR'24 [2310.01798](https://arxiv.org/abs/2310.01798); Kamoi TACL'24 [2406.01297](https://arxiv.org/abs/2406.01297); Large Language Monkeys [2407.21787](https://arxiv.org/abs/2407.21787) | The oracle is the only promotion gate; the critic is mechanical, and any LLM critique is advisory |
| Cheap surrogate selection before expensive verification is the strongest ablation reported (random idea sampling about 0% success against 1–3% with surrogate selection, at about one fifth of the GPU cost) | DeepScientist [2509.26603](https://arxiv.org/abs/2509.26603) | Rank cheaply; spend oracle budget on the top k per round |
| Feedback from results into the next ideation round is present in every system with validated gains | Dolphin [2501.03916](https://arxiv.org/abs/2501.03916); InternAgent [2505.16938](https://arxiv.org/abs/2505.16938); DeepScientist; Kosmos [2511.02824](https://arxiv.org/abs/2511.02824) | The ledger's supported and refuted statements, and its lessons text, go to the next round's proposers |
| A shared structured world model across parallel agents keeps long runs coherent | Kosmos; EvoScientist [2603.08127](https://arxiv.org/abs/2603.08127); ARIS [2605.03042](https://arxiv.org/abs/2605.03042) | One `HypothesisLedger` holds the state; each step reads and writes it |
| Multi-agent structure helps only on decomposable stages: mean effect −3.5% against a single agent over 260 configurations; centralized designs amplify errors least (4.4 times against 17.2 times for independent agents) | Kim et al. [2512.08296](https://arxiv.org/abs/2512.08296); MAST [2503.13657](https://arxiv.org/abs/2503.13657) | Parallelize only generation and simulation; one orchestrator; explicit termination and budget |
| Elo rises with test-time compute but is self-referential | AI co-scientist [2502.18864](https://arxiv.org/abs/2502.18864) | No self-judged rating is a gate; the program allocates budget by a fixed priority, not by Elo |
| No system applies false-discovery control across the whole hypothesis stream (per-analysis Bonferroni in Kosmos; per-hypothesis e-values in POPPER) | POPPER [2502.09858](https://arxiv.org/abs/2502.09858); survey | Benjamini-Hochberg over the ledger; promotion only after held-out replication |
| Ideation novelty does not survive execution (LLM ideas lose their novelty advantage once executed) | Si et al. [2409.04109](https://arxiv.org/abs/2409.04109), [2506.20803](https://arxiv.org/abs/2506.20803) | Judged novelty never promotes anything |
| MAST's most frequent failures: step repetition 15.7%, reasoning-action mismatch 13.2%, unaware of termination 12.4%, disobeying the specification 11.8% | MAST | Dedup against the ledger; a hard budget; structured claims validated before testing |

### 2.2 Design patterns, strongest evidence first

1. Cheap critic, then expensive verification: DeepScientist (the only strong ablation); AlphaEvolve evaluator cascades [2506.13131](https://arxiv.org/abs/2506.13131); the co-scientist's initial and full reviews.
2. Experimental results fed into the next ideation round: Dolphin, InternAgent (35.4 to 34.7 when its adaptive evolution is removed), DeepScientist, Kosmos.
3. A shared structured world model across parallel agents: Kosmos (79.4% of audited statements supported), EvoScientist, Agentic Scientist [2610.18933](https://arxiv.org/abs/2610.18933), ARIS.
4. Pairwise tournament ranking with judges calibrated against experts: co-scientist Elo; Robin [2505.13400](https://arxiv.org/abs/2505.13400) (judge consistency 88% against 61% for humans). Self-referential.
5. An independent critic, ideally from a different model family, plus a verifier step: MAST (+15.6% from task-objective verification); the Virtual Lab critic ([Nature 2025](https://doi.org/10.1038/s41586-025-09442-9)); AHOIS [2606.26722](https://arxiv.org/abs/2606.26722). Counter-evidence: self-review inflation in Agent Laboratory [2501.04227](https://arxiv.org/abs/2501.04227) (6.1/10 self-rated against 3.8/10 human-rated).
6. Meta-review feedback written into generator prompts: co-scientist only; not isolated by ablation.
7. Parallel exploration with deduplication and diversity pressure: co-scientist proximity, Dolphin (novelty from 8/20 to 19/20 with filtering), AlphaEvolve islands. Parallelism is not monotonic (Agentic Scientist: 2 workers beat 4).
8. Test-time compute scaling with a selection signal: co-scientist, DeepScientist (near-linear with GPUs), Kosmos (findings grow with cycles). Works only when patterns 1 and 4 are sound.
9. Tree or beam search over experiment code with repair of failing nodes: AI Scientist-v2 [2504.08066](https://arxiv.org/abs/2504.08066); ScienceAgentBench self-debug (16.7 to 32.4).
10. Claim-to-evidence provenance and citation checks: Kosmos, Agentic Scientist, ARIS; aimed at the dominant failure (MLR-Bench [2505.19955](https://arxiv.org/abs/2505.19955): about 80% fabricated or invalidated results).
11. Human gates at idea selection and before the lab: Agent Laboratory co-pilot (+0.58), Virtual Lab (about 1% human input), Robin, co-scientist.
12. Narrow roles with explicit termination rules: MAST; the Virtual Lab's generic agents produced redundant debates.

Direct evidence that multi-agent structure itself beats a single agent exists only for DeepScientist
(selection), MAST (verification and orchestration), AHOIS (critic), Agentic Scientist (workers), InternAgent
(evolution) and Dolphin (filters). The co-scientist, Kosmos, the Virtual Lab and Robin report no
single-agent baseline.

### 2.3 Evaluation practices, strongest evidence first

1. An external verifier as the only gate (Large Language Monkeys; Huang et al.; MAST).
2. A hypothesis ledger with stream-level false-discovery control; the survey found no system doing this.
3. Pre-registration per campaign (Vaccaro [2606.11217](https://arxiv.org/abs/2606.11217); Thomas et al. [2606.27687](https://arxiv.org/abs/2606.27687), which blocks about 73% of p-hacking transfer).
4. Falsification before promotion (POPPER; Fa and Culjak [2604.22080](https://arxiv.org/abs/2604.22080)).
5. Statement-level accuracy audits with a category split and reference-existence checks (Kosmos 79.4% overall and 57.9% for interpretation; Agents4Science [2511.15534](https://arxiv.org/abs/2511.15534): about 44% of submissions had no hallucinated reference).
6. Scoring by execution rather than ideation, against benchmark floors (ScienceAgentBench [2410.05080](https://arxiv.org/abs/2410.05080) 32.4%; DiscoveryBench [2407.01725](https://arxiv.org/abs/2407.01725) 25%; BixBench [2503.00096](https://arxiv.org/abs/2503.00096) about 17%).
7. Compute-matched architecture ablations, reporting success per 1,000 tokens (Kim et al.: 67.7 for a single agent against 21.5 for a centralized system).
8. Calibrated LLM review from several model families with a human final gate (the Sakana reviewer's false-positive rate 0.31 against 0.17 for humans [2408.06292](https://arxiv.org/abs/2408.06292); sycophancy of the Gemini reviewer in Agents4Science).

Not independently checked: the "Llama2-13B reaches 70B" headline for Agent Forest
[2402.05120](https://arxiv.org/abs/2402.05120); a later 82% BixBench claim; Agents4Science's agreement figures
between AI and human reviewers; Robin's Nature publication. Several 2026 items are preprints or workshop
papers.

## 3. What was built

### 3.1 One round of `ResearchProgram.run`

The order below is the order the code runs, as given in the module docstring of `platform/program.py`:

```
ResearchProgram.run(goal, rounds)
  before round 1: safety screen of the goal, domain names and objectives
                  (flagged -> return gate="route-to-human-biosecurity-review"; nothing proposed, run or saved)
                  promoted and refuted ledger claims written to the knowledge graph again (idempotent)
  round r:
    replicate   supported claims still waiting for held-out replication run first; a pass promotes
    generate    refinements of near-miss claims, then each proposer (domain claims; literature free text)
    proximity   dedup against the whole ledger: exact statement, structured claim key, and for free text
                only, embedding cosine >= 0.92
    safety      each new proposal screened; a flagged one is kept 'untestable' with a note
    critic      mechanical only: testable (a designer accepts it)? grounded? duplicate of a refuted claim?
    rank        _select: domains take turns; within a domain refinements, then evolved claims, then the
                rest, higher score first; later turns take the oldest pending design; at most
                k_per_round designs, only those whose cost fits the evaluations left
    design      Hypothesis -> pre-registered ExperimentDesign
    execute     selected designs x arms x replicates in one parallel, content-addressed batch, each design
                on its own seed block
    analyze     one-sided Welch-t p-value and effect into the ledger
    FDR         Benjamini-Hochberg over every tested p-value in the ledger
    falsify     every BH-supported claim re-run on its held-out seeds at 2x its replicates; BH again;
                survivors promote
    write-back  promoted and refuted findings into the knowledge graph; ledger saved
  after the loop: meta-review = ledger.lessons() plus an optional LLM summary, returned to the caller
  stop: rounds | budget | cancelled | no_new_testable | oracle_failed | safety
```

The orchestrator is centralized: one process decides, and each step reads and writes the ledger. `Budget`
has three limits. `evaluations` is a hard bound on oracle calls (a batch is trimmed to the designs whose
full cost fits), `seconds` is checked between oracle batches, and `llm_calls` stops further LLM proposals and
the LLM meta-reviewer without stopping the run. The meta-review is returned in `ProgramResult.lessons`; it is
not fed back to the proposers. Proposers instead receive the ledger's supported and refuted statements, and
a plain literature generator receives the deterministic `lessons(for_proposer=True)` text. A result that
passed the safety screen carries `gate="pending-human-review"` and caveats saying that the estimates are in
silico and how promotion was decided, and it separates this run's figures
(`promoted_new`, `tested_new`, `evaluations`, `rounds_run`) from the cumulative ledger.

### 3.2 Modules

- `reasoning/ledger.py`: `HypothesisLedger` holds every hypothesis ever proposed, with lineage (`parent`,
  `op`), design hash, p-value, effect, held-out p-value, status and notes. It deduplicates exact statements,
  structured claims by key, and free text by embedding; `apply_fdr` recomputes Benjamini-Hochberg over the
  whole stream; `promote` requires a `supported` status and a recorded held-out replication with
  `holdout_p <= holdout_alpha`; `lessons()` gives deterministic text for the next round. The ledger is saved
  as JSON under the data directory.
- `discovery/designer.py`: `parse_claim` turns `"A > B on <objective> in <domain>"` into a claim dict;
  `ExperimentDesigner` turns a claim into a pre-registered `ExperimentDesign`, validated against the domain
  registry (an unknown domain, objective or candidate gives `None`, never a default); `ComparisonExecutor`
  runs all arms and replicates in parallel through the content-addressed `ExperimentScheduler` and computes a
  one-sided Welch t p-value with the statistical gate's standard-error floor. `seed_base` gives each
  hypothesis its own screening and held-out seed blocks.
- `discovery/claims.py`: `DomainHypothesisGenerator` proposes keyless, machine-testable superiority claims
  over a domain's candidates and evolves new ones from supported winners (`op="evolve"`). It never re-proposes
  a directed statement already in the ledger, and it skips the reverse of a supported statement. The reverse
  of a refuted or unsupported statement stays proposable, so "B > A" can follow a refuted "A > B".
- `platform/program.py`: the orchestrator in 3.1.
- `eval/benchmark_program.py`: a benchmark against ground truth (false-discovery rate, power, scaling with
  rounds, a naive baseline, and an all-null arm).

`types.Hypothesis` gained optional structured fields (`claim`, `id`, `parent`, `op`). Free-text hypotheses
are unchanged, and the designer decides whether they are testable.

### 3.3 Status vocabulary

```
proposed -> duplicate | untestable | designed -> tested -> supported | unsupported
supported -> promoted | refuted
```

`unsupported` is not `refuted`. Failing to reach Benjamini-Hochberg significance is a failure to reject the
null hypothesis; `refuted` is reserved for a claim that was BH-significant and then failed its held-out
replication. `refuted`, `duplicate`, `untestable` and `promoted` are terminal: a later BH pass never rewrites
them.

### 3.4 Stream-level control

Two controls apply to the entire stream of a campaign before anything is promoted:

1. Benjamini-Hochberg at level `q` over every tested p-value in the ledger, recomputed every round. Adding
   more null results can only tighten the threshold, so testing 200 hypotheses cannot yield "the 10 that
   happened to reach p < 0.05" (limit A2, enforced over the stream rather than per analysis).
2. Held-out replication. Every BH-supported claim is run again at twice its screening replicates on seeds it
   was not selected on, under its own pre-registration hash, and only claims with `holdout_p <= holdout_alpha`
   (default 0.05) are promoted.

The seeds come from `designer.seed_base(design, phase)`: each hypothesis has a screening block and a held-out
block derived from a hash of its id, and the phase sets a high bit, so a hypothesis's screening and held-out
seeds never coincide, and two hypotheses share a block only on a 48-bit hash collision. The tests check
this at three levels: `tests/test_designer.py::test_seed_base_is_per_hypothesis_and_phase_disjoint` (blocks
differ per hypothesis and the two phases never meet);
`tests/test_program.py::test_screening_and_holdout_seeds_are_disjoint_and_one_scheduler_batch` (in a run,
the union of screening seeds and the union of held-out seeds do not intersect);
`test_seed_sets_of_all_designs_are_disjoint_at_large_k` and
`test_heldout_seed_sets_are_disjoint_when_the_ledger_stops_growing` (the seed sets of all designs, and of all
held-out replications, are pairwise disjoint and nothing is served from the cache).

A promotion is never withdrawn. When a later, larger stream no longer BH-rejects a promoted claim, the claim
stays promoted and the ledger summary lists it under `promoted_not_significant`. With valid p-values, the
held-out replication, not the stream-level BH, is what bounds false promotions.

### 3.5 Entry points

`Copilot.research(goal, rounds=3, domains=None, budget_evaluations=2000, budget_seconds=600, q=0.1,
replicates=4, k_per_round=8, literature=None)` and

```bash
aiscience research "<goal>" [--literature] [--rounds N] [--domains a,b] [--budget EVALS] \
    [--budget-seconds S] [--q 0.1]
```

The ledger (`ledger.json`) and the knowledge graph (`kg.json`) are saved under `AISCI_DATA_DIR`, so a second
run in the same directory continues the stream (BH covers everything ever tested there) and starts from the
promoted winners. The web interface runs the same program as a background job (`POST /research`).

## 4. Evidence

Ground truth is the stub oracle's noiseless `true_value`. Setup of `eval/benchmark_program.py` (defaults):
structured stub landscape, 12 candidates, `q = 0.1`, 8 claims per round, 3 replicates, adaptive refinement on,
held-out replication at twice the replicates, 20 seeds. A seed renames the candidates, which changes the
landscape values and the noise. "FDR" is false promotions over promotions, pooled over seeds; "naive" judges
the same stream by a per-test p < 0.05 with no BH and no held-out replication; "true/1k ev" is true
promotions per 1,000 oracle evaluations.

The tables below come from `cd phase0 && PYTHONPATH=. python3 eval/benchmark_program.py`, run on 2026-11-26
(about 6 s on 4 CPU cores), and the same with `--noise 0.35 --null-seeds 0`.

Noise 0.12:

| Rounds | Tested | Evaluations | Promoted | FDR | Power | Naive p < .05 | Naive FDR | True/1k ev |
|---|---|---|---|---|---|---|---|---|
| 1 | 8.0 | 74 | 1.8 | 0.000 | 0.42 | 2.5 | 0.013 | 20.7 |
| 2 | 16.0 | 170 | 4.0 | 0.000 | 0.41 | 5.3 | 0.006 | 22.7 |
| 4 | 32.0 | 402 | 8.9 | 0.000 | 0.42 | 11.4 | 0.003 | 21.5 |
| 8 | 64.0 | 874 | 18.9 | 0.000 | 0.43 | 24.1 | 0.011 | 21.0 |

Noise 0.35:

| Rounds | Tested | Evaluations | Promoted | FDR | Power | Naive p < .05 | Naive FDR | True/1k ev |
|---|---|---|---|---|---|---|---|---|
| 1 | 8.0 | 51 | 0.1 | 0.000 | 0.03 | 0.9 | 0.050 | 2.4 |
| 2 | 16.0 | 131 | 0.6 | 0.000 | 0.05 | 2.5 | 0.092 | 3.0 |
| 4 | 32.0 | 328 | 1.2 | 0.000 | 0.06 | 4.8 | 0.074 | 3.4 |
| 8 | 64.0 | 696 | 3.0 | 0.000 | 0.07 | 9.9 | 0.088 | 3.5 |

All-null arm (every candidate has the same true value, so every promotion is false), the check that CI runs
as `eval/benchmark_program.py --null-only`: 200 runs of 4 rounds, at least one promotion in 1 of 200 runs,
0.005 (Wilson 95% interval 0.001 to 0.028), against a target of at most `q = 0.1`.

How to read these numbers:

- The structured-landscape FDR column cannot by itself show that the procedure controls false discovery. On
  this landscape nearly every false claim has a strongly negative effect, so it stays far below `q` even with
  BH and the held-out replication both removed (the benchmark's docstring records a maximum pooled FDR of
  0.028 in that setting). The all-null arm is the check that would fail: replacing stream BH by a per-test
  cut makes it rise above `q`.
- Promotions grow roughly in proportion to rounds (1.8 to 18.9 true claims over 1 to 8 rounds at noise 0.12)
  at about 21 true claims per 1,000 evaluations.
- At noise 0.35 the naive per-test baseline makes false claims at a rate of 0.05 to 0.09 while the program
  makes none; at these effect sizes the naive rate has not crossed `q`, so this benchmark shows the controls
  removing the naive method's false claims, but not a case where the naive method exceeds `q`.
- Power is the limit under high noise (0.03 to 0.07 at noise 0.35, about 0.42 at 0.12). Adaptive refinement
  (an unsupported claim with p < 0.3 is proposed again as a new pre-registered design with twice the
  replicates, at most two levels deep, in the same BH stream) is on in these runs.

> Superseded (2026-11-26): the tables in the first version of this document (noise 0.12: 2.3 to 19.7
> promotions over 1 to 8 rounds at about 50 true claims per 1,000 evaluations; noise 0.35: power about 0.05;
> "zero false promotions across every regime") were measured with a normal-tail p-value, seeds assigned by
> batch position, held-out replication at the screening replicate count, and 10 seeds. The p-value now uses a
> Student-t tail, each hypothesis has its own seed blocks, held-out replication runs at twice the replicates,
> and the benchmark uses 20 seeds, which lowers power and the yield per evaluation. The all-null arm was added
> because the normal-tail p-values let the program promote claims on all-null landscapes more often than `q`.

Also tested in `tests/test_program.py`: promotions against ground truth on a small landscape
(`test_program_promotes_only_true_claims_and_reports_fdr`); budget termination; evolution from supported
claims with no design tested twice; free-text hypotheses marked `untestable` without a crash; termination with
`no_new_testable` when the pair space is exhausted; adaptive refinement. `tests/test_ledger.py`: BH against a
textbook example, deduplication rules, and a failed held-out replication never becoming supported again.
`tests/test_designer.py`: true and false superiority detected, cache hits on a re-run, and the seed blocks
above.

### 4.1 Defects fixed after the first benchmark

A review of the first implementation found two real defects: a resumed ledger could crash `_falsify` by
zipping misaligned lists, and hypotheses designed but not selected in a round were never run. It also found
that screening and held-out seed ranges could collide and that re-runs replayed noise draws; that `_execute`
started `designs × max_concurrent` threads; that `is_specific` counted the digits of an arXiv id in `[cite]`
tags as specificity; that `add_claim` wrote effect sizes into the same warm-start map as campaign means; that
`VinaSimulator` docked at the coordinate origin; and that `_novelties` re-embedded indexed chunks. Each was
fixed with a test. Rounds are numbered globally across resumed runs, pending designs carry over, one scheduler
batch per round bounds concurrency, and Vina refuses to dock without `AISCI_VINA_CENTER`. The seed handling
was later replaced by the per-hypothesis blocks of section 3.4.

## 5. Fixes to the weaknesses in section 1

- Hypothesis scoring (`reasoning/hypotheses.py`): feasibility from distinct supporting papers and
  specificity instead of word count; novelty that excludes the source paper's own chunks; `kind` parsed from an
  explicit field; stub statements carry the retrieved finding, not just a title. Tests in
  `tests/test_hypothesis_scoring.py`. On the corpus of that date, `hypothesize "improve catalyst yield with
  Bayesian optimization"` gave novelty 0.69, 0.59 and 0.56 and feasibility 0.87, 1.00 and 1.00 (previously
  feasibility was always 1.0).
- Belief pool and GP memo (`reasoning/belief.py`, `discovery/surrogate.py`): `most_informative_next(pool=...)`
  never proposes pruned candidates; GP predictions are memoized per fit; replicate rows are aggregated into
  (mean, n) with noise/n, numerically identical to the duplicate-row posterior (checked to 1e-9), so m no
  longer grows with replicates. Tests in `tests/test_belief_pool.py`.
- Elo from beliefs (`platform/elo.py`): `rank_by_belief` uses the probability of superiority
  Φ((μa − μb)/√(σa² + σb²)), so uncertainty shapes the rating. A pinned test has a candidate with mean 0.58
  and std 0.01 finishing above one with mean 0.60 and std 5.0. Tests in `tests/test_elo_belief.py`.

  > Superseded (2026-11-26): the campaign now rates its leaderboard with the order-free
  > `EloRanker.rank_expected` over the same probability of superiority, for display only; no gate reads it
  > (`_rank` in `platform/campaign.py`). The research program does not use Elo.

- Knowledge graph and campaign semantics (`platform/knowledge_graph.py`, `campaign.py`, `governance.py`,
  `app.py`, `cli.py`): per-objective means; write-back gated by the verdict (`promoted` or `unconfirmed`), with
  `warm_start` reading only promoted findings; refuted nodes; the graph saved under the data directory; `--goal`
  passed to the safety screen; replication seeds run in parallel; the gate decision recorded in the run log.
  Tests in `tests/test_campaign_semantics.py`, including the dual-use test through `Copilot.campaign(goal=...)`
  and a barrier test showing that replication runs concurrently.

## 6. Standing limits (from [11](11-open-problems-and-limits.md))

- A1, in silico is not reality. A promoted claim is a screening result on an oracle. Nothing here validates
  anything physically, and human review is the last step on every path.
- A2, parallel search inflates false discovery. Here it is controlled over the stream (BH and held-out
  replication) rather than per analysis. Control does not make a surviving claim true; it bounds the expected
  fraction of false promotions among promotions, under the assumptions of the test.
- B1, the world model needs coordinates. The keyless loop tests superiority claims on an oracle, not
  mechanisms, and `kind` stays `"association"`. Free-text hypotheses from the literature generator enter the
  ledger but are tested only when a designer can map them to a domain claim, and none are mapped
  automatically today.
- The benchmark oracle is a stub. The structured landscape exercises the control logic and shows how
  promotions grow with rounds; effect sizes on a real oracle (shape screening or Vina,
  [18](18-phase1-cost-asymmetric-oracle.md)) will differ.

## 7. Next steps (as planned on 2026-10-23)

1. Adaptive refinement: re-test near-threshold claims with more replicates. Built (section 4).
2. An LLM experiment designer that maps free-text hypotheses to domain claims (candidates, objective,
   domain) validated against the registry; a mapping the registry rejects stays `untestable`. Closes the gap
   under B1.
3. An advisory LLM meta-reviewer for richer lessons; never a gate.
4. A run on a real oracle (`AISCI_SIM=shape` or `vina`, [18](18-phase1-cost-asymmetric-oracle.md)), where the
   cost asymmetry makes the cheap-then-expensive funnel matter.
5. A real-model literature run through Ollama (`qwen2.5:3b-instruct` and `nomic-embed-text`,
   [16](16-real-models-and-trust-layer.md)) of the full `research` path, logged with attribution telemetry.
   qwen2.5:3b-instruct is distributed under the Qwen Research License (non-commercial); choose a differently
   licensed model for commercial use.
