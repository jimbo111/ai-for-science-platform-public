# 19 — Phase 3: federated multi-site discovery

Status: design document written 2026-06-30; last revised 2026-11-26. Implemented in
`phase0/aiscience/federated/` (`ledger.py`, `online_fdr.py`, `records.py`, `privacy.py`, `frontier.py`,
`campaign.py`), `Copilot.federated` and `aiscience federated`, with all sites simulated in one process;
transport, site authentication and hardened cryptography are not implemented. The code is the source of
truth.

This is the software core of the roadmap's Phase 3 ("federated / institutional",
[08 §2](08-tech-stack-and-roadmap.md)). It lets several data-sensitive institutions pool findings into one
shared frontier without exchanging raw data, which extends "data never leaves the customer" from one
site to a consortium. It also implements cumulative false-discovery control across sites and sessions,
the part of [11 §A2](11-open-problems-and-limits.md) that the per-sweep gate left open.

Code: `phase0/aiscience/federated/`, `Copilot.federated` and the `federated` CLI command. Tests:
`phase0/tests/test_federated_*.py` and `phase0/tests/test_online_fdr.py`. Benchmark:
`phase0/eval/benchmark_phase3.py`.

---

## Why federation is Phase 3

Two pharmaceutical companies and a university each run the platform in their own environment. They
work on the same scientific problem (for example, the chemical space around one target) but cannot
share compound libraries, simulator configurations or per-candidate measurements; that data is the
reason they self-host. Pooling evidence across them would still make each one's search more effective.

Federation reconciles the two. Each site keeps its data and its own knowledge graph; only redacted
findings cross the trust boundary; a coordinator pools them under joint statistical control and returns
a shared frontier as a warm-start. It is the Phase-2 knowledge graph's compounding loop, run across
organizations.

It also makes the deferred A2 item unavoidable. Phase-2 `portfolio_fdr` controls the false-discovery
rate within one sweep. A consortium pools claims across many sites and sessions, and testing M × K
claims at the per-sweep rate produces false discoveries in proportion to the cumulative count.

---

## Components

| Module | Responsibility |
|---|---|
| `ledger.CumulativeFDRLedger` | The persistent FDR family. Each distinct claim is one hypothesis. A claim reported by one site carries that site's within-site-corrected p-value; when several sites report it, the ledger combines their p-values by Fisher's method under `dependence='independent'` (the default; valid only when the per-site tests are independent) or by per-claim Bonferroni, min(1, R · min p), under `dependence='arbitrary'` (valid under any dependence). Benjamini-Hochberg (or Benjamini-Yekutieli for `'arbitrary'`) then runs over the whole family. The promoted set is recomputed on each call, so a claim's promotion can change as the family grows. |
| `online_fdr.OnlineFDRLedger` | LORD++ (Ramdas et al. 2017): each claim is tested once, on its first report, at a level that depends on past rejections, and the decision is irrevocable. FDR control holds for independent p-values only, so the frontier refuses `online=True` together with `dependence='arbitrary'`. Later reports of a claim are recorded for display and never combined. |
| `records.FederatedRecord`, `RedactionPolicy` | What crosses the boundary. The candidate structure is the sensitive field; the governance signal (a claim id, the p-value, the score, the accepted flag) reveals less. `PRIVATE` sends no structure but still joins the FDR family and deduplicates across sites through the claim id; `SHARED` also sends the candidate, which enables warm-starting other sites. |
| `privacy` | Standalone primitives for sharing aggregate statistics: `laplace_mean` (the Laplace mechanism for a bounded mean), `DPAccountant` (one in-memory ε budget under basic sequential composition) and `secure_sum` (additive pairwise masking). See the scope section: nothing on the record path calls them. |
| `frontier.FederatedFrontier` | The coordinator. It merges records by claim id (keeping the best score and any shared structure, and tracking which sites reported the claim under which policy), submits every tested winner to the ledger, promotes a claim when the ledger rejects it and its record is accepted, and offers a warm-start built from promoted `SHARED` leads. Only a new (claim, site) pair adds evidence. |
| `campaign.FederatedCampaign` | The orchestrator. Each site runs its own Phase-2 campaign on its own knowledge graph and its own evaluation-seed blocks (`site_seeds`), exports a redacted record, and receives the shared frontier back as a warm-start. In the keyless form all sites run in one process. |

Which policy applies by default depends on the entry point. `FederatedSite.policy` and
`FederatedRecord.from_campaign_result` default to `PRIVATE`. `aiscience federated` without `--private`,
and `Copilot.federated()` (whose `share_structure` defaults to true), export `SHARED` records that
contain candidate structures; the CLI says which policy took effect. A `FederatedRecord` constructed
directly defaults to `SHARED`.

The data flow:

```
site A ─ private KG ─ DiscoveryCampaign ─┐  redacted record (policy)
site B ─ private KG ─ DiscoveryCampaign ─┼─► FederatedFrontier ─ cumulative FDR ─► shared frontier
site C ─ private KG ─ DiscoveryCampaign ─┘        (merge/dedup)        (A2)         │ (pending human review)
        ▲                                                                            │
        └───────────────── federated warm-start (SHARED promoted leads) ◄───────────┘
```

The FDR guarantee covers the ledger's rejection set. The `accepted` flag (within-site significance,
reproduction and the safety screen) is applied afterwards as a non-statistical filter, and the announced
subset has no FDR guarantee of its own: a filter that withholds true effects and keeps nulls can raise
the false share far above q (the frontier's docstring gives a constructed case). The shipped site gates
are meant to drop mostly nulls, but nothing bounds them.

---

## Benchmark

`PYTHONPATH=. python3 eval/benchmark_phase3.py`, run on 2026-11-26 (keyless, stub oracles):

| Section | Setting | Result |
|---|---|---|
| A. Cumulative FDR, real gate p-values through the frontier | All-null consortium of 20 sites, q = 0.05, 1,000 trials; site loop with 5 rounds, `early_stop=False`, 2 replicates (the campaign configuration) | Per-sweep gate: 961 false promotions (about 0.96 per consortium, growing with the number of sites). Cumulative frontier: 46 (about 0.046 per consortium, about 21 times fewer). P(≥ 1 false promotion) = 0.043, Wilson 95% [0.032, 0.057]; the interval contains q, so this trial count cannot distinguish the rate from q. |
| B. BH mechanics with injected p-values | 3 claims at p = 1e-4 among 27 uniform nulls, q = 0.05, no simulator | 9,000 of 9,000 true effects promoted (power near 100% by construction); realized FDR 0.0469 ± 0.0019 (Monte Carlo s.e.), against the BH expectation q · m0 / m = 0.045. |
| C. Compounding across organizations | Site A finds a lead missing from site B's private pool | Shared frontier promotes `WIN`; site B alone finds `b5`; site B with the federated warm-start finds `WIN`, with no raw-data exchange. |
| D. Privacy against utility | The same finding exported both ways | `PRIVATE`: no structure shared, empty warm-start. `SHARED`: warm-start `['CCO']`. `laplace_mean` noise: standard deviation 0.0888 at ε = 2.0 and 0.8884 at ε = 0.2 (expected 0.0884 and 0.8839), a ratio of 10.00. |

Superseded (2026-11-26): section A was earlier reported as about 0.48 false promotions per consortium
for the per-sweep gate against about 0.020 for the cumulative ledger (P(≥ 1) = 0.020, about 24 times
fewer, measured 2026-11-10). The benchmark's site configuration has changed since (per-site seed blocks
among other changes), and the table above replaces those figures. Section B was earlier described as a
mixed consortium; it injects p-values and runs no simulator.

### Online promotion (LORD++)

`FederatedFrontier(online=True)`, `FederatedCampaign(online=True)` and `aiscience federated --online`
select `OnlineFDRLedger`. It persists its clock, so a stream resumes across sessions, and its promotions
only ever grow. The default remains the recomputed BH snapshot; online mode trades recomputation for
irrevocable decisions, which matters when a promotion has been announced to people.

No benchmark section covers online mode. In the setting of
`tests/test_online_fdr.py::test_controls_realized_fdr_under_the_null` (300 all-null streams of 60 uniform
p-values, α = 0.10, seed 20260630), 8 of 300 streams (0.027) had at least one promotion; a per-test gate
at p ≤ 0.10 makes about 6 false promotions per stream of 60. The test asserts a rate of at most 0.15.
Superseded (2026-11-26): an earlier figure of 0.052 had no script that produces it.

---

## Scope: what runs here and what deployment must add

Implemented and tested: the FDR ledgers, the redaction policy and claim ids, merging, deduplication and
warm-start, and the orchestration. The sites are simulated in one process.

The privacy primitives are not on the record path. A federated run sends exact p-values and scores in
its records and keeps no ε state. `secure_sum` is simulated in one process that holds every raw value;
its masks are uniform reals in ±1e6, not elements of a modular field, so a value far above that range
shows through its share, and cancellation is exact only up to floating-point rounding. `DPAccountant` is
one in-memory budget under basic sequential composition with no persistence. Wiring either into the
record path is deployment work.

Not implemented:

- Transport and isolation: mutually authenticated TLS between sites, SSO, per-tenant isolation, a signed
  model registry, HPC integration (SLURM, AiiDA), GxP and HIPAA posture ([08 §2](08-tech-stack-and-roadmap.md)).
  Site identity is unauthenticated in the in-process form.
- Hardened cryptography: a malicious-secure, constant-time MPC or homomorphic-encryption implementation,
  and private set intersection for claim ids.
- Rigorous differential privacy: Rényi or advanced composition, and a per-site privacy-loss ledger over
  the life of a campaign.

The claim id is a content hash of the candidate string (no canonicalization, so two spellings of one
molecule are two claims), and `domain` and `objective` travel in the clear. On an enumerable candidate
space, anyone who can compute the hash can recover a `PRIVATE` structure by dictionary attack. Setting a
per-consortium secret in `AISCI_FED_SECRET` makes the claim id an HMAC, so a party without the secret (an
external aggregator, a network observer, a non-member) cannot reproduce or attack it, while members
still deduplicate. Against a member who holds the secret, `PRIVATE` protects structure only on a
high-entropy candidate space; member-level privacy needs private set intersection or a commit-reveal
scheme.

A1 still applies. Federation pools in-silico evidence under joint FDR control; it does not make an
in-silico screen real. A shared-frontier promotion is pending consortium human review and never
accepted automatically.

---

## Review findings and fixes

A review before release found ten problems, all fixed with tests. The most serious repeated the earlier
A2 failure mode. The frontier first submitted only `accepted` records to the BH family, but `accepted`
already requires p < α, so every p-value in the family was below q and BH rejected all of them: the
cumulative gate did nothing (measured at about 2.0 false promotions per all-null consortium, α times the
number of sites). The ledger's own unit test had fed raw uniform p-values and never exercised the
`accepted` filter. Fix: every tested winner enters the family, so nulls stay roughly uniform, and
`accepted` is applied after BH; the benchmark measures the real frontier path. The other fixes: a NaN
could poison a claim; a `SHARED` peer could re-attribute a `PRIVATE` site's structure; promotion order was
not deterministic; `n_sites` larger than the pool aliased sites onto each other; the DP accountant spent
budget on invalid queries.

Revised 2026-06-30:

- The `PRIVATE` threat model was overstated ("hides structure from a curious peer"); the docstrings now
  state the dictionary-attack limit above, and the optional `AISCI_FED_SECRET` HMAC was added.
- An invalid p-value fails safe. A p ≤ 0 or a non-finite p was floored to 1e-12, which is below q/n for
  any realistic family and so promoted unconditionally; both ledgers now map it to 1.0 ("no evidence"),
  and a `FederatedRecord` coerces it the same way when it is built.
- Corroboration is idempotent. A retry, or a reload followed by re-ingesting the same site's record, was
  counted as independent corroboration. Under Fisher's method a repeated report shrinks the combined p,
  so double counting is a Type-I error; the frontier now adds evidence only for a new (claim, site)
  pair, which protects resumed runs.
- Benjamini-Yekutieli is reachable end to end through `--dependence arbitrary`, and out-of-range q, α
  and W0 are rejected in the constructors.

Revised 2026-11-26: corroboration is described as it is implemented (Fisher's method under
independence, per-claim Bonferroni under `dependence='arbitrary'`; an earlier version of this document
said corroboration kept the strongest p-value and was combined by Bonferroni in all cases); default
redaction policies are stated per entry point; the benchmark figures were re-measured; and the online
figure was replaced by one with a producing test.
