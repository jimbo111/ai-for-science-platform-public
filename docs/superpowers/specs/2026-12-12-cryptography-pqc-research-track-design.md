# Design — a cryptography and post-quantum research track

Written 2026-12-12. Approved scope: the full track (domain plugin, CLI reach, margin reporting, docs),
with collector queries written but the networked collection left for the maintainer to run.

## Intent and why

People are asking whether AI will break modern encryption, and whether post-quantum cryptography (PQC)
survives that. The platform already holds the machinery to study the question — an LWE attack simulator,
a brute-force baseline attack, a crack/safe boundary mapper under false-discovery control, and a bridge
to the Lattice Estimator — but none of it is reachable without writing Python, none of it is wired into
the cross-domain campaign, and the corpus is nearly empty where it matters (of 67,708 titles, 26 mention
post-quantum, 15 LWE, and none mention ML-KEM, ML-DSA or cryptanalysis).

The goal is to make cryptography a first-class topic alongside chemistry, biology and optimization: a
visitor can read the literature on it, propose hypotheses against it, and run measured screening loops
whose results pass the same statistical gates as every other domain.

## Goals

1. `cryptography` is a registered domain, so `campaign`, `research`, `federated`, `/domains` and the
   Knowledge screen include it with no extra configuration.
2. `AISCI_SIM=lwe` stops being an error path. `discover` and the domain registry work with it.
3. `BoundaryMapper` is reachable from the command line, not only from `python3 -c`.
4. The "mitigation" half of the question gets a concrete answer object: an **attack-reach margin**
   report that states the distance between where a measured attack stops and where named parameter
   sets sit, in both lattice dimension and secret density.
5. The collector knows how to fill the PQC gap in the corpus: queries, sub-topics and curated landmark
   papers, runnable offline for the generated outputs and networked by the maintainer later.

## Non-goals

- No new attack capability. The shipped attack stays the existing brute-force search over sparse
  secrets, which succeeds only on toy parameters. Nothing here improves cryptanalysis.
- No hardness estimates. The placeholder `true_value` is a logistic curve, not a security estimate, and
  the margin report never converts a measurement into a security claim.
- No new category of claim. Crypto findings are promoted by the same FDR gates as every other domain.

## Anti-goals (what would make this a failure even if it worked)

- A reader concluding that a measured frontier says something about ML-KEM's security. Every surface
  that prints a frontier or a margin must say what it is a measurement *of*: one attack, one budget,
  one parameter range.
- A report that reads as a cryptanalytic result. The write-ups keep the discipline of
  `discoveries/pqc-ml-lattice-cryptanalysis.md`, which states plainly that it contains no cryptanalytic
  result.
- Framing this as defence against an adversary we are helping. The dual-use statement belongs in the
  architecture document, not as a footnote.

## Constraints

- Keyless and offline by default: the domain's simulator must need nothing beyond numpy.
- Every `config.py` selector validates its value; `Settings.summary()` reports the effective mode.
- Only an oracle measurement promotes a claim; the propose step is advisory.
- `architecture/11` limits A1 (in-silico is not reality), A2 (parallel search inflates false
  discoveries) and B1 (calibrated uncertainty needs a fixed parametric space) all apply and must be
  cited where they bite.
- Adding a corpus category changes generated files (`papers/categories.json`, `papers/README.md`, the
  per-category reading lists) and the "34 categories" figure in several documents.

## Approaches considered

**A. Documentation and corpus only.** Write a PQC research guide, add collector queries, point readers
at the existing Python recipes. Cheapest, changes no code, and leaves the actual gap untouched: the
measurement half of the topic still needs hand-written Python and still cannot enter a campaign.
Rejected — it describes a capability rather than delivering one.

**B. A separate PQC subsystem.** A new package with its own loop, its own gates and its own reporting,
parallel to the discovery loop. Rejected: it duplicates the scheduler, the belief model and the FDR
machinery, and a crypto claim would then be promoted by different rules than a chemistry claim, which
is exactly the property that makes the platform's results comparable.

**C. Register crypto as a domain and widen the reach of what exists. (Chosen.)** One `Domain` entry
puts crypto into campaign, research, federated, `/domains` and Knowledge at once, because every one of
those paths enumerates `build_domains()`. The LWE simulator, boundary mapper, GP surrogate and
estimator bridge already exist and already have 81 tests; they need a candidate pool, a CLI entry and
an honest reporting layer, not a rewrite. Trades off: it converts a documented error path
(`AISCI_SIM=lwe` raises) into a supported path, so four tests that assert the error have to be
rewritten to assert the new behaviour. That churn is the point of the change.

## The design

### 1. The `cryptography` domain

`platform/domains.py` registers a fourth always-on domain:

| field | value |
|---|---|
| `name` | `cryptography` |
| `simulator` | `LWEAttackSimulator()` — keyless, numpy only, placeholder proxy plus noise |
| `candidates` | `_LWE_LIBRARY`: built-in LWE attack configurations in canonical spelling, spanning `n`, `h` and `beta` so the loop has a real landscape rather than a plateau |
| `objectives` | `["crack"]` |
| `description` | names the placeholder tier explicitly |

`OBJECTIVE_INFO["crack"]` gains a label, because `tests/test_surface.py` requires every registered
domain's objectives to carry one. `LWEAttackSimulator` gains `kind = "cryptanalysis"` and
`surface.ORACLE_LABELS` gains the matching label, so the oracle no longer renders as "unknown".

### 2. Non-chemistry oracles get a home instead of an error

Today `build_domains` raises for any simulator whose `domain` is not `chemistry` or `generic`, because
the only built-in pool was the molecule library. With a crypto pool in place, the rule becomes: a
non-chemistry oracle is routed to the domain that owns its problem class.

```
_SIM_DOMAIN_HOME = {"cryptanalysis": "cryptography"}
```

With `AISCI_SIM=lwe`, the configured simulator — which may carry an injected attack backend or an
estimator-backed `difficulty_fn` — becomes the `cryptography` domain's simulator, and no `chemistry`
domain is registered, since the molecule library has no oracle to score it. A simulator whose domain
has no home still raises, with a message naming the homes that exist.

`Copilot.discover` follows the same rule: without explicit candidates it looks up the built-in pool for
the simulator's domain, so `AISCI_SIM=lwe aiscience discover crack` runs instead of exiting.

### 3. Proposals stay valid configurations

`build_generator` branches on `simulator.domain == "chemistry"` only, so a crypto oracle under
`AISCI_GENERATE=mutate` would get `StringMutationGenerator` and propose random character edits, which
almost never parse as `n=..,h=..`. A `cryptanalysis` branch returns a mutation generator that edits
`n`, `h` and `beta` numerically inside `lwe._BOUNDS`, keeps `h <= n`, and emits canonical spellings.

### 4. `aiscience boundary`

A new command wrapping `BoundaryMapper`, which is Python-only today. It builds a pool from range
arguments (or takes an explicit pool), runs the mapper against the placeholder proxy or the baseline
attack, and prints the existing `BoundaryMap.summary()` plus the frontier. `--margin` adds the margin
report below it.

### 5. Attack-reach margin — the mitigation answer

A new module `discovery/margin.py`. It holds reference parameter sets with their lattice dimensions and
secret distributions (ML-KEM-512/768/1024, ML-DSA-44/65/87, and the sparse-secret regimes the published
ML attacks target), and a function that takes a measured frontier and reports, per reference set, the
gap in two independent directions:

- **dimension**: how far the measured frontier's `n` is from the reference set's lattice dimension;
- **secret density**: the measured frontier is a statement about *sparse* secrets at Hamming weight
  `h*`, while the deployed sets draw every coefficient from a centred binomial distribution, so their
  effective weight is the full dimension.

Reporting both is what makes the output honest and what makes it useful to a defender: it says not just
"the attack did not reach" but *which two properties* would have to change for it to reach. The module
returns caveat lines alongside the rows, and every surface that prints the rows prints the caveats.

### 6. Corpus

- A new category `35_post-quantum-cryptography` for schemes, parameter sets, attack-cost estimates,
  cryptanalysis, side-channel and fault resistance, hybrid key exchange, crypto agility and migration.
  Category 21 keeps the AI-and-ML-security material it has accumulated (prompt injection, malware,
  poisoning), which is a different literature.
- Expanded queries on both categories.
- A branch-query file with PQC sub-topics, in the shape the collector already reads.
- Curated landmark entries for the new category: `LANDMARKS` has none for crypto today.
- The offline rewrite (`AI4SCI_OFFLINE=1`) regenerates `categories.json`, `papers/README.md` and the
  reading lists without network access and without touching the shards, so the new category appears in
  the Library screen's category list as soon as papers are filed into it.

### 7. Docs

- `architecture/27-cryptography-and-pqc-research-track.md`: status, what exists in code, the design
  above, the limits restated for this domain, and the dual-use statement.
- `discoveries/pqc-research/RESEARCH-GUIDE.md`: the researcher-facing path — what to ask, what to
  measure, how to read a frontier and a margin, and the reporting rules.
- README, CONTRIBUTING and CHANGELOG updated for the new domain, command, module and category.

## Left to the builder

- The exact membership of `_LWE_LIBRARY`, subject to: every entry parses, the pool spans a crack/safe
  transition under the placeholder proxy, and at least two entries are valid so the hypothesis
  generator has something to work with.
- The mutation generator's step sizes.
- Wording of the printed caveats, within the discipline above.
- Which curated landmark titles to include: only papers whose exact title and identifier can be
  verified, since the collector matches landmarks by exact title.
