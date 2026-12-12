# Researching encryption, PQC and AI cryptanalysis on this platform

Written 2026-12-12. A path through the platform for one question: **can AI break modern encryption,
and what would protect it?** It says what you can ask, what you can measure, how to read the output,
and — the part that matters most here — what none of it entitles you to claim.

The design behind the track is [`architecture/27`](../../architecture/27-cryptography-and-pqc-research-track.md).
The reproduction runbook for the LWE code is [`SETUP.md`](SETUP.md). A worked study is
[`../pqc-ml-lattice-cryptanalysis.md`](../pqc-ml-lattice-cryptanalysis.md).

All commands run from `phase0/` with `PYTHONPATH=.` and need no API key, no network and no GPU.

## Start here: what the question splits into

The worry about AI and encryption splits into four questions, and they need different tools:

| Question | What answers it here |
|---|---|
| What is known? Which attacks exist, how far did they get? | the corpus: `ask`, `hypothesize`, the Library screen, category 35 |
| Where does an attack actually stop, over a parameter space? | `boundary` — a measured crack/safe frontier under false-discovery control |
| Does that reach anything deployed, and if not, by how much does it miss? | `boundary --margin` — the attack-reach margin |
| What would protect it? | the defensive literature in category 35, and the margin's two directions |

## 1. Read the literature

Category `35_post-quantum-cryptography` holds the cryptography literature: schemes and parameter
sets, attack cost (classical, quantum and machine-learning), lattice reduction, side channels and
faults, and the defensive side — masking, constant-time implementation, formal verification, hybrid
key exchange, crypto agility and migration. Category 21 is a different subject: machine learning for
software and AI-system security.

```bash
PYTHONPATH=. python3 -m aiscience.cli ask "How far have machine-learning attacks on Learning With Errors actually got, and what did their authors say about NIST parameters?" -k 6
PYTHONPATH=. python3 -m aiscience.cli ask "What countermeasures protect lattice-based implementations against side-channel attacks?" -k 6
PYTHONPATH=. python3 -m aiscience.cli hypothesize "where machine learning could open researchable directions in post-quantum cryptanalysis and in defending lattice implementations" -n 5
```

The curated reading list is [`papers/categories/35_post-quantum-cryptography.md`](../../papers/categories/35_post-quantum-cryptography.md).

**Before you trust an answer here, two things.** Under the default stub models, `ask` answers by
quoting sentences and scores relevance by word overlap; it does not understand the text. And the
public copy of the corpus has no abstracts, so retrieval matches titles only
([`papers/DATA-NOTICE.md`](../../papers/DATA-NOTICE.md)).

**The category is thin until a collection runs.** Measured on 2026-12-12 on the public copy,
`eval/run_coverage_probe.py` scores the four PQC questions at 4.3, 7.1, 3.8 and one below the
relevance floor — the category holds 13 curated papers and little else. The queries that fill it
are in `collect_papers.py` and `papers/branch-queries-2026-12-pqc.json`; the collection itself needs
network access and hours of rate-limited fetching (see
[CONTRIBUTING](../../CONTRIBUTING.md#publishing-the-corpus)).

## 2. Measure where an attack stops

```bash
PYTHONPATH=. python3 -m aiscience.cli boundary --n 24,32,48 --h 1-5 --beta 5 \
    --attack baseline --budget 180 --batch 3 --margin
```

That maps a crack/safe frontier for the brute-force sparse-secret search over the sweep. Run on
2026-12-12 on 14 CPU cores, it took 0.7 s and printed this frontier:

```
  frontier (per config group: n -> critical h, bracketed by last-crack / first-safe):
    n=24,beta=5               h*≈4.7 in (4, 5)
    n=32,beta=5               h*≈3.9 in (3, 4)
    n=48,beta=5               h*≈3.6 in (3, 4)
```

Read it as: at dimension 48 this search, at this budget, recovered secrets of Hamming weight up to
about 3 and stopped by 4. The critical weight falls as the dimension rises, which is the shape you
expect and is the only thing this run establishes.

Choose the tier deliberately:

- `--attack proxy` (the default) runs no attack. It evaluates a logistic formula in the parameters.
  A frontier from it is a measurement **of the formula** — useful for exercising the loop, worthless
  as evidence about any attack.
- `--attack baseline` generates a real instance and searches sparse secrets under a budget of
  5000·`beta`, counting a crack only when the recovered secret equals the generated one. This is a
  real measurement of a weak attack.

`--surrogate gp` fits a Gaussian process over (`n`, `h`) that also predicts untested configurations.
Use its predictions to choose what to test next, not as measurements: its hyperparameters are fixed
and its standard deviation is not calibrated.

### Reading the verdict honestly

Three things in that output are easy to misread, and all three are load-bearing:

1. **The crackable set is the false-discovery-controlled one.** A configuration earns a p-value only
   from a single confirmation block whose size was fixed before any of its trials ran. Use
   `crackable()`, not the configurations with a high mean.
2. **Not crackable means unsupported, not safe.** The summary says so explicitly for the
   configurations whose measured rate fell below the threshold: "not proven safe".
3. **A conformal band of ±0.64** on the proxy, as section 4 of [`SETUP.md`](SETUP.md) reports, means
   the placeholder does not predict the baseline. That is a result about the placeholder.

## 3. Ask whether it reaches anything

`--margin` adds the report that answers the question people actually have. From the run above:

```
attack-reach margin: brute-force sparse-secret search, budget 5000*beta, 180 evaluations, crack threshold 0.50
  confirmed reach: n=48, secret weight h=4 (8.3% of n, binary secret) over 10 confirmed config(s)
  the largest confirmed n and the largest confirmed h come from different configurations; no single run achieved both
  5 config(s) in the pool were not confirmed crackable and bound nothing; they are unsupported, not safe
  gap to each reference set (both directions must close for it to be in reach):
    reference               dimension      secret weight   in reach?
    ML-KEM-512                 10.7x short    88.0x short  no  (secret is not sparse)
    ML-KEM-768                 16.0x short   120.0x short  no  (secret is not sparse)
    ML-KEM-1024                21.3x short   160.0x short  no  (secret is not sparse)
    ML-DSA-44                  21.3x short   204.8x short  no  (secret is not sparse)
    ML-DSA-65                  26.7x short   284.4x short  no  (secret is not sparse)
    ML-DSA-87                  37.3x short   358.4x short  no  (secret is not sparse)
    FHE-bootstrap-sparse     1365.3x short    16.0x short  no
```

**The two columns are the whole point.** The dimension gap is the obvious one. The secret-weight gap
is the one that gets left out of the public conversation: these attacks need a *sparse* secret, and
the standardised secrets are dense. ML-KEM's is centred binomial, so about two thirds of its
coefficients are non-zero; ML-DSA's is uniform on [−η, η] (FIPS 204 Algorithm 31), which is denser
still — four fifths at η=2. Closing the dimension gap alone would bring neither into reach, because
the attack class does not apply to a dense secret at any dimension. That is why both gaps are
printed and why "in reach?" requires both.

**"Confirmed reach" means confirmed.** The envelope uses only configurations the false-discovery
control confirmed, never ones whose average merely sits above the threshold — a pool of
configurations is a multiple-comparisons problem, and one lucky run must not extend what you report.
A run that confirms nothing prints no gap factors at all. The largest confirmed `n` and the largest
confirmed `h` are taken independently, so they may come from different configurations; the report
says so when they do.

For a defender the useful reading is which direction would have to move, and that also tells you
where the real exposure is: the one sparse-secret row is bootstrapping in CKKS, BFV and BGV, where
sparse secrets *are* normal. The dimension gap there is enormous, but it is the row where the
attack class is on-topic at all.

**A factor here is a ratio of parameters. It is not a security margin and does not convert to bits.**
For an attack-cost estimate in bits, use the Lattice Estimator through
[`estimator_proxy.py`](../../phase0/aiscience/discovery/estimator_proxy.py) (section 6.1 of
[`SETUP.md`](SETUP.md)); it needs SageMath and measures a classical lattice attack, not this one.

## 4. Run it as a research program

The `cryptography` domain is registered like any other, so the propose-test-replicate machinery works
on it, with Benjamini-Hochberg over the ledger stream and held-out replication before promotion:

```bash
PYTHONPATH=. python3 -m aiscience.cli campaign cryptography --rounds 3
PYTHONPATH=. python3 -m aiscience.cli research "find LWE attack configurations the baseline search recovers" --domains cryptography --rounds 3
PYTHONPATH=. python3 -m aiscience.cli discover crack --rounds 3    # with AISCI_SIM=lwe
```

Note what `discover` optimises: maximising `crack` finds the **most** crackable configuration in the
pool — the easiest corner. Use `boundary` for the edge. To search configurations beyond the pool, set
`AISCI_GENERATE=mutate`, which proposes valid configurations rather than string edits.

A promoted crypto claim is a claim about the configured oracle. With the default proxy that is a
claim about a formula. Wire a real attack backend (section 6.2 of [`SETUP.md`](SETUP.md)) before a
promotion means anything about an attack.

## 5. What you may and may not say

The reporting rules from [`SETUP.md`](SETUP.md) apply, and these are the ones people break:

- Report a frontier as a measurement of **a stated attack, budget and parameter range**. Never as a
  statement about ML-KEM, ML-DSA or any deployed system.
- "This attack did not crack it" is not "it is not crackable", and a margin is not a safety
  certificate. Limit A1 in [`architecture/11`](../../architecture/11-open-problems-and-limits.md).
- Say which tier ran. A `proxy` frontier is evidence about a formula.
- Do not describe anything here as a cryptanalytic result. The only attack that ships is a
  brute-force search bounded to toy parameters.
- If you connect a real attack as a backend, everything above still holds, and the claim is then
  about that attack at that budget — not about the scheme.

## What is not here

- No reproduction of a published machine-learning attack. `SETUP.md` section 6.2 gives the backend
  interface and names the upstream projects; none is connected or tested.
- No quantum attack simulation. Quantum attack cost is literature in category 35, not something this
  code computes.
- No reference row for any parameter set whose values were not read off the standard. The table
  covers ML-KEM (FIPS 203 Table 2), ML-DSA (FIPS 204 Table 1) and one sparse-secret FHE regime;
  anything else would be a guess, and a guessed row is worse than no row.
- No hardness estimation of any kind without SageMath and the Lattice Estimator.
