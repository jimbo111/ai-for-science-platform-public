"""Attack-reach margin — how far a measured attack frontier sits from a standardised parameter set.

The boundary mapper (`boundary.py`) answers "where does this attack stop?" as a crack/safe frontier
over LWE attack configurations. The question people actually ask about AI and encryption is the next
one: *does that reach anything real, and if not, by how much does it miss?* This module answers only
the second half, and only as arithmetic over two stated quantities.

For each reference parameter set it reports two independent gaps:

  - dimension: reference lattice dimension / the largest dimension the attack cracked;
  - secret weight: the reference secret's expected Hamming weight / the weight the attack reached.

Both are reported because they are not interchangeable. The published machine-learning attacks on LWE
work on SPARSE secrets — a few non-zero coefficients out of n. A standardised KEM draws every
coefficient of its secret from a centred binomial distribution, so roughly two thirds of them are
non-zero and the secret is not sparse at all. Closing the dimension gap alone would not put an
ML-KEM secret inside the reach of a sparse-secret attack: the secret-weight gap is a statement that
the deployed parameter sets are a different problem for this attack class, not a harder instance of
the same one. A defender reading this wants to know which of the two would have to move.

WHAT A MARGIN ROW IS NOT (architecture/11 A1, architecture/27):

  - not a security estimate, in bits or otherwise. Nothing here is a hardness argument, and a
    factor of 12 in dimension is not "12x the security".
  - not a statement about ML-KEM, ML-DSA or any deployed system. It is a statement about one
    attack, at one evaluation budget, on instances this code generated.
  - not evidence that a parameter set is safe. A configuration the mapper did not declare
    crackable is unsupported at that budget; "not cracked by this attack" is not "not crackable".

For a cost estimate of a classical lattice attack on a parameter set, use `estimator_proxy.py`
(the Lattice Estimator), not this module.

Reference data is the published parameter table of each standard, cited per entry. Only parameters
taken from a standard or a peer-reviewed source are listed; a set whose values could not be checked
is left out rather than guessed.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

# Expected Hamming weight of a centred-binomial secret. A CBD(eta) coefficient is the sum of eta
# bits minus the sum of eta bits, so P(coefficient = 0) = C(2*eta, eta) / 2**(2*eta) and the
# expected number of non-zero coefficients is n * (1 - that). eta=2 -> 0.625 n, eta=3 -> 0.6875 n.
def cbd_nonzero_fraction(eta: int) -> float:
    """Fraction of a CBD(eta) secret's coefficients that are non-zero, in expectation."""
    if eta < 1:
        raise ValueError(f"eta must be >= 1, got {eta}")
    return 1.0 - math.comb(2 * eta, eta) / float(2 ** (2 * eta))


@dataclass(frozen=True)
class ReferenceSet:
    """A parameter set to measure a frontier against.

    dimension is the dimension of the lattice problem the secret lives in (for a Module-LWE scheme,
    the module rank times the polynomial degree). expected_weight is the expected number of non-zero
    secret coefficients, which for a centred-binomial secret is most of the dimension.
    """
    name: str
    dimension: int
    modulus: int
    secret: str
    expected_weight: float
    sparse: bool
    source: str

    @property
    def weight_fraction(self) -> float:
        return self.expected_weight / self.dimension


def _mlkem(name: str, k: int, eta1: int) -> ReferenceSet:
    """An ML-KEM set: Module-LWE over Z_q[X]/(X^256+1) with q=3329, module rank k, secret CBD(eta1).
    Values from FIPS 203 Table 2 (k = 2, 3, 4 and eta1 = 3, 2, 2 for the 512/768/1024 sets)."""
    dim = 256 * k
    return ReferenceSet(name=name, dimension=dim, modulus=3329,
                        secret=f"centred binomial CBD({eta1}) on every coefficient",
                        expected_weight=dim * cbd_nonzero_fraction(eta1), sparse=False,
                        source="FIPS 203 (ML-KEM), Table 2")


# The sets a frontier is measured against. ML-DSA is deliberately absent: its secret is also centred
# binomial, but the per-set eta could not be checked against the standard's table here, and a
# reference row with a guessed parameter would be worse than no row.
REFERENCE_SETS: dict[str, ReferenceSet] = {
    "ML-KEM-512": _mlkem("ML-KEM-512", k=2, eta1=3),
    "ML-KEM-768": _mlkem("ML-KEM-768", k=3, eta1=2),
    "ML-KEM-1024": _mlkem("ML-KEM-1024", k=4, eta1=2),
    # The one regime in deployment where a sparse secret is normal, and therefore the regime the
    # sparse-secret attack literature is actually about. The Hamming weight is a scheme choice in
    # the tens, not a standardised constant, so it is given as the commonly used h = 64.
    "FHE-bootstrap-sparse": ReferenceSet(
        name="FHE-bootstrap-sparse", dimension=1 << 16, modulus=0,
        secret="sparse, Hamming weight about 64 (a scheme choice, not a standard)",
        expected_weight=64.0, sparse=True,
        source="Curtis and Player, 'On the Feasibility and Impact of Standardising Sparse-secret "
               "LWE Parameter Sets for Homomorphic Encryption' (IACR ePrint 2019/1148): CKKS, BFV "
               "and BGV bootstrapping use a sparse secret at ring dimension 2**16 to 2**17"),
}

# What the published machine-learning attacks on sparse-secret LWE have reported reaching. Context
# for a measured frontier, not a target to measure against: these are other people's attacks, not
# the one this code runs. Summarised from `discoveries/pqc-ml-lattice-cryptanalysis.md`, which
# cites each paper.
PUBLISHED_ML_ATTACK_REACH = (
    ("SALSA (arXiv 2207.04785)", "small-to-mid-size n, sparse binary secrets"),
    ("SALSA PICANTE (arXiv 2303.04178)", "n up to 350, h up to about n/10, from 4n samples; "
                                         "states it does not threaten the NIST LWE standards"),
    ("SALSA VERDE (arXiv 2306.11641)", "n up to 512, sparse ternary and narrow Gaussian secrets"),
)


@dataclass(frozen=True)
class Reach:
    """The envelope of what an attack actually cracked, read off a boundary map.

    n is the largest dimension at which any configuration cracked, and h the largest secret weight
    cracked at that dimension. `groups` counts the config groups that contributed, and
    `n_safe_only` the groups where nothing cracked (those bound nothing and are reported as such).
    """
    n: float
    h: float
    groups: int
    n_safe_only: int
    secret: str = "binary"

    @property
    def weight_fraction(self) -> float:
        return self.h / self.n if self.n else 0.0


@dataclass(frozen=True)
class MarginRow:
    reference: str
    dimension_factor: float | None     # reference dimension / reached dimension
    weight_factor: float | None        # reference expected weight / reached weight
    within_dimension: bool
    within_weight: bool

    @property
    def reached(self) -> bool:
        """True only when the attack's envelope covers the reference set in BOTH directions."""
        return self.within_dimension and self.within_weight


@dataclass
class MarginReport:
    reach: Reach | None
    rows: list[MarginRow] = field(default_factory=list)
    caveats: list[str] = field(default_factory=list)
    threshold: float = 0.5
    attack: str = "unnamed attack"
    evaluations: int = 0

    def summary(self) -> str:
        head = (f"attack-reach margin: {self.attack}, {self.evaluations} evaluations, "
                f"crack threshold {self.threshold:.2f}")
        if self.reach is None:
            return "\n".join([head,
                              "  nothing cracked: this run bounds no parameter set in either "
                              "direction (not cracked is not uncrackable)",
                              *(f"  - {c}" for c in self.caveats)])
        lines = [head,
                 f"  reached: n={self.reach.n:g}, secret weight h={self.reach.h:g} "
                 f"({self.reach.weight_fraction:.1%} of n, {self.reach.secret} secret) "
                 f"over {self.reach.groups} config group(s)"]
        if self.reach.n_safe_only:
            lines.append(f"  {self.reach.n_safe_only} config group(s) cracked nothing at this "
                         "budget; they are unsupported, not safe")
        lines.append("  gap to each reference set (both directions must close for it to be in reach):")
        lines.append("    reference".ljust(28) + "dimension      secret weight   in reach?")
        for r in self.rows:
            ref = REFERENCE_SETS[r.reference]
            dim = "covered" if r.within_dimension else f"{r.dimension_factor:>7.1f}x short"
            wt = "covered" if r.within_weight else f"{r.weight_factor:>7.1f}x short"
            lines.append(f"    {r.reference:<24}{dim:<15}{wt:<16}{'YES' if r.reached else 'no'}"
                         + ("" if ref.sparse else "  (secret is not sparse)"))
        lines += [f"  - {c}" for c in self.caveats]
        return "\n".join(lines)


_CAVEATS = (
    "a factor here is a ratio of parameters, not a security margin; nothing in this report "
    "converts to bits of security (use estimator_proxy.py for an attack-cost estimate)",
    "this measures one attack at one evaluation budget on instances this code generated; it says "
    "nothing about any deployed system (architecture/11 A1)",
    "the secret-weight gap is not a harder instance of the same problem: a centred-binomial secret "
    "is dense, and a sparse-secret attack does not apply to it at any dimension",
    "a configuration not declared crackable is unsupported at this budget, not safe",
)


def reach_of(frontier_rows: list[dict]) -> Reach | None:
    """The attack's envelope from `BoundaryMap.frontier_rows`, or None when nothing cracked.

    A row contributes its largest cracked h (`h_last_crack`); an 'all-safe' row cracked nothing and
    contributes only to `n_safe_only`. The envelope is the largest n with any crack, and the largest
    cracked h at that n -- deliberately the most generous reading of the run, so a margin is never
    overstated by picking a conservative corner.
    """
    cracked: list[tuple[float, float]] = []
    safe_only = 0
    secrets: set[str] = set()
    for row in frontier_rows:
        h = row.get("h_last_crack")
        if h is None or not math.isfinite(h):     # 'all-safe' uses -inf, 'untested' None
            if row.get("status") in ("all-safe", "non-monotone"):
                safe_only += 1
            continue
        cracked.append((float(row["n"]), float(h)))
        for key, val in row.get("group", ()):
            if key == "secret":
                secrets.add(str(val))
    if not cracked:
        return None
    n_max = max(n for n, _ in cracked)
    h_at_n = max(h for n, h in cracked if n == n_max)
    secret = "/".join(sorted(secrets)) if secrets else "binary"
    return Reach(n=n_max, h=h_at_n, groups=len(cracked), n_safe_only=safe_only, secret=secret)


def attack_reach_margin(boundary_map, *, attack: str = "unnamed attack",
                        references: dict | None = None) -> MarginReport:
    """How far a `BoundaryMap` sits from each reference parameter set, in both directions.

    `boundary_map` is a BoundaryMap (or anything with `frontier_rows`, `threshold` and
    `evaluations`). Pass `references` to measure against your own sets instead of REFERENCE_SETS.
    """
    refs = REFERENCE_SETS if references is None else references
    reach = reach_of(list(getattr(boundary_map, "frontier_rows", []) or []))
    report = MarginReport(reach=reach, caveats=list(_CAVEATS),
                          threshold=float(getattr(boundary_map, "threshold", 0.5)),
                          attack=attack, evaluations=int(getattr(boundary_map, "evaluations", 0)))
    if reach is None:
        return report
    for name, ref in refs.items():
        within_dim = reach.n >= ref.dimension
        within_wt = reach.h >= ref.expected_weight
        report.rows.append(MarginRow(
            reference=name,
            dimension_factor=None if within_dim else ref.dimension / reach.n,
            weight_factor=None if within_wt else ref.expected_weight / reach.h,
            within_dimension=within_dim, within_weight=within_wt))
    return report
