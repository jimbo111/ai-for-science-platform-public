"""Cross-domain plugins (Phase 2) — the same discovery loop, many domains.

A `Domain` bundles a `Simulator` (the in-silico oracle), a default candidate pool,
and its objectives. Three real, keyless domains beyond the Phase-1 chemistry oracle:

  - optimization : classic BO benchmark functions (Ackley/Rastrigin/Sphere) over
                   numeric-vector candidates — a standard, domain-agnostic testbed.
  - biology      : peptide sequence design — heuristic hydrophobicity/charge/helix.
  - chemistry    : the AISCI_SIM-selected chemistry oracle (`build_simulator(settings)`;
                   the stub when AISCI_SIM is unset, whether or not rdkit is installed)
                   over the built-in molecule library. A non-chemistry oracle such as
                   AISCI_SIM=lwe has no built-in pool, so `build_domains` raises for it.

This realizes the "cross-domain core + per-domain plugin" design (architecture 00/08)
and the Phase-2 "≥3 domains" criterion. New domains are added by registering a Simulator.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from ..discovery.simulator import StubSimulator, _noise  # reuse the deterministic noise model


# ---------------- optimization domain ----------------
class BenchmarkSimulator:
    """Classic continuous-optimization benchmarks. Candidate = "x1,..,x_dim" (exactly
    `dim` coordinates, each in [-5, 5]; ';' also separates). `true_value` maps the
    function to (0, 1] so the loop's maximization finds its MINIMUM (global optimum ->
    1.0). `evaluate` adds unclipped N(0, sigma) noise to that, so a measurement can
    exceed 1 near the optimum, and an invalid candidate measures as noise around 0.
    An unknown objective raises ValueError."""
    name = "benchmark"
    domain = "optimization"
    kind = "benchmark"                           # closed-form benchmark function
    cheap = True                                 # closed-form, in-process -> scheduler runs serially

    def __init__(self, dim: int = 4, noise: float = 0.02):
        self.dim = dim
        self._sigma = max(0.0, noise)

    def objectives(self) -> list[str]:
        return ["ackley", "rastrigin", "sphere"]

    def value_range(self, objective: str = "ackley") -> tuple[float, float]:
        return (0.0, 1.0)                        # support of true_value (clamps the calibrated band)

    def canonical(self, candidate: str) -> str:
        """One spelling per vector: ';' -> ',' and whitespace around coordinates dropped.
        Numeric format variants ('1.0' vs '1') stay distinct."""
        return ",".join(t.strip() for t in (candidate or "").replace(";", ",").split(",") if t.strip())

    def _check(self, objective: str) -> None:
        if objective not in self.objectives():
            raise ValueError(f"unknown objective {objective!r}; supported: {self.objectives()}")

    def _vec(self, candidate: str):
        try:
            v = [float(x) for x in (candidate or "").replace(";", ",").split(",") if x.strip() != ""]
        except ValueError:
            return None
        if len(v) != self.dim:
            return None
        return v if all(-5.0 <= x <= 5.0 for x in v) else None

    def is_valid(self, candidate: str) -> bool:
        return self._vec(candidate) is not None

    def is_synthesizable(self, candidate: str) -> bool:
        return self.is_valid(candidate)

    def _f(self, v, objective):
        n = len(v)
        if objective == "sphere":
            return sum(x * x for x in v)
        if objective == "rastrigin":
            return 10 * n + sum(x * x - 10 * math.cos(2 * math.pi * x) for x in v)
        if objective == "ackley":
            a, b, c = 20.0, 0.2, 2 * math.pi
            s1 = sum(x * x for x in v) / n
            s2 = sum(math.cos(c * x) for x in v) / n
            return -a * math.exp(-b * math.sqrt(s1)) - math.exp(s2) + a + math.e
        raise ValueError(f"unknown objective {objective!r}; supported: {self.objectives()}")

    def true_value(self, candidate: str, objective: str = "ackley") -> float:
        self._check(objective)
        v = self._vec(candidate)
        if v is None:
            return 0.0
        return 1.0 / (1.0 + self._f(v, objective))      # minimum of f -> max of value

    def evaluate(self, candidate: str, *, objective: str = "ackley", seed: int = 0,
                 fidelity: str | None = None) -> float:
        sigma = self._sigma * (2.0 if fidelity == "low" else 1.0)
        return self.true_value(candidate, objective) + _noise(self.canonical(candidate), objective,
                                                              seed, sigma)


# ---------------- biology domain (peptides) ----------------
_AA = set("ACDEFGHIKLMNPQRSTVWY")
_KD = {"A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5, "E": -3.5, "G": -0.4,
       "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6, "S": -0.8,
       "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2}                          # Kyte–Doolittle
_HELIX = {"A": 1.42, "L": 1.21, "M": 1.45, "E": 1.51, "Q": 1.11, "K": 1.16, "R": 0.98, "H": 1.00,
          "F": 1.13, "I": 1.08, "W": 1.08, "D": 1.01, "S": 0.77, "T": 0.83, "Y": 0.69, "C": 0.70,
          "N": 0.67, "G": 0.57, "P": 0.57, "V": 1.06}                       # Chou–Fasman P(a)


class PeptideSimulator:
    """Peptide sequence design. Candidate = amino-acid string (len 5-30; case and
    surrounding whitespace are ignored, see `canonical`).
    `true_value` objectives (all in [0, 1], maximize):
      hydrophobicity : mean Kyte-Doolittle, rescaled
      charge         : closeness of net charge to +2 (a common design target)
      helix          : mean Chou-Fasman helix propensity, rescaled.
    `evaluate` adds unclipped N(0, sigma) noise; an unknown objective raises ValueError."""
    name = "peptide"
    domain = "biology"
    kind = "heuristic"                           # sequence heuristics (Kyte-Doolittle, Chou-Fasman)
    cheap = True                                 # closed-form, in-process -> scheduler runs serially

    def __init__(self, noise: float = 0.03):
        self._sigma = max(0.0, noise)

    def objectives(self) -> list[str]:
        return ["hydrophobicity", "charge", "helix"]

    def value_range(self, objective: str = "hydrophobicity") -> tuple[float, float]:
        return (0.0, 1.0)                        # support of true_value (clamps the calibrated band)

    def canonical(self, candidate: str) -> str:
        """One spelling per sequence: stripped and upper-cased (what is_valid/true_value see)."""
        return (candidate or "").strip().upper()

    def is_valid(self, candidate: str) -> bool:
        s = (candidate or "").strip().upper()
        return 5 <= len(s) <= 30 and all(c in _AA for c in s)

    def is_synthesizable(self, candidate: str) -> bool:
        s = (candidate or "").strip().upper()
        return self.is_valid(candidate) and not re.search(r"(.)\1\1\1", s)   # no 4+ homopolymer runs

    def true_value(self, candidate: str, objective: str = "hydrophobicity") -> float:
        if objective not in self.objectives():
            raise ValueError(f"unknown objective {objective!r}; supported: {self.objectives()}")
        s = (candidate or "").strip().upper()
        if not self.is_valid(candidate):
            return 0.0
        if objective == "hydrophobicity":
            return min(1.0, max(0.0, (sum(_KD[c] for c in s) / len(s) + 4.5) / 9.0))
        if objective == "charge":
            # heuristic net charge: K/R = +1, D/E = -1, His counted as a fractional +0.1
            # (only partially protonated near physiological pH); N-/C-termini deliberately omitted.
            net = sum(c in "KR" for c in s) + 0.1 * sum(c == "H" for c in s) - sum(c in "DE" for c in s)
            return 1.0 / (1.0 + abs(net - 2.0))             # target net charge +2
        # helix (objective validated above)
        return min(1.0, max(0.0, (sum(_HELIX[c] for c in s) / len(s) - 0.5) / 1.0))

    def evaluate(self, candidate: str, *, objective: str = "hydrophobicity", seed: int = 0,
                 fidelity: str | None = None) -> float:
        sigma = self._sigma * (2.0 if fidelity == "low" else 1.0)
        return self.true_value(candidate, objective) + _noise(self.canonical(candidate), objective,
                                                              seed, sigma)


# ---------------- registry ----------------
# What each built-in objective's score is, checked against the formula that computes it. Every
# value the discovery loop compares is maximised, so higher_is_better is True throughout; `scale`
# is the support of the noiseless value (a noisy measurement can fall slightly outside it).
def _info(label: str) -> dict:
    return {"label": label, "higher_is_better": True, "scale": "0-1"}


OBJECTIVE_INFO: dict[str, dict] = {
    # StubSimulator (AISCI_SIM=stub): every landscape is derived from a sha256 hash of the string
    "quality": _info("placeholder score from a hash of the candidate (not a measured property)"),
    # RDKitSimulator (AISCI_SIM=rdkit)
    "qed": _info("QED drug-likeness"),
    "logp": _info("closeness of Crippen logP to the target, 1/(1+|logP-target|)"),
    "mw": _info("molecular-weight desirability: 1 up to 500 Da, then falling linearly to 0 at 1000 Da"),
    # ShapeScreenSimulator / VinaSimulator (AISCI_SIM=shape|vina)
    "shape": _info("3D shape overlap with the reference active, best of k conformers"),
    "affinity": _info("docking desirability 1/(1+exp((E+7)/2)): higher = stronger predicted binding"),
    # BenchmarkSimulator: true_value = 1/(1+f(x)), so the function's minimum scores 1.0
    "ackley": _info("ackley score 1/(1+f): higher = closer to the minimum"),
    "rastrigin": _info("rastrigin score 1/(1+f): higher = closer to the minimum"),
    "sphere": _info("sphere score 1/(1+f): higher = closer to the minimum"),
    # PeptideSimulator
    "hydrophobicity": _info("Kyte-Doolittle mean, rescaled 0-1"),
    "charge": _info("closeness to net charge +2, 1/(1+|net-2|)"),
    "helix": _info("Chou-Fasman helix propensity mean, rescaled 0-1"),
}


@dataclass
class Domain:
    name: str
    simulator: object
    candidates: list = field(default_factory=list)
    objectives: list = field(default_factory=list)
    description: str = ""

    def objective_info(self, name: str) -> dict:
        """{label, higher_is_better, scale} for objective `name` (a fresh dict). An objective not in
        OBJECTIVE_INFO gets label = name and the scale from the simulator's value_range when it
        has one (else None); higher_is_better stays True because the loop always maximises."""
        if name in OBJECTIVE_INFO:
            return dict(OBJECTIVE_INFO[name])
        scale = None
        vr = getattr(self.simulator, "value_range", None)
        if callable(vr):
            try:
                lo, hi = vr(name)
                scale = f"{lo:g}-{hi:g}"
            except Exception:  # noqa: BLE001 - a label must never break a listing
                scale = None
        return {"label": name, "higher_is_better": True, "scale": scale}


def _benchmark_library(dim=4, n=20):
    # deterministic vectors in [-5,5] (no RNG -> reproducible). Coordinate k of point i is
    # frac((i+1)(k+1) * 0.618...) * 10 - 5, so every coordinate is a function of the first
    # (x1 = frac(2*x0), x3 = frac(4*x0) up to the mapping): the n points lie on a one-dimensional
    # curve through the box, not a space-filling design.
    out = []
    for i in range(n):
        out.append(",".join(f"{(((i + 1) * (k + 1) * 0.6180339887) % 1.0) * 10 - 5:.2f}" for k in range(dim)))
    return out


_PEPTIDE_LIBRARY = [
    "ACDEFGHIKL", "KLAKLAKKLA", "GIGAVLKVLT", "FLPIIAKLLG", "RRWWRRWRR", "AAAKAAAKAA",
    "LLLKLLLKLL", "DEKDEKDEKD", "WWGGWWGGWW", "MEMEMEMEME", "KRKRKRKRKR", "VLVLVLVLVL",
    "GLFDIVKKVV", "INLKALAALA", "FKKFKKFKKF", "ASDFGHKLPC",
]


def build_domains(settings=None) -> dict:
    """Registry of available domains (cross-domain core).

    Raises ValueError when AISCI_SIM selects a non-chemistry oracle (e.g. lwe): the only
    built-in pool for that slot is the molecule library, which such an oracle cannot score."""
    from ..discovery.simulator import build_simulator
    from ..discovery.library import default_library
    doms: dict[str, Domain] = {}
    # chemistry: the AISCI_SIM-selected oracle (build_simulator; the stub by default, also when
    # rdkit is installed) over the built-in molecule library. The stub is domain "generic" and
    # scores any string, so it is accepted here; an oracle for another domain is not.
    chem_sim = build_simulator(settings) if settings is not None else StubSimulator()
    sim_domain = getattr(chem_sim, "domain", "chemistry")
    if sim_domain not in ("chemistry", "generic"):
        raise ValueError(
            f"AISCI_SIM={getattr(settings, 'sim', '?')} is a {sim_domain} oracle with no built-in "
            "candidate pool; campaign/federated/research ship molecule, benchmark and peptide pools "
            "only. Use AISCI_SIM=stub|rdkit|shape|vina, or drive the oracle from Python with your "
            "own candidates.")
    # The stub's scores are hashes of the SMILES string, so do not call it property optimisation.
    chem_desc = ("placeholder chemistry: random scores from a hash of each SMILES"
                 if getattr(chem_sim, "kind", None) == "placeholder" else "molecular property optimization")
    doms["chemistry"] = Domain("chemistry", chem_sim, default_library(),
                               list(chem_sim.objectives()), chem_desc)
    # optimization benchmarks
    bs = BenchmarkSimulator(dim=4)
    doms["optimization"] = Domain("optimization", bs, _benchmark_library(4),
                                  bs.objectives(), "continuous BO benchmark functions")
    # peptide / biology
    ps = PeptideSimulator()
    doms["biology"] = Domain("biology", ps, list(_PEPTIDE_LIBRARY), ps.objectives(),
                             "peptide sequence design")
    return doms
