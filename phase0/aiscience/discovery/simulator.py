"""In-silico evaluators — the Execution plane (architecture 05).

A `Simulator` scores a candidate on an objective: the cheap in-silico test the
discovery loop optimizes against. Two implementations behind one interface
(same swap pattern as the LLM/Embedder seams):

  - `StubSimulator`  — deterministic, dependency-free, keyless/offline. Each
    candidate has a fixed hidden "true" value; `evaluate` returns it plus
    seed-deterministic measurement noise so the Belief loop has uncertainty to
    reduce. Lets the whole loop run + be tested with no chemistry stack.
  - `RDKitSimulator` — REAL molecular properties (QED drug-likeness / logP
    desirability / molecular-weight) via RDKit (optional: `pip install rdkit`).

Limit (architecture 11 §A1): these are in-silico estimates, not experimental
measurements. The noise models a real surrogate/simulation's error — the loop
never pretends a screen is ground truth.
"""
from __future__ import annotations

import hashlib
import inspect
import math
from typing import Protocol


def _unit(*parts: object) -> float:
    """Stable pseudo-random float in [0,1] from `parts` (sha256, not salted hash)."""
    blob = "|".join(str(p) for p in parts).encode("utf-8")
    return int(hashlib.sha256(blob).hexdigest()[:8], 16) / 0xFFFFFFFF


def _noise(candidate: str, objective: str, seed: int, sigma: float) -> float:
    """Deterministic ~N(0, sigma) measurement noise for (candidate, objective, seed)."""
    if sigma <= 0:
        return 0.0
    u1 = min(max(_unit(candidate, objective, seed, "n1"), 1e-9), 1.0 - 1e-9)
    u2 = _unit(candidate, objective, seed, "n2")
    z = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)   # Box–Muller
    return z * sigma


class Simulator(Protocol):
    name: str
    domain: str
    # NOTE: `cheap` is OPTIONAL, not a Protocol member. True marks an IN-PROCESS, GIL-bound oracle
    # (closed-form / RDKit) where the loop's thread pool adds overhead without parallelism, so the
    # scheduler should run its batch serially. ShapeScreenSimulator and VinaSimulator define no
    # `cheap`; LWEAttackSimulator sets it per instance (True only when both of its tiers run
    # in-process). Callers read it with getattr(sim, "cheap", False) so an I/O- or subprocess-bound
    # oracle (vina/shape) that omits it is parallelised by default.
    # NOTE: `kind` is OPTIONAL too: what sort of evidence the score is ('placeholder', 'benchmark',
    # 'heuristic', 'cheminformatics', 'physics'). aiscience.surface.oracle_info turns it into the
    # label shown next to results and reads a simulator without it as 'unknown'.
    # NOTE: `canonical(candidate) -> str` is OPTIONAL as well: one spelling per candidate. The
    # discovery loop collapses spelling variants with it (getattr(sim, "canonical", None)).
    def objectives(self) -> list[str]: ...
    # Optional physical support (lo, hi) of an objective's value, so the discovery loop can clamp a
    # calibrated interval to the plausible range (e.g. a [0,1] score) instead of asserting values the
    # objective can never take. A simulator that omits it leaves the band unclipped.
    def value_range(self, objective: str) -> tuple[float, float] | None: ...
    def is_valid(self, candidate: str) -> bool: ...
    def is_synthesizable(self, candidate: str) -> bool: ...                             # stricter gate for proposals
    def true_value(self, candidate: str, objective: str) -> float: ...                 # noiseless
    def evaluate(self, candidate: str, *, objective: str, seed: int = 0,               # noisy measurement
                 fidelity: str | None = None) -> float: ...                            # "low" screen / "high" confirm


def _accepts_fidelity(sim) -> bool:
    """Does sim.evaluate take a `fidelity` keyword (or **kwargs)? `fidelity` is optional in practice:
    callers decide once from the signature and call a Simulator without multi-fidelity support
    without it, so a TypeError raised inside evaluate is never mistaken for a missing parameter. An
    uninspectable signature is assumed to accept it."""
    try:
        params = inspect.signature(sim.evaluate).parameters.values()
    except (TypeError, ValueError):
        return True
    return any(p.name == "fidelity" or p.kind is inspect.Parameter.VAR_KEYWORD for p in params)


def _features(candidate: str, dim: int = 64, n: int = 3) -> list[float]:
    """L2-normalized hashed char-n-gram counts (same family as HashFeaturizer)."""
    v = [0.0] * dim
    s = candidate or ""
    for i in range(max(1, len(s) - n + 1)):
        g = s[i:i + n] or s
        h = 0
        for ch in g:
            h = (h * 131 + ord(ch)) & 0xFFFFFFFF
        v[h % dim] += 1.0
    norm = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / norm for x in v]


def _structured_value(candidate: str, objective: str, dim: int = 64) -> float:
    """A smooth, deterministic [0,1] function of the candidate's features, so
    feature-similar candidates correlate and a feature-GP can generalize."""
    f = _features(candidate, dim)
    z = sum((_unit("w", objective, i) - 0.5) * fi for i, fi in enumerate(f))
    return 1.0 / (1.0 + math.exp(-4.0 * z))


# Several well-separated "scaffold" anchors with distinct heights — a MULTIMODAL landscape
# (a faithful model of real chemistry: many distinct high-value regions, one globally best).
_MM_ANCHORS = ("aaaaaaaaaa", "mmmmmmmmmm", "zzzzzzzzzz", "5555555555")


def _tanimoto_feat(a: list[float], b: list[float]) -> float:
    ab = sum(x * y for x, y in zip(a, b))
    aa = sum(x * x for x in a)
    bb = sum(x * x for x in b)
    return ab / (aa + bb - ab + 1e-9)


def _multimodal_value(candidate: str, objective: str, dim: int = 64) -> float:
    """value = max_k h_k · Tanimoto(features(c), features(anchor_k)). Multiple peaks ->
    pure-UCB can exploit one region while a diverse batch explores all (q-acquisition)."""
    f = _features(candidate, dim)
    best = 0.0
    for k, anchor in enumerate(_MM_ANCHORS):
        h = 0.75 + 0.24 * _unit("h", objective, k)         # peak heights in [0.75, 0.99]
        best = max(best, h * _tanimoto_feat(f, _features(anchor, dim)))
    return best


def canonical_smiles(candidate: str) -> str:
    """RDKit canonical SMILES of `candidate` (atom-order independent), or `candidate` unchanged
    ('' for a non-string) when it does not parse to a molecule with at least one atom. Shared by
    the RDKit-backed chemistry oracles' `canonical`. Needs rdkit (imported lazily)."""
    from rdkit import Chem  # lazy
    if not (isinstance(candidate, str) and candidate.strip()):
        return candidate if isinstance(candidate, str) else ""
    m = Chem.MolFromSmiles(candidate)
    return Chem.MolToSmiles(m) if m is not None and m.GetNumAtoms() > 0 else candidate


class StubSimulator:
    """Deterministic offline oracle. `true_value` is a fixed hidden quality in
    [0,1] per (candidate, objective); `evaluate` adds seed-deterministic noise.
    `landscape="structured"` makes the value a feature-smooth function (so the GP
    surrogate can generalize — used to demonstrate sample efficiency)."""

    name = "stub"
    domain = "generic"
    kind = "placeholder"                         # hash-derived scores: tests the pipeline, not candidates
    cheap = True                                 # closed-form, in-process -> scheduler runs serially

    _LANDSCAPES = ("random", "structured", "multimodal")

    def __init__(self, noise: float = 0.08, landscape: str = "random",
                 objectives: tuple[str, ...] = ("quality",)):
        self._sigma = max(0.0, noise)
        # An unlisted landscape name would fall through to the default random landscape, so reject
        # it at construction.
        if landscape not in self._LANDSCAPES:
            raise ValueError(f"unknown landscape {landscape!r}; have {list(self._LANDSCAPES)}")
        self._landscape = landscape          # "random" (independent) | "structured" (feature-smooth)
        # Declared objective set: the loop validates requested objectives against this, so a stub used
        # for multi-objective work must declare its objectives (default single "quality").
        self._objectives = list(objectives) or ["quality"]

    def objectives(self) -> list[str]:
        return list(self._objectives)

    def value_range(self, objective: str = "quality") -> tuple[float, float]:
        return (0.0, 1.0)                       # every hashed landscape value is a [0,1] score

    def is_valid(self, candidate: str) -> bool:
        return bool(candidate and candidate.strip())

    def is_synthesizable(self, candidate: str) -> bool:
        return self.is_valid(candidate)        # no chemistry in the stub — validity is the gate

    def true_value(self, candidate: str, objective: str = "quality") -> float:
        if self._landscape == "structured":
            return _structured_value(candidate, objective)
        if self._landscape == "multimodal":
            return _multimodal_value(candidate, objective)
        return _unit(candidate, objective)

    def evaluate(self, candidate: str, *, objective: str = "quality", seed: int = 0,
                 fidelity: str | None = None) -> float:
        # multi-fidelity: "low" is a cheaper, NOISIER (but unbiased) screen; "high"/None is precise.
        sigma = self._sigma * (2.0 if fidelity == "low" else 1.0)
        return self.true_value(candidate, objective) + _noise(candidate, objective, seed, sigma)


class RDKitSimulator:
    """Real molecular-property oracle via RDKit (optional dependency).

    objectives:
      qed  — Quantitative Estimate of Drug-likeness, 0..1 (maximize)
      logp — desirability peaking at `logp_target` (Crippen logP), 0..1
      mw   — molecular-weight desirability, 1 below 500 Da then decays (Lipinski)
    """

    name = "rdkit"
    domain = "chemistry"
    kind = "cheminformatics"                     # computed descriptors (QED, Crippen logP, MolWt)
    cheap = True                                 # RDKit property calc is in-process CPU -> serial

    def __init__(self, noise: float = 0.05, logp_target: float = 2.5):
        from rdkit import RDLogger  # lazy
        RDLogger.DisableLog("rdApp.*")          # silence per-parse warnings
        self._sigma = max(0.0, noise)
        self._logp_target = logp_target

    def objectives(self) -> list[str]:
        return ["qed", "logp", "mw"]

    def value_range(self, objective: str = "qed") -> tuple[float, float]:
        return (0.0, 1.0)                       # qed/logp/mw are all normalized to [0,1] desirabilities

    def _mol(self, smiles: str):
        from rdkit import Chem  # lazy
        return Chem.MolFromSmiles(smiles)

    def canonical(self, candidate: str) -> str:
        """RDKit's canonical SMILES, so two spellings of one molecule are one candidate (the
        discovery loop merges them; the noise is keyed on it). A string that does not parse to a
        molecule with atoms is returned unchanged (is_valid rejects it)."""
        return canonical_smiles(candidate)

    # lightweight synthesizability proxy: common organic elements, no formal charges,
    # drug-like mass. (Production: Ertl SA score / retrosynthesis — see architecture/14.)
    _ORGANIC = {"H", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Br", "I"}

    def is_valid(self, candidate: str) -> bool:
        # RDKit parses the empty/whitespace string into a 0-atom molecule (not None), which would
        # otherwise score the MAXIMUM 'mw' desirability and win the loop. A valid candidate must be a
        # non-empty, non-whitespace SMILES whose parsed molecule has at least one atom.
        if not (isinstance(candidate, str) and candidate.strip()):
            return False
        m = self._mol(candidate)
        return m is not None and m.GetNumAtoms() > 0

    def is_synthesizable(self, candidate: str) -> bool:
        from rdkit.Chem import Descriptors  # lazy
        if not self.is_valid(candidate):
            return False
        m = self._mol(candidate)
        if m is None:
            return False
        for a in m.GetAtoms():
            if a.GetSymbol() not in self._ORGANIC or a.GetFormalCharge() != 0:
                return False
        return 60.0 <= float(Descriptors.MolWt(m)) <= 700.0

    def true_value(self, candidate: str, objective: str = "qed") -> float:
        from rdkit.Chem import Crippen, Descriptors, QED  # lazy
        m = self._mol(candidate)
        if m is None:
            return 0.0
        if objective == "qed":
            return float(QED.qed(m))
        if objective == "logp":
            return 1.0 / (1.0 + abs(float(Crippen.MolLogP(m)) - self._logp_target))
        if objective == "mw":
            mw = float(Descriptors.MolWt(m))
            return 1.0 if mw <= 500 else max(0.0, 1.0 - (mw - 500) / 500)
        raise ValueError(f"unknown objective {objective!r}; have {self.objectives()}")

    def evaluate(self, candidate: str, *, objective: str = "qed", seed: int = 0,
                 fidelity: str | None = None) -> float:
        sigma = self._sigma * (2.0 if fidelity == "low" else 1.0)
        return self.true_value(candidate, objective) + _noise(self.canonical(candidate), objective,
                                                              seed, sigma)


def build_simulator(settings) -> Simulator:
    sim = getattr(settings, "sim", "stub")
    # A chemistry oracle needs optional deps (rdkit / vina / meeko). A missing package must fail with a
    # clean, actionable message naming the dep + install command — not a raw ModuleNotFoundError
    # traceback from deep inside Copilot.__init__. The selector itself is already
    # validated in config, so this only guards the dependency, not a typo.
    _PIP = {"rdkit": "pip install rdkit", "shape": "pip install rdkit",
            "vina": "pip install vina meeko rdkit"}
    try:
        if sim == "rdkit":
            return RDKitSimulator(logp_target=getattr(settings, "sim_logp_target", 2.5))
        if sim == "shape":
            from .oracles import ShapeScreenSimulator      # optional dep (rdkit); lazy
            return ShapeScreenSimulator()
        if sim == "vina":
            from .oracles import VinaSimulator              # optional deps (vina/meeko); lazy
            return VinaSimulator(
                receptor=getattr(settings, "vina_receptor", ""),
                center=getattr(settings, "vina_center", None),      # None constructs; fails loud in _affinity
                box_size=getattr(settings, "vina_box_size", (20.0, 20.0, 20.0)),
                exhaustiveness=getattr(settings, "vina_exhaustiveness", 8))
        if sim == "lwe":
            from .lwe import LWEAttackSimulator             # cryptanalysis oracle; dependency-free stub backend
            return LWEAttackSimulator()
    except ImportError as e:
        raise RuntimeError(
            f"AISCI_SIM={sim} needs an optional dependency that isn't installed ({e.name}); "
            f"`{_PIP.get(sim, 'see architecture/12')}`, or use the keyless default (AISCI_SIM=stub)."
        ) from e
    return StubSimulator(landscape=getattr(settings, "sim_landscape", "random"))
