"""Structure-based Phase-1 oracles (architecture/18).

Closed-form oracles (StubSimulator, RDKit QED) cost microseconds, so active
learning has little to save. These are far more expensive (the cost asymmetry
that makes evaluation-efficiency matter), and structured (similar molecules ->
similar score) so the fingerprint GP can generalize. Both honor the Simulator
Protocol -> drop into the loop unchanged.

  ShapeScreenSimulator (AISCI_SIM=shape) — 3D ligand-based virtual screening:
    shape/pharmacophore overlap (RDKit Crippen O3A) of a candidate's conformers
    to a bundled reference active. A docking-adjacent proxy (not receptor
    docking). Cost = 3D conformer generation + alignment: ~tens of ms to ~1s
    depending on `conformers` — orders of magnitude over closed-form, though not
    the minutes-per-eval of real docking.
  VinaSimulator (AISCI_SIM=vina) — real AutoDock Vina receptor docking, same
    interface; docking takes minutes per evaluation (verify against a real receptor
    on a docking-capable host).

Limit (architecture/11 A1): these are in-silico estimates, not experimental validation.
"""
from __future__ import annotations

import math
import threading

from .simulator import _noise, canonical_smiles

_ORGANIC = {"H", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Br", "I"}


class ShapeScreenSimulator:
    name = "shape"
    domain = "chemistry"
    kind = "physics"                             # structure-based score (3D shape overlap)
    supports_fidelity = True                     # "low" fidelity = fewer conformers (a real screen)
    _REFERENCE = "CC(C)Cc1ccc(cc1)C(C)C(=O)O"   # ibuprofen — the bundled reference "active" (a proxy)

    def __init__(self, noise: float = 0.05, conformers: int = 8, reference: str | None = None):
        from rdkit import Chem, RDLogger          # lazy (optional dep)
        from rdkit.Chem import AllChem, rdMolAlign, rdMolDescriptors
        RDLogger.DisableLog("rdApp.*")
        self._sigma = max(0.0, noise)
        self._k = max(1, conformers)
        # _score is a PURE function of (smiles, k) — fixed conformer seed + deterministic
        # MMFF/O3A; only the additive _noise depends on the eval seed. The loop draws a fresh
        # seed per replicate/round, so without this memo the EXPENSIVE 3D work is recomputed
        # replicates*(rounds-selected) times for the same shape overlap, defeating
        # the cost-asymmetric premise of architecture/18. Cache the deterministic overlap.
        self._score_cache: dict = {}
        self._inflight: dict = {}                  # key -> Event: a compute already running for it
        self._cache_lock = threading.Lock()        # scheduler calls evaluate() from many threads
        # Shape overlap depends on atom ORDER, so two spellings of one molecule would otherwise get
        # two different truths (the library's own ibuprofen spelling scored 0.909, not 1.0).
        # Canonicalise every input (and the reference) before embedding so one molecule = one score.
        ref = Chem.AddHs(Chem.MolFromSmiles(self.canonical(reference or self._REFERENCE)))
        AllChem.EmbedMolecule(ref, randomSeed=0xF00D)
        AllChem.MMFFOptimizeMolecule(ref)
        self._ref = ref
        # Crippen contributions MUST be passed explicitly (and computed from the same mol
        # object) — RDKit otherwise raises a misleading "Bad Conformer Id".
        self._refC = rdMolDescriptors._CalcCrippenContribs(ref)
        o3a = rdMolAlign.GetCrippenO3A(ref, ref, self._refC, self._refC, 0, 0)
        o3a.Align()
        self._ref_self = max(o3a.Score(), 1e-9)   # self-overlap == the [0,1] normalizer

    def objectives(self) -> list[str]:
        return ["shape"]

    def value_range(self, objective: str = "shape") -> tuple[float, float]:
        return (0.0, 1.0)                       # normalized best-of-k shape overlap in [0,1]

    def _mol(self, smiles: str):
        from rdkit import Chem
        return Chem.MolFromSmiles(smiles)

    def canonical(self, candidate: str) -> str:
        """One spelling per molecule (RDKit canonical SMILES), so the discovery loop merges two
        spellings of one molecule instead of testing it against itself, and the score cache and
        the noise are keyed on it. Unparseable or empty input is returned unchanged ('' for a
        non-string); is_valid rejects it and _compute_score scores it 0.0."""
        return canonical_smiles(candidate)

    def is_valid(self, candidate: str) -> bool:
        # RDKit parses "" / whitespace into a 0-atom molecule (not None); reject it.
        if not (isinstance(candidate, str) and candidate.strip()):
            return False
        m = self._mol(candidate)
        return m is not None and m.GetNumAtoms() > 0

    def is_synthesizable(self, candidate: str) -> bool:
        from rdkit.Chem import Descriptors
        if not self.is_valid(candidate):
            return False
        m = self._mol(candidate)
        if m is None:
            return False
        for a in m.GetAtoms():
            if a.GetSymbol() not in _ORGANIC or a.GetFormalCharge() != 0:
                return False
        return 60.0 <= float(Descriptors.MolWt(m)) <= 700.0

    def _score(self, smiles: str, k: int) -> float:
        """Deterministic shape overlap in [0,1], memoized by (smiles, k) so the expensive
        3D work runs ONCE — not once per replicate/round. Per-key dedup: the
        scheduler submits a candidate's replicates concurrently, so a plain dict would still
        let them all compute; concurrent callers for the same key wait on the first."""
        key = (smiles, k)
        while True:
            with self._cache_lock:
                if key in self._score_cache:
                    return self._score_cache[key]
                ev = self._inflight.get(key)
                if ev is None:                      # I own the compute for this key
                    ev = threading.Event()
                    self._inflight[key] = ev
                    break
            ev.wait()                               # someone else is computing it; wait, then re-check
        try:
            s = self._compute_score(smiles, k)
            with self._cache_lock:
                self._score_cache[key] = s
            return s
        finally:
            with self._cache_lock:
                self._inflight.pop(key, None)
            ev.set()                                # wake any waiters (they'll read the cache, or retry)

    def _compute_score(self, smiles: str, k: int) -> float:
        from rdkit import Chem
        from rdkit.Chem import AllChem, rdMolAlign, rdMolDescriptors
        m = self._mol(smiles)
        if m is None:
            return 0.0
        m = Chem.AddHs(m)
        cids = list(AllChem.EmbedMultipleConfs(m, numConfs=k, randomSeed=0xF00D))
        if not cids:
            return 0.0
        AllChem.MMFFOptimizeMoleculeConfs(m)
        mC = rdMolDescriptors._CalcCrippenContribs(m)        # contribs from the same mol object
        best = 0.0
        for cid in cids:
            o3a = rdMolAlign.GetCrippenO3A(m, self._ref, mC, self._refC, cid, 0)
            o3a.Align()
            best = max(best, o3a.Score())
        return min(1.0, best / self._ref_self)

    def true_value(self, candidate: str, objective: str = "shape") -> float:
        return self._score(self.canonical(candidate), self._k)

    def evaluate(self, candidate: str, *, objective: str = "shape", seed: int = 0,
                 fidelity: str | None = None) -> float:
        # The low fidelity uses fewer conformers, which is cheaper. Note that fewer conformers
        # can only lower the best-of-k overlap, so "low" is a downward-biased estimate of
        # true_value, not merely noisier-but-unbiased (unlike the stub). This is why the discovery loop
        # re-confirms the top gate candidates at confirm_fidelity before the A2 comparison; the gate
        # never compares a low-fidelity (biased) estimate against a high-fidelity one.
        k = max(1, self._k // 2) if fidelity == "low" else self._k
        sigma = self._sigma * (2.0 if fidelity == "low" else 1.0)
        c = self.canonical(candidate)
        return self._score(c, k) + _noise(c, objective, seed, sigma)


class VinaSimulator:
    """Real AutoDock Vina receptor docking. Same interface as the rest; lazy
    optional deps (vina, meeko, rdkit). Not exercised in keyless CI; verify against a
    real receptor on a docking-capable host. The affinity -> desirability mapping and
    error handling are unit-tested with a mocked dock."""

    name = "vina"
    domain = "chemistry"
    kind = "physics"                             # structure-based score (receptor docking)
    supports_fidelity = False                    # real Vina has a single fidelity; `fidelity` is ignored

    def __init__(self, receptor: str = "", noise: float = 0.0, exhaustiveness: int = 8,
                 center: tuple = None, box_size: tuple = (20.0, 20.0, 20.0)):
        self._receptor = receptor
        self._sigma = max(0.0, noise)
        self._exh = exhaustiveness
        # The docking search box must be set to the binding POCKET: a hardcoded origin
        # box silently docks into empty space for any receptor not centered at (0,0,0). Only a MALFORMED
        # center/box raises here; receptor="" and center=None construct fine and fail loud inside
        # _affinity instead (under the scheduler's catch-all, so DiscoveryLoop then returns a normal
        # Discovery with best="", 0 evaluations and an "All evaluations failed" caveat).
        self._center = tuple(center) if center is not None else None
        self._box_size = tuple(box_size)
        # Defense-in-depth at the true choke point (a direct caller bypasses the config env-parse):
        # a docking box needs exactly 3 FINITE coords; a wrong-arity / nan / inf center docks into
        # undefined space and returns meaningless affinities. Fail loud at construction.
        if self._center is not None and not (len(self._center) == 3 and all(math.isfinite(c) for c in self._center)):
            raise ValueError(f"AISCI_VINA_CENTER must be exactly 3 finite floats (x,y,z); got {self._center!r}")
        if not (len(self._box_size) == 3 and all(math.isfinite(s) for s in self._box_size)):
            raise ValueError(f"AISCI_VINA_BOX_SIZE must be exactly 3 finite floats; got {self._box_size!r}")

    def objectives(self) -> list[str]:
        return ["affinity"]

    def value_range(self, objective: str = "affinity") -> tuple[float, float]:
        return (0.0, 1.0)                       # affinity mapped through a sigmoid to (0,1)

    def is_valid(self, candidate: str) -> bool:
        from rdkit import Chem   # lazy
        if not (isinstance(candidate, str) and candidate.strip()):
            return False
        m = Chem.MolFromSmiles(candidate)        # "" parses to a 0-atom mol (not None); reject it
        return m is not None and m.GetNumAtoms() > 0

    def is_synthesizable(self, candidate: str) -> bool:
        return self.is_valid(candidate)

    def canonical(self, candidate: str) -> str:
        """One spelling per molecule (RDKit canonical SMILES), so the discovery loop merges two
        spellings of one molecule; evaluate and true_value dock and draw noise on it. Unparseable
        or empty input is returned unchanged. Without rdkit the input is returned unchanged too, so
        the dock fails with _affinity's install hint rather than a bare ImportError."""
        try:
            return canonical_smiles(candidate)
        except ImportError:
            return candidate

    @staticmethod
    def _desirability(aff: float) -> float:
        """Map a Vina affinity (kcal/mol, lower = stronger) to a (0,1] desirability. Shared by
        true_value and evaluate so both agree on the mapping."""
        x = (aff + 7.0) / 2.0                               # -7 ~ 0.5; stronger binding -> ->1
        # math.exp raises OverflowError (not inf) for x > ~709.78; a finite-but-huge (very weak/
        # clashing) affinity must map to ~0 desirability, not raise (which drops the pose as `failed`).
        return 0.0 if x > 700 else 1.0 / (1.0 + math.exp(x))

    def _affinity(self, smiles: str, seed: int = 1) -> float:
        """Best Vina binding affinity (kcal/mol, lower = stronger). Host step. The dock is seeded
        from `seed` so the same (candidate, seed) reproduces the affinity."""
        if not self._receptor:
            raise RuntimeError(
                "AISCI_SIM=vina requires AISCI_VINA_RECEPTOR=<path to a prepared receptor .pdbqt>.")
        if self._center is None:
            raise RuntimeError(
                "VinaSimulator needs an explicit docking-box `center` on the binding pocket "
                "(AISCI_VINA_CENTER=x,y,z in Å, e.g. the co-crystal ligand centroid) — "
                "an origin box silently docks into empty space and returns meaningless affinities.")
        try:
            from rdkit import Chem
            from rdkit.Chem import AllChem
            from meeko import MoleculePreparation
            from vina import Vina
        except ImportError as e:
            raise RuntimeError(
                "AISCI_SIM=vina needs `pip install vina meeko rdkit` on a docking-capable host."
            ) from e
        m = Chem.AddHs(Chem.MolFromSmiles(smiles))
        if AllChem.EmbedMolecule(m, randomSeed=0xF00D) == -1:
            raise RuntimeError(f"could not embed {smiles!r} in 3D")
        AllChem.MMFFOptimizeMolecule(m)
        prep = MoleculePreparation()
        prep.prepare(m)
        ligand_pdbqt = prep.write_pdbqt_string()
        # Seed the dock from the eval seed: Vina picks a RANDOM seed when given none (its
        # default 0 == "randomly chosen"), so an unseeded dock breaks the content-addressed /
        # pre-registration contract. Keep the seed in [1, 2^31-1] (never 0, 32-bit).
        v = Vina(sf_name="vina", seed=1 + (int(seed) % 2147483646), verbosity=0)
        v.set_receptor(self._receptor)
        v.set_ligand_from_string(ligand_pdbqt)
        v.compute_vina_maps(center=list(self._center), box_size=list(self._box_size))
        v.dock(exhaustiveness=self._exh, n_poses=5)
        return float(v.energies(n_poses=1)[0][0])           # best pose total energy (kcal/mol)

    def true_value(self, candidate: str, objective: str = "affinity") -> float:
        # fixed seed -> deterministic; docked on the canonical spelling, so spellings agree
        return self._desirability(self._affinity(self.canonical(candidate)))

    def evaluate(self, candidate: str, *, objective: str = "affinity", seed: int = 0,
                 fidelity: str | None = None) -> float:
        # not memoized in-process (unlike ShapeScreen's pure overlap), but the scheduler already
        # content-addresses by (candidate, objective, seed), so a second run() on the same
        # DiscoveryLoop replays from its cache (0 oracle calls). Replicates differ because their SEEDS
        # differ; the dock is now seeded from the eval seed, so the same (candidate, seed)
        # reproduces the dock. `noise`/`_sigma` defaults to 0 (the only simulator adding no synthetic
        # _noise); a single-fidelity oracle, so `fidelity` is ignored (supports_fidelity = False).
        # Dock and noise are keyed on the canonical spelling, so two spellings of one molecule
        # measure the same.
        c = self.canonical(candidate)
        return self._desirability(self._affinity(c, seed=seed)) + _noise(c, objective, seed, self._sigma)
