"""Phase-1 expensive structure-based oracles (shape VS + vina docking adapter)."""
from __future__ import annotations

import pytest


def test_shape_simulator_scores_reference_high_and_dissimilar_low():
    pytest.importorskip("rdkit")
    from aiscience.discovery.oracles import ShapeScreenSimulator
    sim = ShapeScreenSimulator(noise=0.0, conformers=4)
    assert sim.objectives() == ["shape"]
    ref = sim.true_value(sim._REFERENCE, "shape")          # the reference itself
    assert 0.0 <= ref <= 1.0 and ref > 0.8                 # near-identical shape -> high overlap
    benzene = sim.true_value("c1ccccc1", "shape")          # small, dissimilar
    assert 0.0 <= benzene <= 1.0 and benzene < ref
    assert sim.is_valid(sim._REFERENCE) and not sim.is_valid("not-a-smiles")
    assert sim.is_synthesizable(sim._REFERENCE)


def test_shape_score_is_memoized_but_noise_still_varies():
    # The expensive deterministic _compute_score must run ONCE per (smiles, k);
    # repeated evaluate() across replicate seeds reuse the cache, yet still vary via _noise.
    pytest.importorskip("rdkit")
    from aiscience.discovery.oracles import ShapeScreenSimulator
    sim = ShapeScreenSimulator(noise=0.05, conformers=4)
    calls = {"n": 0}
    orig = sim._compute_score
    sim._compute_score = lambda smi, k: (calls.__setitem__("n", calls["n"] + 1), orig(smi, k))[1]
    smi = "COc1ccc2cc(ccc2c1)C(C)C(=O)O"                  # naproxen
    v1 = sim.evaluate(smi, seed=1)
    v2 = sim.evaluate(smi, seed=2)
    v3 = sim.evaluate(smi, seed=3)
    assert calls["n"] == 1                                # expensive 3D work computed ONCE
    assert v1 != v2 != v3                                 # noise still varies per seed
    assert sim.true_value(smi) == sim.true_value(smi)     # deterministic, cached


def test_build_simulator_routes_shape():
    pytest.importorskip("rdkit")
    from aiscience.config import Settings
    from aiscience.discovery.oracles import ShapeScreenSimulator
    from aiscience.discovery.simulator import build_simulator
    s = Settings()
    s.sim = "shape"
    assert isinstance(build_simulator(s), ShapeScreenSimulator)


def test_build_simulator_routes_vina_without_deps():
    from aiscience.config import Settings
    from aiscience.discovery.oracles import VinaSimulator
    from aiscience.discovery.simulator import build_simulator
    s = Settings()
    s.sim = "vina"
    s.vina_receptor = "recept.pdbqt"
    sim = build_simulator(s)                                   # constructs without vina installed
    assert isinstance(sim, VinaSimulator) and sim._receptor == "recept.pdbqt"


def test_build_simulator_structured_stub_from_setting():
    from aiscience.config import Settings
    from aiscience.discovery.simulator import StubSimulator, build_simulator
    s = Settings()
    s.sim_landscape = "structured"
    sim = build_simulator(s)
    assert isinstance(sim, StubSimulator) and sim._landscape == "structured"


def test_vina_requires_a_receptor():
    from aiscience.discovery.oracles import VinaSimulator
    with pytest.raises(RuntimeError, match="AISCI_VINA_RECEPTOR"):
        VinaSimulator(receptor="")._affinity("CCO")


def test_vina_requires_a_docking_box_center():
    # An unset box center must fail loud, not silently dock at the origin
    # (empty space) and return meaningless affinities.
    from aiscience.discovery.oracles import VinaSimulator
    with pytest.raises(RuntimeError, match="center"):
        VinaSimulator(receptor="dummy.pdbqt", center=None)._affinity("CCO")
    # WITH a center it passes the box guard (then fails later for the missing host deps)
    with pytest.raises(RuntimeError, match="vina"):
        VinaSimulator(receptor="dummy.pdbqt", center=(5.0, 5.0, 5.0))._affinity("CCO")


def test_vina_affinity_maps_to_desirability(monkeypatch):
    from aiscience.discovery.oracles import VinaSimulator
    sim = VinaSimulator(receptor="dummy.pdbqt", noise=0.0)
    assert sim.objectives() == ["affinity"]
    monkeypatch.setattr(sim, "_affinity", lambda s: -11.0)     # strong binder (very negative)
    strong = sim.true_value("CCO")
    monkeypatch.setattr(sim, "_affinity", lambda s: -3.0)      # weak binder
    weak = sim.true_value("CCO")
    assert 0.0 <= weak <= 1.0 and 0.0 <= strong <= 1.0
    assert strong > weak                                       # stronger binding -> higher desirability


def test_build_simulator_wires_vina_center_and_box():
    # the documented `discover affinity` path was unrunnable: VinaSimulator needs a docking-box
    # center but build_simulator never passed one. Wire center/box/exhaustiveness through.
    from aiscience.config import Settings
    from aiscience.discovery.oracles import VinaSimulator
    from aiscience.discovery.simulator import build_simulator
    s = Settings()
    s.sim = "vina"; s.vina_receptor = "r.pdbqt"
    s.vina_center = (5.0, 6.0, 7.0); s.vina_box_size = (16.0, 16.0, 16.0); s.vina_exhaustiveness = 12
    sim = build_simulator(s)
    assert isinstance(sim, VinaSimulator)
    assert sim._center == (5.0, 6.0, 7.0)
    assert sim._box_size == (16.0, 16.0, 16.0)
    assert sim._exh == 12


def test_vina_ctor_rejects_wrong_arity_and_non_finite_center():
    # defense-in-depth at the true choke point: a direct VinaSimulator(center=...) caller (bypassing
    # the config env-parse) must still be rejected — a 2/4-tuple or nan/inf center docks into nowhere.
    import pytest
    from aiscience.discovery.oracles import VinaSimulator
    for bad in ((1.0, 2.0), (1.0, 2.0, 3.0, 4.0), (1.0, 2.0, float("nan")), (1.0, 2.0, float("inf"))):
        with pytest.raises(ValueError):
            VinaSimulator(receptor="r.pdbqt", center=bad)
    VinaSimulator(receptor="r.pdbqt", center=(1.0, 2.0, 3.0))    # valid 3-tuple constructs
    VinaSimulator(receptor="r.pdbqt")                            # None constructs (fails loud later)


def test_vina_desirability_clamps_huge_affinity(monkeypatch):
    from aiscience.discovery.oracles import VinaSimulator
    sim = VinaSimulator(receptor="r.pdbqt", center=(1.0, 2.0, 3.0))
    monkeypatch.setattr(sim, "_affinity", lambda c: 1e6)        # absurd finite affinity
    assert sim.true_value("CCO") == 0.0                         # ~0 desirability, not OverflowError


# ---- Reject zero-atom SMILES across the chemistry simulators + landscape typo ---------

def test_chem_simulators_reject_empty_and_whitespace_smiles():
    # RDKit parses "" / "   " into a 0-atom molecule (not None), which scored the MAX 'mw'
    # desirability and won the loop. is_valid/is_synthesizable must reject it.
    pytest.importorskip("rdkit")
    from aiscience.discovery.oracles import ShapeScreenSimulator, VinaSimulator
    from aiscience.discovery.simulator import RDKitSimulator
    for sim in (RDKitSimulator(noise=0.0), ShapeScreenSimulator(noise=0.0, conformers=2),
                VinaSimulator(receptor="r.pdbqt", center=(1.0, 2.0, 3.0))):
        assert not sim.is_valid(""), sim
        assert not sim.is_valid("   "), sim
        assert not sim.is_synthesizable(""), sim
        assert sim.is_valid("CCO")                         # a real molecule still passes


def test_rdkit_loop_drops_empty_candidate():
    pytest.importorskip("rdkit")
    from aiscience.discovery.loop import DiscoveryLoop
    from aiscience.discovery.simulator import RDKitSimulator
    d = DiscoveryLoop(RDKitSimulator(noise=0.0)).run(["", "CCO", "c1ccccc1"], objective="mw")
    assert d.best != ""                                    # the empty string no longer wins
    assert any("invalid" in c.lower() for c in d.caveats)  # and the drop is reported


def test_stub_rejects_unknown_landscape():
    from aiscience.discovery.simulator import StubSimulator
    with pytest.raises(ValueError):
        StubSimulator(landscape="structuredd")             # a typo must fail, not run the default
    StubSimulator(landscape="random")                      # listed names still construct
    StubSimulator(landscape="structured")
    StubSimulator(landscape="multimodal")


# ---- One molecule, two SMILES spellings => one shape score ---------------------------

def test_shape_score_is_canonical_across_spellings():
    pytest.importorskip("rdkit")
    from aiscience.discovery.oracles import ShapeScreenSimulator
    sim = ShapeScreenSimulator(noise=0.0, conformers=4)
    a = sim.true_value("CC(C)Cc1ccc(cc1)C(C)C(=O)O", "shape")   # the bundled reference spelling
    b = sim.true_value("CC(C)Cc1ccc(C(C)C(=O)O)cc1", "shape")   # same ibuprofen, different atom order
    assert a == pytest.approx(b, abs=1e-9)                       # before: 1.0 vs 0.909
    assert a == pytest.approx(1.0, abs=1e-9)                     # and it matches the reference at 1.0


# ---- The Vina dock is seeded from the eval seed ----------------------------------------

def test_vina_dock_is_seeded_from_eval_seed(monkeypatch):
    pytest.importorskip("rdkit")
    import sys
    import types
    from aiscience.discovery.oracles import VinaSimulator
    seeds = []

    class FakeVina:
        def __init__(self, sf_name="vina", seed=0, verbosity=1, **kw):
            seeds.append(seed)

        def set_receptor(self, r):
            pass

        def set_ligand_from_string(self, s):
            pass

        def compute_vina_maps(self, center, box_size):
            pass

        def dock(self, exhaustiveness=8, n_poses=5):
            pass

        def energies(self, n_poses=1):
            return [[-7.0]]

    class FakePrep:
        def prepare(self, m):
            pass

        def write_pdbqt_string(self):
            return "PDBQT"

    fake_vina = types.ModuleType("vina")
    fake_vina.Vina = FakeVina
    fake_meeko = types.ModuleType("meeko")
    fake_meeko.MoleculePreparation = FakePrep
    monkeypatch.setitem(sys.modules, "vina", fake_vina)
    monkeypatch.setitem(sys.modules, "meeko", fake_meeko)

    sim = VinaSimulator(receptor="r.pdbqt", center=(1.0, 2.0, 3.0), noise=0.0)
    sim.evaluate("CCO", seed=7)
    sim.evaluate("CCO", seed=7)
    assert seeds[0] == seeds[1] and seeds[0] != 0          # same seed reproduces the dock, never 0
    sim.evaluate("CCO", seed=8)
    assert seeds[-1] != seeds[0]                           # a different seed differs
    sim.evaluate("CCO", seed=10 ** 12)
    assert 1 <= seeds[-1] <= 2 ** 31 - 1                   # mapped into a 32-bit, non-zero range


def test_vina_supports_fidelity_flag():
    from aiscience.discovery.oracles import ShapeScreenSimulator, VinaSimulator
    assert VinaSimulator.supports_fidelity is False        # single-fidelity oracle
    assert ShapeScreenSimulator.supports_fidelity is True   # "low" = fewer conformers
