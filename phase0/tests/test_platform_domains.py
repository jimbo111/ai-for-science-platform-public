"""Phase 2 — cross-domain plugins."""
from __future__ import annotations

from aiscience.discovery.loop import DiscoveryLoop
from aiscience.platform.domains import BenchmarkSimulator, PeptideSimulator, build_domains


def test_registry_has_three_distinct_domains():
    doms = build_domains()
    assert {"chemistry", "optimization", "biology"} <= set(doms)
    assert len({d.simulator.domain for d in doms.values()}) >= 3       # genuinely distinct domains
    for d in doms.values():
        assert d.candidates and d.objectives


def test_benchmark_simulator_optimum_and_validity():
    s = BenchmarkSimulator(dim=4, noise=0.0)
    assert abs(s.true_value("0,0,0,0", "ackley") - 1.0) < 1e-6          # global optimum at origin
    assert s.true_value("0,0,0,0", "sphere") == 1.0
    assert s.true_value("3,3,3,3", "ackley") < s.true_value("0,0,0,0", "ackley")  # worse away from origin
    assert s.is_valid("1.5,-2.0,0,3")
    assert not s.is_valid("9,9,9,9")                                    # out of [-5,5]
    assert not s.is_valid("not,a,vector")
    assert s.evaluate("1,1,1,1", seed=3) == s.evaluate("1,1,1,1", seed=3)  # deterministic


def test_peptide_simulator_properties_and_gate():
    s = PeptideSimulator(noise=0.0)
    assert s.is_valid("ACDEFGHIKL") and not s.is_valid("ACDEF1")        # only AA letters
    assert not s.is_valid("AC")                                        # too short
    assert s.is_synthesizable("ACDEFG") and not s.is_synthesizable("AAAAAA")  # rejects homopolymer run
    # hydrophobic residues (V/L) score higher than charged (D/E)
    assert s.true_value("VLVLVLVLVL", "hydrophobicity") > s.true_value("DEDEDEDEDE", "hydrophobicity")
    assert 0.0 <= s.true_value("KRKRKRKRKR", "charge") <= 1.0


def test_loop_runs_on_every_domain():
    for name, dom in build_domains().items():
        d = DiscoveryLoop(dom.simulator, replicates=2).run(
            dom.candidates, objective=dom.objectives[0], rounds=3, early_stop=False)
        assert d.best in dom.candidates
        assert 0.0 <= dom.simulator.true_value(d.best, dom.objectives[0]) <= 1.0


def test_domain_determinism():
    dom = build_domains()["biology"]
    runs = [DiscoveryLoop(dom.simulator, replicates=2).run(
        dom.candidates, objective="hydrophobicity", rounds=3, seed0=0, early_stop=False).best
        for _ in range(2)]
    assert runs[0] == runs[1]


# ---- value_range, cheap, unknown objectives, wrong-dimension vectors ----
import pytest  # noqa: E402

from aiscience.platform.domains import _PEPTIDE_LIBRARY, _benchmark_library  # noqa: E402


def test_closed_form_simulators_are_cheap_and_bounded():
    for sim, objs in ((BenchmarkSimulator(dim=4), ["ackley", "rastrigin", "sphere"]),
                      (PeptideSimulator(), ["hydrophobicity", "charge", "helix"])):
        assert sim.cheap is True                      # serial scheduling, no thread-pool overhead
        for o in objs:
            assert sim.value_range(o) == (0.0, 1.0)


def test_biology_calibrated_interval_is_clamped_to_value_range():
    dom = build_domains()["biology"]
    d = DiscoveryLoop(dom.simulator, replicates=2).run(
        dom.candidates, objective="hydrophobicity", rounds=5, early_stop=False)
    cal = d.calibrated
    assert cal and not cal.get("abstained")
    lo, hi = cal["interval"]
    assert 0.0 <= lo <= hi <= 1.0


def test_unknown_objective_raises_instead_of_silently_substituting():
    with pytest.raises(ValueError, match="sphear"):
        BenchmarkSimulator(noise=0.0).true_value("1,1,1,1", "sphear")      # was the Ackley value
    with pytest.raises(ValueError, match="sphear"):
        PeptideSimulator(noise=0.0).true_value("KLAKLAKKLA", "sphear")     # was 0.0
    with pytest.raises(ValueError):
        BenchmarkSimulator().evaluate("1,1,1,1", objective="sphear")


def test_benchmark_rejects_wrong_dimension_vectors():
    s = BenchmarkSimulator(dim=4)
    assert not s.is_valid("0")                    # was valid, sphere value 1.0 above every 4-D point
    assert not s.is_valid("0,0,0,0,0,0,0,0")
    assert s.is_valid("0,0,0,0")


def test_cheap_flag_does_not_change_loop_results():
    from aiscience.discovery.loop import DiscoveryLoop as _DL

    class _Threaded(PeptideSimulator):
        cheap = False
    runs = []
    for sim in (PeptideSimulator(), _Threaded()):
        d = _DL(sim, replicates=2).run(list(_PEPTIDE_LIBRARY), objective="helix", rounds=3,
                                       seed0=0, early_stop=False)
        runs.append((d.best, d.leaderboard, d.evaluations))
    assert runs[0] == runs[1]


# ---- Canonical spelling (the loop-side merge lands separately) ----
def test_canonical_forms_and_noise_keyed_on_them():
    p, b = PeptideSimulator(), BenchmarkSimulator()
    assert p.canonical(" klaklakkla ") == "KLAKLAKKLA"
    assert b.canonical(" 1 ; 2 ,3,4") == "1,2,3,4"
    assert all(p.canonical(c) == c for c in _PEPTIDE_LIBRARY)       # shipped pools unchanged
    assert all(b.canonical(c) == c for c in _benchmark_library(4))
    for seed in range(3):
        v = p.evaluate("KLAKLAKKLA", seed=seed)
        assert p.evaluate("klaklakkla", seed=seed) == v
        assert p.evaluate(" KLAKLAKKLA", seed=seed) == v
        w = b.evaluate("1,2,3,4", seed=seed)
        assert b.evaluate("1; 2 ,3,4", seed=seed) == w


# ---- A non-chemistry AISCI_SIM has no built-in candidate pool ----
def test_build_domains_rejects_a_non_chemistry_oracle():
    from aiscience.config import Settings
    s = Settings()
    s.sim = "lwe"
    with pytest.raises(ValueError, match="AISCI_SIM=lwe"):
        build_domains(s)
    s.sim = "stub"
    assert "chemistry" in build_domains(s)


def test_loop_merges_peptide_spelling_variants():
    # One peptide spelled three ways was three pool entries that tied at the top, flipped
    # the gate to fail and could make ' VLVLVLVLVL' (leading space) the reported winner
    sim = PeptideSimulator()
    clean = DiscoveryLoop(sim).run(list(_PEPTIDE_LIBRARY), objective="hydrophobicity", rounds=3)
    d = DiscoveryLoop(sim).run(list(_PEPTIDE_LIBRARY) + ["vlvlvlvlvl", " VLVLVLVLVL"],
                               objective="hydrophobicity", rounds=3)
    assert d.best == clean.best == "VLVLVLVLVL"
    assert d.pool_size == 16
    assert d.stat_gate == clean.stat_gate
    assert any("2 candidate(s) were spelling variants" in c for c in d.caveats)
    assert not any("spelling variants" in c for c in clean.caveats)


def test_canonical_spellings_and_shipped_libraries():
    assert BenchmarkSimulator().canonical(" 1 ; 2 ,3,4") == "1,2,3,4"
    assert [PeptideSimulator().canonical(c) for c in _PEPTIDE_LIBRARY] == list(_PEPTIDE_LIBRARY)
    b = BenchmarkSimulator()
    lib = _benchmark_library()
    assert [b.canonical(c) for c in lib] == list(lib)
