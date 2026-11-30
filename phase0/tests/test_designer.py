"""Hypothesis -> ExperimentDesign -> parallel oracle test -> p-value (the bridge
that was missing: nothing ever turned a Hypothesis into an Experiment)."""
import numpy as np

from aiscience.discovery.designer import ComparisonExecutor, ExperimentDesigner, parse_claim
from aiscience.discovery.claims import DomainHypothesisGenerator
from aiscience.discovery.simulator import StubSimulator
from aiscience.platform.domains import Domain
from aiscience.types import Hypothesis


def _domains(noise=0.0, landscape="structured"):
    sim = StubSimulator(noise=noise, landscape=landscape)
    return {"chemistry": Domain("chemistry", sim, ["CCO", "c1ccccc1", "CC(=O)O", "Cc1ccccc1", "CCN", "CCC"],
                                list(sim.objectives()), "stub")}


def test_parse_claim_from_text_superiority():
    c = parse_claim("CCO > c1ccccc1 on quality in chemistry")
    assert c == {"kind": "superiority", "domain": "chemistry", "objective": "quality",
                 "arms": ["CCO"], "controls": ["c1ccccc1"]}
    assert parse_claim("vague prose about catalysts") is None


def test_designer_accepts_structured_and_rejects_untestable():
    des = ExperimentDesigner(_domains())
    ok = des.design(Hypothesis(statement="CCO > c1ccccc1 on quality in chemistry", rationale=""))
    assert ok is not None and ok.domain == "chemistry" and ok.objective == "quality"
    assert ok.arms == ["CCO"] and ok.controls == ["c1ccccc1"] and ok.replicates >= 3
    assert ok.design_hash.startswith("preg:")
    # unknown domain / objective / invalid candidate -> None, never a silent default
    assert des.design(Hypothesis(statement="CCO > CC on quality in physics", rationale="")) is None
    assert des.design(Hypothesis(statement="CCO > CC on tastiness in chemistry", rationale="")) is None
    assert des.design(Hypothesis(statement="x", rationale="", claim={
        "kind": "superiority", "domain": "chemistry", "objective": "quality",
        "arms": ["   "], "controls": ["CCO"]})) is None   # stub: blank = invalid
    assert des.design(Hypothesis(statement="free text hypothesis", rationale="")) is None


def test_executor_detects_true_superiority_and_not_false():
    doms = _domains(noise=0.02)
    sim = doms["chemistry"].simulator
    cands = doms["chemistry"].candidates
    ranked = sorted(cands, key=lambda c: sim.true_value(c, "quality"), reverse=True)
    des, ex = ExperimentDesigner(doms, replicates=6), ComparisonExecutor(doms)
    good = des.design(Hypothesis(statement=f"{ranked[0]} > {ranked[-1]} on quality in chemistry", rationale=""))
    bad = des.design(Hypothesis(statement=f"{ranked[-1]} > {ranked[0]} on quality in chemistry", rationale=""))
    rg, rb = ex.run(good, seed0=0), ex.run(bad, seed0=0)
    assert rg.p < 0.01 and rg.effect > 0
    assert rb.p > 0.5 and rb.effect < 0
    assert rg.n == 12 and rg.design_hash == good.design_hash
    # content-addressed: re-running the same design with the same seeds is all cache hits
    again = ex.run(good, seed0=0)
    assert again.cached == 12 and again.p == rg.p


def test_executor_held_out_seeds_differ_from_screening_seeds():
    doms = _domains(noise=0.05)
    des, ex = ExperimentDesigner(doms, replicates=4), ComparisonExecutor(doms)
    d = des.design(Hypothesis(statement="CCO > c1ccccc1 on quality in chemistry", rationale=""))
    a, b = ex.run(d, seed0=0), ex.run(d, seed0=10_000)
    assert a.seeds.isdisjoint(b.seeds) and b.cached == 0


def test_domain_generator_proposes_valid_distinct_claims_and_uses_lessons():
    doms = _domains()
    gen = DomainHypothesisGenerator(doms["chemistry"])
    hyps = gen.generate(k=6, round=0)
    assert 1 <= len(hyps) <= 6
    des = ExperimentDesigner(doms)
    assert all(des.design(h) is not None for h in hyps)
    assert len({h.statement for h in hyps}) == len(hyps)
    assert all(h.kind == "association" and h.claim["kind"] == "superiority" for h in hyps)
    # round 1 builds on supported winners (evolution) and avoids refuted pairs
    sup = [hyps[0].statement]
    nxt = gen.generate(k=6, round=1, supported=sup, refuted=[h.statement for h in hyps[1:]])
    assert nxt and all(h.statement not in {x.statement for x in hyps} for h in nxt)
    assert any(h.op == "evolve" for h in nxt)


# ---- Welch-t tail, finite-only samples -------------------------------------------------

def _null_rates(reps, trials=20_000, seed=0):
    import random
    from aiscience.discovery.designer import _welch_one_sided
    rng = random.Random(seed)
    lt01 = lt05 = 0
    for _ in range(trials):
        t = [rng.gauss(0.0, 1.0) for _ in range(reps)]
        u = [rng.gauss(0.0, 1.0) for _ in range(reps)]
        p, _ = _welch_one_sided(t, u)
        lt01 += p < 0.01
        lt05 += p < 0.05
    return lt01 / trials, lt05 / trials


def test_welch_p_value_is_calibrated_under_the_null_at_few_replicates():
    # normal tail (before): reps=2 -> 0.071 / 0.119, reps=4 -> 0.029 / 0.076
    for reps in (2, 4):
        r01, r05 = _null_rates(reps)
        assert r01 <= 0.013 and r05 <= 0.056, (reps, r01, r05)


def test_welch_one_sided_non_finite_input_is_no_evidence():
    from aiscience.discovery.designer import _welch_one_sided
    assert _welch_one_sided([float("nan"), 1.0], [0.0, 1.0]) == (1.0, 0.0)
    assert _welch_one_sided([float("inf"), 1.0], [0.0, 1.0]) == (1.0, 0.0)
    assert _welch_one_sided([1.0], [0.0, 1.0]) == (1.0, 0.0)
    p, eff = _welch_one_sided([1.0, 1.0, 1.0], [0.0, 0.0, 0.0])     # zero variance: SE floor
    assert 1e-12 <= p < 1e-3 and eff == 1.0


def test_welch_one_sided_huge_finite_samples_are_no_evidence_not_a_crash():
    from aiscience.discovery.designer import _welch_one_sided
    assert _welch_one_sided([1e308, -1e308], [0, 1]) == (1.0, 0.0)     # before: OverflowError
    assert _welch_one_sided([0, 1], [1e308, -1e308]) == (1.0, 0.0)
    assert _welch_one_sided([1e308, 1e308], [0, 1]) == (1.0, 0.0)      # mean overflows to inf
    assert _welch_one_sided([1e200, -1e200], [0, 1]) == (1.0, 0.0)     # variance overflows to inf


class _NaNFor(StubSimulator):
    def __init__(self, bad, **kw):
        super().__init__(**kw)
        self.bad = bad

    def evaluate(self, candidate, *, objective="quality", seed=0, fidelity=None):
        if candidate == self.bad:
            return float("nan")
        return super().evaluate(candidate, objective=objective, seed=seed, fidelity=fidelity)


class _Raises(StubSimulator):
    def evaluate(self, candidate, *, objective="quality", seed=0, fidelity=None):
        if candidate == "c1ccccc1":
            raise RuntimeError("oracle down")
        return super().evaluate(candidate, objective=objective, seed=seed, fidelity=fidelity)


def _one_domain(sim):
    return {"chemistry": Domain("chemistry", sim, ["CCO", "c1ccccc1"], list(sim.objectives()), "stub")}


def test_executor_drops_non_finite_outputs_and_reports_not_assessable():
    import math
    doms = _one_domain(_NaNFor("c1ccccc1", noise=0.05))
    d = ExperimentDesigner(doms, replicates=4).design(
        Hypothesis(statement="CCO > c1ccccc1 on quality in chemistry", rationale=""))
    r = ComparisonExecutor(doms).run(d, seed0=0)
    assert math.isfinite(r.p) and r.p == 1.0            # before: p was NaN
    assert r.failed == 4 and r.n == 4                   # before: failed 0, n 8
    assert r.arm_n == {"CCO": 4, "c1ccccc1": 0}
    assert r.assessable is False
    assert r.errors == ["non-finite output"]


def test_executor_collects_distinct_scheduler_errors():
    doms = _one_domain(_Raises(noise=0.05))
    d = ExperimentDesigner(doms, replicates=3).design(
        Hypothesis(statement="CCO > c1ccccc1 on quality in chemistry", rationale=""))
    r = ComparisonExecutor(doms).run(d, seed0=0)
    assert r.failed == 3 and r.assessable is False and r.p == 1.0
    assert r.errors == ["RuntimeError: oracle down"]


def test_executor_result_is_assessable_with_enough_finite_samples():
    doms = _domains(noise=0.05)
    d = ExperimentDesigner(doms, replicates=2).design(
        Hypothesis(statement="CCO > c1ccccc1 on quality in chemistry", rationale=""))
    r = ComparisonExecutor(doms).run(d, seed0=0)
    assert r.assessable and r.arm_n == {"CCO": 2, "c1ccccc1": 2} and r.errors == []
    assert "Welch-t" in d.plan()["test"]


# ---- Per-hypothesis seed blocks, domain-keyed results ------------------------------------

def _claim_hyp(arms, controls, domain="chemistry", reps=None, hid=""):
    claim = {"kind": "superiority", "domain": domain, "objective": "quality",
             "arms": arms, "controls": controls}
    if reps is not None:
        claim["replicates"] = reps
    return Hypothesis(statement="x", rationale="", claim=claim, id=hid)


def test_large_designs_get_disjoint_seed_ranges_from_seed0():
    doms = _domains(noise=0.05)
    des, ex = ExperimentDesigner(doms), ComparisonExecutor(doms)
    a = des.design(_claim_hyp(["CCO"], ["c1ccccc1"], reps=600))
    b = des.design(_claim_hyp(["CC(=O)O"], ["Cc1ccccc1"], reps=600))
    ra, rb = ex.run_many([a, b], seed0=0)
    assert len(ra.seeds) == len(rb.seeds) == 1200
    assert ra.seeds.isdisjoint(rb.seeds)            # before: stride 1000 < 1200 -> 200 shared


def test_seed_base_is_per_hypothesis_and_phase_disjoint():
    from aiscience.discovery.designer import seed_base
    doms = _domains()
    des = ExperimentDesigner(doms)
    d1 = des.design(_claim_hyp(["CCO"], ["c1ccccc1"], hid="h1"))
    d1b = des.design(_claim_hyp(["CCO"], ["c1ccccc1"], hid="h1"))
    d2 = des.design(_claim_hyp(["CCO"], ["c1ccccc1"], hid="h2"))
    anon = des.design(_claim_hyp(["CCO"], ["c1ccccc1"]))
    anon2 = des.design(_claim_hyp(["CCO"], ["Cc1ccccc1"]))
    assert seed_base(d1, "screen") == seed_base(d1b, "screen")         # deterministic
    assert seed_base(d1, "screen") != seed_base(d2, "screen")          # per hypothesis
    assert seed_base(anon, "screen") != seed_base(anon2, "screen")     # content when no id
    block = 1 << 22
    screens = [seed_base(d, "screen") for d in (d1, d2, anon, anon2)]
    holds = [seed_base(d, "holdout") for d in (d1, d2, anon, anon2)]
    assert max(screens) + block <= min(holds)                         # phases never meet
    assert all(s % block == 0 for s in screens + holds)
    import pytest
    with pytest.raises(ValueError):
        seed_base(d1, "replication")


def test_run_many_uses_seed_bases_and_validates_their_length():
    import pytest
    from aiscience.discovery.designer import seed_base
    doms = _domains(noise=0.05)
    des, ex = ExperimentDesigner(doms, replicates=3), ComparisonExecutor(doms)
    d = des.design(_claim_hyp(["CCO"], ["c1ccccc1"], hid="h1"))
    base = seed_base(d, "holdout")
    (r,) = ex.run_many([d], seed_bases=[base])
    assert r.seeds == set(range(base + 1, base + 7))
    with pytest.raises(ValueError):
        ex.run_many([d, d], seed_bases=[base])


def test_two_domains_with_same_named_simulators_do_not_share_results():
    def dom(name, landscape):
        sim = StubSimulator(noise=0.05, landscape=landscape)
        return Domain(name, sim, ["C0", "C1"], list(sim.objectives()), "stub")
    doms = {"a": dom("a", "structured"), "b": dom("b", "random")}
    des = ExperimentDesigner(doms, replicates=3)
    da = des.design(_claim_hyp(["C0"], ["C1"], domain="a"))
    db = des.design(_claim_hyp(["C0"], ["C1"], domain="b"))
    both = ComparisonExecutor(doms).run_many([da, db], seed_bases=[0, 0])
    alone_a = ComparisonExecutor(doms).run_many([da], seed_bases=[0])[0]
    alone_b = ComparisonExecutor(doms).run_many([db], seed_bases=[0])[0]
    assert both[0].means == alone_a.means and both[1].means == alone_b.means
    assert both[0].means != both[1].means


def test_scheduler_runs_serially_for_a_cheap_simulator():
    class Slow(StubSimulator):
        cheap = False
    ex = ComparisonExecutor({**_domains(), "slow": Domain("slow", Slow(), ["A", "B"], ["quality"], "")})
    assert ex._scheduler("chemistry").parallel is False
    assert ex._scheduler("slow").parallel is True


# ---- Oracle identity, seeds and hypothesis in the pre-registration; claim validation ----

def test_design_hash_binds_the_simulator_configuration():
    claim = "CCO > c1ccccc1 on quality in chemistry"
    h = lambda doms: ExperimentDesigner(doms).design(Hypothesis(statement=claim, rationale="")).design_hash
    quiet = h(_domains(noise=0.0))
    loud = h(_domains(noise=0.5, landscape="multimodal"))
    assert quiet != loud                                  # before: identical hashes
    assert quiet == h(_domains(noise=0.0))                # stable across fresh instances


def test_design_hash_binds_the_hypothesis_id():
    des = ExperimentDesigner(_domains())
    a = des.design(_claim_hyp(["CCO"], ["c1ccccc1"], hid="h1"))
    b = des.design(_claim_hyp(["CCO"], ["c1ccccc1"], hid="h2"))
    assert a.design_hash != b.design_hash and a.plan()["hypothesis_id"] == "h1"


def test_sim_fingerprint_prefers_config_and_skips_mutable_state():
    from aiscience.discovery.designer import _sim_fingerprint

    class Configured(StubSimulator):
        def config(self):
            return {"model": "m1"}
    assert _sim_fingerprint(Configured()) == {"model": "m1"}
    fp = _sim_fingerprint(StubSimulator(noise=0.1))
    assert fp["class"] == "StubSimulator" and fp["_sigma"] == 0.1 and fp["_objectives"] == ["quality"]
    sim = StubSimulator()
    sim.cache = {"x": 1}                                 # dicts (caches) are not identity
    sim.scorer = len                                     # callables are named, not dumped
    fp = _sim_fingerprint(sim)
    assert "cache" not in fp and fp["scorer"] == "len"
    assert list(fp) == sorted(fp)


def test_plan_seed_bases_are_what_run_many_uses():
    from aiscience.discovery.designer import seed_base
    doms = _domains(noise=0.05)
    d = ExperimentDesigner(doms, replicates=2).design(_claim_hyp(["CCO"], ["c1ccccc1"], hid="h9"))
    sb = d.plan()["seed_bases"]
    assert sb == {"screen": seed_base(d, "screen"), "holdout": seed_base(d, "holdout")}
    (r,) = ComparisonExecutor(doms).run_many([d], seed_bases=[sb["holdout"]])
    assert min(r.seeds) == sb["holdout"] + 1


def test_designer_rejects_malformed_claims():
    des = ExperimentDesigner(_domains())
    assert des.design(_claim_hyp("CCO", ["c1ccccc1"])) is None          # before: arms ['C','C','O']
    assert des.design(_claim_hyp([123], ["c1ccccc1"])) is None
    assert des.design(_claim_hyp(["CCO"], [""])) is None
    assert des.design(_claim_hyp(["CCO"], ["c1ccccc1"], reps="lots")) is None   # before: ValueError
    assert des.design(_claim_hyp(["CCO"], ["c1ccccc1"], reps=10 ** 7)) is None  # before: uncapped
    assert des.design(_claim_hyp(["CCO"], ["c1ccccc1"], reps=1)) is None
    assert des.design(_claim_hyp(["CCO"], ["c1ccccc1"], reps=2.5)) is None
    assert des.design(_claim_hyp(["CCO"], ["c1ccccc1"], reps=True)) is None
    assert des.design(_claim_hyp(["CCO"], ["c1ccccc1"], reps=8.0)).replicates == 8
    assert des.design(_claim_hyp(["CCO"], ["c1ccccc1"], reps=4096)).replicates == 4096
    assert des.design(_claim_hyp(["CCO"], ["c1ccccc1"], reps=np.bool_(True))) is None
    assert des.design(_claim_hyp(["CCO"], ["c1ccccc1"], reps=np.float64(2.5))) is None
    assert des.design(_claim_hyp(["CCO"], ["c1ccccc1"], reps=np.int64(1))) is None

    class Boom(StubSimulator):
        def is_valid(self, candidate):
            raise RuntimeError("parser crashed")
    boom = ExperimentDesigner({"chemistry": Domain("chemistry", Boom(), [], ["quality"], "")})
    assert boom.design(_claim_hyp(["CCO"], ["c1ccccc1"])) is None


def test_designer_accepts_numpy_integer_replicates():
    des = ExperimentDesigner(_domains())
    d = des.design(_claim_hyp(["CCO"], ["c1ccccc1"], reps=np.int64(3)))     # before: None
    assert d is not None and d.replicates == 3 and type(d.replicates) is int
    assert des.design(_claim_hyp(["CCO"], ["c1ccccc1"], reps=np.int32(5))).replicates == 5
    assert des.design(_claim_hyp(["CCO"], ["c1ccccc1"], reps=np.float64(6.0))).replicates == 6


def test_designer_deduplicates_arms_in_order():
    d = ExperimentDesigner(_domains()).design(_claim_hyp(["CCO", "CC(=O)O", "CCO"], ["c1ccccc1", "c1ccccc1"]))
    assert d.arms == ["CCO", "CC(=O)O"] and d.controls == ["c1ccccc1"]


def test_registry_key_different_from_domain_name_designs_and_runs():
    sim = StubSimulator(noise=0.05)
    doms = {"chem": Domain("chemistry", sim, ["CCO", "c1ccccc1"], ["quality"], "")}
    d = ExperimentDesigner(doms, replicates=3).design(_claim_hyp(["CCO"], ["c1ccccc1"], domain="chem"))
    assert d is not None and d.domain == "chem"
    r = ComparisonExecutor(doms).run(d)                   # before: KeyError 'chemistry'
    assert r.n == 6 and r.assessable


# ---- Results are mapped back by position, not by re-hashing ------------------------------

def test_run_many_reports_an_unkeyable_design_as_failed_not_typeerror():
    from aiscience.discovery.designer import ExperimentDesign

    class Opaque:                        # hashable, but the scheduler cannot canonicalise it
        pass

    doms = _domains(noise=0.05)
    ok = ExperimentDesigner(doms, replicates=3).design(_claim_hyp(["CCO"], ["c1ccccc1"], hid="ok"))
    odd = ExperimentDesign("odd", "chemistry", "quality", ["CCO"], [Opaque()], 3)
    r_ok, r_odd = ComparisonExecutor(doms).run_many([ok, odd], seed_bases=[0, 10_000])
    # before: run_many re-hashed res.experiment.idempotency_key and raised TypeError
    assert r_ok.assessable and r_ok.failed == 0
    assert r_odd.failed == 3 and r_odd.arm_n["CCO"] == 3 and r_odd.assessable is False
    assert r_odd.p == 1.0 and r_odd.errors and r_odd.errors[0].startswith("unkeyable: TypeError")

