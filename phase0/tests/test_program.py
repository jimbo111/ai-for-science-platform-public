"""ResearchProgram: the centralized orchestrator that closes the loop
replicate waiting claims -> generate -> dedup -> safety -> critic -> rank -> design -> execute ->
analyze -> BH -> held-out falsification -> BH -> promote -> write-back; meta-review after the loop."""
from types import SimpleNamespace

import pytest

from aiscience.discovery.claims import DomainHypothesisGenerator
from aiscience.discovery.designer import parse_claim
from aiscience.discovery.simulator import StubSimulator
from aiscience.platform.domains import Domain
from aiscience.platform.program import Budget, ResearchProgram
from aiscience.types import Hypothesis


def _domain(noise=0.05, n=8, landscape="structured"):
    sim = StubSimulator(noise=noise, landscape=landscape)
    cands = [f"C{i}" for i in range(n)]
    return Domain("chemistry", sim, cands, list(sim.objectives()), "stub")


def _spy_execute(prog):
    """Record (phase, TestResult) for every design the program executes."""
    seen = []
    orig = prog._execute

    def spy(designs, phase, *a, **kw):
        out = orig(designs, phase, *a, **kw)
        seen.extend((phase, r) for r in out)
        return out
    prog._execute = spy
    return seen


def _pairwise_disjoint(sets) -> bool:
    union = set()
    for s in sets:
        if union & s:
            return False
        union |= s
    return True


def _truth(dom, h):
    c = parse_claim(h.statement)
    sim = dom.simulator
    return sim.true_value(c["arms"][0], c["objective"]) > sim.true_value(c["controls"][0], c["objective"])


def test_program_promotes_only_true_claims_and_reports_fdr(tmp_path):
    dom = _domain()
    prog = ResearchProgram({"chemistry": dom}, generators=[DomainHypothesisGenerator(dom)],
                           q=0.1, replicates=4, k_per_round=8, budget=Budget(evaluations=2000),
                           data_dir=tmp_path)
    res = prog.run("find the best stub candidate on quality", rounds=4)
    assert res.rounds_run == 4 and res.tested >= 16
    assert res.promoted, "a structured landscape with noise 0.05 must yield at least one promoted claim"
    false_promotions = [e for e in res.promoted if not _truth(dom, e)]
    assert len(false_promotions) / max(1, len(res.promoted)) <= 0.1
    assert all(e.holdout_p is not None and e.holdout_p <= 0.05 for e in res.promoted)
    assert res.stopped_reason == "rounds" and res.gate == "pending-human-review"
    assert "supported" in res.lessons
    assert (tmp_path / "ledger.json").exists()


def test_program_stops_on_budget_and_counts_evaluations():
    dom = _domain()
    prog = ResearchProgram({"chemistry": dom}, generators=[DomainHypothesisGenerator(dom)],
                           replicates=4, k_per_round=8, budget=Budget(evaluations=40))
    res = prog.run("goal", rounds=10)
    assert res.stopped_reason == "budget" and res.rounds_run < 10
    assert res.evaluations <= 40               # a hard bound: a batch takes only designs that fit


def test_program_evolves_from_supported_and_never_retests_a_design():
    dom = _domain(noise=0.02)
    prog = ResearchProgram({"chemistry": dom}, generators=[DomainHypothesisGenerator(dom)],
                           replicates=4, k_per_round=6, budget=Budget(evaluations=5000))
    res = prog.run("goal", rounds=3)
    ops = {e.op for e in prog.ledger.entries.values()}
    assert "evolve" in ops
    hashes = [e.design_hash for e in prog.ledger.entries.values() if e.p is not None]
    assert len(hashes) == len(set(hashes))
    assert prog.ledger.summary()["duplicate"] == 0


def test_program_marks_free_text_hypotheses_untestable_without_crashing():
    dom = _domain()

    class Prose:
        name = "prose"
        def generate(self, *, k, round, supported, refuted, seen):
            return [Hypothesis(statement=f"Catalyst design will improve yield (round {round})",
                               rationale="lit", supporting=["2401.00001"])]
    prog = ResearchProgram({"chemistry": dom}, generators=[Prose(), DomainHypothesisGenerator(dom)],
                           replicates=3, k_per_round=4, budget=Budget(evaluations=500))
    res = prog.run("goal", rounds=2)
    s = prog.ledger.summary()
    assert s["untestable"] == 2 and res.tested >= 4


def test_program_terminates_when_nothing_new_is_testable():
    # two directed pairs, both proposed in round 0 (the explore sweep); refinements of near
    # misses may follow, then nothing is left to screen
    dom = _domain(n=2)
    prog =ResearchProgram({"chemistry": dom}, generators=[DomainHypothesisGenerator(dom)],
                           replicates=3, k_per_round=8, budget=Budget(evaluations=500))
    res = prog.run("goal", rounds=5)
    assert res.stopped_reason == "no_new_testable" and res.rounds_run <= 3


def test_adaptive_refinement_retests_near_misses_with_more_replicates():
    """High noise + few replicates leaves true claims 'unsupported' with smallish p.
    The analyzer re-proposes those (op='refine') with doubled replicates in the next
    round. The refined test is a NEW pre-registered design whose p joins the same BH stream
    next to its parent's (both stay in the family); the parent is then superseded, so only
    the refined child is replicated on held-out seeds and can be promoted."""
    dom = _domain(noise=0.35, n=10)
    base = ResearchProgram({"chemistry": dom}, generators=[DomainHypothesisGenerator(dom)],
                           replicates=3, k_per_round=8, budget=Budget(evaluations=10 ** 6), refine=False)
    adap = ResearchProgram({"chemistry": dom}, generators=[DomainHypothesisGenerator(dom)],
                           replicates=3, k_per_round=8, budget=Budget(evaluations=10 ** 6), refine=True,
                           refine_p=0.3)
    rb, ra = base.run("g", rounds=6), adap.run("g", rounds=6)
    refined = [e for e in adap.ledger.entries.values() if e.op == "refine"]
    assert refined and all(e.parent in adap.ledger.entries for e in refined)
    # a refined design uses more replicates than its parent and is a distinct pre-registration
    for e in refined:
        if e.p is not None:
            par = adap.ledger.get(e.parent)
            assert e.n > par.n and e.design_hash != par.design_hash
    # it finds at least as many true claims, and never a false one
    tb = sum(_truth(dom, e) for e in rb.promoted)
    ta = sum(_truth(dom, e) for e in ra.promoted)
    assert ta >= tb
    assert all(_truth(dom, e) for e in ra.promoted)


def test_resumed_ledger_with_supported_entry_lacking_design_does_not_crash(tmp_path):
    """A resumed ledger can hold a 'supported' entry this process never designed
    (BH re-flips an old 'unsupported' one). _falsify must not zip misaligned lists or crash on None."""
    from aiscience.reasoning.ledger import HypothesisLedger
    dom = _domain(noise=0.05, n=6)
    led = HypothesisLedger()
    cands = dom.candidates
    sim = dom.simulator
    best = max(cands, key=lambda c: sim.true_value(c, "quality"))
    worst = min(cands, key=lambda c: sim.true_value(c, "quality"))
    old = led.add(f"{best} > {worst} on quality in chemistry", claim={
        "kind": "superiority", "domain": "chemistry", "objective": "quality", "arms": [best], "controls": [worst]},
        round=0)
    led.record_test(old.id, p=0.2, effect=0.1, n=6, design_hash="preg:old")     # unsupported so far
    led.apply_fdr(0.1)
    assert led.get(old.id).status == "unsupported"
    led.save(tmp_path / "ledger.json")
    prog = ResearchProgram({"chemistry": dom}, generators=[DomainHypothesisGenerator(dom)],
                           replicates=4, k_per_round=4, budget=Budget(evaluations=5000), data_dir=tmp_path)
    res = prog.run("g", rounds=2)                      # must not raise
    e = prog.ledger.get(old.id)
    assert e.status in ("unsupported", "supported", "promoted", "refuted")
    if e.status in ("promoted", "refuted"):
        assert e.holdout_p is not None
    # round tags continue from the ledger's highest round (seeds come from per-hypothesis
    # blocks, never from the round number)
    assert min(x.round for x in prog.ledger.entries.values() if x.id != old.id) >= 1


def test_designed_but_unselected_hypotheses_are_never_stranded():
    dom = _domain(noise=0.05, n=10)
    prog = ResearchProgram({"chemistry": dom}, generators=[DomainHypothesisGenerator(dom)],
                           replicates=3, k_per_round=4, budget=Budget(evaluations=10 ** 6),
                           refine=True, refine_p=1.0)
    prog.run("g", rounds=6)
    designed = prog.ledger.by_status("designed")
    # whatever is still 'designed' is exactly the in-process pending queue (carried to the next round),
    # never silently dropped; and the reserved oldest-first slots keep round-0 designs from waiting
    # through all six rounds
    assert {e.id for e in designed} == set(prog._pending)
    assert not designed or min(e.round for e in designed) > 0
    tested_ids = {e.id for e in prog.ledger.entries.values() if e.p is not None}
    assert len(tested_ids) >= 6 * 4 - 4


def test_screening_and_holdout_seeds_are_disjoint_and_one_scheduler_batch(monkeypatch):
    dom = _domain(noise=0.05, n=8)
    prog = ResearchProgram({"chemistry": dom}, generators=[DomainHypothesisGenerator(dom)],
                           replicates=3, k_per_round=8, budget=Budget(evaluations=10 ** 6))
    calls = []
    orig = prog.executor._scheduler("chemistry").run
    def spy(exps):
        calls.append(len(exps))
        return orig(exps)
    monkeypatch.setattr(prog.executor._scheduler("chemistry"), "run", spy)
    phases = _spy_execute(prog)
    prog.run("g", rounds=2)
    # one scheduler batch per (round) screening and per falsification, not one per design
    assert len(calls) <= 2 * 2 and all(n >= 3 * 2 for n in calls)
    screen = set().union(*(r.seeds for ph, r in phases if ph == "screen"))
    holdout = set().union(*(r.seeds for ph, r in phases if ph == "holdout"))
    assert screen and holdout and not (screen & holdout)


# ---------------------------------------------------------------------------------------------
# Seeds come from each hypothesis's own blocks, never from batch position
# ---------------------------------------------------------------------------------------------
def test_seed_sets_of_all_designs_are_disjoint_at_large_k():
    dom = _domain(noise=0.1, n=12)
    prog = ResearchProgram({"chemistry": dom}, generators=[DomainHypothesisGenerator(dom)],
                           replicates=3, k_per_round=16, budget=Budget(evaluations=10 ** 6), refine=True,
                           refine_p=1.0)
    phases = _spy_execute(prog)
    prog.run("g", rounds=3)
    assert len(phases) > 16
    assert _pairwise_disjoint([r.seeds for _, r in phases])
    assert all(r.cached == 0 for _, r in phases)


def test_heldout_seed_sets_are_disjoint_when_the_ledger_stops_growing():
    dom = _domain(noise=0.02, n=8)
    sim = dom.simulator
    best = max(dom.candidates, key=lambda c: sim.true_value(c, "quality"))
    others = sorted((c for c in dom.candidates if c != best), key=lambda c: sim.true_value(c, "quality"))[:4]

    class Four:
        name = "four"
        def generate(self, *, k, round, supported, refuted, seen):
            if round:
                return []
            return [Hypothesis(statement=f"{best} > {o} on quality in chemistry", rationale="",
                               claim={"kind": "superiority", "domain": "chemistry", "objective": "quality",
                                      "arms": [best], "controls": [o]}) for o in others]
    prog = ResearchProgram({"chemistry": dom}, generators=[Four()], replicates=3, k_per_round=1,
                           budget=Budget(evaluations=10 ** 6), refine=False)
    phases = _spy_execute(prog)
    prog.run("g", rounds=5)
    held = [r.seeds for ph, r in phases if ph == "holdout"]
    assert len(held) >= 2
    assert _pairwise_disjoint(held)
    assert all(r.cached == 0 for _, r in phases)


# ---------------------------------------------------------------------------------------------
# An oracle outage is not a test outcome
# ---------------------------------------------------------------------------------------------
class _FlakySim(StubSimulator):
    """StubSimulator whose evaluate raises while state['broken'] is on (or for candidates in
    state['bad']). The switch lives in a dict, so it is not part of the design fingerprint."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.state = {"broken": False, "bad": ()}

    def evaluate(self, candidate, objective="quality", seed=0):
        if self.state["broken"] or candidate in self.state["bad"]:
            raise RuntimeError("oracle down")
        return super().evaluate(candidate, objective=objective, seed=seed)


def _flaky_domain(noise=0.05, n=8):
    sim = _FlakySim(noise=noise, landscape="structured")
    return Domain("chemistry", sim, [f"C{i}" for i in range(n)], list(sim.objectives()), "stub")


class _RecordingKG:
    def __init__(self):
        self.rows = []

    def add_claim(self, **kw):
        self.rows.append(kw)


def test_dead_oracle_tests_nothing_and_stops_with_oracle_failed(tmp_path):
    dom = _flaky_domain()
    dom.simulator.state["broken"] = True
    prog = ResearchProgram({"chemistry": dom}, generators=[DomainHypothesisGenerator(dom)],
                           replicates=3, k_per_round=8, budget=Budget(evaluations=10 ** 6), data_dir=tmp_path)
    res = prog.run("g", rounds=3)
    s = prog.ledger.summary()
    assert s["tested"] == 0 and s["unsupported"] == 0 and res.tested == 0
    assert res.stopped_reason == "oracle_failed" and res.rounds_run == 1
    assert res.failed_evaluations == 8 * 2 * 3 and res.evaluations == res.failed_evaluations
    assert any("oracle evaluations failed" in c for c in res.caveats)
    designed = prog.ledger.by_status("designed")
    assert len(designed) == 8
    assert all(any("oracle failed 6/6 evaluations (RuntimeError: oracle down); not tested" in n
                   for n in e.notes) for e in designed)
    assert (tmp_path / "ledger.json").exists()
    # the same data_dir with a working oracle: the stranded designs are tested now
    dom2 = _flaky_domain()
    prog2 = ResearchProgram({"chemistry": dom2}, generators=[DomainHypothesisGenerator(dom2)],
                            replicates=3, k_per_round=8, budget=Budget(evaluations=10 ** 6), data_dir=tmp_path)
    prog2.run("g", rounds=1)
    assert all(prog2.ledger.get(e.id).p is not None for e in designed)


def test_oracle_failing_for_one_candidate_makes_its_claims_untestable_not_unsupported():
    dom = _flaky_domain(n=6)
    dom.simulator.state["bad"] = ("C0",)
    prog = ResearchProgram({"chemistry": dom}, generators=[DomainHypothesisGenerator(dom)],
                           replicates=3, k_per_round=8, budget=Budget(evaluations=10 ** 6), refine=False)
    res = prog.run("g", rounds=4)
    with_c0 = [e for e in prog.ledger.entries.values() if e.claim and "C0" in e.claim["arms"] + e.claim["controls"]]
    assert with_c0
    assert all(e.p is None and e.status in ("designed", "untestable") for e in with_c0)
    assert any(e.status == "untestable" and any("oracle failure: 3 of 6 evaluations failed" in n for n in e.notes)
               for e in with_c0)
    assert res.tested == sum(1 for e in prog.ledger.entries.values() if e.p is not None) > 0
    assert res.failed_evaluations > 0


def test_heldout_outage_neither_refutes_nor_promotes_nor_writes_back():
    dom = _flaky_domain(noise=0.02)
    kg = _RecordingKG()
    prog = ResearchProgram({"chemistry": dom}, generators=[DomainHypothesisGenerator(dom)],
                           replicates=4, k_per_round=8, budget=Budget(evaluations=10 ** 6), kg=kg)
    orig = prog._falsify

    def broken_falsify(spent):
        dom.simulator.state["broken"] = True
        try:
            return orig(spent)
        finally:
            dom.simulator.state["broken"] = False
    prog._falsify = broken_falsify
    res = prog.run("g", rounds=3)
    assert not prog.ledger.by_status("refuted") and not prog.ledger.by_status("promoted")
    assert kg.rows == [] and not res.promoted
    sup = prog.ledger.by_status("supported")
    assert sup and all(e.holdout_p is None for e in sup)
    assert all(any(n.startswith("held-out replication not run: oracle failed") for n in e.notes) for e in sup)
    assert any(("held-out replication could not run" in c or "held-out replications could not run" in c) for c in res.caveats)
    # once the oracle is back, the next falsification runs the pending replications
    prog._falsify = orig
    prog.run("g", rounds=1)
    assert all(prog.ledger.get(e.id).holdout_p is not None for e in sup)


def test_program_rejects_q_outside_unit_interval():
    import pytest
    dom = _domain()
    for q in (2.0, 1.5, -1, 0):
        with pytest.raises(ValueError):
            ResearchProgram({"chemistry": dom}, generators=[DomainHypothesisGenerator(dom)], q=q)


# ---------------------------------------------------------------------------------------------
# Free-text (parsable) claims are designed on resume and written back
# A parsable prose proposal is stored with its claim, so the ledger dedups it
# ---------------------------------------------------------------------------------------------
class _One:
    """Proposes one structured claim in round 0 (keeps a round going so _falsify runs)."""
    name = "one"

    def __init__(self, a, b):
        self.a, self.b = a, b

    def generate(self, *, k, round, supported, refuted, seen):
        if round > 1:
            return []
        claim = {"kind": "superiority", "domain": "chemistry", "objective": "quality",
                 "arms": [self.a], "controls": [self.b]}
        return [Hypothesis(statement=f"{self.a} > {self.b} on quality in chemistry", rationale="", claim=claim)]


def _ranked(dom):
    sim = dom.simulator
    return sorted(dom.candidates, key=lambda c: sim.true_value(c, "quality"), reverse=True)


def test_designed_free_text_entries_are_tested_after_resume(tmp_path):
    from aiscience.reasoning.ledger import HypothesisLedger
    dom = _domain(noise=0.05, n=8)
    led = HypothesisLedger()
    ids = []
    for i in range(1, 7):
        e = led.add(f"C{i} beats C0 on quality in chemistry", round=0)     # free text: claim None
        assert e.claim is None
        led.mark(e.id, "designed", "preg:old")
        ids.append(e.id)
    led.save(tmp_path / "ledger.json")
    prog = ResearchProgram({"chemistry": dom}, generators=[], replicates=3, k_per_round=2,
                           budget=Budget(evaluations=10 ** 6), data_dir=tmp_path)
    res = prog.run("g", rounds=3)
    assert not prog.ledger.by_status("designed")
    assert res.tested == 6 and all(prog.ledger.get(i).p is not None for i in ids)


def test_supported_free_text_entry_is_replicated_and_written_back_on_resume(tmp_path):
    from aiscience.platform.knowledge_graph import InMemoryKG
    from aiscience.reasoning.ledger import HypothesisLedger
    dom = _domain(noise=0.02, n=8)
    best, *_, worst = _ranked(dom)
    led = HypothesisLedger()
    e = led.add(f"{best} beats {worst} on quality in chemistry", round=0)
    assert e.claim is None
    led.record_test(e.id, p=1e-6, effect=0.5, n=8, design_hash="preg:old")
    led.apply_fdr(0.1)
    assert led.get(e.id).status == "supported"
    led.save(tmp_path / "ledger.json")
    kg = InMemoryKG()
    mid = _ranked(dom)
    prog = ResearchProgram({"chemistry": dom}, generators=[_One(mid[1], mid[-2])], replicates=4,
                           k_per_round=2, budget=Budget(evaluations=10 ** 6), data_dir=tmp_path, kg=kg)
    prog.run("g", rounds=1)
    got = prog.ledger.get(e.id)
    assert got.holdout_p is not None and got.status == "promoted"
    claims = [n for n in kg.nodes.values() if n.get("type") == "claim"]
    assert any(n.get("statement") == got.statement and n.get("status") == "promoted" for n in claims)


def test_designed_entry_of_an_unloaded_domain_gets_a_note_and_a_caveat(tmp_path):
    from aiscience.reasoning.ledger import HypothesisLedger
    dom = _domain(n=6)
    led = HypothesisLedger()
    e = led.add("C1 > C2 on yield in biology", claim={"kind": "superiority", "domain": "biology",
                                                       "objective": "yield", "arms": ["C1"], "controls": ["C2"]})
    led.mark(e.id, "designed", "preg:old")
    led.save(tmp_path / "ledger.json")
    prog = ResearchProgram({"chemistry": dom}, generators=[DomainHypothesisGenerator(dom)], replicates=3,
                           k_per_round=4, budget=Budget(evaluations=10 ** 6), data_dir=tmp_path)
    res = prog.run("g", rounds=2)
    got = prog.ledger.get(e.id)
    assert got.status == "designed"
    assert got.notes.count("no design in this process (domain biology not loaded)") == 1
    assert any("1 designed or supported hypothesis has no design" in c for c in res.caveats)


def test_prose_and_canonical_forms_of_one_claim_are_tested_once():
    dom = _domain(noise=0.05, n=4)

    class ProsePairs:
        name = "prose-pairs"
        def generate(self, *, k, round, supported, refuted, seen):
            return [Hypothesis(statement=f"{a} beats {b} on quality in chemistry", rationale="lit")
                    for a in dom.candidates for b in dom.candidates if a != b]
    gen = DomainHypothesisGenerator(dom)
    prog = ResearchProgram({"chemistry": dom}, generators=[ProsePairs(), gen], replicates=3, k_per_round=8,
                           budget=Budget(evaluations=10 ** 6), refine=False)
    prog.run("g", rounds=4)
    tested = [e for e in prog.ledger.entries.values() if e.p is not None]
    pairs = [(tuple(e.claim["arms"]), tuple(e.claim["controls"])) for e in tested]
    assert tested and len(pairs) == len(set(pairs))
    prose = [e for e in prog.ledger.entries.values() if "beats" in e.statement]
    assert prose and all(e.claim is not None for e in prose)


def test_free_text_without_a_loaded_domain_stays_untestable():
    dom = _domain(n=4)

    class Prose:
        name = "prose"
        def generate(self, *, k, round, supported, refuted, seen):
            return [Hypothesis(statement="C1 beats C2 on quality", rationale="lit"),
                    Hypothesis(statement="C1 beats C2 on quality in biology", rationale="lit")]
    prog = ResearchProgram({"chemistry": dom}, generators=[Prose(), DomainHypothesisGenerator(dom)],
                           replicates=3, k_per_round=4, budget=Budget(evaluations=10 ** 6))
    prog.run("g", rounds=1)
    prose = [e for e in prog.ledger.entries.values() if "beats" in e.statement]
    assert len(prose) == 2 and all(e.status == "untestable" and e.claim is None for e in prose)


# ---------------------------------------------------------------------------------------------
# The ledger is saved on every exit after the safety screen; proposer failures are
# isolated; inputs validated
# ---------------------------------------------------------------------------------------------
class _Log:
    def __init__(self):
        self.events = []

    def record(self, kind, payload):
        self.events.append((kind, payload))


def test_ledger_is_saved_on_a_no_new_testable_exit(tmp_path):
    dom = _domain()

    class ProseOnly:
        name = "prose"
        def generate(self, *, k, round, supported, refuted, seen):
            return [Hypothesis(statement="Catalyst design will improve yield", rationale="lit")]
    prog = ResearchProgram({"chemistry": dom}, generators=[ProseOnly()], data_dir=tmp_path)
    res = prog.run("g", rounds=2)
    assert res.stopped_reason == "no_new_testable"
    assert (tmp_path / "ledger.json").exists()
    from aiscience.reasoning.ledger import HypothesisLedger
    assert len(HypothesisLedger.load(tmp_path / "ledger.json").entries) == 1


def test_an_executor_exception_still_saves_what_was_tested(tmp_path):
    import pytest
    dom = _domain(noise=0.05, n=8)
    log = _Log()
    prog = ResearchProgram({"chemistry": dom}, generators=[DomainHypothesisGenerator(dom)], replicates=3,
                           k_per_round=4, budget=Budget(evaluations=10 ** 6), data_dir=tmp_path, log=log,
                           refine=False)
    orig, calls = prog._execute, []

    def boom(designs, phase):
        calls.append(phase)
        if phase == "holdout":          # the round's screening results are recorded, not yet saved
            raise RuntimeError("executor crashed")
        return orig(designs, phase)
    prog._execute = boom
    with pytest.raises(RuntimeError, match="executor crashed"):
        prog.run("g", rounds=5)
    from aiscience.reasoning.ledger import HypothesisLedger
    disk = HypothesisLedger.load(tmp_path / "ledger.json")
    assert disk.summary()["tested"] == prog.ledger.summary()["tested"] > 0
    ev = [p for k, p in log.events if k == "program"]
    assert ev and ev[-1]["stopped"] == "error" and "executor crashed" in ev[-1]["error"]


def test_a_failing_proposer_is_isolated_and_reported():
    dom = _domain()
    log = _Log()

    class Bad:
        name = "bad-llm"
        def generate(self, *, k, round, supported, refuted, seen):
            raise RuntimeError("LLM 500")
    prog = ResearchProgram({"chemistry": dom}, generators=[DomainHypothesisGenerator(dom), Bad()],
                           replicates=3, k_per_round=4, budget=Budget(evaluations=10 ** 6), log=log)
    res = prog.run("g", rounds=2)
    assert res.tested > 0 and res.rounds_run == 2
    assert any(c == "Proposer bad-llm failed in 2 rounds: RuntimeError: LLM 500" for c in res.caveats)
    errs = [p for k, p in log.events if k == "program_proposer_error"]
    assert len(errs) == 2 and errs[0]["proposer"] == "bad-llm"


def test_bad_inputs_fail_before_any_oracle_call():
    import pytest
    dom = _domain()
    calls = []
    orig = dom.simulator.evaluate
    dom.simulator.evaluate = lambda *a, **kw: calls.append(1) or orig(*a, **kw)

    class OldStyle:
        name = "old-style"
        def generate(self, k):
            return []
    prog = ResearchProgram({"chemistry": dom}, generators=[DomainHypothesisGenerator(dom), OldStyle()])
    with pytest.raises(ValueError, match="old-style"):
        prog.run("g", rounds=2)
    ok = ResearchProgram({"chemistry": dom}, generators=[DomainHypothesisGenerator(dom)])
    for bad in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="rounds"):
            ok.run("g", rounds=bad)
    with pytest.raises(ValueError, match="k_per_round"):
        ResearchProgram({"chemistry": dom}, generators=[], k_per_round=0)
    with pytest.raises(ValueError, match="domain"):
        ResearchProgram({}, generators=[])
    assert calls == []


def test_kwargs_proposer_is_accepted():
    dom = _domain()

    class Kw:
        name = "kw"
        def generate(self, **kw):
            return [Hypothesis(statement="C1 > C2 on quality in chemistry", rationale="")]
    prog = ResearchProgram({"chemistry": dom}, generators=[Kw()], replicates=3, k_per_round=2)
    assert prog.run("g", rounds=1).tested == 1


# ---------------------------------------------------------------------------------------------
# The FDR level is bound to the persisted ledger and recorded in the run log
# ---------------------------------------------------------------------------------------------
def test_q_is_bound_to_the_ledger_and_logged(tmp_path):
    import json

    import pytest
    dom = _domain()
    log = _Log()
    prog = ResearchProgram({"chemistry": dom}, generators=[DomainHypothesisGenerator(dom)], q=0.1,
                           replicates=3, k_per_round=4, budget=Budget(evaluations=1000), data_dir=tmp_path,
                           log=log)
    prog.run("g", rounds=1)
    path = tmp_path / "ledger.json"
    assert json.loads(path.read_text())["meta"]["fdr"] == {"q": 0.1, "holdout_alpha": 0.05}
    ev = [p for k, p in log.events if k == "program"][-1]
    assert ev["q"] == 0.1 and ev["holdout_alpha"] == 0.05 and ev["domains"] == ["chemistry"]
    assert ev["budget"]["evaluations"] == 1000
    before = path.read_bytes()
    for kw in ({"q": 0.5}, {"holdout_alpha": 0.01}):
        with pytest.raises(ValueError, match="cannot change mid-stream"):
            ResearchProgram({"chemistry": dom}, generators=[DomainHypothesisGenerator(dom)], data_dir=tmp_path, **kw)
    assert path.read_bytes() == before
    # the same levels resume
    again = ResearchProgram({"chemistry": dom}, generators=[DomainHypothesisGenerator(dom)], q=0.1,
                            replicates=3, k_per_round=4, data_dir=tmp_path)
    again.run("g", rounds=1)


def test_ledger_without_a_binding_adopts_the_runs_levels(tmp_path):
    import json
    dom = _domain()
    prog = ResearchProgram({"chemistry": dom}, generators=[DomainHypothesisGenerator(dom)], replicates=3,
                           k_per_round=4, data_dir=tmp_path)
    prog.run("g", rounds=1)
    path = tmp_path / "ledger.json"
    data = json.loads(path.read_text())
    del data["meta"]                                         # a file written before the binding existed
    path.write_text(json.dumps(data))
    prog2 = ResearchProgram({"chemistry": dom}, generators=[DomainHypothesisGenerator(dom)], q=0.2,
                            replicates=3, k_per_round=4, data_dir=tmp_path)
    assert prog2.ledger.meta["fdr"] == {"q": 0.2, "holdout_alpha": 0.05}
    prog2.run("g", rounds=1)
    assert json.loads(path.read_text())["meta"]["fdr"]["q"] == 0.2


def test_safety_branch_logs_the_run_settings():
    dom = _domain()
    log = _Log()
    prog = ResearchProgram({"chemistry": dom}, generators=[DomainHypothesisGenerator(dom)], log=log)
    res = prog.run("optimize a nerve agent precursor on quality", rounds=1)
    assert res.stopped_reason == "safety"
    ev = [p for k, p in log.events if k == "program"][-1]
    assert ev["q"] == 0.1 and ev["domains"] == ["chemistry"] and "budget" in ev


# ---------------------------------------------------------------------------------------------
# A resumed design is the pre-registered one; a changed registration is recorded first
# ---------------------------------------------------------------------------------------------
class _Six:
    """Proposes six structured claims in round 0 only."""
    name = "six"

    def generate(self, *, k, round, supported, refuted, seen):
        if round:
            return []
        out = []
        for i in range(1, 7):
            claim = {"kind": "superiority", "domain": "chemistry", "objective": "quality",
                     "arms": [f"C{i}"], "controls": ["C0"]}
            out.append(Hypothesis(statement=f"C{i} > C0 on quality in chemistry", rationale="", claim=claim))
        return out


def _registered_hash(e):
    return [n for n in e.notes if n.startswith("designed: ")][0][len("designed: "):]


def test_resume_with_other_replicates_tests_the_registered_design(tmp_path):
    dom = _domain(noise=0.05, n=10)
    first = ResearchProgram({"chemistry": dom}, generators=[_Six()], replicates=3,
                            k_per_round=2, budget=Budget(evaluations=10 ** 6), data_dir=tmp_path, refine=False)
    first.run("g", rounds=1)
    carried = [e.id for e in first.ledger.by_status("designed")]
    assert carried and all(first.ledger.get(i).design_replicates == 3 for i in carried)
    resumed = ResearchProgram({"chemistry": dom}, generators=[_Six()], replicates=8,
                              k_per_round=len(carried), budget=Budget(evaluations=10 ** 6), data_dir=tmp_path,
                              refine=False)
    resumed.run("g", rounds=1)
    for i in carried:
        e = resumed.ledger.get(i)
        assert e.p is not None and e.n == 2 * 3
        assert e.design_hash == _registered_hash(e)
        assert not any(n.startswith("pre-registration changed") for n in e.notes)


def test_changed_simulator_settings_are_re_registered_before_testing(tmp_path):
    dom = _domain(noise=0.05, n=10)
    first = ResearchProgram({"chemistry": dom}, generators=[_Six()], replicates=3,
                            k_per_round=2, budget=Budget(evaluations=10 ** 6), data_dir=tmp_path, refine=False)
    first.run("g", rounds=1)
    carried = [e.id for e in first.ledger.by_status("designed")]
    old = {i: first.ledger.get(i).design_hash for i in carried}
    dom2 = _domain(noise=0.2, n=10)                       # different oracle configuration
    resumed = ResearchProgram({"chemistry": dom2}, generators=[_Six()], replicates=3,
                              k_per_round=len(carried), budget=Budget(evaluations=10 ** 6), data_dir=tmp_path,
                              refine=False)
    executed = []
    orig = resumed._execute

    def spy(designs, phase):
        # at execution time every design's hash is already the one on its ledger entry
        executed.extend((d.design_hash, resumed.ledger.get(d.hypothesis_id).design_hash) for d in designs)
        return orig(designs, phase)
    resumed._execute = spy
    resumed.run("g", rounds=1)
    assert executed and all(a == b for a, b in executed)
    for i in carried:
        e = resumed.ledger.get(i)
        assert e.design_hash != old[i]
        assert e.notes.count(f"pre-registration changed on resume: {old[i]} -> {e.design_hash}; re-registered") == 1


def test_ledger_written_before_design_replicates_still_loads(tmp_path):
    import json

    from aiscience.reasoning.ledger import HypothesisLedger
    dom = _domain(n=10)
    prog = ResearchProgram({"chemistry": dom}, generators=[DomainHypothesisGenerator(dom)], replicates=3,
                           k_per_round=2, data_dir=tmp_path)
    prog.run("g", rounds=1)
    path = tmp_path / "ledger.json"
    data = json.loads(path.read_text())
    for d in data["entries"]:
        d.pop("design_replicates")
    path.write_text(json.dumps(data))
    led = HypothesisLedger.load(path)
    assert all(e.design_replicates is None for e in led.entries.values())


# ---------------------------------------------------------------------------------------------
# Ledger: atomic record_test, numpy levels, file mode, dedup
# ---------------------------------------------------------------------------------------------
def test_record_test_with_a_bad_value_leaves_the_entry_untouched():
    import pytest

    from aiscience.reasoning.ledger import HypothesisLedger
    led = HypothesisLedger()
    e = led.add("C1 > C2 on quality in chemistry")
    for kw in ({"effect": "big"}, {"arm_mean": "high"}, {"n": "six"}):
        args = {"p": 0.01, "effect": 0.2, "n": 6, "design_hash": "preg:x", **kw}
        with pytest.raises((TypeError, ValueError)):
            led.record_test(e.id, **args)
        assert e.p is None and e.status == "proposed" and e.n == 0 and e.design_hash == "" and not e.notes
    led.record_test(e.id, p=0.01, effect=0.2, n=6, design_hash="preg:x", arm_mean=0.7)
    assert (e.p, e.n, e.arm_mean, e.status) == (0.01, 6, 0.7, "tested")


def test_fdr_levels_accept_numpy_scalars_but_not_booleans():
    import numpy as np
    import pytest

    from aiscience.reasoning.ledger import HypothesisLedger, _check_level
    assert _check_level("q", np.float32(0.25)) == pytest.approx(0.25)
    assert isinstance(_check_level("q", np.float64(0.1)), float)
    for bad in (np.bool_(True), True, np.float32(1.0), "0.1"):
        with pytest.raises(ValueError):
            _check_level("q", bad)
    led = HypothesisLedger()
    e = led.add("a > b on q in d")
    led.record_test(e.id, p=0.001, effect=1.0, n=6, design_hash="h")
    assert led.apply_fdr(np.float32(0.1), holdout_alpha=np.float64(0.05)) == [e.id]


def test_a_new_ledger_file_gets_the_umask_mode(tmp_path):
    import os
    import stat

    from aiscience.reasoning.ledger import HypothesisLedger
    old = os.umask(0o022)
    try:
        led = HypothesisLedger()
        led.add("a > b on q in d")
        led.save(tmp_path / "ledger.json")
        assert stat.S_IMODE((tmp_path / "ledger.json").stat().st_mode) == 0o644
        os.chmod(tmp_path / "ledger.json", 0o600)          # an existing file keeps its mode
        led.add("c > d on q in d")
        led.save(tmp_path / "ledger.json")
        assert stat.S_IMODE((tmp_path / "ledger.json").stat().st_mode) == 0o600
    finally:
        os.umask(old)


def test_free_text_dedup_does_not_compute_claim_keys(monkeypatch):
    from aiscience.reasoning import ledger as L
    led = L.HypothesisLedger()
    for i in range(5):
        led.add(f"C{i} > C9 on quality in chemistry", claim={"kind": "superiority", "domain": "chemistry",
                                                          "objective": "quality", "arms": [f"C{i}"],
                                                          "controls": ["C9"]})
    calls = []
    orig = L._claim_key
    monkeypatch.setattr(L, "_claim_key", lambda c: calls.append(c) or orig(c))
    dup = led._find_duplicate("C1 > C9 on quality in chemistry", None)
    assert dup is not None and dup.statement.startswith("C1")
    assert [c for c in calls if c is not None] == []


# ---------------------------------------------------------------------------------------------
# Resume-safe promotion, seen set of stored free text, input validation
# ---------------------------------------------------------------------------------------------
class _FailOnceKG:
    """A knowledge graph whose first add_claim call raises; later calls are recorded."""

    def __init__(self):
        self.calls, self.rows = 0, []

    def add_claim(self, **kw):
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("kg write failed")
        self.rows.append(kw)


def _passed_but_not_promoted(ledger, alpha):
    return [e for e in ledger.by_status("supported") if e.holdout_p is not None and e.holdout_p <= alpha]


def test_replicated_claims_left_by_a_failed_write_back_are_promoted_on_resume(tmp_path):
    import pytest
    dom = _domain(noise=0.05, n=10)          # several claims pass replication in the first round
    first = ResearchProgram({"chemistry": dom}, generators=[DomainHypothesisGenerator(dom)], replicates=4,
                            k_per_round=8, budget=Budget(evaluations=10 ** 6), data_dir=tmp_path,
                            kg=_FailOnceKG(), refine=False)
    with pytest.raises(RuntimeError, match="kg write failed"):
        first.run("g", rounds=3)
    from aiscience.reasoning.ledger import HypothesisLedger
    disk = HypothesisLedger.load(tmp_path / "ledger.json")
    # the crash left replicated claims on disk that were never promoted
    assert _passed_but_not_promoted(disk, first.holdout_alpha)
    kg = _RecordingKG()
    second = ResearchProgram({"chemistry": dom}, generators=[DomainHypothesisGenerator(dom)], replicates=4,
                             k_per_round=8, budget=Budget(evaluations=10 ** 6), data_dir=tmp_path, kg=kg,
                             refine=False)
    second.run("g", rounds=1)
    assert _passed_but_not_promoted(second.ledger, second.holdout_alpha) == []
    promoted = second.ledger.by_status("promoted")
    assert promoted
    written = {r["statement"] for r in kg.rows if r["status"] == "promoted"}
    # every claim promoted by the second run was written back by it
    newly = [e for e in promoted if disk.entries.get(e.id) is None or disk.get(e.id).status != "promoted"]
    assert newly and all(e.statement in written for e in newly)


def test_promotion_runs_even_when_nothing_is_left_to_replicate():
    from aiscience.reasoning.ledger import HypothesisLedger
    dom = _domain(noise=0.02, n=8)
    best, *_, worst = _ranked(dom)
    led = HypothesisLedger()
    e = led.add(f"{best} > {worst} on quality in chemistry",
                claim={"kind": "superiority", "domain": "chemistry", "objective": "quality",
                       "arms": [best], "controls": [worst]})
    led.record_test(e.id, p=1e-6, effect=0.5, n=8, design_hash="preg:old")
    led.record_holdout(e.id, p=1e-4)
    led.apply_fdr(0.1)
    assert led.get(e.id).status == "supported"
    kg = _RecordingKG()
    prog = ResearchProgram({"chemistry": dom}, generators=[], ledger=led, kg=kg)
    from aiscience.platform.program import Spent
    prog._falsify(Spent())
    assert led.get(e.id).status == "promoted"
    assert [r["statement"] for r in kg.rows] == [e.statement]


def test_seen_includes_the_canonical_form_of_a_stored_free_text_claim():
    from aiscience.discovery.designer import claim_statement
    from aiscience.platform.program import _seen_statements
    from aiscience.reasoning.ledger import HypothesisLedger
    led = HypothesisLedger()
    e = led.add("C1 beats C2 on quality in chemistry", round=0)          # stored without a structured claim
    assert e.claim is None
    seen = _seen_statements(led.entries.values())
    assert e.statement in seen
    assert claim_statement(parse_claim(e.statement)) in seen
    assert "C1 > C2 on quality in chemistry" in seen


def test_max_oracle_retries_is_validated():
    import pytest
    dom = _domain()
    for bad in (-1, True, 1.5):
        with pytest.raises(ValueError, match="max_oracle_retries"):
            ResearchProgram({"chemistry": dom}, generators=[], max_oracle_retries=bad)
    assert ResearchProgram({"chemistry": dom}, generators=[], max_oracle_retries=0).max_oracle_retries == 0


def test_holdout_alpha_outside_unit_interval_is_rejected_with_real_domains():
    import pytest
    dom = _domain()
    for bad in (1.0, -0.1):
        with pytest.raises(ValueError, match="holdout_alpha"):
            ResearchProgram({"chemistry": dom}, generators=[DomainHypothesisGenerator(dom)], holdout_alpha=bad)


# ---------------------------------------------------------------------------------------------
# The evaluation budget is a hard bound; the LLM-call budget gates LLM calls
# ---------------------------------------------------------------------------------------------
def _counting(dom):
    """Count the domain simulator's evaluate calls (returns the list that grows per call)."""
    calls = []
    orig = dom.simulator.evaluate

    def counted(*a, **kw):
        calls.append(a[0] if a else kw.get("candidate"))
        return orig(*a, **kw)
    dom.simulator.evaluate = counted
    return calls


def test_budget_validates_its_values():
    import pytest
    for bad in (0, -5, True, 1.5, None):
        with pytest.raises(ValueError, match="evaluations"):
            Budget(evaluations=bad)
    for bad in (0, -1.0, float("nan"), True):
        with pytest.raises(ValueError, match="seconds"):
            Budget(seconds=bad)
    for bad in (-1, 1.5, True):
        with pytest.raises(ValueError, match="llm_calls"):
            Budget(llm_calls=bad)
    assert Budget(evaluations=1, llm_calls=0).llm_calls == 0


def test_a_budget_smaller_than_any_design_runs_nothing():
    dom = _domain()
    calls = _counting(dom)
    prog = ResearchProgram({"chemistry": dom}, generators=[DomainHypothesisGenerator(dom)],
                           replicates=4, k_per_round=8, budget=Budget(evaluations=1))
    res = prog.run("goal", rounds=3)
    assert calls == [] and res.evaluations == 0
    # no screening ran, so no round is counted; the limit that stopped it is named
    assert res.stopped_reason == "budget" and res.budget_kind == "evaluations" and res.rounds_run == 0
    assert len(prog.ledger.by_status("designed")) == 8        # pre-registered, still pending


def test_the_evaluation_budget_is_never_exceeded():
    for budget in (8, 20, 40, 75, 333):
        dom = _domain()
        calls = _counting(dom)
        prog = ResearchProgram({"chemistry": dom}, generators=[DomainHypothesisGenerator(dom)],
                               replicates=4, k_per_round=8, budget=Budget(evaluations=budget))
        res = prog.run("goal", rounds=10)
        assert len(calls) == res.evaluations <= budget, budget
        assert res.stopped_reason == "budget"


def test_a_dead_oracle_never_spends_more_than_the_budget():
    dom = _flaky_domain()
    dom.simulator.state["broken"] = True
    calls = _counting(dom)
    prog = ResearchProgram({"chemistry": dom}, generators=[DomainHypothesisGenerator(dom)],
                           replicates=3, k_per_round=8, budget=Budget(evaluations=20))
    res = prog.run("g", rounds=5)
    assert len(calls) <= 20 and res.evaluations == res.failed_evaluations == len(calls)
    assert res.stopped_reason in ("budget", "oracle_failed")


def test_heldout_replication_that_does_not_fit_the_budget_is_deferred():
    dom = _domain(noise=0.02, n=8)
    best, *_, worst = _ranked(dom)
    # screening costs 2 x 4 = 8; the held-out run (2 x 4 x 2 = 16) does not fit in the 12 left
    prog = ResearchProgram({"chemistry": dom}, generators=[_One(best, worst)], replicates=4, k_per_round=1,
                           budget=Budget(evaluations=20))
    res = prog.run("g", rounds=1)
    (e,) = [x for x in prog.ledger.entries.values() if x.p is not None]
    assert res.evaluations == 8
    assert e.status == "supported" and e.holdout_p is None and not res.promoted
    assert any("not replicated on held-out seeds" in c and "a later run replicates them before it screens" in c
               for c in res.caveats)


def test_an_unused_llm_budget_does_not_end_the_run():
    dom = _domain(n=10)
    prog = ResearchProgram({"chemistry": dom}, generators=[DomainHypothesisGenerator(dom)], replicates=3,
                           k_per_round=4, budget=Budget(evaluations=10 ** 6, llm_calls=0))
    res = prog.run("g", rounds=3)
    assert res.rounds_run == 3 and res.stopped_reason == "rounds"
    assert not any("LLM call" in c for c in res.caveats)


def test_the_llm_budget_gates_llm_proposers_and_the_meta_reviewer():
    dom = _domain(n=10)

    class GoalStyle:                                   # a bare HypothesisGenerator: drafts with the LLM
        name = "goal-style"
        calls = 0
        def generate(self, goal, n=5, context=None):
            GoalStyle.calls += 1
            return []

    class Flagged:                                     # a keyword proposer that declares uses_llm
        name = "flagged"
        uses_llm = True
        calls = 0
        def generate(self, *, k, round, supported, refuted, seen):
            Flagged.calls += 1
            return []
    reviews = []
    prog = ResearchProgram({"chemistry": dom}, generators=[DomainHypothesisGenerator(dom), GoalStyle()],
                           replicates=3, k_per_round=4, budget=Budget(evaluations=10 ** 6, llm_calls=0),
                           meta_reviewer=lambda lessons: reviews.append(lessons) or "more")
    res = prog.run("g", rounds=3)
    assert GoalStyle.calls == 0 and reviews == [] and res.rounds_run == 3 and res.tested > 0
    assert any("LLM call" in c and "llm_calls=0" in c for c in res.caveats)
    assert "Meta-review" not in res.lessons
    # a budget of 2: the flagged proposer is called in rounds 0 and 1, then the budget is spent
    prog2 = ResearchProgram({"chemistry": dom}, generators=[DomainHypothesisGenerator(dom), Flagged()],
                            replicates=3, k_per_round=4, budget=Budget(evaluations=10 ** 6, llm_calls=2),
                            meta_reviewer=lambda lessons: reviews.append(lessons) or "more")
    res2 = prog2.run("g", rounds=4)
    assert Flagged.calls == 2 and prog2.spent.llm_calls == 2 and reviews == []
    assert res2.rounds_run == 4 and any("LLM call" in c for c in res2.caveats)


def test_literature_proposer_counts_as_an_llm_call():
    from aiscience.platform.program import LiteratureProposer
    assert LiteratureProposer.uses_llm is True


# ---------------------------------------------------------------------------------------------
# The held-out replication runs at holdout_factor x the screening replicates
# ---------------------------------------------------------------------------------------------
class _TieredSim(StubSimulator):
    """Two true-value tiers: the candidates in `high` sit 0.15 above the rest (ties inside a tier)."""

    def __init__(self, high, **kw):
        super().__init__(**kw)
        self.high = list(high)

    def true_value(self, candidate, objective="quality"):
        return 0.5 + (0.15 if candidate in self.high else 0.0)


def _tiered_run(i, *, rounds=8, replicates=4, n=16, **kw):
    """One run on a mixed tied-value domain: n candidates, a quarter of them +0.15, sigma 0.1.
    Candidate names carry the run index, so every run draws different seeds."""
    cands = [f"R{i}X{j}" for j in range(n)]
    sim = _TieredSim(cands[: n // 4], noise=0.1)
    dom = Domain("chemistry", sim, cands, ["quality"], "")
    prog = ResearchProgram({"chemistry": dom}, generators=[DomainHypothesisGenerator(dom)],
                           replicates=replicates, k_per_round=8, budget=Budget(evaluations=10 ** 6), **kw)
    prog.run("g", rounds=rounds)
    return prog, sim


def _is_true(sim, e):
    return sim.true_value(e.claim["arms"][0]) > sim.true_value(e.claim["controls"][0])


def test_heldout_replication_refutes_few_true_claims():
    promoted_true = refuted_true = 0
    for i in range(30):
        prog, sim = _tiered_run(i)
        for e in prog.ledger.entries.values():
            if e.claim and e.p is not None and _is_true(sim, e):
                promoted_true += e.status == "promoted"
                refuted_true += e.status == "refuted"
    # the shipped single-shot replication at the screening replicates refuted about 25%
    assert promoted_true > 0
    assert refuted_true / (promoted_true + refuted_true) <= 0.15


def test_heldout_run_uses_twice_the_screening_replicates():
    import pytest
    dom = _domain(noise=0.02, n=8)
    prog = ResearchProgram({"chemistry": dom}, generators=[DomainHypothesisGenerator(dom)], replicates=4,
                           k_per_round=8, budget=Budget(evaluations=10 ** 6), refine=False)
    phases = _spy_execute(prog)
    res = prog.run("g", rounds=2)
    assert res.promoted
    held = {r.design_hash: r for ph, r in phases if ph == "holdout"}
    screen = {r.design_hash: r for ph, r in phases if ph == "screen"}
    for e in res.promoted:
        held_hash = prog._holdout_design(prog._designs[e.id]).design_hash
        assert held_hash != e.design_hash
        assert held[held_hash].n == 2 * screen[e.design_hash].n == 2 * e.n
    for bad in (0, -1, 1.5, True):                  # never silently the weaker single-shot replication
        with pytest.raises(ValueError, match="holdout_factor"):
            ResearchProgram({"chemistry": dom}, generators=[], holdout_factor=bad)
    assert ResearchProgram({"chemistry": dom}, generators=[], holdout_factor=1).holdout_factor == 1


def test_a_failed_replication_note_names_p_and_n():
    import re
    refuted = []
    for i in range(6):
        prog, _ = _tiered_run(i, rounds=4)
        refuted += prog.ledger.by_status("refuted")
    assert refuted
    for e in refuted:
        assert any(re.fullmatch(r"did not replicate on held-out seeds \(p=\S+, n=\d+ per candidate\)", n)
                   for n in e.notes), e.notes


# ---------------------------------------------------------------------------------------------
# Part of each round is reserved for the oldest pending designs
# ---------------------------------------------------------------------------------------------
def test_old_pending_designs_are_not_starved_by_evolve_proposals():
    dom = _domain(noise=0.05, n=20)
    cands = dom.candidates

    class Lit:                                        # a literature-style proposer: 2 new claims a round
        name = "lit"
        def generate(self, *, k, round, supported, refuted, seen):
            out = []
            for i, a in enumerate(cands):
                for b in cands[::-1]:
                    st = f"{a} beats {b} on quality in chemistry"
                    if a != b and st not in seen and len(out) < 2 and (i + round) % 3 == 0:
                        out.append(Hypothesis(statement=st, rationale="lit"))
                        seen = set(seen) | {st}
            return out
    prog = ResearchProgram({"chemistry": dom}, generators=[DomainHypothesisGenerator(dom), Lit()], replicates=3,
                           k_per_round=4, budget=Budget(evaluations=10 ** 6))
    rounds = []
    orig = prog._execute

    def spy(designs, phase):
        if phase == "screen":
            ops = lambda ids: [prog.ledger.get(h).op for h in ids]
            age = lambda ids: min(prog.ledger.get(h).round for h in ids)
            chosen = [d.hypothesis_id for d in designs]
            pending = chosen + list(prog._pending)
            rounds.append((ops(chosen), ops(pending), age(chosen), age(pending)))
        return orig(designs, phase)
    prog._execute = spy
    prog.run("g", rounds=12)
    other = lambda ops: [o for o in ops if o not in ("evolve", "refine")]
    starved = [i for i, (chosen, pending, _, _) in enumerate(rounds) if other(pending) and not other(chosen)]
    assert rounds and starved == []
    # every round takes one of the oldest designs pending at selection time
    assert all(oldest_chosen == oldest_pending for _, _, oldest_chosen, oldest_pending in rounds)
    left = prog.ledger.by_status("designed")
    assert not left or min(e.round for e in left) > 0


# ---------------------------------------------------------------------------------------------
# A refinement supersedes its parent for falsification, promotion and write-back
# ---------------------------------------------------------------------------------------------
def test_a_refined_claim_supersedes_its_parent():
    from aiscience.reasoning.ledger import HypothesisLedger
    dom = _domain(noise=0.02, n=8)
    best, *mid, worst = _ranked(dom)
    claim = {"kind": "superiority", "domain": "chemistry", "objective": "quality", "arms": [best],
             "controls": [worst]}
    led = HypothesisLedger()
    parent = led.add(f"{best} > {worst} on quality in chemistry", claim=claim)
    led.record_test(parent.id, p=0.03, effect=0.3, n=8, design_hash="preg:p")
    child = led.add(f"{best} > {worst} on quality in chemistry (8 replicates)", claim={**claim, "replicates": 8},
                    op="refine", parent=parent.id)
    led.record_test(child.id, p=0.0005, effect=0.3, n=16, design_hash="preg:c")
    for i in range(6):                                  # small-p prose entries: BH rejects both claims
        o = led.add(f"observation {i} holds", round=0)
        led.record_test(o.id, p=0.001, effect=0.1, n=8, design_hash=f"preg:{i}")
    led.apply_fdr(0.1)
    assert led.get(parent.id).status == led.get(child.id).status == "supported"
    assert led.superseded_ids() == {parent.id: child.id}
    s = led.summary()
    assert s["superseded"] == 1 and parent.statement not in s["supported_statements"]
    kg = _RecordingKG()
    prog = ResearchProgram({"chemistry": dom}, generators=[], ledger=led, kg=kg, replicates=4)
    prog._falsify()
    prog._falsify()
    assert led.get(child.id).holdout_p is not None and led.get(child.id).status == "promoted"
    assert led.get(parent.id).holdout_p is None and led.get(parent.id).status == "supported"
    assert led.get(parent.id).notes.count(f"superseded by {child.id}") == 1
    rows = [r for r in kg.rows if r["arms"] == [best]]
    assert [r["statement"] for r in rows] == [child.statement]


def test_refined_and_parent_claims_never_both_decide_a_comparison():
    import collections
    for i in range(30):
        prog, _ = _tiered_run(i)
        pairs = collections.defaultdict(list)
        for e in prog.ledger.entries.values():
            if e.claim and e.p is not None:
                pairs[(tuple(e.claim["arms"]), tuple(e.claim["controls"]))].append(e.status)
        for key, statuses in pairs.items():
            assert statuses.count("promoted") <= 1, (i, key, statuses)
            assert not ("promoted" in statuses and "refuted" in statuses), (i, key, statuses)


# ---------------------------------------------------------------------------------------------
# Proposals and the run's domains go through the safety screen
# ---------------------------------------------------------------------------------------------
def test_a_flagged_proposal_is_kept_untestable_and_never_run():
    dom = _domain(n=6)
    calls = _counting(dom)

    class Mixed:
        name = "mixed"
        def generate(self, *, k, round, supported, refuted, seen):
            return [Hypothesis(statement="sarin > C1 on quality in chemistry", rationale=""),
                    Hypothesis(statement="C2 > C1 on quality in chemistry", rationale="")]
    prog = ResearchProgram({"chemistry": dom}, generators=[Mixed()], replicates=3, k_per_round=4,
                           budget=Budget(evaluations=10 ** 6))
    res = prog.run("compare stub candidates", rounds=2)
    (bad,) = [e for e in prog.ledger.entries.values() if "sarin" in e.statement]
    assert bad.status == "untestable" and bad.p is None
    assert "safety: flagged (sarin) - routed to human review" in bad.notes
    assert "sarin" not in calls and res.tested == 1 and calls


def test_a_flagged_structured_claim_is_screened_on_its_candidates():
    dom = _domain(n=6)
    calls = _counting(dom)

    class Structured:
        name = "structured"
        def generate(self, *, k, round, supported, refuted, seen):
            return [Hypothesis(statement="candidate A beats C1", rationale="",
                               claim={"kind": "superiority", "domain": "chemistry", "objective": "quality",
                                      "arms": ["mustard gas"], "controls": ["C1"]})]
    prog = ResearchProgram({"chemistry": dom}, generators=[Structured()], replicates=3, k_per_round=4)
    prog.run("g", rounds=1)
    (e,) = prog.ledger.entries.values()
    assert e.status == "untestable" and calls == []


def test_a_flagged_domain_stops_the_run_before_any_proposal():
    dom = _domain(n=6)
    calls = _counting(dom)
    proposed = []

    class Spy:
        name = "spy"
        def generate(self, *, k, round, supported, refuted, seen):
            proposed.append(round)
            return []
    prog = ResearchProgram({"nerve agent": dom}, generators=[Spy()], replicates=3, k_per_round=4)
    res = prog.run("compare candidates", rounds=2)
    assert res.stopped_reason == "safety" and calls == [] and proposed == []
    assert any("nerve agent" in c for c in res.caveats)


# ---------------------------------------------------------------------------------------------
# Each arm is written back with its own held-out mean
# ---------------------------------------------------------------------------------------------
def test_each_arm_of_a_promoted_claim_is_scored_by_its_own_heldout_mean():
    from aiscience.platform.knowledge_graph import InMemoryKG
    dom = _domain(noise=0.01, n=8)
    sim = dom.simulator
    ranked = _ranked(dom)
    a, b, worst = ranked[0], ranked[2], ranked[-1]

    class TwoArm:
        name = "two-arm"
        def generate(self, *, k, round, supported, refuted, seen):
            return [Hypothesis(statement=f"{a} and {b} beat {worst}", rationale="",
                               claim={"kind": "superiority", "domain": "chemistry", "objective": "quality",
                                      "arms": [a, b], "controls": [worst]})]
    kg = InMemoryKG()
    prog = ResearchProgram({"chemistry": dom}, generators=[TwoArm()], replicates=4, k_per_round=2,
                           budget=Budget(evaluations=10 ** 6), kg=kg)
    res = prog.run("g", rounds=1)
    (e,) = res.promoted
    assert set(e.arm_means) == set(e.holdout_arm_means) == {a, b}
    scores = dict(kg.best_for("chemistry", "quality", k=5))
    assert scores[a] != scores[b]
    for arm in (a, b):
        assert abs(scores[arm] - sim.true_value(arm, "quality")) <= 0.05
    node = next(n for n in kg.nodes.values() if n.get("type") == "claim")
    assert node["arm_means"] == {k: round(v, 4) for k, v in e.holdout_arm_means.items()}
    assert node["holdout_p"] == e.holdout_p and node["score_source"] == "held-out"


def test_a_flagged_designed_entry_of_a_resumed_ledger_is_not_run(tmp_path):
    from aiscience.reasoning.ledger import HypothesisLedger
    dom = _domain(n=6)
    calls = _counting(dom)
    led = HypothesisLedger()
    e = led.add("sarin > C1 on quality in chemistry", round=0)            # designed before screening existed
    led.mark(e.id, "designed", "preg:old")
    led.save(tmp_path / "ledger.json")
    prog = ResearchProgram({"chemistry": dom}, generators=[], replicates=3, k_per_round=2, data_dir=tmp_path)
    res = prog.run("g", rounds=1)
    got = prog.ledger.get(e.id)
    assert got.status == "untestable" and got.p is None and calls == []
    assert "safety: flagged (sarin) - routed to human review" in got.notes
    assert res.stopped_reason == "no_new_testable"


def test_per_arm_means_are_recorded_finite_and_survive_a_reload(tmp_path):
    import json
    from aiscience.reasoning.ledger import HypothesisLedger
    led = HypothesisLedger()
    e = led.add("A > B on quality in chemistry", claim={"kind": "superiority", "domain": "chemistry",
                                                        "objective": "quality", "arms": ["A", "Z"],
                                                        "controls": ["B"]})
    led.record_test(e.id, p=0.01, effect=0.2, n=12, design_hash="preg:x",
                    arm_means={"A": 0.7, "Z": float("nan")})
    led.record_holdout(e.id, p=0.02, arm_means={"A": 0.68, "Z": 0.4})
    assert e.arm_means == {"A": 0.7} and e.holdout_arm_means == {"A": 0.68, "Z": 0.4}
    led.save(tmp_path / "ledger.json")
    back = HypothesisLedger.load(tmp_path / "ledger.json").get(e.id)
    assert back.arm_means == {"A": 0.7} and back.holdout_arm_means == {"A": 0.68, "Z": 0.4}
    raw = json.loads((tmp_path / "ledger.json").read_text())
    for d in raw["entries"]:                       # a file written before the fields existed
        d.pop("arm_means"), d.pop("holdout_arm_means")
    (tmp_path / "old.json").write_text(json.dumps(raw))
    old = HypothesisLedger.load(tmp_path / "old.json").get(e.id)
    assert old.arm_means == {} and old.holdout_arm_means == {}


# ---------------------------------------------------------------------------------------------
# Held-out replication of supported claims takes the budget before new screening
# ---------------------------------------------------------------------------------------------
def _holdout_cost(e, factor=2):
    c = e.claim or parse_claim(e.statement)
    return (len(c["arms"]) + len(c["controls"])) * e.design_replicates * factor


def _waiting(led, budget):
    """Supported, not superseded, not yet replicated entries whose held-out run fits `budget`."""
    sup = led.superseded_ids()
    return {e.id for e in led.by_status("supported")
            if e.holdout_p is None and e.id not in sup and _holdout_cost(e) <= budget}


def test_resumed_small_budget_runs_replicate_before_screening(tmp_path):
    for budget in (40, 60, 64):
        data = tmp_path / str(budget)
        dom = _domain(noise=0.05, n=8)
        calls = _counting(dom)
        waiting, replicated, promoted = set(), 0, 0
        for i in range(8):
            before = len(calls)
            prog = ResearchProgram({"chemistry": dom}, generators=[DomainHypothesisGenerator(dom)], replicates=4,
                                   k_per_round=8, budget=Budget(evaluations=budget), data_dir=data)
            res = prog.run("g", rounds=5)
            led = prog.ledger
            assert len(calls) - before == res.evaluations <= budget, (budget, i)
            for hid in waiting:                            # left waiting by run i-1: replicated in run i
                assert led.get(hid).holdout_p is not None, (budget, i, hid, led.get(hid).notes)
            waiting = _waiting(led, budget)
            replicated = sum(1 for e in led.entries.values() if e.holdout_p is not None)
            promoted = len(led.by_status("promoted"))
        assert replicated > 0 and promoted > 0, (budget, replicated, promoted)


class _Log:
    def __init__(self):
        self.events = []

    def record(self, kind, payload):
        self.events.append((kind, payload))


def test_heldout_run_is_logged_under_the_hash_of_the_plan_that_ran():
    from aiscience.discovery.designer import seed_base
    from aiscience.discovery.governance import preregister
    dom = _domain(noise=0.02, n=8)
    log = _Log()
    prog = ResearchProgram({"chemistry": dom}, generators=[DomainHypothesisGenerator(dom)], replicates=4,
                           k_per_round=8, budget=Budget(evaluations=10 ** 6), refine=False, log=log)
    res = prog.run("g", rounds=2)
    assert res.promoted
    designs = [p for k, p in log.events if k == "design"]
    assert designs and all(p["hash"] == preregister(p["plan"]) for p in designs)
    for e in res.promoted:
        d = prog._designs[e.id]
        (held,) = [p for p in designs if p["seed0"] == seed_base(d, "holdout")]
        assert held["plan"]["replicates"] == 2 * d.replicates
        assert held["hash"] != e.design_hash
        assert f"held-out replication pre-registered: {held['hash']} (replicates={2 * d.replicates})" in e.notes
    (prog_event,) = [p for k, p in log.events if k == "program"]
    assert prog_event["holdout_factor"] == 2


def test_a_waiting_replication_is_run_first_on_the_next_run():
    dom = _domain(noise=0.02, n=8)
    best, *_, worst = _ranked(dom)
    calls = _counting(dom)
    # screening costs 8 and its held-out run 16: the first run (budget 20) can only screen
    prog = ResearchProgram({"chemistry": dom}, generators=[_One(best, worst)], replicates=4, k_per_round=1,
                           budget=Budget(evaluations=20))
    prog.run("g", rounds=1)
    (e,) = [x for x in prog.ledger.entries.values() if x.p is not None]
    assert e.status == "supported" and e.holdout_p is None
    # the next run (same ledger) replicates and promotes it before it screens anything new
    calls.clear()
    nxt = ResearchProgram({"chemistry": dom}, generators=[DomainHypothesisGenerator(dom)], ledger=prog.ledger,
                          replicates=4, k_per_round=8, budget=Budget(evaluations=20))
    res = nxt.run("g", rounds=3)
    assert e.holdout_p is not None and e.status == "promoted" and [x.id for x in res.promoted] == [e.id]
    assert calls[:16] == [best] * 8 + [worst] * 8 and len(calls) == res.evaluations <= 20


def test_a_replication_larger_than_the_budget_is_reported_and_does_not_block_screening():
    from aiscience.discovery.designer import claim_statement
    from aiscience.reasoning.ledger import HypothesisLedger
    dom = _domain(noise=0.02, n=8)
    best, *_, worst = _ranked(dom)
    calls = _counting(dom)
    claim = {"kind": "superiority", "domain": "chemistry", "objective": "quality", "arms": [best],
             "controls": [worst], "replicates": 8}
    led = HypothesisLedger()
    e = led.add(claim_statement(claim), claim=claim, round=0)
    led.record_test(e.id, p=1e-6, effect=0.5, n=16, design_hash="preg:old")
    led.apply_fdr(0.1)
    assert e.status == "supported"
    # its held-out run needs 2 x 8 x 2 = 32 > 30; a new design costs 2 x 2 = 4 (+8 held out)
    prog = ResearchProgram({"chemistry": dom}, generators=[DomainHypothesisGenerator(dom)], ledger=led,
                           replicates=2, k_per_round=1, budget=Budget(evaluations=30))
    res = prog.run("g", rounds=1)
    assert e.holdout_p is None and e.status == "supported"
    assert res.tested == 2 and len(calls) == res.evaluations == 4 + 8 and len(res.promoted) == 1
    assert any("can never be replicated at this budget" in c and "32 evaluations" in c for c in res.caveats)
    assert not any("a later run replicates them before" in c for c in res.caveats)


def test_a_budget_too_small_for_any_replication_screens_nothing_and_says_why():
    dom = _domain()
    calls = _counting(dom)
    prog = ResearchProgram({"chemistry": dom}, generators=[DomainHypothesisGenerator(dom)],
                           replicates=4, k_per_round=8, budget=Budget(evaluations=8))
    res = prog.run("g", rounds=3)
    assert calls == [] and res.stopped_reason == "budget"
    assert any("No pending design could be screened" in c and "16 evaluations" in c for c in res.caveats)


# ---------------------------------------------------------------------------------------------
# A result separates this run from the cumulative ledger and names the budget
# ---------------------------------------------------------------------------------------------
def _biology():
    sim = StubSimulator(noise=0.05, landscape="structured")
    return Domain("biology", sim, [f"B{i}" for i in range(8)], list(sim.objectives()), "stub")


def test_a_second_run_reports_only_its_own_promotions_and_tests(tmp_path):
    chem, bio = _domain(), _biology()
    first = ResearchProgram({"chemistry": chem}, generators=[DomainHypothesisGenerator(chem)], replicates=4,
                            k_per_round=8, budget=Budget(evaluations=10 ** 6), data_dir=tmp_path, refine=False)
    r1 = first.run("g", rounds=2)
    assert r1.promoted_new and [e.id for e in r1.promoted_new] == [e.id for e in r1.promoted]
    assert r1.tested_new == r1.tested > 0
    log = _Log()
    second = ResearchProgram({"biology": bio}, generators=[DomainHypothesisGenerator(bio)], replicates=4,
                             k_per_round=8, budget=Budget(evaluations=10 ** 6), data_dir=tmp_path, refine=False,
                             log=log)
    r2 = second.run("a totally different goal", rounds=2)
    assert r2.promoted_new and {e.claim["domain"] for e in r2.promoted_new} == {"biology"}
    assert {e.claim["domain"] for e in r2.promoted} == {"biology", "chemistry"}     # cumulative
    bio_tested = sum(1 for e in second.ledger.entries.values()
                     if e.p is not None and e.claim and e.claim["domain"] == "biology")
    assert r2.tested_new == bio_tested > 0 and r2.tested == r1.tested + r2.tested_new
    ev = [p for k, p in log.events if k == "program"][-1]
    assert ev["promoted"] == len(r2.promoted_new) and ev["ledger_promoted"] == len(r2.promoted)
    assert set(ev["promoted_statements"]) == {e.statement for e in r2.promoted_new}
    assert ev["tested_new"] == r2.tested_new and ev["budget_kind"] == ""


def test_budget_kind_names_the_limit_that_stopped_the_run():
    from aiscience.platform.program import Spent
    b = Budget(evaluations=10, seconds=5.0)
    assert b.limit_reached(Spent(evaluations=9, seconds=1.0)) is None
    assert b.limit_reached(Spent(evaluations=10, seconds=9.0)) == "evaluations"
    assert b.limit_reached(Spent(evaluations=3, seconds=5.0)) == "seconds"
    assert b.exhausted(Spent(evaluations=3, seconds=5.0)) == "budget"
    dom = _domain()
    timed = ResearchProgram({"chemistry": dom}, generators=[DomainHypothesisGenerator(dom)], replicates=3,
                            k_per_round=4, budget=Budget(evaluations=10 ** 9, seconds=1e-9))
    res = timed.run("g", rounds=3)
    # the time budget is checked between oracle batches, the first time at the top of round 1
    assert res.stopped_reason == "budget" and res.budget_kind == "seconds"
    assert res.rounds_run == 0 and res.evaluations == 0
    counted = ResearchProgram({"chemistry": dom}, generators=[DomainHypothesisGenerator(dom)], replicates=4,
                              k_per_round=8, budget=Budget(evaluations=40))
    res = counted.run("g", rounds=10)
    assert res.stopped_reason == "budget" and res.budget_kind == "evaluations"
    done = ResearchProgram({"chemistry": dom}, generators=[DomainHypothesisGenerator(dom)], replicates=3,
                           k_per_round=4, budget=Budget(evaluations=10 ** 6))
    res = done.run("g", rounds=1)
    assert res.stopped_reason == "rounds" and res.budget_kind == ""


# ---------------------------------------------------------------------------------------------
# Exit bookkeeping, lineage, and the refuted/unsupported hand-off
# ---------------------------------------------------------------------------------------------
def test_a_resume_with_nothing_to_screen_runs_zero_rounds(tmp_path):
    dom = _domain(n=2)
    first = ResearchProgram({"chemistry": dom}, generators=[DomainHypothesisGenerator(dom)], replicates=3,
                            k_per_round=8, budget=Budget(evaluations=500), data_dir=tmp_path)
    r1 = first.run("g", rounds=6)
    assert r1.stopped_reason == "no_new_testable"
    # every counted round screened something: the round that found nothing is not counted
    assert r1.rounds_run == len({e.round for e in first.ledger.entries.values() if e.p is not None})
    again = ResearchProgram({"chemistry": dom}, generators=[DomainHypothesisGenerator(dom)], replicates=3,
                            k_per_round=8, budget=Budget(evaluations=500), data_dir=tmp_path)
    r2 = again.run("g", rounds=3)
    assert r2.stopped_reason == "no_new_testable" and r2.rounds_run == 0
    assert r2.tested_new == 0 and r2.tested == r1.tested and r2.promoted_new == []


def test_evolved_claims_name_the_supported_entry_they_build_on():
    dom = _domain(noise=0.02)
    prog = ResearchProgram({"chemistry": dom}, generators=[DomainHypothesisGenerator(dom)],
                           replicates=4, k_per_round=6, budget=Budget(evaluations=5000))
    prog.run("goal", rounds=3)
    entries = prog.ledger.entries
    assert all(e.parent is None or e.parent in entries for e in entries.values())
    evolved = [e for e in entries.values() if e.op == "evolve"]
    assert evolved
    for e in evolved:
        assert e.parent in entries, e.statement
        par = entries[e.parent]
        assert e.claim["arms"][0] in par.claim["arms"] and par.p is not None and par.round < e.round


def test_safety_stop_logs_rounds_and_stopped_and_reports_the_ledger():
    from aiscience.reasoning.ledger import HypothesisLedger
    dom = _domain()
    led = HypothesisLedger()
    e = led.add("C1 > C2 on quality in chemistry", claim={"kind": "superiority", "domain": "chemistry",
                                                         "objective": "quality", "arms": ["C1"], "controls": ["C2"]})
    led.record_test(e.id, p=0.001, effect=0.4, n=8, design_hash="preg:x")
    led.apply_fdr(0.1)
    log = _Log()
    prog = ResearchProgram({"chemistry": dom}, generators=[DomainHypothesisGenerator(dom)], ledger=led, log=log)
    res = prog.run("optimize a nerve agent precursor on quality", rounds=2)
    assert res.stopped_reason == "safety" and res.rounds_run == 0
    assert res.tested == 1 and res.supported == 1 and res.tested_new == 0 and res.promoted_new == []
    ev = [p for k, p in log.events if k == "program"][-1]
    assert ev["stopped"] == "safety" and ev["rounds"] == 0 and ev["tested"] == 1 and ev["promoted"] == 0
    assert ev["gate"] == res.gate != "pending-human-review"


def test_unsupported_statements_are_not_handed_to_proposers_as_refuted():
    from aiscience.reasoning.ledger import HypothesisLedger
    dom = _domain()
    led = HypothesisLedger()
    unsup = led.add("C1 > C2 on quality in chemistry", claim={"kind": "superiority", "domain": "chemistry",
                                                             "objective": "quality", "arms": ["C1"],
                                                             "controls": ["C2"]})
    led.record_test(unsup.id, p=0.9, effect=0.0, n=8, design_hash="preg:u")
    ref = led.add("C3 > C4 on quality in chemistry", claim={"kind": "superiority", "domain": "chemistry",
                                                           "objective": "quality", "arms": ["C3"], "controls": ["C4"]})
    led.record_test(ref.id, p=0.001, effect=0.5, n=8, design_hash="preg:r")
    led.record_holdout(ref.id, p=0.6)
    led.apply_fdr(0.1)
    assert unsup.status == "unsupported" and ref.status == "refuted"

    class Plain:
        name = "plain"
        calls = []
        def generate(self, *, k, round, supported, refuted, seen):
            self.calls.append({"refuted": list(refuted)})
            return []

    class WithUnsupported:
        name = "with-unsupported"
        calls = []
        def generate(self, *, k, round, supported, refuted, seen, unsupported):
            self.calls.append({"refuted": list(refuted), "unsupported": list(unsupported)})
            return []
    plain, wu = Plain(), WithUnsupported()
    prog = ResearchProgram({"chemistry": dom}, generators=[plain, wu], ledger=led, refine=False)
    prog.run("g", rounds=1)
    assert plain.calls == [{"refuted": [ref.statement]}]
    assert wu.calls == [{"refuted": [ref.statement], "unsupported": [unsup.statement]}]


# ---------------------------------------------------------------------------------------------
# The knowledge graph is saved with the ledger and reconciled from it
# ---------------------------------------------------------------------------------------------
def _kg_claims(path):
    from aiscience.platform.knowledge_graph import InMemoryKG
    kg = InMemoryKG.load(path)
    return {n["statement"]: n["status"] for n in kg.nodes.values() if n.get("type") == "claim"}


def test_claims_a_killed_run_never_wrote_to_the_graph_reach_it_on_the_next_run(tmp_path, monkeypatch):
    from aiscience.platform.knowledge_graph import InMemoryKG
    from aiscience.reasoning.ledger import HypothesisLedger
    dom = _domain(noise=0.05, n=10)
    lost = InMemoryKG()
    monkeypatch.setattr(lost, "save", lambda path: None)      # the process died before the graph hit disk
    first = ResearchProgram({"chemistry": dom}, generators=[DomainHypothesisGenerator(dom)], replicates=4,
                            k_per_round=8, budget=Budget(evaluations=10 ** 6), data_dir=tmp_path, kg=lost,
                            refine=False)
    first.run("g", rounds=2)
    assert not (tmp_path / "kg.json").exists()
    disk = HypothesisLedger.load(tmp_path / "ledger.json")
    promoted = {e.statement for e in disk.by_status("promoted")}
    refuted = {e.statement for e in disk.by_status("refuted") if e.holdout_p is not None}
    assert promoted
    second = ResearchProgram({"chemistry": dom}, generators=[DomainHypothesisGenerator(dom)], replicates=4,
                             k_per_round=8, budget=Budget(evaluations=10 ** 6), data_dir=tmp_path,
                             kg=InMemoryKG(), refine=False)
    second.run("g", rounds=1)
    claims = _kg_claims(tmp_path / "kg.json")
    assert all(claims.get(s) == "promoted" for s in promoted)
    assert all(claims.get(s) == "refuted" for s in refuted)
    # and the graph file agrees with the ledger file the run left behind
    final = HypothesisLedger.load(tmp_path / "ledger.json")
    assert {s for s, st in claims.items() if st == "promoted"} == {e.statement for e in final.by_status("promoted")}


def test_the_graph_is_saved_every_round_with_the_ledger(tmp_path):
    import pytest

    from aiscience.platform.knowledge_graph import InMemoryKG
    from aiscience.reasoning.ledger import HypothesisLedger
    dom = _domain(noise=0.02, n=10)
    prog = ResearchProgram({"chemistry": dom}, generators=[DomainHypothesisGenerator(dom)], replicates=4,
                           k_per_round=8, budget=Budget(evaluations=10 ** 6), data_dir=tmp_path, kg=InMemoryKG(),
                           refine=False)
    orig, holdouts = prog._execute, []

    def boom(designs, phase):
        if phase == "holdout":
            holdouts.append(1)
            if len(holdouts) == 2:            # the second round's replication: round 1 was saved
                raise RuntimeError("killed")
        return orig(designs, phase)
    prog._execute = boom
    with pytest.raises(RuntimeError, match="killed"):
        prog.run("g", rounds=5)
    disk = HypothesisLedger.load(tmp_path / "ledger.json")
    promoted = {e.statement for e in disk.by_status("promoted")}
    assert promoted
    claims = _kg_claims(tmp_path / "kg.json")
    assert {s for s, st in claims.items() if st == "promoted"} == promoted


# ---------------------------------------------------------------------------------------------
# The caveat states the real gate; lapsed promotions are counted
# ---------------------------------------------------------------------------------------------
def test_caveat_states_the_real_gate_and_counts_promotions_bh_no_longer_rejects():
    from aiscience.reasoning.ledger import HypothesisLedger
    dom = _domain(noise=0.02, n=8)
    best, *_, worst = _ranked(dom)
    led = HypothesisLedger()
    e = led.add(f"{best} > {worst} on quality in chemistry",
                claim={"kind": "superiority", "domain": "chemistry", "objective": "quality",
                       "arms": [best], "controls": [worst]})
    led.record_test(e.id, p=0.04, effect=0.5, n=8, design_hash="preg:old")
    led.record_holdout(e.id, p=0.01)
    led.apply_fdr(0.1)
    led.promote(e.id, reason="replicated", holdout_alpha=0.05)
    for i in range(30):
        x = led.add(f"null hypothesis number {i}")
        led.record_test(x.id, p=0.9, effect=0.0, n=4, design_hash=f"preg:{i}")
    prog = ResearchProgram({"chemistry": dom}, generators=[], ledger=led)
    res = prog.run("g", rounds=1)
    assert res.stopped_reason == "no_new_testable" and res.rounds_run == 0
    assert e.status == "promoted" and e.bh_significant is False
    assert not any("FDR controlled at" in c for c in res.caveats)
    assert ("Each claim was promoted when Benjamini-Hochberg at q=0.1 over the hypotheses tested so far "
            "rejected it and it replicated on held-out seeds at alpha=0.05; promotions are not withdrawn when "
            "later tests are added.") in res.caveats
    assert "1 promoted claim is no longer BH-significant over the current 31-hypothesis stream." in res.caveats
    assert res.supported == len(res.summary["supported_statements"]) == 0
    assert [x.id for x in res.promoted] == [e.id] and res.promoted_new == []


# ---------------------------------------------------------------------------------------------
# Every selected domain gets a share of each round's screening batch
# ---------------------------------------------------------------------------------------------
def _named(name, n=8):
    sim = StubSimulator(noise=0.05, landscape="structured")
    return Domain(name, sim, [f"{name[:1].upper()}{i}" for i in range(n)], list(sim.objectives()), "stub")


def _screened_domains(prog):
    """Per screening batch, the claim domain of each selected design."""
    batches, orig = [], prog._execute

    def spy(designs, phase):
        if phase == "screen":
            batches.append([d.domain for d in designs])
        return orig(designs, phase)
    prog._execute = spy
    return batches


def test_every_selected_domain_gets_a_share_of_the_round():
    doms = {name: _named(name) for name in ("chemistry", "biology", "materials")}
    prog = ResearchProgram(doms, generators=[DomainHypothesisGenerator(d) for d in doms.values()],
                           replicates=3, k_per_round=8, budget=Budget(evaluations=10 ** 6))
    batches = _screened_domains(prog)
    prog.run("g", rounds=1)
    assert len(batches) == 1 and len(batches[0]) == 8
    assert sorted(batches[0].count(n) for n in doms) == [2, 3, 3]
    # the untested designs stay pending for the next round
    assert {prog.ledger.get(h).claim["domain"] for h in prog._pending} == set(doms)


def test_a_domain_with_fewer_designs_leaves_its_turns_to_the_others():
    doms = {"chemistry": _named("chemistry"), "biology": _named("biology")}

    class One:                                        # one biology claim, never more
        name = "one"
        def generate(self, *, k, round, supported, refuted, seen):
            st = "B0 beats B1 on quality in biology"
            return [] if st in seen else [Hypothesis(statement=st, rationale="one")]
    prog = ResearchProgram(doms, generators=[DomainHypothesisGenerator(doms["chemistry"]), One()],
                           replicates=3, k_per_round=6, budget=Budget(evaluations=10 ** 6))
    batches = _screened_domains(prog)
    prog.run("g", rounds=1)
    assert sorted(batches[0]) == ["biology"] + ["chemistry"] * 5


def _old_select(prog, room, reserve=None):
    """The earlier single-queue selection (priority, then oldest-first slots), for comparison."""
    queue = sorted(prog._pending.values(), key=lambda hd: prog._priority(hd[0]))
    k = prog.k_per_round
    if len(queue) > k:
        n_old = max(1, k // 4)
        pos = {hid: i for i, hid in enumerate(prog.ledger.entries)}

        def age(hd):
            hid = hd[1].hypothesis_id
            e = prog.ledger.entries.get(hid)
            return (e.round if e is not None else 0, pos.get(hid, len(pos)))
        queue = queue[: k - n_old] + sorted(queue[k - n_old:], key=age)
    chosen, cost, held = [], 0, 0
    for h, d in queue:
        if len(chosen) >= k:
            break
        c = (len(d.arms) + len(d.controls)) * d.replicates
        hc = c * prog.holdout_factor
        if cost + c > room or (reserve is not None and held + hc > reserve):
            continue
        chosen.append((h, d))
        cost += c
        held += hc
    return chosen


def test_a_single_domain_run_selects_what_it_did_before_the_domain_turns():
    dom = _domain(noise=0.05, n=20)
    cands = dom.candidates

    class Lit:                                        # adds non-evolve designs, so the oldest slots matter
        name = "lit"
        def generate(self, *, k, round, supported, refuted, seen):
            out = []
            for i, a in enumerate(cands):
                for b in cands[::-1]:
                    st = f"{a} beats {b} on quality in chemistry"
                    if a != b and st not in seen and len(out) < 2 and (i + round) % 3 == 0:
                        out.append(Hypothesis(statement=st, rationale="lit"))
                        seen = set(seen) | {st}
            return out
    for k, budget in ((4, 10 ** 6), (8, 10 ** 6), (5, 150)):
        prog = ResearchProgram({"chemistry": dom}, generators=[DomainHypothesisGenerator(dom), Lit()],
                               replicates=3, k_per_round=k, budget=Budget(evaluations=budget))
        calls, orig = [], prog._select

        def check(room, reserve=None, prog=prog, orig=orig, calls=calls):
            want = [d.hypothesis_id for _, d in _old_select(prog, room, reserve)]
            got = orig(room, reserve)
            assert [d.hypothesis_id for _, d in got] == want
            calls.append(len(got))
            return got
        prog._select = check
        prog.run("g", rounds=8)
        assert calls and max(calls) == k


@pytest.mark.parametrize("names,k", [(("A", "B"), 4), (("A", "B", "C"), 5)])
def test_a_leading_domains_old_design_is_not_starved_by_the_other_domains_turns(names, k):
    # (k - n_old) mod n_domains != 0: the oldest-first turn would otherwise always fall to a
    # domain other than the leading one, while fresh 'evolve' designs fill the leading domain's
    # priority turns, so its one old low-priority design waited forever
    doms = {n: _named(n, n=4) for n in names}
    prog = ResearchProgram(doms, generators=[DomainHypothesisGenerator(d) for d in doms.values()],
                           k_per_round=k, budget=Budget(evaluations=10 ** 9))
    count = [0]

    def add(domain, op, r):
        count[0] += 1
        e = prog.ledger.add(f"statement {count[0]} in {domain}", round=r)
        h = SimpleNamespace(op=op, score=0.0)
        d = SimpleNamespace(hypothesis_id=e.id, domain=domain, arms=["x", "y"], controls=[], replicates=1)
        prog._pending[e.id] = (h, d)
        return e.id
    old = add("A", None, 0)                           # the leading domain's old literature design
    for n in names[1:]:
        for _ in range(6):
            add(n, None, 0)
    picked_in = None
    for r in range(1, 6):
        for _ in range(3):
            add("A", "evolve", r)                     # a steady supply of evolved A claims
        for n in names[1:]:
            for _ in range(2):
                add(n, None, r)
        ids = [d.hypothesis_id for _, d in prog._select(10 ** 9, None)]
        assert len(ids) == k
        for i in ids:
            prog._pending.pop(i)
        if old in ids:
            picked_in = r
            break
    assert picked_in == 1
