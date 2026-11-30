"""ResearchProgram.run: should_stop and the time budget are checked between oracle batches, and
on_progress is told where the run stands."""
import json

import pytest

import aiscience.platform.program as program_mod
from aiscience.discovery.claims import DomainHypothesisGenerator
from aiscience.discovery.simulator import StubSimulator
from aiscience.platform.domains import Domain
from aiscience.platform.program import Budget, ResearchProgram


def _domain(noise=0.02, n=8):
    sim = StubSimulator(noise=noise, landscape="structured")
    return Domain("chemistry", sim, [f"C{i}" for i in range(n)], list(sim.objectives()), "stub")


def _program(dom, **kw):
    kw.setdefault("budget", Budget(evaluations=10 ** 6))
    return ResearchProgram({"chemistry": dom}, generators=[DomainHypothesisGenerator(dom)], replicates=4,
                           k_per_round=8, refine=False, **kw)


class _Clock:
    """A fake time.time for the program module: each oracle batch takes `step` seconds."""
    def __init__(self, step):
        self.now, self.step = 1000.0, step

    def time(self):
        return self.now


def _phases(prog, clock=None, hook=None):
    """Record the phase of every oracle batch; optionally advance the fake clock and call hook."""
    seen, orig = [], prog._execute

    def spy(designs, phase):
        out = orig(designs, phase)
        seen.append(phase)
        if clock is not None:
            clock.now += clock.step
        if hook is not None:
            hook(phase)
        return out
    prog._execute = spy
    return seen


class _Log:
    def __init__(self):
        self.events = []

    def record(self, kind, payload):
        self.events.append((kind, payload))


def _saved_tested(path):
    """Entries with a p-value in the saved ledger file."""
    entries = json.loads((path / "ledger.json").read_text())["entries"]
    return sum(1 for e in entries if e.get("p") is not None)


def test_a_time_budget_smaller_than_one_batch_stops_before_the_heldout_replication(tmp_path, monkeypatch):
    clock = _Clock(step=10.0)
    monkeypatch.setattr(program_mod, "time", clock)
    prog = _program(_domain(), budget=Budget(evaluations=10 ** 6, seconds=5.0), data_dir=tmp_path)
    seen = _phases(prog, clock)
    res = prog.run("g", rounds=3)
    assert seen == ["screen"]                        # no held-out batch after the screening
    assert res.stopped_reason == "budget" and res.budget_kind == "seconds" and res.rounds_run == 1
    assert res.tested_new == 8 and res.evaluations == 8 * 2 * 4
    # BH ran on what was recorded; supported claims wait for a later replication, none promoted
    sup = prog.ledger.by_status("supported")
    assert sup and all(e.holdout_p is None for e in sup) and not res.promoted_new
    assert _saved_tested(tmp_path) == 8
    assert any("time budget reached" in c and ("await their held-out replication" in c or "awaits its held-out replication" in c)
               for c in res.caveats)


def test_should_stop_after_round_one_cancels_and_keeps_round_one(tmp_path):
    rounds_done = []
    prog = _program(_domain(), data_dir=tmp_path)
    res = prog.run("g", rounds=4, should_stop=lambda: len(rounds_done) >= 1,
                   on_progress=lambda p: rounds_done.append(p) if p["phase"] == "round done" else None)
    assert res.stopped_reason == "cancelled" and res.budget_kind == "" and res.rounds_run == 1
    assert res.tested_new == 8 and _saved_tested(tmp_path) == 8
    assert any("stopped by request" in c for c in res.caveats)


def test_should_stop_from_the_start_runs_no_oracle_batch(tmp_path):
    prog = _program(_domain(), data_dir=tmp_path)
    seen = _phases(prog)
    res = prog.run("g", rounds=2, should_stop=lambda: True)
    assert seen == [] and res.stopped_reason == "cancelled" and res.rounds_run == 0 and res.evaluations == 0


def test_a_cancel_during_the_screening_skips_the_heldout_batch(tmp_path):
    flag = {"stop": False}
    log = _Log()
    prog = _program(_domain(), data_dir=tmp_path, log=log)
    seen = _phases(prog, hook=lambda phase: flag.update(stop=True))
    res = prog.run("g", rounds=3, should_stop=lambda: flag["stop"])
    assert seen == ["screen"] and res.stopped_reason == "cancelled" and res.rounds_run == 1
    assert _saved_tested(tmp_path) == 8
    # the halted round's screening ran, so it has its round event (one per counted round)
    rounds = [p for k, p in log.events if k == "program_round"]
    assert len(rounds) == res.rounds_run and rounds[0]["halted"] == "cancelled"
    assert rounds[0]["evaluations"] == res.evaluations


def test_a_time_budget_halt_after_screening_logs_one_round_event_per_counted_round(monkeypatch):
    clock = _Clock(step=10.0)
    monkeypatch.setattr(program_mod, "time", clock)
    log = _Log()
    prog = _program(_domain(), budget=Budget(evaluations=10 ** 6, seconds=5.0), log=log)
    _phases(prog, clock)
    res = prog.run("g", rounds=3)
    rounds = [p for k, p in log.events if k == "program_round"]
    assert res.rounds_run == 1 and len(rounds) == 1 and rounds[0]["halted"] == "budget"


@pytest.mark.parametrize("arg", ["should_stop", "on_progress"])
def test_a_callback_that_is_not_callable_is_rejected_before_the_run(arg, tmp_path):
    prog = _program(_domain(), data_dir=tmp_path)
    seen = _phases(prog)
    with pytest.raises(ValueError, match=arg):
        prog.run("g", rounds=1, **{arg: True})
    assert seen == [] and not (tmp_path / "ledger.json").exists()


def test_a_cancel_during_the_waiting_replications_skips_the_screening(tmp_path, monkeypatch):
    dom = _domain()
    first = _program(dom, data_dir=tmp_path, budget=Budget(evaluations=10 ** 6, seconds=5.0))
    clock = _Clock(step=10.0)
    with monkeypatch.context() as m:
        m.setattr(program_mod, "time", clock)
        _phases(first, clock)
        r1 = first.run("g", rounds=1)                # screening only: supported claims wait
    assert r1.stopped_reason == "budget" and first.ledger.by_status("supported")
    flag = {"stop": False}
    second = _program(dom, data_dir=tmp_path)
    seen = _phases(second, hook=lambda phase: flag.update(stop=True))
    res = second.run("g", rounds=2, should_stop=lambda: flag["stop"])
    assert seen == ["holdout"] and res.stopped_reason == "cancelled" and res.rounds_run == 0
    assert all(e.holdout_p is not None for e in second.ledger.by_status("promoted", "refuted"))
    assert second.ledger.by_status("promoted") or second.ledger.by_status("refuted")


def test_on_progress_reports_each_step_and_a_round_done_summary():
    events = []
    prog = _program(_domain())
    res = prog.run("g", rounds=2, on_progress=events.append)
    phases = [(e["phase"], e["round"], e["rounds"]) for e in events]
    assert phases[0] == ("proposing", 1, 2)
    assert ("testing", 1, 2) in phases and ("replicating", 1, 2) in phases
    done = [e for e in events if e["phase"] == "round done"]
    assert [e["round"] for e in done] == [1, 2]
    last = done[-1]
    assert set(last) == {"phase", "round", "rounds", "evaluations", "budget_evaluations", "seconds",
                         "budget_seconds", "tested", "promoted"}
    assert last["evaluations"] == res.evaluations and last["budget_evaluations"] == 10 ** 6
    assert last["tested"] == res.tested_new and last["promoted"] == len(res.promoted_new)
    assert last["budget_seconds"] == prog.budget.seconds and last["seconds"] >= 0
    # within a round the order is: replicate what waits, propose, test, replicate
    r2 = [e["phase"] for e in events if e["round"] == 2]
    assert r2.index("proposing") < r2.index("testing") < r2.index("round done")


def test_a_failing_progress_callback_never_stops_the_run():
    def boom(_):
        raise RuntimeError("ui went away")
    prog = _program(_domain())
    res = prog.run("g", rounds=2, on_progress=boom)
    assert res.stopped_reason == "rounds" and res.rounds_run == 2


def test_without_callbacks_a_run_is_unchanged():
    a = _program(_domain()).run("g", rounds=2)
    b = _program(_domain()).run("g", rounds=2, should_stop=lambda: False, on_progress=lambda p: None)
    assert (a.tested_new, a.evaluations, [e.statement for e in a.promoted_new], a.stopped_reason) == \
        (b.tested_new, b.evaluations, [e.statement for e in b.promoted_new], b.stopped_reason)
