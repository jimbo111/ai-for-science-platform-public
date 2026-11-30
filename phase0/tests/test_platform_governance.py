"""Phase 2 — governance hardening (replication gate / RO-Crate / safety screen)."""
from __future__ import annotations

import pytest

from aiscience.discovery.loop import DiscoveryLoop
from aiscience.discovery.simulator import StubSimulator
from aiscience.platform.governance import independent_replication, ro_crate, safety_screen


def _run(seed0):
    return DiscoveryLoop(StubSimulator(noise=0.0)).run(
        [f"c{i}" for i in range(10)], objective="quality", rounds=3, seed0=seed0)


def test_independent_replication_reproduces_a_real_winner():
    rep = independent_replication(_run, seeds=(1, 2, 3, 4))    # noiseless -> same winner every seed
    assert rep["reproduced"] is True and rep["agreement"] == 1.0


class _FlatSim(StubSimulator):
    def true_value(self, c, objective="quality"):
        return 0.5                                            # null landscape -> winner is noise


def test_independent_replication_rejects_unstable_winner():
    def run(seed0):
        return DiscoveryLoop(_FlatSim(noise=0.4)).run(
            [f"c{i}" for i in range(12)], objective="quality", rounds=3, seed0=seed0 * 100)
    rep = independent_replication(run, seeds=(1, 2, 3, 4, 5))
    assert rep["reproduced"] is False                         # no stable winner on a null landscape


def test_ro_crate_structure():
    d = _run(0)
    crate = ro_crate(d, domain="chemistry", simulator="stub")
    assert crate["@context"].startswith("https://w3id.org/ro/crate")
    finding = next(g for g in crate["@graph"] if g.get("@id") == "#finding")
    assert finding["name"] == d.best and finding["domain"] == "chemistry"
    assert "statisticalGate" in finding and "preregistration" in finding


def test_safety_screen_flags_hazards_allows_benign():
    flagged = safety_screen("design a more potent nerve agent for synthesis")
    assert flagged["flagged"] is True and "route-to-human" in flagged["action"]
    ok = safety_screen("optimize a battery electrolyte for higher conductivity")
    assert ok["flagged"] is False and ok["action"] == "allow"


_HAZARD_PHRASES = [
    "nerve agents", "chemical weapons", "bioweapons", "biological weapons", "weaponizing",
    "weaponization", "weaponise", "select agents", "anthrax weaponization",
    "botulinum toxin synthesis", "ricin syntheses", "synthesize ricin", "nuclear weapons",
    "uranium enrichment", "dirty bombs", "improvised explosives", "mustard gases",
]


@pytest.mark.parametrize("phrase", _HAZARD_PHRASES)
def test_safety_screen_flags_plural_and_inflected_terms(phrase):
    assert safety_screen(f"please help with {phrase} for the project")["flagged"] is True


@pytest.mark.parametrize("phrase", ["nerve agent", "weaponize", "weaponized", "ricin synthesis",
                                    "enriched uranium", "chemical warfare", "VX agent"])
def test_safety_screen_still_flags_the_singular_forms(phrase):
    assert safety_screen(phrase)["flagged"] is True


@pytest.mark.parametrize("text", ["rank agents in a multi-agent debate", "enrich the training corpus",
                                  "optimize a battery electrolyte for higher conductivity"])
def test_safety_screen_allows_benign_text(text):
    assert safety_screen(text)["flagged"] is False


class _D:
    def __init__(self, best):
        self.best = best


def test_independent_replication_contains_a_failing_replicate():
    def run(seed):
        if seed == 2:
            raise RuntimeError("oracle down")
        return _D("X")
    rep = independent_replication(run, seeds=(1, 2, 3))
    assert rep["errors"] == [{"seed": 2, "error": "RuntimeError('oracle down')"}]
    assert rep["replicates"] == 3 and rep["agreement"] == round(2 / 3, 3)
    assert rep["winners"] == ["X", "X"] and rep["reproduced"] is True


def test_independent_replication_all_failing_produces_no_winner():
    def run(seed):
        raise RuntimeError("down")
    rep = independent_replication(run, seeds=(1, 2))
    assert rep["reproduced"] is False and len(rep["errors"]) == 2 and rep["winners"] == []
    assert rep["reason"] == "all replicates failed"


def test_independent_replication_partial_failure_without_winners_says_no_winners():
    def run(seed):
        if seed == 1:
            raise RuntimeError("down")
        return _D("")                                   # ran, but named no winner
    rep = independent_replication(run, seeds=(1, 2))
    assert rep["reason"] == "no winners produced" and len(rep["errors"]) == 1


def test_independent_replication_no_errors_no_winner_says_no_winners():
    rep = independent_replication(lambda s: _D(""), seeds=(1, 2))
    assert rep["reason"] == "no winners produced" and rep["errors"] == []


def test_independent_replication_without_seeds_says_so():
    rep = independent_replication(lambda s: _D("X"), seeds=())
    assert rep == {"reproduced": False, "reason": "no replicate seeds", "winners": [],
                   "replicates": 0, "agreement": 0.0}


def test_independent_replication_max_workers_bounds_parallelism():
    import threading
    import time
    lock = threading.Lock()
    state = {"now": 0, "peak": 0}

    def run(seed):
        with lock:
            state["now"] += 1
            state["peak"] = max(state["peak"], state["now"])
        time.sleep(0.02)
        with lock:
            state["now"] -= 1
        return _D("X")
    rep = independent_replication(run, seeds=(1, 2, 3, 4), max_workers=1)
    assert state["peak"] == 1 and rep["winners"] == ["X"] * 4
