"""LWE-cryptanalysis oracle (AISCI_SIM=lwe): protocol conformance, config parsing,
directional 'box' shape, and end-to-end drive of the Phase-1 discovery loop.

The oracle ships a dependency-free stub backend, so these run offline (no GPU / no
crypto libs) — the same reason the platform keeps a StubSimulator.
"""
from aiscience.config import Settings
from aiscience.discovery.lwe import LWEAttackSimulator, parse_config
from aiscience.discovery.loop import DiscoveryLoop
from aiscience.discovery.simulator import build_simulator


def test_config_parsing_and_validation():
    ok = parse_config("n=80,h=3,q=3329,secret=binary,beta=30")
    assert ok == {"n": 80.0, "h": 3.0, "q": 3329.0, "secret": "binary", "beta": 30.0}
    # n and h fill defaults for the rest
    d = parse_config("n=64,h=2")
    assert d is not None and d["q"] == 3329.0 and d["secret"] == "binary" and d["beta"] == 20.0
    # malformed / out-of-contract inputs are rejected (return None), never raise
    for bad in ["", "garbage", "n=80", "h=3", "n=abc,h=3", "n=80,h=3,secret=elvish",
                "n=80,h=3,zzz=1", "n=80,h=200000", "n=8,h=20", "beta=30"]:
        assert parse_config(bad) is None, bad


def test_protocol_surface():
    sim = LWEAttackSimulator()
    assert sim.name == "lwe" and sim.domain == "cryptanalysis"
    assert sim.objectives() == ["crack"]
    assert sim.value_range("crack") == (0.0, 1.0)
    good = "n=64,h=2,beta=30"
    assert sim.is_valid(good) and sim.is_synthesizable(good)
    assert not sim.is_valid("nonsense")
    assert 0.0 <= sim.true_value(good) <= 1.0
    # invalid candidate scores 0, doesn't crash
    assert sim.true_value("nonsense") == 0.0


def test_unknown_objective_rejected():
    sim = LWEAttackSimulator()
    for call in (lambda: sim.true_value("n=64,h=2", "speed"),
                 lambda: sim.evaluate("n=64,h=2", objective="speed")):
        try:
            call()
            assert False, "expected ValueError for unknown objective"
        except ValueError:
            pass


def test_directional_box_shape():
    """Crackability must fall as dimension n and Hamming weight h rise, and rise with the
    BKZ budget beta — the 'box' from the writeup. This is the placeholder proxy's contract."""
    sim = LWEAttackSimulator()
    easy = sim.true_value("n=48,h=2,beta=30")
    harder_n = sim.true_value("n=160,h=2,beta=30")
    harder_h = sim.true_value("n=48,h=12,beta=30")
    more_bkz = sim.true_value("n=48,h=2,beta=45")
    assert easy > harder_n, "bigger n must be harder to crack"
    assert easy > harder_h, "denser secret must be harder to crack"
    assert more_bkz >= easy, "more BKZ preprocessing must not reduce crackability"
    # a clearly-easy corner is highly crackable; a clearly-hard one is not
    assert sim.true_value("n=40,h=1,beta=40") > 0.8
    assert sim.true_value("n=400,h=40,beta=20") < 0.1


def test_low_fidelity_is_noisier_screen():
    sim = LWEAttackSimulator(noise=0.1)
    base = sim.true_value("n=64,h=3,beta=25")
    hi = sim.evaluate("n=64,h=3,beta=25", seed=1, fidelity="high")
    lo = sim.evaluate("n=64,h=3,beta=25", seed=1, fidelity="low")
    # both are the proxy plus noise; low fidelity uses 2x sigma so deviates further (same seed)
    assert abs(lo - base) >= abs(hi - base)


def test_real_backend_hook_is_used_when_provided():
    calls = {}

    def fake_attack(cfg, *, seed):
        calls["cfg"] = cfg
        calls["seed"] = seed
        return 0.42                          # a "real" recovery score

    sim = LWEAttackSimulator(attack_backend=fake_attack)
    # high fidelity routes to the backend...
    assert sim.evaluate("n=64,h=3,beta=25", seed=7, fidelity="high") == 0.42
    assert calls["cfg"]["n"] == 64.0 and calls["seed"] == 7
    # ...low fidelity stays on the cheap proxy screen (no expensive backend call)
    calls.clear()
    sim.evaluate("n=64,h=3,beta=25", fidelity="low")
    assert "cfg" not in calls


def test_build_simulator_wires_lwe():
    sim = build_simulator(Settings(sim="lwe"))
    assert isinstance(sim, LWEAttackSimulator)


def test_drives_discovery_loop_end_to_end():
    """Pool-based AL over a set of attack configs: the loop must run and surface an
    easy (crackable) config as the leader over a hard one."""
    sim = LWEAttackSimulator()
    pool = [
        "n=40,h=1,beta=40",     # very easy
        "n=48,h=2,beta=35",
        "n=64,h=3,beta=30",
        "n=128,h=6,beta=25",
        "n=256,h=20,beta=20",   # far outside the box (should not win)
        "n=400,h=40,beta=20",   # clearly safe
    ]
    loop = DiscoveryLoop(simulator=sim, replicates=2)
    d = loop.run(pool, objective="crack", rounds=3, batch=3, seed0=0)
    assert d.best, "loop should produce a winner"
    assert parse_config(d.best) is not None, "winner must be a valid attack config"
    # the winner should be a genuinely crackable corner, not a safe one
    assert sim.true_value(d.best) > 0.5, f"winner {d.best!r} should be crackable"
    assert d.best not in ("n=256,h=20,beta=20", "n=400,h=40,beta=20")


# ---- No overflow, integral params, one identity per config ----------------------------

from aiscience.discovery.lwe import canonical_config


def test_in_bounds_hard_config_does_not_overflow():
    sim = LWEAttackSimulator()
    for cfg in ("n=4096,h=4096", "n=2048,h=1200"):
        v = sim.true_value(cfg)                       # before: OverflowError in math.exp
        assert 0.0 <= v <= 1e-6


_SPELLINGS = ["h=3,n=80", "n=80,h=3,q=3329", "N=80,H=3", "n=80.0,h=3",
              " n = 80 , h = 3 ", "n=80,h=3,beta=20"]


def test_spellings_canonicalise_to_one_value():
    sim = LWEAttackSimulator()
    vals = {sim.evaluate(s, seed=0) for s in _SPELLINGS}
    assert len(vals) == 1                             # before: six distinct noise draws
    assert {canonical_config(s) for s in _SPELLINGS} == {"n=80,h=3"}


def test_boundary_dedups_spellings_to_one_hypothesis():
    # boundary.py dedups by sim.canonical (as loop.py does); six spellings of one config plus a
    # distinct one => two hypotheses, not seven.
    from aiscience.discovery.boundary import BoundaryMapper
    sim = LWEAttackSimulator()
    res = BoundaryMapper(sim).map(_SPELLINGS + ["n=40,h=2"], budget=200, batch=2, seed0=0)
    assert len(res.stats) == 2


def test_parse_rejects_fractional_and_repeated_keys():
    assert parse_config("n=80.7,h=3") is None          # fractional n: backend truncates -> reject
    assert parse_config("n=80,h=3.9") is None
    assert parse_config("n=80,h=3,n=10") is None        # repeated key -> reject (not last-wins)
    assert parse_config("n=80.0,h=3") is not None       # integer-valued float still accepted


def test_cheap_flag_tracks_in_process_tiers():
    assert LWEAttackSimulator().cheap is True                               # built-in proxy, no backend
    assert LWEAttackSimulator(difficulty_fn=lambda c: 0.5).cheap is False   # estimator spawns Sage


_NON_FINITE = ["n=inf,h=3", "n=nan,h=3", "n=80,h=inf", "n=80,h=3,q=inf", "n=1e400,h=2",
               "n=80,h=3,beta=nan", "n=80,h=3,beta=-inf"]


def test_non_finite_values_are_rejected_without_raising():
    # parse_config is total: before, int(inf) raised OverflowError and int(nan) ValueError.
    sim = LWEAttackSimulator()
    for s in _NON_FINITE:
        assert parse_config(s) is None, s
        assert sim.is_valid(s) is False, s
        assert canonical_config(s) is None, s
        assert sim.canonical(s) == s                  # invalid -> raw fallback, no raise


def test_loop_survives_a_non_finite_candidate():
    d = DiscoveryLoop(simulator=LWEAttackSimulator()).run(
        ["n=80,h=3", "n=40,h=2", "n=inf,h=3"], objective="crack")
    assert d.best == "n=40,h=2"


def test_canonical_beta_is_lossless_and_idempotent():
    assert canonical_config("n=80,h=3,beta=30.0000001") != canonical_config("n=80,h=3,beta=30")
    assert canonical_config("n=80,h=3,beta=30") == "n=80,h=3,beta=30"
    near_default = canonical_config("n=80,h=3,beta=20.0000001")
    assert near_default != "n=80,h=3"                 # before: '%g' rendered it as the default
    for s in _SPELLINGS + ["n=80,h=3,beta=20.0000001", "n=80,h=3,beta=33.3333333333",
                           "n=64,h=2,q=7681,secret=ternary,beta=45.5"]:
        c = canonical_config(s)
        assert canonical_config(c) == c, s            # fixed point
        assert parse_config(c) == parse_config(s), s  # same instance, no precision lost
