"""Real (dependency-free) baseline LWE attack: instance generation, deterministic
verification, and the budget-capped sparse-secret search that reproduces the 'box'.

These are genuine cracks, not the placeholder proxy: the attack actually recovers the
secret on easy (small n, sparse h) configs and genuinely gives up on hard ones.
"""
import numpy as np

from aiscience.discovery.lwe import LWEAttackSimulator
from aiscience.discovery.loop import DiscoveryLoop
from aiscience.discovery.lwe_instance import (
    baseline_attack_backend,
    generate_lwe,
    search_space_size,
    sparse_search_attack,
    _residual_small,
)


def test_generate_is_deterministic_and_wellformed():
    A1, b1, s1 = generate_lwe(20, 2, 3329, "binary", seed=7)
    A2, b2, s2 = generate_lwe(20, 2, 3329, "binary", seed=7)
    assert np.array_equal(A1, A2) and np.array_equal(b1, b2) and np.array_equal(s1, s2)
    assert s1.shape == (20,)
    assert int((s1 != 0).sum()) == 2          # exactly Hamming weight h
    assert set(np.unique(s1)).issubset({0, 1})
    # a different seed gives a different instance
    _, _, s3 = generate_lwe(20, 2, 3329, "binary", seed=8)
    assert not np.array_equal(s1, s3)


def test_verifier_accepts_truth_rejects_wrong():
    A, b, s = generate_lwe(24, 3, 3329, "ternary", seed=1)
    assert _residual_small(A, b, s, 3329)                 # the true secret verifies
    wrong = s.copy()
    wrong[0] = (wrong[0] + 1)                             # perturb one coordinate
    assert not _residual_small(A, b, wrong, 3329)         # a wrong secret does not


def test_attack_recovers_easy_secret():
    A, b, s = generate_lwe(28, 2, 3329, "binary", seed=3)
    recovered, tried = sparse_search_attack(A, b, 3329, "binary", max_hamming=2, budget=100_000)
    assert recovered is not None
    assert np.array_equal(recovered, s)                   # exact recovery
    assert tried <= search_space_size(28, 2, "binary")


def test_attack_gives_up_under_budget():
    # a hard-ish config with a tiny budget must fail cleanly (return None), not hang
    A, b, s = generate_lwe(64, 6, 3329, "binary", seed=2)
    recovered, tried = sparse_search_attack(A, b, 3329, "binary", max_hamming=6, budget=500)
    assert recovered is None
    assert tried == 500                                   # stopped exactly at the budget


def test_search_space_size_matches_binary_and_ternary():
    # binary: sum C(n,k); ternary: sum C(n,k)*2^k
    assert search_space_size(10, 2, "binary") == 1 + 10 + 45
    assert search_space_size(10, 2, "ternary") == 1 + 10 * 2 + 45 * 4


def test_gaussian_is_declined_by_baseline():
    # the baseline can't brute-force Gaussian secrets — it must decline (0.0), not crash
    assert baseline_attack_backend({"n": 20, "h": 2, "q": 3329, "secret": "gaussian", "beta": 30}, seed=0) == 0.0


def test_backend_cracks_easy_fails_hard():
    easy = {"n": 32, "h": 1, "q": 3329, "secret": "binary", "beta": 30}
    # small beta -> small budget; weight-3 alone (C(128,3)=341k) already dwarfs it, so this
    # fails fast while still genuinely demonstrating the combinatorial wall.
    hard = {"n": 128, "h": 6, "q": 3329, "secret": "binary", "beta": 2}
    assert baseline_attack_backend(easy, seed=0) == 1.0   # real crack
    assert baseline_attack_backend(hard, seed=0) == 0.0   # combinatorially out of budget


def test_real_backend_drives_the_oracle_and_loop():
    """End-to-end: the platform loop, using the REAL attack as the oracle's high-fidelity
    backend, surfaces a genuinely crackable config over uncrackable ones."""
    sim = LWEAttackSimulator(attack_backend=baseline_attack_backend)
    pool = [
        "n=24,h=1,beta=30",     # trivially crackable
        "n=32,h=2,beta=30",     # crackable
        "n=96,h=8,beta=2",      # out of budget (small beta -> fails fast)
        "n=128,h=10,beta=2",    # far outside the box
    ]
    loop = DiscoveryLoop(simulator=sim, replicates=1)
    d = loop.run(pool, objective="crack", rounds=2, batch=2, seed0=0)
    assert d.best in ("n=24,h=1,beta=30", "n=32,h=2,beta=30")
    # a real crack scores 1.0; verify the winner actually cracks
    assert sim.evaluate(d.best, fidelity="high") == 1.0


# ---- A crack is scored only when the recovered secret IS the true one -------------------

def test_baseline_rejects_small_q_false_accepts():
    # For small q a WRONG candidate passes the residual test (band 2B+1=5 >= q), so the old backend
    # reported a crack that never happened. It must now confirm recovery against s_true -> 0.0.
    for s in range(10):
        assert baseline_attack_backend(
            {"n": 30, "h": 6, "q": 3, "secret": "binary", "beta": 2}, seed=s) == 0.0
        assert baseline_attack_backend(
            {"n": 20, "h": 4, "q": 6, "secret": "ternary", "beta": 2}, seed=s) == 0.0
    # a large-q instance still genuinely cracks (recovered == s_true)
    assert baseline_attack_backend(
        {"n": 32, "h": 1, "q": 3329, "secret": "binary", "beta": 30}, seed=0) == 1.0


def _naive_search(A, b, q, secret_type, *, max_hamming, budget):
    import itertools
    values = {"binary": (1,), "ternary": (-1, 1)}.get(secret_type)
    if values is None:
        return None, 0
    n = A.shape[1]
    tried = 0
    for k in range(0, int(max_hamming) + 1):
        for positions in itertools.combinations(range(n), k):
            for assignment in itertools.product(values, repeat=k):
                if tried >= budget:
                    return None, tried
                tried += 1
                s = np.zeros(n, dtype=np.int64)
                for p, v in zip(positions, assignment):
                    s[p] = v
                r = (b - A @ s) % q
                centered = np.where(r > q // 2, r - q, r)
                if bool(np.all(np.abs(centered) <= 2)):
                    return s, tried
    return None, tried


def test_column_gather_search_matches_naive_reference():
    # the column-gather optimisation must return the identical (recovered, tried) as a plain dense
    # matvec search, including the budget cut-off and the small-q false-accept cases.
    cases = [(200, 3, 3329, "binary"), (40, 3, 3329, "ternary"),
             (20, 4, 7, "ternary"), (30, 6, 3, "binary")]
    for (n, h, q, secret) in cases:
        for seed in range(3):
            A, b, _ = generate_lwe(n, h, q, secret, seed=seed)
            got = sparse_search_attack(A, b, q, secret, max_hamming=h, budget=3000)
            exp = _naive_search(A, b, q, secret, max_hamming=h, budget=3000)
            assert got[1] == exp[1], (n, h, q, secret, seed)
            if exp[0] is None:
                assert got[0] is None
            else:
                assert got[0] is not None and np.array_equal(got[0], exp[0])


def test_baseline_backend_is_cheap():
    assert baseline_attack_backend.cheap is True           # in-process -> scheduler runs it serially


def _loop_search(A, b, q, secret_type, *, max_hamming, budget):
    """Reference copy of the per-candidate column-gather loop that sparse_search_attack replaced
    with blocked numpy evaluation (kept to pin the order, the hit and the budget accounting)."""
    import itertools
    values = {"binary": (1,), "ternary": (-1, 1)}.get(secret_type)
    if values is None:
        return None, 0
    n = A.shape[1]
    AT = np.ascontiguousarray(A.T)
    bq = b % q
    half = q // 2
    tried = 0
    for k in range(0, int(max_hamming) + 1):
        for positions in itertools.combinations(range(n), k):
            cols = AT[list(positions)]
            for assignment in itertools.product(values, repeat=k):
                if tried >= budget:
                    return None, tried
                tried += 1
                if k == 0:
                    r = bq
                else:
                    r = (bq - np.asarray(assignment, dtype=np.int64) @ cols) % q
                centered = np.where(r > half, r - q, r)
                if bool(np.all(np.abs(centered) <= 2)):
                    s = np.zeros(n, dtype=np.int64)
                    for p, v in zip(positions, assignment):
                        s[p] = v
                    return s, tried
    return None, tried


def _same(got, exp):
    if type(got[1]) is not type(exp[1]) or got[1] != exp[1] or (got[0] is None) != (exp[0] is None):
        return False
    return got[0] is None or (got[0].dtype == exp[0].dtype and np.array_equal(got[0], exp[0]))


def test_blocked_search_matches_per_candidate_loop(monkeypatch):
    # The blocked search must return exactly the loop's (recovered, tried): same enumeration order,
    # same first hit (including small-q false accepts), and stop at exactly `budget` checks. Small
    # block sizes put block edges (and k boundaries) inside the budgets tried here.
    import aiscience.discovery.lwe_instance as li
    cases = [(n, h, q, st) for n in (6, 11) for h in (0, 1, 2, 3)
             for q in (3, 7, 97, 3329) for st in ("binary", "ternary")]
    budgets = (-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 17, 31, 64, 10_000,
               # non-int budgets behave as in the loop: a fractional budget allows ceil(budget)
               # checks, and inf / nan never exhaust it
               -0.5, 0.5, 2.5, 7.25, 100.0, np.float64(12.5), float("inf"), float("nan"))
    for block in (1, 2, 3, 512):
        monkeypatch.setattr(li, "_SEARCH_BLOCK", block)
        for (n, h, q, st) in cases:
            for seed in range(2):
                A, b, _ = generate_lwe(n, h, q, st, seed=seed)
                for budget in budgets:
                    got = sparse_search_attack(A, b, q, st, max_hamming=h, budget=budget)
                    exp = _loop_search(A, b, q, st, max_hamming=h, budget=budget)
                    assert _same(got, exp), (block, n, h, q, st, seed, budget, got, exp)
    # gaussian is not searched at all
    A, b, _ = generate_lwe(8, 1, 97, "binary", seed=0)
    assert sparse_search_attack(A, b, 97, "gaussian", max_hamming=1, budget=10) == (None, 0)


def test_blocked_search_matches_loop_at_default_block():
    # realistic sizes at the shipped block size, including budgets that end inside a block
    for (n, h, q, st) in [(32, 2, 3329, "ternary"), (48, 3, 3329, "binary"), (24, 3, 7, "ternary"),
                          (40, 2, 97, "binary")]:
        for seed in range(2):
            A, b, _ = generate_lwe(n, h, q, st, seed=seed)
            for budget in (511, 512, 513, 1023, 1024, 1025, 10_000, 511.5, 1024.0, float("inf")):
                got = sparse_search_attack(A, b, q, st, max_hamming=h, budget=budget)
                exp = _loop_search(A, b, q, st, max_hamming=h, budget=budget)
                assert _same(got, exp), (n, h, q, st, seed, budget, got, exp)
