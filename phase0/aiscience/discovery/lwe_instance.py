"""A real (if deliberately simple) LWE attack you can run offline, today.

The `LWEAttackSimulator` in `lwe.py` ships a *placeholder* difficulty proxy so the
loop is runnable with zero setup. This module provides the honest next rung: an actual
LWE instance generator, a deterministic secret-recovery verifier, and a REAL baseline
attack — brute-force search over sparse secrets. Wire `baseline_attack_backend` into the
oracle and its "crack / no-crack" verdicts are genuine cryptanalysis, not a proxy. The residual
test alone is only NECESSARY (a small residual does not prove correctness; for small q wrong
candidates pass), so the backend confirms the recovered secret against the generated one.

WHY A BRUTE-FORCE BASELINE IS THE RIGHT STARTING POINT
------------------------------------------------------
It IS the reason the "box" from the writeup exists. Recovering a secret of Hamming
weight h in dimension n by search costs ~C(n, h) candidate checks. That is cheap for
small n and sparse h (the crackable corner) and blows up combinatorially as either
grows (the safe region) — the exact boundary the research maps, reproduced here with a
real attack. It will NOT scale to NIST parameters; that ceiling is the honest point,
and it's where the fancy transformer attack (SALSA/TAPAS) and lattice reduction (fpylll)
take over (see SETUP.md). This baseline lets you reproduce a real crack on toy params
first, exactly the milestone gate.

HONESTY (architecture/11 A1)
----------------------------
A recovered secret is verified deterministically by equality with the generated secret (the
residual test is only a cheap pre-filter: small residual is necessary, not sufficient — for q <= 5
every candidate passes, at q=6 all wrong, at q=7 ~1-in-10 wrong). A failure means "not cracked by
THIS search within THIS budget" — never a proof of security. `beta` is mapped to the search budget,
so "more effort cracks more" is literally true here, mirroring the directional claim in `lwe.py`.
"""
from __future__ import annotations

import itertools
import math

# Small error magnitude: entries of e are drawn uniformly from [-_ERR_B, _ERR_B].
# Real LWE uses a narrow (e.g. centered-binomial) distribution; a tiny uniform band keeps
# the toy instance honest AND makes the residual test sharply discriminative.
_ERR_B = 2

# Position sets the sparse search checks per numpy block. Its residual array is
# block x (values per position)**k x m int64, so this bounds peak memory (about 17 MB per temporary
# for a ternary k=4 search with m=256 rows); larger blocks were no faster when measured.
_SEARCH_BLOCK = 512

# nonzero secret values by distribution (what the search enumerates over the chosen positions)
_SECRET_VALUES = {"binary": (1,), "ternary": (-1, 1)}


def _rows(n: int) -> int:
    """Number of samples m. A random residual entry lands in [-B,B] with prob ~min(1,(2B+1)/q), so a
    single WRONG candidate passes the m-row residual test with prob ~min(1,(2B+1)/q)**m. This is a
    PER-CANDIDATE rate: it is negligible only for q large relative to the band (2B+1 = 5 here) AND
    when few candidates are tried — for small q it exceeds 1 (every candidate passes) and the search
    can try up to ~600k candidates, so the baseline must confirm recovery against s_true, not trust a
    small residual alone. Bounded so matvecs stay cheap."""
    return min(max(2 * n, 40), 256)


def generate_lwe(n, h, q, secret_type, *, seed):
    """Build one LWE instance. Returns (A, b, s_true) as numpy arrays, all mod q.

    s_true has EXACTLY Hamming weight h, nonzero entries drawn from the distribution.
    Deterministic in `seed` so the whole attack is reproducible.
    """
    import numpy as np

    n, h, q = int(n), int(h), int(q)
    rng = np.random.default_rng(seed)
    m = _rows(n)
    A = rng.integers(0, q, size=(m, n), dtype=np.int64)
    s = np.zeros(n, dtype=np.int64)
    if h > 0:
        pos = rng.choice(n, size=h, replace=False)
        vals = _SECRET_VALUES.get(secret_type, (1,))
        s[pos] = rng.choice(vals, size=h)
    e = rng.integers(-_ERR_B, _ERR_B + 1, size=m, dtype=np.int64)
    b = (A @ s + e) % q
    return A, b, s


def _residual_small(A, b, s_candidate, q):
    """Deterministic residual test: is (b - A·s') mod q small in every coordinate? A small residual is
    NECESSARY but not SUFFICIENT for s' == s: for q <= 5 (band 2B+1 = 5 >= q) every candidate passes,
    and even at q=6/7 wrong candidates slip through. The true secret always passes (residual is the
    tiny noise e); callers that need certainty must compare the recovered vector with s_true."""
    import numpy as np

    r = (b - A @ s_candidate) % q
    centered = np.where(r > q // 2, r - q, r)         # map to (-q/2, q/2]
    return bool(np.all(np.abs(centered) <= _ERR_B))


def sparse_search_attack(A, b, q, secret_type, *, max_hamming, budget):
    """Recover the secret by trying all secrets of Hamming weight 0..max_hamming.

    Returns (recovered_s | None, tried). Stops and returns None once `budget` candidate
    checks are exhausted — a genuine "not cracked at this budget" outcome, not a hang.
    """
    import numpy as np

    n = A.shape[1]
    values = _SECRET_VALUES.get(secret_type)
    if values is None:                                # e.g. gaussian: this baseline doesn't handle it
        return None, 0
    # The residual b - A·s depends only on the k chosen positions, so gather those columns of A^T
    # (O(k·m), not a dense O(n·m) matvec). Candidates are checked a block of position sets at a time
    # in numpy, in the order of the plain nested loop (weight k ascending; within k, position sets in
    # itertools.combinations order, and for each set every assignment in itertools.product order),
    # so the first accepted candidate and the `tried` count are exactly the loop's.
    AT = np.ascontiguousarray(A.T)
    bq = b % q
    half = q // 2
    tried = 0
    for k in range(0, int(max_hamming) + 1):
        assignments = list(itertools.product(values, repeat=k))
        V = np.array(assignments, dtype=np.int64).reshape(len(assignments), k)    # (v, k)
        combos = itertools.combinations(range(n), k)
        while True:
            block = list(itertools.islice(combos, _SEARCH_BLOCK))
            if not block:
                break
            P = np.array(block, dtype=np.intp).reshape(len(block), k)                 # (c, k)
            if tried >= budget:
                return None, tried                    # budget exhausted -> give up (honest)
            # R[c, v] = (b - V[v] · A^T[P[c]]) mod q; flattened, row c*len(V)+v is the loop's order.
            # When k == 0 there is one empty position set and one empty assignment, so R is b mod q.
            R = (bq - np.einsum("vk,ckm->cvm", V, AT[P])) % q
            ok = np.all(np.abs(np.where(R > half, R - q, R)) <= _ERR_B, axis=2).reshape(-1)
            # The loop checks candidate i of this block iff not tried + i >= budget. That holds for a
            # prefix of the block; budget may be any number (a float, inf or nan), as in the loop.
            if not tried + len(ok) - 1 >= budget:
                allowed = len(ok)
            else:
                allowed = math.ceil(budget - tried)   # finite here: tried < budget <= tried+len-1
            hit = np.flatnonzero(ok[:allowed])
            if hit.size:
                i = int(hit[0])
                s = np.zeros(n, dtype=np.int64)       # build the dense secret only on acceptance
                s[P[i // len(V)]] = V[i % len(V)]
                return s, tried + i + 1
            if allowed < len(ok):
                return None, tried + allowed          # budget exhausted inside this block
            tried += len(ok)
    return None, tried                                # searched the whole weight<=max_hamming space


def search_space_size(n, max_hamming, secret_type) -> int:
    """Exact candidate count for weight 0..max_hamming — lets you predict feasibility (and
    is the cheap analytic quantity the low-fidelity screen could use)."""
    v = len(_SECRET_VALUES.get(secret_type, (1,)))
    return sum(math.comb(int(n), k) * v ** k for k in range(0, int(max_hamming) + 1))


# Map the config's `beta` (BKZ/effort knob) to a search budget so "more effort cracks more"
# is literally true for this baseline, matching the proxy's direction in lwe.py.
_BUDGET_PER_BETA = 5000


def baseline_attack_backend(config: dict, *, seed: int) -> float:
    """A REAL attack backend for LWEAttackSimulator(attack_backend=...).

    Generates the instance from `config` (+seed), runs the sparse search under a budget
    derived from `beta`, and returns 1.0 iff the recovered secret EQUALS the generated one,
    else 0.0. A small residual is necessary but not sufficient (for small q a wrong candidate
    passes the residual test), so recovery is confirmed against s_true here. Assumes the true
    Hamming weight h as the search ceiling — a mild baseline simplification (documented); a
    real attacker would search increasing weights until the budget runs out.
    """
    import numpy as np

    secret_type = config.get("secret", "binary")
    if secret_type not in _SECRET_VALUES:             # gaussian etc. — baseline can't; honest 0.0
        return 0.0
    budget = max(1, int(config.get("beta", 20)) * _BUDGET_PER_BETA)
    A, b, s_true = generate_lwe(config["n"], config["h"], config.get("q", 3329),
                                secret_type, seed=seed)
    recovered, _ = sparse_search_attack(A, b, int(config.get("q", 3329)), secret_type,
                                        max_hamming=int(config["h"]), budget=budget)
    return 1.0 if recovered is not None and np.array_equal(recovered, s_true) else 0.0


# In-process (no subprocess/GPU): the scheduler should run its batch serially (read via getattr).
baseline_attack_backend.cheap = True
