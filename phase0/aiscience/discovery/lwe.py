"""Phase-1 LWE-cryptanalysis oracle (post-quantum research topic; see
`discoveries/pqc-ml-lattice-cryptanalysis.md` and `discoveries/pqc-research/SETUP.md`).

WHAT THIS IS
------------
A `Simulator`-protocol oracle whose "candidate" is not a molecule but an **attack
configuration** for a machine-learning attack on Learning-With-Errors (LWE) — the
hard problem under NIST's ML-KEM (Kyber) / ML-DSA (Dilithium). One `evaluate` =
"run the attack at this setting and report how much of the secret it recovered".

The research goal (reproduce-first milestone): wrap a *known* ML attack (the SALSA
family / the TAPAS toolkit) as this oracle so the platform's cost-asymmetric
active-learning loop can later MAP the boundary between "AI cracks it" and "safe"
across (dimension n, Hamming weight h, ...). See architecture/18 (cost-asymmetric
oracle) and architecture/11 A1/A2 (honesty limits).

TWO TIERS (the cost asymmetry that makes active learning worth it)
------------------------------------------------------------------
  * `true_value`  — a CHEAP analytic difficulty proxy (microseconds, no GPU).
                    Ships here as a PLACEHOLDER hardness model; the real thing is
                    the Lattice Estimator (Albrecht et al.). Used as the low-fidelity
                    screen and as the deterministic landscape the GP generalizes over.
  * `evaluate`    — one attack MEASUREMENT. There is no in-module BKZ/transformer path: with no
                    `attack_backend` (the default, and what AISCI_SIM=lwe builds) evaluate returns the
                    placeholder proxy plus noise (offline, deterministic, GPU-free) so the loop is
                    runnable and testable on a laptop TODAY. The only shipped real backend is the
                    brute-force sparse search in lwe_instance.py; plug it in via `attack_backend`.

HONESTY (architecture/11 A1)
----------------------------
A recovered secret is a DETERMINISTIC, verifiable success (plug the candidate secret
back in; the residual is small iff it's right). A *failure* is only "not cracked by
THIS attack at THIS budget" — never a proof of security. Report an empirical frontier,
never "we broke Kyber". The placeholder proxy below is NOT a validated hardness
estimate; swap in the Lattice Estimator before drawing any real conclusion.
"""
from __future__ import annotations

import math

from .simulator import _noise

# ---- attack-config parsing -------------------------------------------------
# A candidate is a compact config string, e.g.:
#     "n=80,h=3,q=3329,secret=binary,beta=30"
# Only n and h are required; the rest carry sensible LWE defaults (Kyber's q=3329). parse_config is
# NOT a canonicaliser: reordered or default-spelled strings parse to the same dict but remain distinct
# raw candidates with their own noise. Use canonical_config / LWEAttackSimulator.canonical to collapse
# spellings to one identity (the BoundaryMapper dedup and evaluate's noise key both go through it).
_SECRET_TYPES = {"binary", "ternary", "gaussian"}
_DEFAULTS = {"q": 3329.0, "secret": "binary", "beta": 20.0}

# Sane bounds for the reproduce milestone (toy/local scale). A config outside these is
# treated as invalid (dropped by the loop) rather than silently scored — the loop only
# ranks candidates it deems valid, so an out-of-range n must fail is_valid, not evaluate.
_BOUNDS = {"n": (2.0, 4096.0), "h": (0.0, 4096.0), "q": (2.0, 2.0**32), "beta": (2.0, 120.0)}


def parse_config(candidate: str) -> dict | None:
    """Parse "n=..,h=..,.." -> dict, or None if malformed / out of bounds.

    Pure and total (never raises) so it is safe to call from is_valid on arbitrary
    generator output: non-finite values (inf, nan, or an overflowing literal like 1e400) are
    rejected before the integrality test. n, h and q must be integer-valued (the backend
    truncates them, so a fractional value would describe a DIFFERENT instance than the proxy
    scores). A repeated key is rejected rather than silently taking the last occurrence.
    """
    if not candidate or not isinstance(candidate, str):
        return None
    cfg: dict = dict(_DEFAULTS)
    seen: set = set()
    for tok in candidate.split(","):
        tok = tok.strip()
        if not tok or "=" not in tok:
            return None
        key, _, val = tok.partition("=")
        key, val = key.strip().lower(), val.strip()
        if key in seen:                      # repeated key -> reject (don't silently overwrite)
            return None
        if key == "secret":
            if val.lower() not in _SECRET_TYPES:
                return None
            cfg["secret"] = val.lower()
        elif key in ("n", "h", "q", "beta"):
            try:
                f = float(val)
            except ValueError:
                return None
            if not math.isfinite(f):         # inf/nan (incl. '1e400' -> inf): reject, never raise
                return None
            if key in ("n", "h", "q") and not f.is_integer():   # must be integer-valued
                return None
            cfg[key] = f
        else:
            return None                      # unknown key -> reject (don't silently ignore)
        seen.add(key)
    if "n" not in seen or "h" not in seen:   # n and h are required
        return None
    for key, (lo, hi) in _BOUNDS.items():
        if key in cfg and not (lo <= cfg[key] <= hi):
            return None
    if cfg["h"] > cfg["n"]:                   # Hamming weight can't exceed the dimension
        return None
    return cfg


def canonical_config(candidate: str) -> str | None:
    """Canonical spelling of an accepted config, or None if `candidate` is invalid. One identity per
    instance: 'n=<int>,h=<int>' followed (in this order, only when different from the default) by
    ',q=<int>', ',secret=<s>', ',beta=<b>'. <b> is lossless: an integer-valued beta renders as an int,
    any other as repr(float), which round-trips exactly, so two distinct betas never share a spelling
    and canonical_config(canonical_config(s)) == canonical_config(s). Default omission compares the
    parsed value. So all six spellings of n=80,h=3 map to 'n=80,h=3'."""
    cfg = parse_config(candidate)
    if cfg is None:
        return None
    parts = [f"n={int(cfg['n'])}", f"h={int(cfg['h'])}"]
    if int(cfg["q"]) != int(_DEFAULTS["q"]):
        parts.append(f"q={int(cfg['q'])}")
    if cfg["secret"] != _DEFAULTS["secret"]:
        parts.append(f"secret={cfg['secret']}")
    if cfg["beta"] != _DEFAULTS["beta"]:
        b = cfg["beta"]
        parts.append(f"beta={int(b)}" if b.is_integer() else f"beta={b!r}")
    return ",".join(parts)


# ---- placeholder difficulty proxy ------------------------------------------
# NOT a validated LWE hardness estimate — a smooth, directionally-correct stand-in so
# the loop runs and the GP has something to generalize over. Replace `true_value` with
# the Lattice Estimator for real work. Directionally: crackability RISES with the BKZ
# budget beta, FALLS with dimension n and Hamming weight h (the "box" from the writeup).
_N_REF, _H_REF, _BETA_REF, _SCALE, _THRESH = 32.0, 2.5, 18.0, 1.4, 2.8
# Denser secret distributions leak a touch less per coordinate -> modest extra hardness.
_SECRET_HARDNESS = {"binary": 0.0, "ternary": 0.4, "gaussian": 0.9}


def _crack_probability(cfg: dict) -> float:
    """Placeholder P(recover the secret) in [0,1] for a config dict."""
    difficulty = (cfg["n"] / _N_REF
                  + cfg["h"] / _H_REF
                  + _SECRET_HARDNESS.get(cfg["secret"], 0.0)
                  - cfg["beta"] / _BETA_REF)
    # logistic: small difficulty -> high crack probability. math.exp raises OverflowError (not inf)
    # for arguments above ~709.78, so a very hard (in-bounds) config like n=4096,h=4096 must map to
    # ~0 crackability, not raise and lose a whole BoundaryMapper run (same guard as oracles.py).
    x = _SCALE * difficulty - _THRESH
    return 0.0 if x > 700 else 1.0 / (1.0 + math.exp(x))


class LWEAttackSimulator:
    """ML-attack-on-LWE oracle (AISCI_SIM=lwe).

    objective:
      crack — fraction of the secret recovered / crack probability, 0..1 (MAXIMIZE). NOTE: the
              maximum of this placeholder proxy is the EASIEST corner, not the boundary edge:
              true_value('n=2,h=0,beta=120') = 0.999994 against 0.815 for n=40,h=2 and 0.127 for
              n=128,h=4,beta=40. So pure maximisation hunts the most-crackable settings (SETUP.md
              line 44 labels the leader "most crackable"), not the hardest still-crackable ones.

    attack_backend (optional): a callable `backend(config: dict, *, seed: int) -> float`
      returning a recovery score in [0,1] from a REAL attack run. When None (default),
      a deterministic offline STUB is used so everything is runnable/testable without a
      GPU or any crypto dependency. Wire the real SALSA/TAPAS attack here — see
      `discoveries/pqc-research/SETUP.md`.

    difficulty_fn (optional): a callable `fn(config: dict) -> [0,1]` supplying the noiseless
      difficulty/crack-proxy used by `true_value` (and the low-fidelity screen). When None
      (default), the built-in PLACEHOLDER `_crack_probability` is used. Pass
      `EstimatorProxy().difficulty_fn()` to back it with the real Lattice Estimator
      (estimator_proxy.py) instead of the made-up model.
    """

    name = "lwe"
    domain = "cryptanalysis"
    # `kind` names what scored the candidate (surface.ORACLE_LABELS). It describes the tier that
    # actually ran: the default build has no attack backend, so both tiers are the placeholder
    # proxy. The label says so; it must never read as a hardness estimate.
    kind = "cryptanalysis"

    def __init__(self, noise: float = 0.06, attack_backend=None, difficulty_fn=None):
        self._sigma = max(0.0, noise)
        self._backend = attack_backend
        self._difficulty_fn = difficulty_fn
        # `cheap` marks an in-process oracle the scheduler runs serially (read via getattr). True only
        # when BOTH tiers are in-process: the built-in proxy true_value (no difficulty_fn subprocess)
        # AND a backend that is itself cheap (or none). An estimator-backed difficulty_fn spawns Sage,
        # so it is NOT cheap.
        self.cheap = difficulty_fn is None and (
            attack_backend is None or getattr(attack_backend, "cheap", False))
        # `measured` is True when a high-fidelity evaluate() runs a real attack rather than the
        # placeholder proxy. Read by the domain registry and the CLI to label the run honestly;
        # it says an attack ran, not that the attack is relevant to any deployed parameter set.
        self.measured = attack_backend is not None

    def canonical(self, candidate: str) -> str:
        """One identity per instance (collapses reordered / default-spelled candidates). Falls back to
        the raw input for an invalid candidate, so a canonicaliser miss never drops it."""
        return canonical_config(candidate) or candidate

    def objectives(self) -> list[str]:
        return ["crack"]

    def value_range(self, objective: str = "crack") -> tuple[float, float]:
        return (0.0, 1.0)                     # recovery fraction / crack probability

    def is_valid(self, candidate: str) -> bool:
        return parse_config(candidate) is not None

    def is_synthesizable(self, candidate: str) -> bool:
        # No "synthesis" concept for an attack config; validity IS the proposal gate.
        return self.is_valid(candidate)

    def true_value(self, candidate: str, objective: str = "crack") -> float:
        """Noiseless CHEAP proxy. Uses the injected `difficulty_fn` (e.g. the real Lattice
        Estimator) when provided, else the built-in placeholder hardness model."""
        if objective != "crack":
            raise ValueError(f"unknown objective {objective!r}; have {self.objectives()}")
        cfg = parse_config(candidate)
        if cfg is None:
            return 0.0
        if self._difficulty_fn is not None:
            return min(1.0, max(0.0, float(self._difficulty_fn(cfg))))
        return _crack_probability(cfg)

    def evaluate(self, candidate: str, *, objective: str = "crack", seed: int = 0,
                 fidelity: str | None = None) -> float:
        """One (noisy) attack measurement.

        fidelity "low"  -> cheap, NOISIER screen: always the analytic proxy (no attack run).
        fidelity "high"/None -> the real attack via `attack_backend` if provided, else the
                                proxy + noise (the offline stub). The real backend is where
                                GPU-hours are actually spent.
        """
        if objective != "crack":
            raise ValueError(f"unknown objective {objective!r}; have {self.objectives()}")
        cfg = parse_config(candidate)
        if cfg is None:
            return 0.0
        if fidelity != "low" and self._backend is not None:
            # REAL attack path (expensive). The backend owns search + verification.
            return float(self._backend(cfg, seed=seed))
        # Stub / low-fidelity screen: the (proxy or estimator-backed) difficulty + unbiased noise.
        # Key the noise on the CANONICAL spelling so reordered / default-spelled candidates get the
        # same measurement (otherwise six spellings of one config draw six different noise values).
        sigma = self._sigma * (2.0 if fidelity == "low" else 1.0)
        return self.true_value(candidate, objective) + _noise(
            self.canonical(candidate), objective, seed, sigma)
