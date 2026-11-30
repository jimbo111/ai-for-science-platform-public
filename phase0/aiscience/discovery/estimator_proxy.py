"""LWE difficulty from the Lattice Estimator (Sage), used as a cheap proxy.

`lwe.py`'s built-in `true_value` is a *placeholder* difficulty model. This module replaces it
with a REAL number: the classical lattice-attack cost of the LWE instance, computed by the
Lattice Estimator (Albrecht et al.) running in a Sage conda env. `EstimatorProxy.difficulty_fn()`
returns a callable you drop into `LWEAttackSimulator(difficulty_fn=...)`.

    from .estimator_proxy import EstimatorProxy
    ep = EstimatorProxy()     # AISCI_LWE_SAGE_ENV (default pqc-sage) and
                              # AISCI_LWE_ESTIMATOR_DIR (default ~/lattice-estimator)
    sim = LWEAttackSimulator(difficulty_fn=ep.difficulty_fn())

Limit (architecture/11 A1): the estimator measures the cost of the best known *classical*
lattice attack (primal uSVP / BKZ), not the ML/transformer attack and not our brute-force
baseline. So it is a principled *difficulty* signal (intrinsic hardness of the instance), and a
legitimate cheap screen that correlates with crackability, but it does not *predict* any specific
attack's success. The `bits` it returns are real; turning them into a [0,1] "crack proxy" against a
reference budget is a stated modeling choice. Difficulty depends on (n, h, q, secret) only — not on
`beta` (the estimator optimises its own block size), so the proxy varies with dimension/secret, not
with our attack's effort knob.

PERFORMANCE. Sage startup is ~15s but each estimate is ~0.04s. bits() batches a whole LIST of configs
into ONE subprocess and caches by (n, h, q, secret). difficulty_fn, however, calls bits([cfg]) one
config at a time, so each uncached config would start its own Sage — call warm(candidates) to prime the
whole pool in one subprocess first; reads are then free. A failed index is left UNCACHED (retried on
the next call); after two consecutive runs that yield nothing the proxy marks itself unavailable and
stops spawning. When the estimator is unavailable, crack_proxy falls back to lwe._crack_probability
(which DOES depend on beta, unlike the estimator) unless strict=True, which raises instead.
"""
from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import threading

_DEFAULT_ENV = os.environ.get("AISCI_LWE_SAGE_ENV", "pqc-sage")
_DEFAULT_DIR = os.environ.get("AISCI_LWE_ESTIMATOR_DIR",
                              os.path.expanduser("~/lattice-estimator"))
_RESULT_RE = re.compile(r"^RESULT\s+(\d+)\s+(nan|-?inf|-?[0-9.]+)\s*$", re.MULTILINE)
_ATTACKS = {"usvp", "bdd", "hybrid"}


def _key(cfg: dict) -> tuple:
    # bits depend only on the instance shape, not on beta (attacker effort)
    return (int(cfg["n"]), int(cfg["h"]), int(cfg.get("q", 3329)), cfg.get("secret", "binary"))


def _xs_expr(secret: str, h: int, n: int) -> str:
    if secret == "binary":
        return f"ND.SparseBinary({h}, n={n})"
    if secret == "ternary":
        # SparseTernary(p, m, n) has p entries +1 and m entries -1 (total weight h), not 2h. The
        # +1/-1 split of generate_lwe is random, so ceil(h/2) / floor(h/2) is the nearest fixed-weight
        # description (upstream main semantics).
        return f"ND.SparseTernary({h - h // 2}, {h // 2}, n={n})"
    return "ND.DiscreteGaussian(3.0)"          # gaussian: dense secret, h ignored


def build_sage_script(configs, *, sigma_e: float, attack: str) -> str:
    """Emit a Sage script that prints 'RESULT <i> <log2(rop)>' (or 'nan') per config."""
    lines = ["from estimator import *",
             "from estimator.lwe_parameters import LWEParameters",
             "import math"]
    for i, cfg in enumerate(configs):
        xs = _xs_expr(cfg.get("secret", "binary"), int(cfg["h"]), int(cfg["n"]))
        lines += [
            "try:",
            f"    _p = LWEParameters(n={int(cfg['n'])}, q={int(cfg.get('q', 3329))}, "
            f"Xs={xs}, Xe=ND.DiscreteGaussian({sigma_e}))",
            f"    _r = LWE.primal_{attack}(_p)",
            f"    print('RESULT {i} %.6f' % math.log2(float(_r['rop'])))",
            "except Exception as _e:",
            f"    print('RESULT {i} nan')",
        ]
    return "\n".join(lines)


def parse_results(text: str) -> dict:
    """Parse 'RESULT <i> <bits|nan|inf>' lines into {index: float|None}. 'nan' -> None (a failed
    estimate), 'inf' -> math.inf (an unbounded/intractable cost)."""
    out: dict[int, float | None] = {}
    for m in _RESULT_RE.finditer(text or ""):
        idx = int(m.group(1))
        val = m.group(2)
        out[idx] = None if val == "nan" else float(val)   # float("inf")/float("-inf") handle inf
    return out


def bits_to_crack_proxy(bits: float, *, budget_bits: float, scale: float) -> float:
    """Map real classical-hardness `bits` to a [0,1] crack proxy against a reference budget:
    crackable when hardness < budget. Logistic; the bits are real, the squash is the model.
    A very hard (or infinite) hardness must map to ~0, not raise OverflowError in math.exp."""
    x = scale * (bits - budget_bits)
    return 0.0 if x > 700 else 1.0 / (1.0 + math.exp(x))


class EstimatorProxy:
    def __init__(self, *, sage_env: str = _DEFAULT_ENV, estimator_dir: str = _DEFAULT_DIR,
                 attack: str = "usvp", sigma_e: float = 1.5,
                 budget_bits: float = 45.0, scale: float = 0.5, timeout: int = 300,
                 strict: bool = False):
        # Validate the parameters that are interpolated into the generated Sage script: an unknown
        # attack would emit LWE.primal_<typo> (fails silently to nan), and a non-numeric sigma_e is a
        # Sage-injection vector. A typo must never silently change what runs.
        if attack not in _ATTACKS:
            raise ValueError(f"unknown attack {attack!r}; have {sorted(_ATTACKS)}")
        sigma_e = float(sigma_e)                       # raises ValueError on a non-numeric string
        if not (math.isfinite(sigma_e) and sigma_e > 0):
            raise ValueError(f"sigma_e must be finite and > 0; got {sigma_e!r}")
        self._env = sage_env
        self._dir = estimator_dir
        self._attack = attack
        self._sigma_e = sigma_e
        self._budget_bits = budget_bits
        self._scale = scale
        self._timeout = timeout
        self._strict = strict
        self._cache: dict[tuple, float | None] = {}
        self._lock = threading.Lock()                  # the scheduler calls difficulty_fn from threads
        self.source: dict[tuple, str] = {}             # key -> "estimator" | "placeholder"
        self.last_error: str | None = None
        self._failures = 0                             # consecutive runs that yielded nothing
        self._unavailable = False                      # set after _MAX_FAILURES empty runs

    @staticmethod
    def available(sage_env: str = _DEFAULT_ENV, estimator_dir: str = _DEFAULT_DIR) -> bool:
        """True iff conda + the sage env + the estimator dir are all present (cheap checks)."""
        if not shutil.which("conda") or not os.path.isdir(estimator_dir):
            return False
        try:
            envs = subprocess.run(["conda", "env", "list"], capture_output=True,
                                  text=True, timeout=30).stdout
        except Exception:
            return False
        return any(line.split() and line.split()[0] == sage_env for line in envs.splitlines())

    _MAX_FAILURES = 2                           # consecutive empty runs before giving up

    def bits(self, configs) -> list:
        """Real classical-attack cost in bits (log2 rop) per config; None on failure. Batched + cached.
        The whole miss-detect / run / cache-fill is done under one lock so concurrent callers for the
        same uncached key cause exactly one subprocess."""
        with self._lock:
            need = [c for c in configs if _key(c) not in self._cache]
            if need:
                self._run(need)
            return [self._cache.get(_key(c)) for c in configs]

    def _run(self, configs) -> None:
        if self._unavailable:                  # already given up -> don't spawn; leave all uncached
            return
        script = build_sage_script(configs, sigma_e=self._sigma_e, attack=self._attack)
        text = ""
        try:
            proc = subprocess.run(["conda", "run", "-n", self._env, "sage", "-c", script],
                                  cwd=self._dir, capture_output=True, text=True, timeout=self._timeout)
            text = proc.stdout or ""
            if proc.returncode != 0:
                self.last_error = f"sage exited {proc.returncode}: {(proc.stderr or '')[-200:]}"
        except subprocess.TimeoutExpired as e:
            out = e.stdout                      # partial output captured before the timeout
            text = out.decode("utf-8", "replace") if isinstance(out, (bytes, bytearray)) else (out or "")
            self.last_error = f"timeout after {self._timeout}s"
        except Exception as e:                  # unavailable (no conda / bad dir / ...) -> graceful
            text = ""
            self.last_error = f"{type(e).__name__}: {e}"
        parsed = parse_results(text)
        # Cache only indices actually present in the output (a 'nan' line caches None). Absent indices
        # are left uncached so the next call retries them instead of pinning a transient failure.
        for i, cfg in enumerate(configs):
            if i in parsed:
                self._cache[_key(cfg)] = parsed[i]
        if parsed:
            self._failures = 0
        else:
            self._failures += 1
            if self._failures >= self._MAX_FAILURES:
                self._unavailable = True

    def crack_proxy(self, cfg: dict) -> float:
        """[0,1] crack proxy from real estimator bits; falls back to the placeholder if unavailable
        (or raises when strict). Records which source produced each value for summary()."""
        key = _key(cfg)
        b = self.bits([cfg])[0]
        if b is None:
            if self._strict:
                raise RuntimeError(
                    f"estimator unavailable for {key}; last_error={self.last_error}")
            self.source[key] = "placeholder"
            from .lwe import _crack_probability          # lazy: graceful degradation (depends on beta)
            return _crack_probability(cfg)
        self.source[key] = "estimator"
        return bits_to_crack_proxy(b, budget_bits=self._budget_bits, scale=self._scale)

    def warm(self, candidates) -> None:
        """Prime the cache for a whole candidate pool in ONE subprocess (difficulty_fn is per-config,
        so warm first to avoid one Sage startup per config). Non-config strings are skipped."""
        from .lwe import parse_config               # lazy (avoids an import cycle)
        cfgs = [c for c in (parse_config(s) for s in candidates) if c is not None]
        if cfgs:
            self.bits(cfgs)

    def summary(self) -> dict:
        """Counts per source, the last error, and availability, for the run report."""
        from collections import Counter
        return {"sources": dict(Counter(self.source.values())),
                "cached": len(self._cache), "last_error": self.last_error,
                "unavailable": self._unavailable}

    def difficulty_fn(self):
        """Callable cfg -> [0,1] for LWEAttackSimulator(difficulty_fn=...)."""
        return lambda cfg: self.crack_proxy(cfg)
