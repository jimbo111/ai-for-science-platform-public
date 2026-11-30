"""The parallel, content-addressed ExperimentScheduler: a scheduler over a SET of
experiments (not a for-loop over one), each a self-contained, content-addressed job.

The discovery loop and the comparison executor send every oracle call through it (the stub,
RDKit QED, shape and vina oracles alike) by wrapping the simulator in a runner. Concurrency
is a thread pool created per `run()` call inside one process; `max_concurrent` caps the
threads of that one call, not the scheduler as a whole. The cache is in-process only.

Idempotency key: the SHA-256 of a type-tagged canonical form (`canonicalize`) of the domain,
simulator id, params, prepared inputs, seed and `env_digest`. No caller sets `env_digest`, so
every experiment hashes with the default 'stub-runtime:0', and simulator configuration beyond
`simulator_id` never enters the key. `resource_caps` is deliberately excluded. An object the
canonicaliser does not know raises TypeError instead of being stringified, and `run()` turns
that into an error result for that experiment alone.
"""
from __future__ import annotations

import concurrent.futures as cf
import copy
import datetime as _dt
import enum
import fractions
import hashlib
import json
import pathlib
import threading
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Callable, Optional

# Keys used by the tagged forms below. A str-keyed dict that uses one of them is written in the
# '__dict__' pair-list form, so user data can never collide with a tagged value.
_TAGS = frozenset({"__dict__", "__bytes__", "__ndarray__", "__type__"})
_VALUE_TYPES = (Decimal, fractions.Fraction, pathlib.PurePath, _dt.date, _dt.time,
                _dt.timedelta, uuid.UUID)


def _sort_key(canonical) -> str:
    return json.dumps(canonical, sort_keys=True)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonicalize(obj):
    """Return a JSON-serialisable, type-tagged canonical form of `obj` for hashing.

    - str, bool, None, int and float pass through. A subclass is reduced to the base type's
      value through the base method (str.__str__, int.__int__, float.__float__), so a subclass
      that overrides __str__/__int__/__float__ cannot change its key.
    - A dict whose keys are all str stays an object; any other mapping becomes
      {'__dict__': [[key, value], ...]} sorted by the JSON of the canonical key, so {1: 'a'}
      and {'1': 'a'} differ and mixed key types are allowed.
    - list and tuple become lists (equivalent on purpose); set and frozenset become a list
      sorted by the JSON of each canonical element, so a set equals its sorted list and the
      order never depends on PYTHONHASHSEED (the old `sorted(o, key=str)` left ties such as
      1 and '1' in hash order).
    - bytes, bytearray and memoryview become {'__bytes__': sha256 hex}.
    - A zero-dimensional numpy datetime64/timedelta64 scalar or array (dtype kind 'M'/'m')
      becomes {'__type__': 'numpy.' + its dtype name, 'value': str(obj)}, e.g.
      'numpy.timedelta64[ns]' and '5 nanoseconds': `.item()` would drop the unit (5 ns, 5 ps
      and the int 5 would share a key) and turn NaT into None.
    - Any other zero-dimensional numpy scalar or array (duck-typed: `dtype`, empty `shape`,
      `item`) becomes its `.item()`, so np.int64(5) and 5 share a key. Any other object with `dtype`,
      `shape` and `tobytes` becomes {'__ndarray__': [dtype, shape, sha256 of the bytes]}
      (an object-dtype array hashes its `tolist()` instead).
    - Decimal, Fraction, PurePath, date/datetime/time/timedelta and UUID become
      {'__type__': qualified type name, 'value': str(obj)}; an Enum member uses its name.
    - Anything else raises TypeError naming the type (no str() fallback: str() elides the
      middle of large arrays and makes distinct objects collide).
    """
    if isinstance(obj, enum.Enum):
        t = type(obj)
        return {"__type__": f"{t.__module__}.{t.__qualname__}", "value": obj.name}
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, str):
        return str.__str__(obj)
    if isinstance(obj, int):
        return int.__int__(obj)
    if isinstance(obj, float):
        return float.__float__(obj)
    if isinstance(obj, Mapping):
        if all(isinstance(k, str) for k in obj) and not _TAGS.intersection(obj):
            return {str(k): canonicalize(v) for k, v in obj.items()}
        pairs = [[canonicalize(k), canonicalize(v)] for k, v in obj.items()]
        pairs.sort(key=lambda kv: (_sort_key(kv[0]), _sort_key(kv[1])))
        return {"__dict__": pairs}
    if isinstance(obj, (list, tuple)):
        return [canonicalize(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted((canonicalize(v) for v in obj), key=_sort_key)
    if isinstance(obj, (bytes, bytearray, memoryview)):
        return {"__bytes__": _sha256(bytes(obj))}
    if isinstance(obj, _VALUE_TYPES):
        t = type(obj)
        return {"__type__": f"{t.__module__}.{t.__qualname__}", "value": str(obj)}
    dtype, shape = getattr(obj, "dtype", None), getattr(obj, "shape", None)
    if dtype is not None and shape is not None:
        if tuple(shape) == () and getattr(dtype, "kind", None) in ("M", "m"):
            return {"__type__": f"numpy.{getattr(dtype, 'name', dtype)}", "value": str(obj)}
        if tuple(shape) == () and callable(getattr(obj, "item", None)):
            return canonicalize(obj.item())
        if getattr(dtype, "hasobject", False) and callable(getattr(obj, "tolist", None)):
            return {"__ndarray__": [str(dtype), list(shape), canonicalize(obj.tolist())]}
        if callable(getattr(obj, "tobytes", None)):
            return {"__ndarray__": [str(dtype), list(shape), _sha256(obj.tobytes())]}
    raise TypeError(f"cannot canonicalize object of type {type(obj).__module__}.{type(obj).__qualname__} "
                    "for an idempotency key")


@dataclass(frozen=True)
class Experiment:
    """One content-addressed job. The idempotency key covers domain, simulator_id, params,
    inputs, seed and env_digest; resource_caps is deliberately excluded (a resource limit
    does not change what the experiment computes)."""
    domain: str
    simulator_id: str
    params: dict
    seed: int = 0
    env_digest: str = "stub-runtime:0"          # no caller sets it; constant in practice
    inputs: dict = field(default_factory=dict)  # content of prepared input files
    resource_caps: dict = field(default_factory=dict)

    @property
    def idempotency_key(self) -> str:
        """SHA-256 of the canonical form; raises TypeError if a value cannot be canonicalised."""
        blob = json.dumps(
            canonicalize({"domain": self.domain, "sim": self.simulator_id, "params": self.params,
                          "inputs": self.inputs, "seed": self.seed, "env": self.env_digest}),
            sort_keys=True,
        )
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()


@dataclass
class ExperimentResult:
    key: str
    experiment: Experiment
    output: dict
    cached: bool = False
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.error is None


# A runner turns an Experiment into an output mapping. The discovery loop and the comparison
# executor plug their simulators (stub, RDKit QED, shape, vina) in here; a runner that returns
# anything other than a Mapping produces an error result.
Runner = Callable[[Experiment], dict]


def demo_runner(exp: Experiment) -> dict:
    """Deterministic placeholder: a stand-in 'objective' so the scheduler +
    Belief loop can be exercised end-to-end without a real simulator."""
    h = int(exp.idempotency_key[:8], 16)
    return {"objective": (h % 1000) / 1000.0}


def _copy_or_share(output):
    try:
        return copy.deepcopy(output)
    except Exception:
        return output


class ExperimentScheduler:
    """Runs a SET of experiments, optionally on a per-call thread pool, with a content-addressed
    cache of successful outputs. Within one run() call an experiment repeated in the batch runs
    once; across calls a key already cached is a hit. Failures are never cached, and two run()
    calls on the same scheduler that overlap in time can each execute the same experiment
    (the cache is checked before and after the runner, not held across it)."""

    def __init__(self, runner: Runner = demo_runner, *, max_concurrent: int = 8, parallel: bool = True):
        self.runner = runner
        self.max_concurrent = max(1, max_concurrent)
        # parallel=False runs the batch serially: a fresh ThreadPoolExecutor per run() plus
        # submit/as_completed is pure overhead for an in-process, GIL-bound runner (a cheap oracle
        # gains no parallelism from threads), ~16x the actual work per round. Threads are
        # a real win only for an I/O- or subprocess-bound oracle (vina/shape), so the DEFAULT stays
        # True; the loop flips it off when the simulator advertises `cheap`.
        self.parallel = parallel
        self._cache: dict[str, ExperimentResult] = {}
        self._lock = threading.Lock()

    def _cached(self, key: str, exp: Experiment) -> Optional[ExperimentResult]:
        c = self._cache.get(key)
        if c is None:
            return None
        # hand out a DEEP copy of the cached output: returning the cached dict by reference let a
        # caller mutating its result silently corrupt the cache for every future hit of this key.
        # deepcopy (not dict()) so a nested mutable — {"trace": [...]} — can't alias through either.
        # Only outputs that deep-copied once are cached, so this copy succeeds too.
        return ExperimentResult(key, exp, copy.deepcopy(c.output), cached=True, error=c.error)

    def _run_one(self, key: str, exp: Experiment) -> ExperimentResult:
        with self._lock:                              # check
            hit = self._cached(key, exp)
        if hit is not None:
            return hit
        try:
            out = self.runner(exp)
            if not isinstance(out, Mapping):
                raise TypeError(f"runner returned {type(out).__name__}, expected dict")
            res = ExperimentResult(key, exp, out, cached=False)
        except Exception as e:  # a failed experiment drops to error, doesn't kill the batch
            res = ExperimentResult(key, exp, {}, cached=False, error=f"{type(e).__name__}: {e}")
        # cache a private DEEP copy (the caller gets `res` itself and may mutate res.output at any
        # depth). Copy outside the lock; an output that cannot be copied is returned but not cached.
        snapshot = None
        if res.error is None:                         # never cache a (possibly transient) failure
            try:
                snapshot = copy.deepcopy(res.output)
            except Exception:
                snapshot = None
        with self._lock:                              # double-check, then act
            hit = self._cached(key, exp)
            if hit is not None:
                return hit
            if snapshot is not None:
                self._cache[key] = ExperimentResult(key, exp, snapshot, cached=False)
        return res

    def run(self, experiments: list[Experiment]) -> list[ExperimentResult]:
        """Run the batch and return one result per experiment, in input order, once the whole
        batch is done. Each key is computed once; an experiment whose key cannot be computed gets
        an 'unkeyable' error result and is not executed. Duplicate keys in one batch run exactly
        once; each later occurrence gets its own ExperimentResult (its own Experiment and a deep
        copy of the output). max_concurrent caps the threads of this call."""
        if not experiments:
            return []
        keys: list[Optional[str]] = []
        unkeyable: dict[int, ExperimentResult] = {}
        unique: dict[str, Experiment] = {}
        for i, e in enumerate(experiments):
            try:
                k = e.idempotency_key
            except Exception as exc:
                keys.append(None)
                unkeyable[i] = ExperimentResult(f"unkeyable:{i}", e, {}, cached=False,
                                                error=f"unkeyable: {type(exc).__name__}: {exc}")
                continue
            keys.append(k)
            unique.setdefault(k, e)
        done: dict[str, ExperimentResult] = {}
        if not self.parallel or self.max_concurrent <= 1 or len(unique) <= 1:
            # Serial path: an in-process runner is GIL-bound, so a thread pool adds overhead and no
            # parallelism. Results are identical; the content-addressed cache, dedup and ordering
            # are unchanged.
            for k, e in unique.items():
                done[k] = self._run_one(k, e)
        else:
            with cf.ThreadPoolExecutor(max_workers=self.max_concurrent) as ex:
                futs = {ex.submit(self._run_one, k, e): k for k, e in unique.items()}
                for fut in cf.as_completed(futs):
                    done[futs[fut]] = fut.result()
        # map back through the keys computed above (a runner may have mutated exp.params)
        out: list[ExperimentResult] = []
        seen: set[str] = set()
        for i, (e, k) in enumerate(zip(experiments, keys)):
            if k is None:
                out.append(unkeyable[i])
                continue
            res = done[k]
            if k in seen:
                res = ExperimentResult(k, e, _copy_or_share(res.output), cached=res.cached, error=res.error)
            else:
                seen.add(k)
            out.append(res)
        return out
