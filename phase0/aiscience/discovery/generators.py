"""Candidate generation (Phase 1.1) — turn ranking into search.

The base loop can only rank candidates you hand it. A `Generator` proposes NEW
candidates from the current leaders each round, so the loop *searches* chemical
space instead of ranking a fixed list. Paired with the GP surrogate (1.2), proposals
get a predicted value before any expensive evaluation — guided search.

  - `NullGenerator`           — propose nothing (rank-only; the default).
  - `StringMutationGenerator` — generic/keyless: edit leader strings (for the stub).
  - `LWEConfigMutationGenerator` — cryptanalysis (AISCI_SIM=lwe / the cryptography domain):
    move one field of an LWE attack configuration along a fixed ladder of steps, so every
    proposal is a valid, canonical config rather than text the parser rejects.
  - `SelfiesMutationGenerator`— chemistry (optional `pip install selfies`): mutate at
    the SELFIES level, so every proposal decodes to a VALID molecule (synthesizability
    still gated downstream by the simulator's validity check). The token alphabet is
    sorted, so proposals do not depend on PYTHONHASHSEED.
  - `LLMGenerator`            — LLM-proposed variations; counts failed calls in
    `errors` / `last_error` so a silent LLM outage is visible to the caller.

`build_generator` maps AISCI_GENERATE (none | mutate | llm) to one of these and raises
ValueError for any other value. Without selfies installed, chemistry mutation falls back
to string edits with a warning on stderr.
"""
from __future__ import annotations

import hashlib
import re
import string
from typing import Protocol

_ALPHABET = string.ascii_uppercase + string.digits
_MODES = ("none", "mutate", "llm")
# A bullet or enumerator is removed only when whitespace follows it, so a candidate that itself
# starts with a digit or '*' (e.g. "5555A", "1.5", "*CC") is kept whole.
_LIST_MARKER = re.compile(r"^\s*(?:[-*•]\s+|\d+[.)]\s+)?")


def _h(*parts: object) -> int:
    blob = "|".join(str(p) for p in parts).encode("utf-8")
    return int(hashlib.sha256(blob).hexdigest()[:8], 16)


class Generator(Protocol):
    name: str
    def propose(self, leaders: list[str], k: int) -> list[str]: ...


class NullGenerator:
    name = "none"

    def reset(self, seed: int = 0) -> None:
        pass

    def propose(self, leaders: list[str], k: int) -> list[str]:
        return []


class StringMutationGenerator:
    """Deterministic string edits (substitute/insert/delete) of the leaders."""
    name = "string-mutate"

    def __init__(self, alphabet: str = _ALPHABET):
        self.alphabet = alphabet
        self._counter = 0

    def reset(self, seed: int = 0) -> None:
        self._counter = seed                  # same seed -> same proposal sequence (reproducibility)

    def propose(self, leaders: list[str], k: int) -> list[str]:
        if not leaders:
            return []
        out: list[str] = []
        for j in range(k):
            self._counter += 1
            out.append(self._mutate(leaders[j % len(leaders)], self._counter))
        return out

    def _mutate(self, s: str, salt: int) -> str:
        s = s or "A"
        h = _h(s, salt)
        op, pos = h % 3, (h // 3) % len(s)
        ch = self.alphabet[(h // 9) % len(self.alphabet)]
        if op == 0:                       # substitute
            return s[:pos] + ch + s[pos + 1:]
        if op == 1:                       # insert
            return s[:pos] + ch + s[pos:]
        return (s[:pos] + s[pos + 1:]) or "A"   # delete (never empty)


class LWEConfigMutationGenerator:
    """Mutate LWE attack configurations so every proposal is a valid, canonical config.

    Generic string edits turn "n=64,h=4" into text that `lwe.parse_config` rejects, so the loop
    would drop almost every proposal. This generator moves one field at a time along a fixed ladder
    of steps, clamps the result into `lwe._BOUNDS`, keeps h <= n, and returns the canonical
    spelling, so a proposal is always a configuration the oracle can score. It proposes nothing for
    a leader that does not parse, and never returns the leader unchanged.

    Steps are multiplicative on n (dimension is explored on a log-ish scale, where the published
    attacks report their reach) and additive on h and beta.

    One field moves per proposal, except that shrinking n also lowers h when h would otherwise
    exceed it (h > n is not a configuration). Clamping to the bounds means two different steps can
    land on the same proposal, so a batch may contain fewer distinct configurations than asked for;
    the caller (`loop.py`) de-duplicates.
    """
    name = "lwe-mutate"
    _N_STEPS = (0.5, 0.75, 1.5, 2.0)
    _H_STEPS = (-2, -1, 1, 2)
    _BETA_STEPS = (-10, -5, 5, 10)

    def __init__(self):
        self._counter = 0

    def reset(self, seed: int = 0) -> None:
        self._counter = seed                  # same seed -> same proposal sequence

    def propose(self, leaders: list[str], k: int) -> list[str]:
        from .lwe import _BOUNDS, canonical_config, parse_config
        if not leaders:
            return []
        out: list[str] = []
        for j in range(k):
            self._counter += 1
            base = leaders[j % len(leaders)]
            cfg = parse_config(base)
            if cfg is None:                   # not a configuration: nothing sensible to mutate
                continue
            h_ = _h(base, self._counter)
            field = ("n", "h", "beta")[h_ % 3]
            cfg = dict(cfg)
            if field == "n":
                step = self._N_STEPS[(h_ // 3) % len(self._N_STEPS)]
                cfg["n"] = float(max(2, round(cfg["n"] * step)))
            elif field == "h":
                step = self._H_STEPS[(h_ // 3) % len(self._H_STEPS)]
                cfg["h"] = float(cfg["h"] + step)
            else:
                step = self._BETA_STEPS[(h_ // 3) % len(self._BETA_STEPS)]
                cfg["beta"] = float(cfg["beta"] + step)
            for key in ("n", "h", "beta"):
                lo, hi = _BOUNDS[key]
                cfg[key] = float(min(max(cfg[key], lo), hi))
            cfg["h"] = float(min(cfg["h"], cfg["n"]))     # h > n is invalid by construction
            # ":.0f", not ":g": these are integer-valued parameters and %g keeps only 6 significant
            # digits, so a modulus such as ML-DSA's 8380417 would silently become 8380420 and the
            # attack would run on a different problem than the one named.
            text = ",".join(f"{key}={cfg[key]:.0f}" for key in ("n", "h", "q", "beta")) \
                + f",secret={cfg['secret']}"
            proposal = canonical_config(text)
            if proposal and proposal != canonical_config(base):
                out.append(proposal)
        return out


class SelfiesMutationGenerator:
    """Mutate at the SELFIES level so every proposal is a valid molecule."""
    name = "selfies-mutate"

    def __init__(self):
        self._counter = 0

    def reset(self, seed: int = 0) -> None:
        self._counter = seed

    def propose(self, leaders: list[str], k: int) -> list[str]:
        import selfies as sf  # lazy/optional
        # the alphabet is a set of str whose iteration order follows PYTHONHASHSEED; sort it so
        # the same seed proposes the same molecules in every process (pre-registration relies on it)
        alphabet = sorted(sf.get_semantic_robust_alphabet())
        out: list[str] = []
        for j in range(k):
            base = leaders[j % len(leaders)] if leaders else None
            if not base:
                continue
            try:
                toks = list(sf.split_selfies(sf.encoder(base)))
            except Exception:
                continue
            if not toks:
                continue
            self._counter += 1
            h = _h(base, self._counter)
            pos, op = h % len(toks), (h // 7) % 2
            tok = alphabet[(h // 13) % len(alphabet)]
            if op == 0:
                toks[pos] = tok
            else:
                toks.insert(pos, tok)
            try:
                smiles = sf.decoder("".join(toks))
            except Exception:
                continue
            if smiles:
                out.append(smiles)
        return out


class LLMGenerator:
    """Propose candidates with an LLM (the AutoResearch insight: LLM-as-proposer).

    Generalizes beyond hand-coded mutation — the LLM suggests novel variations of
    the current leaders. Works with any gateway LLM (self-hosted or external);
    proposals are still validity/synthesizability-gated downstream by the loop, so
    a bad suggestion is dropped, never trusted. An LLM error returns [] so the loop
    continues, and is counted in `errors` with its message in `last_error`, so a run
    whose calls all failed is distinguishable from rank-only.
    """
    name = "llm"

    def __init__(self, llm, *, domain: str = "generic", max_tokens: int = 400):
        self.llm = llm
        self.domain = domain
        self.max_tokens = max_tokens
        self.errors = 0
        self.last_error = ""

    def reset(self, seed: int = 0) -> None:
        pass                                  # LLM proposals depend on the model, not a counter

    def propose(self, leaders: list[str], k: int) -> list[str]:
        if not leaders or k <= 0:
            return []
        what = "SMILES strings for drug-like molecules" if self.domain == "chemistry" \
            else "candidate strings"
        prompt = (
            f"Current best {what}:\n" + "\n".join(f"- {x}" for x in leaders[:5]) +
            f"\n\nPropose {k} NEW {what} that are plausible variations likely to score better. "
            "Output ONLY the candidates, one per line — no numbering, no commentary."
        )
        try:
            raw = self.llm.complete(prompt, max_tokens=self.max_tokens)
        except Exception as e:
            self.errors += 1
            self.last_error = f"{type(e).__name__}: {e}"[:200]
            return []
        seen = set(leaders)
        out: list[str] = []
        for line in (raw or "").splitlines():
            s = _LIST_MARKER.sub("", line).strip().strip("`").strip()
            if s and s not in seen:
                seen.add(s)
                out.append(s)
        return out[:k]


def _has_selfies() -> bool:
    try:
        import selfies  # noqa: F401
        return True
    except Exception:
        return False


def build_generator(settings, simulator, llm=None):
    """AISCI_GENERATE -> a generator; ValueError for a value outside none|mutate|llm.

    'llm' with a real (non-stub) LLM builds LLMGenerator, whether or not selfies is installed.
    'llm' without a real LLM warns on stderr and falls back to mutation (unlike build_verifier,
    which raises for AISCI_VERIFY=llm without a real LLM). Mutation on a chemistry oracle uses
    SELFIES edits; when selfies is missing it falls back to generic string edits with a stderr
    warning — this applies to 'mutate' and to 'llm' only when no real LLM is wired.
    """
    import sys
    mode = getattr(settings, "generate", "none")
    if mode not in _MODES:
        raise ValueError(f"AISCI_GENERATE={mode!r} is not one of {_MODES}")
    domain = getattr(simulator, "domain", "generic")
    if mode == "llm":
        if llm is None or getattr(llm, "name", "stub") == "stub":
            # no real LLM -> the stub's marker string would be parsed as a candidate and pollute the
            # pool. Warn and fall back to mutation (keyless guided search); unlike build_verifier,
            # which raises for AISCI_VERIFY=llm without a real LLM.
            print("⚠ AISCI_GENERATE=llm but no self-hosted LLM is wired — falling back to string/"
                  "SELFIES mutation (guided search without a generative model).", file=sys.stderr)
        else:
            return LLMGenerator(llm, domain=domain)
    if mode in ("mutate", "llm"):
        if domain == "cryptanalysis":
            return LWEConfigMutationGenerator()   # keyless; every proposal parses as a config
        if domain == "chemistry":
            if _has_selfies():
                return SelfiesMutationGenerator()
            print("⚠ AISCI_GENERATE={} on a chemistry oracle but `selfies` is not installed — "
                  "falling back to generic string mutation (proposals may be invalid molecules); "
                  "`pip install selfies` for SELFIES-level mutation (every proposal a valid molecule)."
                  .format(mode), file=sys.stderr)
        return StringMutationGenerator()
    return NullGenerator()
