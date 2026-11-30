"""The hypothesis ledger — the shared world model of the research program.

Every hypothesis the system ever generates lands here with its lineage (parent, op),
its experimental design hash, its test outcome and a status, so that:

  - agents coordinate through ONE structured state (Kosmos / EvoScientist pattern)
    instead of passing prose around;
  - duplicates are caught before they spend oracle budget (MAST "step repetition");
  - false discovery is controlled over the stream of tested hypotheses with
    Benjamini-Hochberg, not per analysis: each `apply_fdr` call recomputes BH over every
    p-value recorded so far (architecture 11 §A2), so a campaign that tests 200
    hypotheses cannot call "the 10 that happened to hit p<0.05" supported;
  - `promote` is a separate step that requires a 'supported' status AND a recorded
    held-out replication with holdout_p <= holdout_alpha, so BH significance alone never
    makes a "discovery".

Promotion is decided at the round it happens and never revisited: a promoted entry stays
'promoted' when a later, larger stream no longer BH-rejects it. `bh_significant` records the
current stream verdict, and `summary()` lists such entries separately
('promoted_not_significant') instead of as supported. With valid p-values it is the held-out
replication, not the stream BH, that bounds false promotions.

Statuses: proposed -> duplicate | untestable | designed -> tested -> supported |
unsupported -> promoted | refuted (the research program also marks a 'designed' entry
'untestable' when the oracle repeatedly could not evaluate it).  "unsupported" = not
BH-significant (failing to reject H0 is NOT a refutation); "refuted" = failed its held-out
replication. 'refuted', 'duplicate', 'untestable' and 'promoted' are terminal: `apply_fdr`
never rewrites them. Besides the entries the file holds `meta`, a free-form dict for facts
about the whole stream (the research program binds its FDR levels there). Stdlib only; JSON.
"""
from __future__ import annotations

import hashlib
import json
import math
import numbers
import os
import re
import tempfile
import time
import unicodedata
from contextlib import contextmanager
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Callable, Optional

try:                                   # advisory file lock for save(); absent on Windows
    import fcntl
except ImportError:                    # pragma: no cover - POSIX test hosts always have it
    fcntl = None

STATUSES = ("proposed", "duplicate", "untestable", "designed", "tested", "supported", "unsupported",
            "refuted", "promoted")
# statuses apply_fdr never rewrites (their p, if any, stays in the BH family)
_STICKY = ("refuted", "duplicate", "untestable")
_NONFINITE_NOTE = "non-finite p recorded as 1.0 (no evidence)"


class LedgerError(ValueError):
    """A ledger file that cannot be read as a ledger (the message names the file)."""


class LedgerConflict(RuntimeError):
    """The ledger file changed on disk since this ledger read it; saving would erase the
    other writer's entries, so nothing was written."""


def _check_level(name: str, value) -> float:
    """Validate an FDR level / alpha: a real number (Python or numpy; booleans rejected)
    strictly between 0 and 1, returned as a float."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real) or not 0.0 < float(value) < 1.0:
        raise ValueError(f"{name} must be a number strictly between 0 and 1 (got {value!r})")
    return float(value)


def _umask() -> int:
    """The process umask, read without changing it where /proc allows (os.umask can only be
    read by setting it, which races with other threads creating files)."""
    try:
        with open("/proc/self/status", encoding="ascii") as f:
            for line in f:
                if line.startswith("Umask:"):
                    return int(line.split()[1], 8)
    except (OSError, ValueError, IndexError):
        pass
    mask = os.umask(0o022)
    os.umask(mask)
    return mask


def benjamini_hochberg(pvalues: list[float], q: float = 0.1) -> list[bool]:
    """Reject H_i (True) for the BH procedure at FDR level q (0<q<1). Order-preserving and
    order-independent. Delegates to `discovery.governance.benjamini_hochberg` (one BH in the
    code base; that module is stdlib-only), which treats non-numeric or non-finite p as 1.0."""
    q = _check_level("q", q)
    from ..discovery.governance import benjamini_hochberg as _bh
    return _bh(pvalues, q=q)


_END_PUNCT = ".;:!?"


def _norm(text: str) -> str:
    """Identity text of a statement: NFKC, whitespace collapsed, trailing sentence punctuation
    dropped, and purely alphabetic tokens case-folded. Tokens holding digits, signs, operators
    or brackets (SMILES, numbers, '>', 'IL-6') are kept exactly, so 'Dose 1.5 mg' and
    'Dose 15 mg', or 'c1ccccc1' and 'C1CCCCC1', stay different."""
    toks = unicodedata.normalize("NFKC", text).split()
    while toks:
        last = toks[-1].rstrip(_END_PUNCT)
        if last:
            toks[-1] = last
            break
        toks.pop()
    return " ".join(t.casefold() if t.isalpha() else t for t in toks)


def _legacy_norm(text: str) -> str:
    """The normalization ids were derived from before `_norm` (kept so a resumed ledger written
    with the old ids still recognises a re-proposed statement)."""
    return re.sub(r"[^a-z0-9 ]+", "", text.lower()).strip()


def _hid(ntext: str, key: Optional[str]) -> str:
    return "h:" + hashlib.sha256(f"{ntext}|{key}".encode()).hexdigest()[:12]


def _claim_key(claim: Optional[dict]) -> Optional[str]:
    if not claim:
        return None
    # direction matters (one-sided tests): A>B and B>A are different hypotheses;
    # arm ORDER within a group does not.
    return json.dumps({"kind": claim.get("kind"), "domain": claim.get("domain"),
                       "objective": claim.get("objective"),
                       "arms": sorted(str(a) for a in claim.get("arms", [])),
                       "controls": sorted(str(a) for a in claim.get("controls", [])),
                       "feature": claim.get("feature"),
                       "replicates": claim.get("replicates")}, sort_keys=True)   # a refinement is a new design


def _unit(v) -> list[float]:
    """`v` as a list of floats scaled to unit length (a zero vector stays zero), so the cosine of
    two such vectors is their dot product."""
    v = [float(x) for x in v]
    norm = math.sqrt(sum(x * x for x in v)) or 1e-12
    return [x / norm for x in v]


def _dot(a, b) -> float:
    return sum(x * y for x, y in zip(a, b))


def _finite_or_none(x) -> Optional[float]:
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def _finite_means(means) -> dict:
    """{arm: float(mean)} for the finite means in `means` (None -> {}); a value that is not a
    number raises (TypeError/ValueError), like the other record_* arguments."""
    out = {}
    for arm, v in dict(means or {}).items():
        fv = _finite_or_none(v)
        if fv is not None:
            out[str(arm)] = fv
    return out


@dataclass
class LedgerEntry:
    id: str
    statement: str
    claim: Optional[dict] = None
    status: str = "proposed"
    round: int = 0
    parent: Optional[str] = None
    op: str = "generate"                      # generate | domain | evolve | refine
    p: Optional[float] = None
    effect: Optional[float] = None
    n: int = 0
    design_hash: str = ""
    holdout_p: Optional[float] = None         # falsification-first: p on held-out seeds (None = not yet run)
    arm_mean: Optional[float] = None          # observed mean of the treatment arm (comparable to campaign means)
    supporting: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    created: float = field(default_factory=time.time)
    bh_significant: Optional[bool] = None     # stream BH verdict at the last apply_fdr (None = never computed)
    # replicates of the pre-registered design (set when it is designed; None in older files), so a
    # resumed run rebuilds the registered design rather than one at its own replicate setting
    design_replicates: Optional[int] = None
    # finite mean of each treatment arm in the screening run and in the held-out replication
    # (empty in older files and when nothing was measured)
    arm_means: dict = field(default_factory=dict)
    holdout_arm_means: dict = field(default_factory=dict)
    # name of the oracle (simulator) that ran the screening test ('' = not recorded: untested, or
    # an older file). Not part of the claim, the id or the design hash.
    oracle: str = ""


# LedgerEntry's fields in declaration order: save() writes each entry with these keys in this
# order (the same dict asdict gives), and load() rejects any other key.
_FIELD_ORDER = tuple(f.name for f in fields(LedgerEntry))
_FIELDS = set(_FIELD_ORDER)


def _entry_json(e: LedgerEntry) -> dict:
    """`e` as a JSON-ready dict: the same keys, order and values as dataclasses.asdict(e),
    without asdict's deep copy of every nested dict and list (the values are plain JSON data
    and are only serialized), which made each per-round save's serialization about 3x slower."""
    return {name: getattr(e, name) for name in _FIELD_ORDER}


class HypothesisLedger:
    def __init__(self, *, embed: Callable[[list[str]], list[list[float]]] | None = None,
                 dedup_cosine: float = 0.92):
        self.entries: dict[str, LedgerEntry] = {}     # insertion order = save order
        self._embed = embed
        self.dedup_cosine = dedup_cosine
        self._vecs: dict[str, list[float]] = {}       # id -> unit-length embedding (free text only)
        # dedup indexes over `entries`, kept by add() and load() and rebuilt by _sync_index() when
        # `entries` was changed directly: insertion position, claim key per id, ids by claim key,
        # ids by normalized text (all entries / free-text entries only), free-text ids in order.
        # They hold duplicates too; lookups skip entries whose status is 'duplicate' at that time.
        self._pos: dict[str, int] = {}
        self._keys: dict[str, Optional[str]] = {}
        self._by_key: dict[str, list[str]] = {}
        self._by_text: dict[str, list[str]] = {}
        self._by_free_text: dict[str, list[str]] = {}
        self._free: list[str] = []
        # free-form, JSON-able facts about the whole stream, saved under 'meta' (e.g. the
        # research program binds the FDR level here: meta['fdr'] = {'q', 'holdout_alpha'})
        self.meta: dict = {}
        # conflict detection: the file this ledger was read from / last wrote, and the sha256 of
        # its bytes then (None = the file did not exist). Unbound until load/open/first save.
        self._bound_path: Optional[str] = None
        self._bound_hash: Optional[str] = None

    # ---- mutation ----
    def add(self, statement: str, *, claim: dict | None = None, round: int = 0,
            parent: str | None = None, op: str = "generate", supporting: list | None = None) -> LedgerEntry:
        """Record a proposed hypothesis and return its entry. The same hypothesis again (same
        normalized statement and claim key) returns the existing entry unchanged; a duplicate of
        an active entry (see _lookup_duplicate) is stored with status 'duplicate' and that entry as
        parent. When the embedder fails, the entry carries a note and only exact dedup applied."""
        ntext = _norm(statement)
        if not any(ch.isalnum() for ch in ntext):
            raise ValueError("a hypothesis needs a non-empty statement")
        key = _claim_key(claim)
        hid = _hid(ntext, key)
        if hid in self.entries:                       # the same hypothesis again: unchanged
            return self.entries[hid]
        self._sync_index()
        lid = _hid(_legacy_norm(statement), key)
        legacy = self.entries.get(lid)
        if legacy is not None and self._keys.get(lid) == key and _norm(legacy.statement) == ntext:
            return legacy                             # same hypothesis, stored under its pre-_norm id
        entry = LedgerEntry(hid, statement, claim, round=round, parent=parent, op=op,
                            supporting=list(supporting or []))
        dup, vec, note = self._lookup_duplicate(statement, key, ntext)
        if note:
            entry.notes.append(note)
        if dup is not None:
            entry.status, entry.parent = "duplicate", dup.id
            entry.notes.append(f"duplicate of {dup.id}")
        elif vec is not None:
            self._vecs[hid] = vec
        self.entries[hid] = entry
        self._index_entry(hid, key, ntext)
        return entry

    def _index_entry(self, hid: str, key: Optional[str], ntext: str) -> None:
        self._pos[hid] = len(self._pos)
        self._keys[hid] = key
        self._by_text.setdefault(ntext, []).append(hid)
        if key is None:
            self._by_free_text.setdefault(ntext, []).append(hid)
            self._free.append(hid)
        else:
            self._by_key.setdefault(key, []).append(hid)

    def _sync_index(self) -> None:
        """Rebuild the dedup indexes when `entries` no longer matches them (an entry inserted or
        removed directly rather than through add/load)."""
        if len(self._pos) == len(self.entries) and (
                not self.entries or next(reversed(self.entries)) in self._pos):
            return
        self._pos, self._keys, self._by_key = {}, {}, {}
        self._by_text, self._by_free_text, self._free = {}, {}, []
        for hid, e in self.entries.items():
            self._index_entry(hid, _claim_key(e.claim), _norm(e.statement))
        self._vecs = {h: v for h, v in self._vecs.items() if h in self.entries}

    def _first_active(self, ids) -> Optional[str]:
        for hid in ids:
            e = self.entries.get(hid)
            if e is not None and e.status != "duplicate":
                return hid
        return None

    def _find_duplicate(self, statement: str, claim: dict | None = None) -> Optional[LedgerEntry]:
        """The active entry `statement` (with `claim`) would duplicate, or None (see
        _lookup_duplicate; an embedder failure counts as no embedding match)."""
        return self._lookup_duplicate(statement, _claim_key(claim), _norm(statement))[0]

    def _lookup_duplicate(self, statement: str, key: Optional[str],
                          ntext: str) -> tuple[Optional[LedgerEntry], Optional[list], Optional[str]]:
        """(earliest active entry the new hypothesis duplicates or None, the new statement's
        unit embedding when one was computed, a note when embedding dedup failed).

        Exact rule: two structured claims are the same hypothesis only by claim key (their
        statements can normalize alike while the claims differ: SMILES case, stereo marks);
        any other pair compares normalized statements. Embedding dedup is for FREE TEXT only:
        structured claims have exact keys, and two different SMILES comparisons can look >0.9
        similar to a text embedder. It makes at most one embed call: the new statement plus
        every active free-text entry without a cached vector."""
        self._sync_index()
        if key is not None:
            found = [self._first_active(self._by_key.get(key, ())),
                     self._first_active(self._by_free_text.get(ntext, ()))]
        else:
            found = [self._first_active(self._by_text.get(ntext, ()))]
        found = [h for h in found if h is not None]
        if found:
            return self.entries[min(found, key=self._pos.__getitem__)], None, None
        if key is not None or self._embed is None:
            return None, None, None
        active = [h for h in self._free if self.entries[h].status != "duplicate"]
        if not active:
            return None, None, None           # the new vector is computed later, with the next batch
        missing = [h for h in active if h not in self._vecs]
        try:
            vecs = [_unit(v) for v in self._embed([statement] + [self.entries[h].statement for h in missing])]
            if len(vecs) != 1 + len(missing):
                raise ValueError(f"embedder returned {len(vecs)} vectors for {1 + len(missing)} texts")
        except Exception as exc:                  # an embedder outage costs dedup quality, not the run
            return None, None, f"embedding dedup unavailable: {type(exc).__name__}"
        self._vecs.update(zip(missing, vecs[1:]))
        v = vecs[0]
        for h in active:
            if _dot(v, self._vecs[h]) >= self.dedup_cosine:
                return self.entries[h], v, None
        return None, v, None

    def mark(self, hid: str, status: str, note: str = "") -> None:
        """Set a status by hand. 'supported' and 'promoted' are refused: only `apply_fdr` and
        `promote` (which checks the held-out replication) set them."""
        if status not in STATUSES:
            raise ValueError(f"unknown status {status!r}")
        if status in ("supported", "promoted"):
            raise ValueError(f"status {status!r} is set only by apply_fdr/promote, not by mark")
        e = self.get(hid)
        e.status = status
        if note:
            e.notes.append(f"{status}: {note}")

    @staticmethod
    def _p_value(e: LedgerEntry, p, what: str) -> float:
        p = float(p)
        if not math.isfinite(p):
            e.notes.append(f"{what}: {_NONFINITE_NOTE}")
            return 1.0
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"{what} p-value must lie in [0, 1] (got {p!r})")
        return p

    def record_test(self, hid: str, *, p: float, effect: float, n: int, design_hash: str,
                    arm_mean: float | None = None, arm_means: dict | None = None,
                    oracle: str = "") -> None:
        """Record the screening test. An entry is tested once (a re-test is a new entry with its
        own design, as refinement does). A non-finite p is stored as 1.0 with a note; a
        non-finite effect or arm_mean is stored as None, and non-finite values in `arm_means`
        (each treatment arm's mean) are dropped. `oracle` names the simulator that ran the
        test (stored when non-empty). Every argument is converted and checked before any
        field changes, so a bad value leaves the entry untouched."""
        if not isinstance(oracle, str):
            raise ValueError(f"oracle must be a string (got {oracle!r})")
        e = self.get(hid)
        if e.p is not None:
            raise ValueError(f"{hid} already has a test result (p={e.p}); a re-test is a new entry")
        n_i = int(n)
        if n_i < 0:
            raise ValueError(f"n must be >= 0 (got {n!r})")
        pf = float(p)
        if math.isfinite(pf) and not 0.0 <= pf <= 1.0:
            raise ValueError(f"test p-value must lie in [0, 1] (got {pf!r})")
        eff = _finite_or_none(effect)
        mean = _finite_or_none(arm_mean) if arm_mean is not None else e.arm_mean
        per_arm = _finite_means(arm_means) if arm_means is not None else e.arm_means
        e.p = self._p_value(e, pf, "test")
        e.effect, e.n, e.design_hash, e.arm_mean = eff, n_i, design_hash, mean
        e.arm_means = per_arm
        if oracle:
            e.oracle = oracle
        e.status = "tested"

    def record_holdout(self, hid: str, *, p: float, arm_means: dict | None = None) -> None:
        """Held-out-seed replication outcome (the falsification attempt). A non-finite p is
        stored as 1.0 with a note, so it fails the replication. `arm_means` (each treatment
        arm's held-out mean; non-finite values dropped) is stored when given."""
        e = self.get(hid)
        pf = float(p)
        if math.isfinite(pf) and not 0.0 <= pf <= 1.0:
            raise ValueError(f"holdout p-value must lie in [0, 1] (got {pf!r})")
        per_arm = _finite_means(arm_means) if arm_means is not None else e.holdout_arm_means
        e.holdout_p = self._p_value(e, pf, "holdout")
        e.holdout_arm_means = per_arm

    def apply_fdr(self, q: float = 0.1, *, holdout_alpha: float = 0.05) -> list[str]:
        """Benjamini-Hochberg over every entry with a p-value, recomputed on the stream as it
        stands now, and returns the ids that are BH-significant and 'supported' or 'promoted'.

        Every tested entry gets `bh_significant` set to the current verdict. Statuses:
          - 'refuted', 'duplicate' and 'untestable' are kept (their p stays in the BH family);
          - 'promoted' is kept even when BH no longer rejects it (promotions are irrevocable
            decisions made against the stream as it stood at that round; summary() lists
            such entries as 'promoted_not_significant', not as supported);
          - an entry whose held-out replication failed (not holdout_p <= holdout_alpha)
            becomes 'refuted' and stays refuted under any later alpha;
          - every other tested entry becomes 'supported' or 'unsupported'."""
        q = _check_level("q", q)
        holdout_alpha = _check_level("holdout_alpha", holdout_alpha)
        tested = [e for e in self.entries.values() if e.p is not None]
        rej = benjamini_hochberg([e.p for e in tested], q=q)
        sig = []
        for e, r in zip(tested, rej):
            e.bh_significant = bool(r)
            if e.status in _STICKY:
                continue
            if e.status == "promoted":
                if r:
                    sig.append(e.id)
                continue
            if e.holdout_p is not None and not (e.holdout_p <= holdout_alpha):
                e.status = "refuted"
                continue
            e.status = "supported" if r else "unsupported"
            if r:
                sig.append(e.id)
        return sig

    def promote(self, hid: str, *, reason: str, holdout_alpha: float = 0.05) -> None:
        """Promote a 'supported' entry whose held-out replication passed (holdout_p <= holdout_alpha)."""
        holdout_alpha = _check_level("holdout_alpha", holdout_alpha)
        e = self.get(hid)
        if e.status != "supported":
            raise ValueError(f"only a 'supported' hypothesis can be promoted (got {e.status!r})")
        if e.holdout_p is None or not (e.holdout_p <= holdout_alpha):
            raise ValueError(f"promotion needs a passed held-out replication "
                             f"(holdout_p={e.holdout_p!r}, alpha={holdout_alpha})")
        e.status = "promoted"
        e.notes.append(f"promoted: {reason}")

    # ---- queries ----
    def get(self, hid: str) -> LedgerEntry:
        return self.entries[hid]

    def active(self) -> list[LedgerEntry]:
        return [e for e in self.entries.values() if e.status != "duplicate"]

    def by_status(self, *statuses: str) -> list[LedgerEntry]:
        return [e for e in self.entries.values() if e.status in statuses]

    def superseded_ids(self) -> dict[str, str]:
        """{parent id: child id} for every entry superseded by a refinement: the parent of an
        entry with op 'refine' whose status is not 'duplicate' or 'untestable' (the latest such
        child when there are several). The refinement re-tests the same comparison with more
        replicates, so it, not the parent, is replicated, promoted and written back; the
        parent's p stays in the BH family."""
        out: dict[str, str] = {}
        for e in self.entries.values():
            if e.op == "refine" and e.parent and e.parent in self.entries \
                    and e.status not in ("duplicate", "untestable"):
                out[e.parent] = e.id
        return out

    def summary(self) -> dict:
        """Status counts plus statement lists. 'supported_statements' = 'supported' entries and
        promoted entries still BH-significant (or never re-checked), leaving out entries
        superseded by a refinement (counted under 'superseded'); promoted entries the current
        stream no longer BH-rejects are in 'promoted_not_significant[_statements]'."""
        counts = {s: 0 for s in STATUSES}
        for e in self.entries.values():
            counts[e.status] += 1
        counts["tested"] = sum(1 for e in self.entries.values() if e.p is not None)
        counts["total"] = len(self.entries)
        superseded = self.superseded_ids()
        counts["superseded"] = len(superseded)
        lapsed = [e for e in self.by_status("promoted") if e.bh_significant is False]
        counts["supported_statements"] = [e.statement for e in self.by_status("supported", "promoted")
                                          if not (e.status == "promoted" and e.bh_significant is False)
                                          and e.id not in superseded]
        counts["promoted_not_significant"] = len(lapsed)
        counts["promoted_not_significant_statements"] = [e.statement for e in lapsed]
        counts["refuted_statements"] = [e.statement for e in self.by_status("refuted")]
        counts["unsupported_statements"] = [e.statement for e in self.by_status("unsupported")]
        return counts

    def fdr_info(self) -> dict:
        """What the p-values are corrected for: {'method': 'Benjamini-Hochberg', 'q', 'family_size'
        (entries with a p-value, the BH family apply_fdr uses), 'holdout_alpha'}. q and
        holdout_alpha come from meta['fdr'] (bound by the research program); None when unset."""
        bound = self.meta.get("fdr")
        q = alpha = None
        if isinstance(bound, dict):
            q, alpha = bound.get("q"), bound.get("holdout_alpha")
        elif bound is not None:                # a bare q, as _bind_fdr also accepts
            q = bound

        def _level(x):
            return float(x) if isinstance(x, numbers.Real) and not isinstance(x, bool) else None
        return {"method": "Benjamini-Hochberg", "q": _level(q),
                "family_size": sum(1 for e in self.entries.values() if e.p is not None),
                "holdout_alpha": _level(alpha)}

    def lessons(self, *, max_items: int = 5, for_proposer: bool = False) -> str:
        """Deterministic meta-review: what the stream has learned (the keyless stand-in for an
        LLM meta-reviewer). The default form is for readers and names each status by what it
        means ('unsupported' = not significant yet, 'refuted' = failed held-out replication).
        `for_proposer=True` gives the imperative form fed to the next generation round's
        proposers ('Build on', 'Avoid', 'do not re-propose')."""
        s = self.summary()
        lapsed = s["promoted_not_significant"]
        lapsed_txt = f", {lapsed} promoted earlier but no longer BH-significant" if lapsed else ""
        # 'supported' here is the status count (passed the first test, awaiting held-out
        # replication), the same number the web UI's ledger totals show; promoted is separate
        tested = s["tested"]
        lines = [f"{tested} {'hypothesis' if tested == 1 else 'hypotheses'} tested: "
                 f"{s['promoted'] - lapsed} promoted{lapsed_txt}, {s.get('supported', 0)} supported and "
                 f"awaiting replication, {len(s['unsupported_statements'])} unsupported, "
                 f"{len(s['refuted_statements'])} refuted on held-out seeds, "
                 f"{s['untestable']} untestable, {s['duplicate']} duplicates."]
        if for_proposer:
            heads = ("Build on (supported): ", "Avoid (refuted): ",
                     "Not supported so far (do not re-propose): ")
        else:
            heads = ("Promoted or supported so far: ",
                     "Refuted: failed held-out replication (the effect did not reproduce): ",
                     "Unsupported: not significant yet (may be retested with more replicates): ")
        if s["supported_statements"]:
            lines.append(heads[0] + "; ".join(s["supported_statements"][:max_items]))
        if s["promoted_not_significant_statements"]:
            lines.append("Promoted earlier, no longer BH-significant over the current stream (provisional): "
                         + "; ".join(s["promoted_not_significant_statements"][:max_items]))
        if s["refuted_statements"]:
            lines.append(heads[1] + "; ".join(s["refuted_statements"][:max_items]))
        if s["unsupported_statements"]:
            lines.append(heads[2] + "; ".join(s["unsupported_statements"][:max_items]))
        return "\n".join(lines)

    # ---- durability ----
    @staticmethod
    @contextmanager
    def _file_lock(path: Path):
        """Advisory exclusive lock on '<path>.lock' (no-op where fcntl is unavailable)."""
        if fcntl is None:
            yield
            return
        with open(path.with_name(path.name + ".lock"), "a") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    def save(self, path) -> None:
        """Crash-safe write with conflict detection.

        The JSON goes to a unique temp file in the same directory, is fsynced, then replaces
        the target with os.replace, so a reader (the web API's /ledger) sees the old or the new
        file, never a partial one; on any error the temp file is removed and the old file is
        untouched. When this ledger is bound to `path` (it was loaded/opened from it or saved
        there before), the file's current sha256 is compared under an advisory lock with the one
        remembered then: if another writer changed it, LedgerConflict is raised and nothing is
        written. A ledger built with the plain constructor is unbound until its first save."""
        path = Path(path)
        blob = json.dumps({"entries": [_entry_json(e) for e in self.entries.values()],
                           "dedup_cosine": self.dedup_cosine, "meta": self.meta}).encode("utf-8")
        apath = os.path.abspath(path)
        with self._file_lock(path):
            if self._bound_path == apath:
                current = hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None
                if current != self._bound_hash:
                    raise LedgerConflict(
                        f"{path} changed on disk since this ledger read it (another research run "
                        f"wrote it); not overwriting its entries — reload the ledger and retry")
            fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
            try:
                with os.fdopen(fd, "wb") as f:
                    f.write(blob)
                    f.flush()
                    os.fsync(f.fileno())
                if path.exists():                      # keep the existing file's permissions
                    os.chmod(tmp, path.stat().st_mode & 0o7777)
                else:                                  # a new file: what open() would give (mkstemp is 0600)
                    os.chmod(tmp, 0o666 & ~_umask())
                os.replace(tmp, path)
            except BaseException:
                try:
                    os.unlink(tmp)
                except FileNotFoundError:
                    pass
                raise
            self._bound_path, self._bound_hash = apath, hashlib.sha256(blob).hexdigest()

    @classmethod
    def load(cls, path, *, embed=None, dedup_cosine: float | None = None) -> "HypothesisLedger":
        """Read a ledger file, validating it: LedgerError (a ValueError naming the file) for
        malformed JSON, a missing 'entries' list, a repeated id, an unknown status or an entry
        that does not fit LedgerEntry, or a 'meta' that is not an object. Files written before
        `bh_significant` / `design_replicates` existed load with them None, before `oracle`
        existed with oracle '', and files without 'meta' with meta {}. The returned ledger is bound to `path` for save()'s conflict check."""
        path = Path(path)
        raw = path.read_bytes()
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise LedgerError(f"{path}: not a ledger file ({type(exc).__name__}: {exc})") from exc
        if not isinstance(data, dict) or not isinstance(data.get("entries"), list):
            raise LedgerError(f"{path}: malformed ledger (no 'entries' list)")
        meta = data.get("meta", {})
        if not isinstance(meta, dict):
            raise LedgerError(f"{path}: malformed ledger ('meta' is not an object)")
        cos = dedup_cosine if dedup_cosine is not None else data.get("dedup_cosine", 0.92)
        led = cls(embed=embed, dedup_cosine=cos)
        led.meta = meta
        for i, d in enumerate(data["entries"]):
            if not isinstance(d, dict):
                raise LedgerError(f"{path}: entry {i} is not an object")
            unknown = set(d) - _FIELDS
            if unknown:
                raise LedgerError(f"{path}: entry {i} has unknown fields {sorted(unknown)}")
            try:
                e = LedgerEntry(**d)
            except TypeError as exc:
                raise LedgerError(f"{path}: entry {i} does not fit a ledger entry ({exc})") from exc
            if not isinstance(e.id, str) or not isinstance(e.statement, str):
                raise LedgerError(f"{path}: entry {i} needs a string id and statement")
            if not isinstance(e.oracle, str):
                raise LedgerError(f"{path}: entry {e.id} has a non-string oracle {e.oracle!r}")
            if e.status not in STATUSES:
                raise LedgerError(f"{path}: entry {e.id} has unknown status {e.status!r}")
            if e.id in led.entries:
                raise LedgerError(f"{path}: repeated entry id {e.id}")
            led.entries[e.id] = e
        led._sync_index()
        led._bound_path, led._bound_hash = os.path.abspath(path), hashlib.sha256(raw).hexdigest()
        return led

    @classmethod
    def open(cls, path, *, embed=None, dedup_cosine: float | None = None) -> "HypothesisLedger":
        """Load `path` if it exists, else a new empty ledger bound to the absent file (so a
        save conflicts if another writer creates the file first)."""
        path = Path(path)
        if path.exists():
            return cls.load(path, embed=embed, dedup_cosine=dedup_cosine)
        led = cls(embed=embed) if dedup_cosine is None else cls(embed=embed, dedup_cosine=dedup_cosine)
        led._bound_path, led._bound_hash = os.path.abspath(path), None
        return led
