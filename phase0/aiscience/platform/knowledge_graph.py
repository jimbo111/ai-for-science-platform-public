"""The compounding feedback loop (Phase 2, architecture 03/13) — findings written
BACK into a knowledge graph so every completed discovery makes the next one
better-informed. The single most important property of the platform.

`InMemoryKG` is a keyless, JSON-persistable graph of typed nodes (finding /
candidate / objective / domain / claim / refuted) and typed edges. It is
cross-domain (one graph holds findings from chemistry, optimization, biology, …)
and exposes a `warm_start(domain, objective)` that returns the best-known
candidates to seed a new run; that is how one run seeds the next.

Two rules keep unconfirmed results out of warm starts:
  - a finding node carries a `status`: "promoted" or "unconfirmed". DiscoveryCampaign
    writes "promoted" only when every automatic gate passed and the portfolio FDR step
    did (a size-1 test in `run`, Benjamini-Hochberg over the sweep in
    `run_cross_domain`). A claim node carries "promoted" (the research program found it
    BH-significant over the ledger stream and it reproduced on held-out seeds) or
    "refuted" (it failed the held-out replication). A warm-start
    score is derived from the sources that are promoted right now: each finding or
    claim contributes its mean under its own node id, re-ingesting a node replaces
    its contribution, and a node re-labelled unconfirmed / refuted withdraws it.
    The score of a (domain, objective, candidate) cell is the mean of its current
    contributions (not the maximum, which ranked candidates by their luckiest draw).
  - scores are per objective: a multi-objective winner's cost mean is its cost
    mean, not its primary-objective mean copied under every key.

Negative results are stored too: `add_refuted` records a subject (a candidate or a
claim statement) that did not hold. They are queryable via `refuted()` and shown at
/kg; no generator reads them today (exclusions come from the hypothesis ledger), and
a refuted node does not by itself remove a score — only the source's own status does.

Concurrency and durability: every mutator, `to_dict`, `load_dict`, `snapshot` and the
node/edge queries hold one re-entrant lock. A new node is inserted with all its
attributes in one assignment, so a lock-free reader of `nodes` (campaign.py reads a
node's status that way) never sees a half-built node; score tables are edited in place,
so a reader of the private `_scores` table must copy it with dict(...) before iterating,
or call `snapshot()` (what the /kg route does). `save` serialises under
the lock (allow_nan=False), writes a unique temp file in the same directory, fsyncs it
and renames it over the target (keeping the target's file mode), so a crash cannot leave a truncated kg.json; `load`
raises ValueError naming the file when it is not a valid graph. There is no storage
interface behind this class (callers, api.py included, use it directly).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import stat
import tempfile
import threading
from collections import Counter
from pathlib import Path

STATUSES = ("promoted", "unconfirmed")          # finding statuses
CLAIM_STATUSES = ("promoted", "refuted")        # research-program claim statuses
SCORE_SOURCES = ("held-out", "screening")       # where a claim's arm means were measured
LEGACY_SOURCE = "legacy"                        # score cells loaded from a file that no node explains


def _hash_id(prefix: str, *fields) -> str:
    # Delimiter-safe content hash: json-encode the fields so a '|' inside a domain/best/objective
    # can't shift the field boundaries and collide two distinct nodes onto one id.
    return prefix + ":" + hashlib.sha256(json.dumps(list(fields)).encode()).hexdigest()[:12]


_UMASK_LOCK = threading.Lock()


def _current_umask() -> int:
    """The process umask, read without changing it where /proc allows; otherwise set and
    restored at once (os.umask has no read-only form)."""
    try:
        with open("/proc/self/status", encoding="ascii") as f:
            for line in f:
                if line.startswith("Umask:"):
                    return int(line.split()[1], 8)
    except (OSError, ValueError, IndexError):
        pass
    with _UMASK_LOCK:
        old = os.umask(0o022)
        os.umask(old)
    return old


def _finite_or_none(v):
    """A float, or None when `v` is None / not a number / NaN / ±inf."""
    if v is None or isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _clean(v):
    """Replace non-finite floats (at any depth of dicts/lists) with None, so a node never
    carries a NaN that `save` (allow_nan=False) would refuse or a reader would mis-sort."""
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    return v


def _per_objective_means(discovery, objs: list[str]) -> dict[str, float]:
    """{objective: mean} for the winner. Sources, in order of precedence:
    the winner's Pareto entry (the front is computed on the SAME rounded means the
    run reports), the loop's `best_means` ({objective: belief mean of `best`}),
    and finally the primary belief mean for the primary objective only. An
    objective with no measurement — or a non-finite one — is left out rather than
    filled with the primary mean."""
    means = {o: round(float(m), 4) for o, m in (getattr(discovery, "best_means", None) or {}).items()
             if o in objs}
    for entry in getattr(discovery, "pareto", None) or []:
        cand, pmeans = entry[0], entry[1]
        if cand == discovery.best and isinstance(pmeans, dict):
            means.update({o: round(float(pmeans[o]), 4) for o in objs if o in pmeans})
            break
    if not means and objs:
        means = {objs[0]: round(discovery.estimate.mean, 4)}
    return {o: m for o, m in means.items() if math.isfinite(m)}


class InMemoryKG:
    def __init__(self):
        self._lock = threading.RLock()
        self.nodes: dict[str, dict] = {}          # id -> {type, **attrs}
        self.edges: list[tuple] = []              # (src, rel, dst, weight)
        self._edge_set: set = set()               # dedup guard for edges (idempotent re-ingest)
        self._triples: dict = {}                  # (src, rel, dst) -> weight: O(1) single-valued lookup
        self._edge_pos: dict = {}                 # (src, rel, dst) -> index in self.edges: O(1) in-place replace
        # (domain, objective) -> {candidate: mean of the current promoted contributions}. Derived
        # from _score_src. Tables are edited IN PLACE under _lock: a reader that does not take the
        # lock must copy a table with dict(...) before iterating it (as api.kg does) or call snapshot().
        self._scores: dict = {}
        # (domain, objective) -> {candidate: {source node id: value}}  — the contributions
        self._score_src: dict = {}
        self._src_cells: dict = {}                # source node id -> {(domain, objective, candidate)}

    # ---- mutation ----
    def _node(self, nid: str, ntype: str, **attrs) -> str:
        attrs = {k: _clean(v) for k, v in attrs.items()}
        cur = self.nodes.get(nid)
        if cur is None:
            self.nodes[nid] = {"type": ntype, **attrs}      # published complete, in one assignment
        else:
            cur.update(attrs)                               # content-addressed: keys already present
        return nid

    def _edge(self, src: str, rel: str, dst: str, weight: float = 1.0) -> None:
        # dedup: re-ingesting an identical finding must not double its edges.
        # Nodes are already content-addressed (_node updates an existing id); edges need the same idempotence.
        e = (src, rel, dst, weight)
        if e not in self._edge_set:
            self._edge_set.add(e)
            self._triples[(src, rel, dst)] = weight
            self._edge_pos[(src, rel, dst)] = len(self.edges)   # position for O(1) single-valued replace
            self.edges.append(e)

    def _set_edge(self, src: str, rel: str, dst: str, weight: float) -> None:
        """A SINGLE-VALUED (src, rel, dst) edge: replace any existing weight rather than append a
        second copy. Used for the `scored` edge (candidate -> objective), which holds the latest
        mean written by ANY finding for that candidate and objective — unconfirmed ones included —
        and is keyed without the domain. It is NOT the warm-start score: `_scores` holds the mean
        of the current promoted contributions per (domain, objective). `neighbors()` reads the edge
        list; no production code reads the `scored` edge.

        Both the existence check AND the weight-replace are O(1): the old replace path rebuilt the
        whole `edges` list and `_edge_set` with two O(E) comprehensions on EVERY refreshed mean, so a
        compounding run that keeps re-scoring a stable winner was O(F^2) (measured ~278x slower at
        F=8000 under a stochastic oracle whose means drift). The single edge is swapped IN PLACE at
        its recorded position (`_edge_pos`), keeping the edge multiset, `_edge_set` and `_triples`
        identical to a rebuild; only the order of `edges` differs (a replaced edge keeps its place)."""
        key = (src, rel, dst)
        if key not in self._triples:
            self._edge(src, rel, dst, weight)
            return
        if self._triples[key] == weight:
            return                                          # already at this weight: nothing to do
        idx = self._edge_pos[key]                           # the single edge for this single-valued triple
        old = self.edges[idx]
        new = (src, rel, dst, weight)
        self._edge_set.discard(old)
        self._edge_set.add(new)
        self.edges[idx] = new
        self._triples[key] = weight

    # ---- derived warm-start scores ----
    def _recompute(self, domain: str, objective: str, candidate: str) -> None:
        """Set one `_scores` cell to the rounded mean of its contributions, or delete it (and
        an emptied table) when it has none. A cell that keeps a source keeps its table position."""
        key = (domain, objective)
        srcs = self._score_src.get(key, {}).get(candidate)
        if srcs:
            self._scores.setdefault(key, {})[candidate] = round(sum(srcs.values()) / len(srcs), 4)
            return
        table = self._scores.get(key)
        if table is not None:
            table.pop(candidate, None)
            if not table:
                del self._scores[key]

    def _add(self, source_id: str, domain: str, objective: str, candidate: str, value) -> bool:
        """Record `source_id`'s value for one cell without recomputing; False if non-finite."""
        v = _finite_or_none(value)
        if v is None:
            return False
        self._score_src.setdefault((domain, objective), {}).setdefault(candidate, {})[source_id] = v
        self._src_cells.setdefault(source_id, set()).add((domain, objective, candidate))
        return True

    def _set_contributions(self, source_id: str, contribs) -> None:
        """Make `contribs` ([(domain, objective, candidate, value), ...]) the complete set of
        `source_id`'s contributions: its earlier ones are withdrawn, non-finite values are
        ignored, and every affected cell is recomputed once."""
        touched = set()
        for d, o, c in self._src_cells.pop(source_id, ()):
            cell = self._score_src.get((d, o), {})
            srcs = cell.get(c, {})
            srcs.pop(source_id, None)
            if not srcs:
                cell.pop(c, None)
            if not cell:
                self._score_src.pop((d, o), None)
            touched.add((d, o, c))
        for d, o, c, value in contribs:
            if self._add(source_id, d, o, c, value):
                touched.add((d, o, c))
        for d, o, c in sorted(touched, key=repr):
            self._recompute(d, o, c)

    def add_finding(self, discovery, *, domain: str, papers: list | None = None,
                    validated: bool = True, status: str | None = None) -> str:
        """Write a Phase-1 Discovery back into the graph. The finding NODE is always
        recorded (audit / exploration memory); only a `promoted` finding (the campaign's
        label for one that passed every automatic gate and the FDR step) contributes to warm-start, so the compounding loop
        builds on accepted survivors, not unvalidated artifacts. Re-ingesting the same
        finding (same domain, winner, objectives, preregistration) first withdraws its
        earlier contribution, so re-labelling it "unconfirmed" stops it seeding.
        `status` ("promoted" / "unconfirmed") is the stored label; `validated=False` is
        shorthand for status="unconfirmed"."""
        if status is None:
            status = "promoted" if validated else "unconfirmed"
        if status not in STATUSES:
            raise ValueError(f"unknown finding status {status!r}; expected one of {STATUSES}")
        objs = list(getattr(discovery, "objectives", None) or [discovery.objective])
        best = discovery.best
        means = _per_objective_means(discovery, objs)
        fid = _hash_id("finding", domain, best, objs, discovery.preregistration)
        with self._lock:
            self._node(fid, "finding", domain=domain, best=best, objectives=objs, status=status,
                       mean=round(discovery.estimate.mean, 4), means=means, confident=discovery.confident,
                       gate_pass=bool(discovery.stat_gate.get("pass")), evaluations=discovery.evaluations)
            self._node("domain:" + domain, "domain")
            self._edge(fid, "in_domain", "domain:" + domain)
            cid = self._node("cand:" + best, "candidate", value=best)
            self._edge(fid, "winner", cid)
            contribs = []
            for o in objs:
                self._node("obj:" + o, "objective")
                self._edge(fid, "optimizes", "obj:" + o)
                if o not in means:                    # no (finite) measurement on this objective
                    continue
                self._set_edge(cid, "scored", "obj:" + o, means[o])   # single-valued (no stale dup)
                if status == "promoted":              # only confirmed knowledge compounds
                    contribs.append((domain, o, best, means[o]))
            self._set_contributions(fid, contribs)   # replaces any earlier contribution of this finding
            for p in (papers or []):                  # optional grounding links to the corpus
                self._node("paper:" + p, "paper")
                self._edge(fid, "grounded_in", "paper:" + p)
        return fid

    def add_claim(self, *, statement: str, domain: str, objective: str, arms: list, effect: float,
                  p: float | None, status: str, arm_mean: float | None = None,
                  arm_means: dict | None = None, holdout_p: float | None = None,
                  score_source: str | None = None) -> str:
        """Write a research-program claim (a tested superiority hypothesis) back into the
        graph. `status` must be "promoted" or "refuted" (ValueError otherwise). A promoted
        claim makes its arms warm-start candidates, each scored by that arm's OBSERVED MEAN
        — `arm_means[arm]` when given, else the shared `arm_mean` — never by the effect size;
        an arm with no finite mean is linked but not scored. Re-writing the same statement
        replaces the claim's earlier contribution, so a claim that goes from promoted to
        refuted stops seeding. A refuted claim also gets a refuted node (reason "failed
        held-out replication"). Non-finite `effect` / means are stored as None.
        `arm_means`, `holdout_p` and `score_source` ("held-out" / "screening": where
        `arm_means` were measured) are stored on the node (None when not given)."""
        if status not in CLAIM_STATUSES:
            raise ValueError(f"unknown claim status {status!r}; expected one of {CLAIM_STATUSES}")
        if score_source is not None and score_source not in SCORE_SOURCES:
            raise ValueError(f"unknown score_source {score_source!r}; expected one of {SCORE_SOURCES}")
        cid = _hash_id("claim", domain, objective, statement)
        mean = _finite_or_none(arm_mean)
        mean = None if mean is None else round(mean, 4)
        eff = _finite_or_none(effect)
        per_arm = None
        if arm_means is not None:
            per_arm = {}
            for a, v in dict(arm_means).items():
                fv = _finite_or_none(v)
                if fv is not None:
                    per_arm[str(a)] = round(fv, 4)
        # every key is written on every call, so a re-write cannot leave a stale arm_means behind
        # that a reload (which rebuilds scores from the nodes) would score differently
        attrs = dict(domain=domain, objective=objective, statement=statement, arms=list(arms),
                     effect=None if eff is None else round(eff, 4), p=_finite_or_none(p), status=status,
                     arm_mean=mean, arm_means=per_arm, holdout_p=_finite_or_none(holdout_p),
                     score_source=score_source)
        with self._lock:
            self._node(cid, "claim", **attrs)
            self._node("domain:" + domain, "domain")
            self._node("obj:" + objective, "objective")
            self._edge(cid, "in_domain", "domain:" + domain)
            self._edge(cid, "optimizes", "obj:" + objective)
            contribs = []
            for a in arms:
                an = self._node("cand:" + a, "candidate", value=a)
                self._edge(cid, "arm", an)
                if status == "promoted":
                    contribs.append((domain, objective, a, (per_arm or {}).get(a, mean)))
            self._set_contributions(cid, contribs)   # a refuted re-write withdraws the claim's scores
            if status == "refuted":
                self.add_refuted(statement, domain=domain, objective=objective,
                                 reason="failed held-out replication")
        return cid

    def add_refuted(self, subject: str, *, domain: str, objective: str, reason: str) -> str:
        """Record a negative result: `subject` (a candidate or a claim statement) did NOT
        hold for `objective` in `domain`. Queryable via `refuted()` and `snapshot()`; it
        does not change any warm-start score (a source's own status does that)."""
        rid = _hash_id("refuted", domain, objective, subject, reason)
        with self._lock:
            self._node(rid, "refuted", domain=domain, objective=objective, subject=subject, reason=reason)
            self._node("domain:" + domain, "domain")
            self._edge(rid, "in_domain", "domain:" + domain)
            self._node("obj:" + objective, "objective")
            self._edge(rid, "optimizes", "obj:" + objective)
            cid = "cand:" + subject
            if cid in self.nodes:                     # link back to the candidate when it is one
                self._edge(rid, "refutes", cid)
        return rid

    # ---- queries ----
    def best_for(self, domain: str, objective: str, k: int = 5) -> list[tuple[str, float]]:
        with self._lock:
            items = self._scores.get((domain, objective), {})
            return sorted(items.items(), key=lambda kv: -kv[1])[:k]

    def warm_start(self, domain: str, objective: str, k: int = 8) -> list[str]:
        """Best-known candidates (by mean over their current
        promoted sources) to seed a new run."""
        return [c for c, _ in self.best_for(domain, objective, k)]

    def neighbors(self, node_id: str) -> list[tuple[str, str, float]]:
        with self._lock:
            return [(rel, dst, w) for (src, rel, dst, w) in self.edges if src == node_id]

    def findings(self, domain: str | None = None, *, status: str | None = None) -> list[str]:
        with self._lock:
            return [nid for nid, n in self.nodes.items()
                    if n["type"] == "finding" and (domain is None or n.get("domain") == domain)
                    and (status is None or n.get("status") == status)]

    def refuted(self, domain: str | None = None) -> list[dict]:
        """Negative results for a domain: [{id, subject, objective, reason}]."""
        with self._lock:
            return [{"id": nid, "subject": n.get("subject", ""), "objective": n.get("objective", ""),
                     "reason": n.get("reason", "")}
                    for nid, n in self.nodes.items()
                    if n["type"] == "refuted" and (domain is None or n.get("domain") == domain)]

    def cross_domain_candidates(self, objective: str) -> dict[str, list[str]]:
        """Candidates that score on the same objective across different domains, as
        {domain: [candidate, ...]}. No production code calls it (warm-start is per
        (domain, objective)); only tests do."""
        out: dict[str, list[str]] = {}
        with self._lock:
            for (dom, obj), scores in self._scores.items():
                if obj == objective:
                    out[dom] = list(scores)
        return out

    def stats(self) -> dict:
        with self._lock:
            nt = Counter(n["type"] for n in self.nodes.values())
            return {"nodes": len(self.nodes), "edges": len(self.edges), "findings": nt.get("finding", 0),
                    "claims": nt.get("claim", 0), "candidates": nt.get("candidate", 0),
                    "domains": nt.get("domain", 0), "refuted": nt.get("refuted", 0)}

    def snapshot(self, k: int = 5) -> dict:
        """A consistent read of the graph for display (the /kg route): `stats()`, the top-`k`
        warm-start scores per (domain, objective) in sorted order as [[candidate, value], ...],
        and every refuted node with its domain."""
        with self._lock:
            return {"stats": self.stats(),
                    "findings": [{"domain": d, "objective": o,
                                  "best": [[c, v] for c, v in self.best_for(d, o, k)]}
                                 for d, o in sorted(self._scores)],
                    "refuted": [{"domain": n.get("domain", ""), "subject": n.get("subject", ""),
                                 "objective": n.get("objective", ""), "reason": n.get("reason", "")}
                                for n in self.nodes.values() if n.get("type") == "refuted"]}

    # ---- durability ----
    def to_dict(self) -> dict:
        # Scores are persisted as [domain, objective, table] triples, not a 'domain||objective'
        # joined string: a name containing the delimiter would make load() raise on split,
        # making the saved graph unloadable. They are derived data:
        # load_dict recomputes them from the nodes. Copies, so the caller can serialise them freely.
        with self._lock:
            return {"nodes": {nid: dict(n) for nid, n in self.nodes.items()},
                    "edges": list(self.edges),
                    "scores": [[d, o, dict(v)] for (d, o), v in self._scores.items()]}

    def _rebuild_scores(self, stored: dict) -> None:
        """Rebuild the contributions from the nodes: promoted findings (their `means`, or
        the primary `mean` for nodes written before per-objective means) and promoted
        claims (`arm_means`, else `arm_mean`). A node with a recognised status (a finding
        in STATUSES, a claim in CLAIM_STATUSES) explains the cells it mentions: those are
        recomputed from the current promoted sources, so stale values disappear. A stored
        cell that no such node explains — including one mentioned only by a node with no
        or an unknown status — is kept under the "legacy" source."""
        covered = set()
        for nid, n in self.nodes.items():
            t, dom, status = n.get("type"), n.get("domain"), n.get("status")
            if t == "finding" and dom is not None and n.get("best") is not None:
                if status not in STATUSES:            # unknown provenance: reproduces nothing
                    continue
                means = n.get("means")
                if not isinstance(means, dict):
                    objs = n.get("objectives") or []
                    means = {objs[0]: n.get("mean")} if objs else {}
                for o, v in means.items():
                    covered.add((dom, o, n["best"]))
                    if status == "promoted":
                        self._add(nid, dom, o, n["best"], v)
            elif t == "claim" and dom is not None and n.get("objective") is not None:
                if status not in CLAIM_STATUSES:
                    continue
                per_arm = n.get("arm_means") if isinstance(n.get("arm_means"), dict) else {}
                for a in n.get("arms") or []:
                    covered.add((dom, n["objective"], a))
                    if status == "promoted":
                        self._add(nid, dom, n["objective"], a, per_arm.get(a, n.get("arm_mean")))
        for (d, o), table in stored.items():
            for c, v in table.items():
                if (d, o, c) not in covered:
                    self._add(LEGACY_SOURCE, d, o, c, v)
        # recompute in the stored table order first, so tie order in best_for survives a reload
        order = [(d, o, c) for (d, o), table in stored.items() for c in table
                 if c in self._score_src.get((d, o), {})]
        order += [(d, o, c) for (d, o), cell in self._score_src.items() for c in cell]
        for d, o, c in dict.fromkeys(order):
            self._recompute(d, o, c)

    def load_dict(self, data: dict) -> "InMemoryKG":
        """Replace this graph's contents with a `to_dict()` payload and rebuild every
        index (`_edge_set` dedup guard, `_triples`, `_edge_pos`): without them the first
        post-resume re-score of a known (candidate, objective) hits `_set_edge`'s replace
        path and KeyErrors. Warm-start scores are recomputed from
        the nodes (see `_rebuild_scores`). Non-finite floats become None. A malformed payload
        raises ValueError naming the first bad record, and leaves this graph unchanged."""
        if not isinstance(data, dict):
            raise ValueError(f"knowledge-graph payload must be an object, not {type(data).__name__}")
        raw_nodes = data.get("nodes", {})
        if not isinstance(raw_nodes, dict):
            raise ValueError("knowledge-graph 'nodes' must be an object")
        nodes = {}
        for nid, n in raw_nodes.items():
            if not isinstance(n, dict) or "type" not in n:
                raise ValueError(f"node {nid!r}: expected an object with a 'type'")
            nodes[nid] = _clean(n)
        edges = []
        for i, e in enumerate(data.get("edges", []) or []):
            if (not isinstance(e, (list, tuple)) or len(e) != 4
                    or not all(isinstance(x, str) for x in e[:3])
                    or not (e[3] is None or isinstance(e[3], (int, float)))):
                raise ValueError(f"edge {i}: expected [src, rel, dst, weight], got {e!r}")
            w = e[3] if not isinstance(e[3], float) or math.isfinite(e[3]) else None
            edges.append((e[0], e[1], e[2], w))
        stored: dict = {}
        scores = data.get("scores", []) or []
        if isinstance(scores, dict):                             # back-compat: old 'domain||objective' keys
            for key, v in scores.items():
                if not isinstance(key, str) or "||" not in key or not isinstance(v, dict):
                    raise ValueError(f"score row {key!r}: expected 'domain||objective': {{candidate: value}}")
                d, o = key.rsplit("||", 1)
                stored[(d, o)] = v
        else:
            for i, row in enumerate(scores):
                if (not isinstance(row, (list, tuple)) or len(row) != 3 or not isinstance(row[2], dict)
                        or not isinstance(row[0], str) or not isinstance(row[1], str)):
                    raise ValueError(f"score row {i}: expected [domain, objective, {{candidate: value}}]")
                stored[(row[0], row[1])] = row[2]
        names = ("nodes", "edges", "_edge_set", "_triples", "_edge_pos", "_scores", "_score_src", "_src_cells")
        with self._lock:
            previous = {k: getattr(self, k) for k in names}
            try:
                self.nodes = nodes
                self.edges = edges
                self._edge_set = set(edges)
                self._triples = {e[:3]: e[3] for e in edges}     # rebuild the O(1) single-valued index
                self._edge_pos = {e[:3]: i for i, e in enumerate(edges)}   # last position per triple (matches _triples)
                self._scores, self._score_src, self._src_cells = {}, {}, {}
                self._rebuild_scores(stored)
            except (TypeError, AttributeError, KeyError, IndexError) as e:   # e.g. an unhashable 'best'
                for k, v in previous.items():
                    setattr(self, k, v)
                raise ValueError(f"knowledge-graph records cannot be indexed ({type(e).__name__}: {e})") from e
        return self

    def save(self, path) -> None:
        """Write the graph atomically: serialise under the lock (allow_nan=False), write a
        unique temp file in the same directory, fsync it and rename it over `path`. The file
        keeps `path`'s existing mode, or gets the usual 0o666 & ~umask for a new file (not
        mkstemp's 0o600). On any failure the temp file is removed and the previous `path` is
        left as it was."""
        path = Path(path)
        with self._lock:
            s = json.dumps(self.to_dict(), allow_nan=False)
        try:
            mode = stat.S_IMODE(os.stat(path).st_mode)
        except FileNotFoundError:
            mode = 0o666 & ~_current_umask()
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(s)
                f.flush()
                os.fsync(f.fileno())
            os.chmod(tmp, mode)
            os.replace(tmp, path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    @classmethod
    def load(cls, path) -> "InMemoryKG":
        """Load a graph written by `save`. A file that is not valid JSON or not a valid graph
        raises ValueError naming the file (and, for a bad record, which one)."""
        with open(path, encoding="utf-8") as f:
            try:
                return cls().load_dict(json.loads(f.read()))
            except (ValueError, KeyError, TypeError, AttributeError) as e:   # JSONDecodeError, UnicodeDecodeError
                raise ValueError(f"{path}: knowledge-graph file is unreadable or malformed "
                                 f"({type(e).__name__}: {e})") from e
