"""Keyless, domain-structured hypothesis generation: propose machine-testable
superiority claims over a domain's candidates, and EVOLVE them from what the ledger
has learned.

The claims are DIRECTED statements "A > B on <objective> in <domain>": A > B and B > A
are distinct proposals but share one unordered pair, which is what pair coverage counts.
What this generator does:

  - the pool is filtered by the domain simulator's `is_valid`; an undesignable candidate
    is dropped, and a domain with fewer than two valid candidates generates nothing
    (with a warning), so a mismatched oracle like AISCI_SIM=lwe does not emit undesignable
    proposals that the designer then rejects;
  - EVOLVE builds on supported winners OF THIS DOMAIN AND OBJECTIVE only (a winner from
    another domain is ignored), challenging candidates the winner has not already faced;
  - EVOLVE skips any unordered pair already faced in `seen`, `supported` or `refuted`
    (either direction); EXPLORE skips only the exact directed statement already in `seen`
    (which includes `supported` and `refuted`) and the reverse of a supported statement, so
    the reverse of a refuted or merely seen statement stays proposable;
  - EXPLORE sweeps the whole directed-pair space when the hashed draws fall short, so an
    empty return means the pair space is exhausted, not that the draws missed.

This is the generation step that keeps the research program closed-loop without an LLM:
cheap to propose, every proposal designable, and the oracle decides. The LLM generator
(reasoning/hypotheses.py) adds literature-grounded free-text hypotheses on top; the
designer decides which of those are testable.
"""
from __future__ import annotations

import hashlib
import warnings

from ..types import Hypothesis
from .designer import claim_statement, parse_claim


def _h(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


class DomainHypothesisGenerator:
    name = "domain-claims"

    def __init__(self, domain, *, objective: str | None = None, warm_start: list | None = None):
        self.domain = domain
        self.objective = objective or list(domain.simulator.objectives())[0]
        pool = dict.fromkeys(list(warm_start or []) + list(domain.candidates))
        sim = domain.simulator
        valid: list[str] = []
        for c in pool:
            try:
                ok = bool(sim.is_valid(c))
            except Exception:
                ok = False
            if ok:
                valid.append(c)
        self.candidates = valid
        # statement -> parse_claim(statement) (None when it is not a claim). The research program
        # passes the whole ledger stream to generate() every round, so each statement is parsed
        # once per generator rather than once per round. The parsed dicts are shared between
        # calls: generate() only reads them.
        self._parsed: dict[str, dict | None] = {}
        self._too_few = len(valid) < 2
        if self._too_few:
            warnings.warn(
                f"DomainHypothesisGenerator on domain {domain.name!r} with simulator "
                f"{getattr(sim, 'name', type(sim).__name__)!r}: only {len(valid)} of {len(pool)} "
                f"candidate(s) are valid for this oracle; need at least 2 to form a claim, so this "
                f"generator proposes nothing.")

    def _pair(self, a: str, b: str, op: str, parent: str = "", rationale: str | None = None) -> Hypothesis:
        claim = {"kind": "superiority", "domain": self.domain.name, "objective": self.objective,
                 "arms": [a], "controls": [b]}
        return Hypothesis(statement=claim_statement(claim),
                          rationale=rationale or f"domain-structured claim ({op}) on "
                                                 f"{self.domain.name}/{self.objective}",
                          claim=claim, kind="association", op=op, parent=parent, feasibility=1.0)

    def _parsed_for_domain(self, statements) -> list:
        """Claims in `statements` that belong to this domain and objective."""
        dom = self.domain.name.lower()
        parsed = self._parsed
        out = []
        for s in statements or []:
            if s in parsed:
                c = parsed[s]
            else:
                c = parsed[s] = parse_claim(s)
            if c and (c.get("domain") or dom) == dom and c.get("objective") == self.objective:
                out.append(c)
        return out

    def generate(self, *, k: int = 8, round: int = 0, supported: list | None = None,
                 refuted: list | None = None, seen: set | None = None) -> list[Hypothesis]:
        if self._too_few:
            return []
        seen = set(seen or ()) | set(refuted or ()) | set(supported or ())
        out: list[Hypothesis] = []
        cands = self.candidates
        n = len(cands)
        pool = set(cands)

        # Unordered pairs already faced (either direction), from everything the ledger has tested
        # for this domain and objective — only EVOLVE skips these (EXPLORE works on directed statements).
        faced: set[frozenset] = set()
        for src in (seen, supported, refuted):
            for c in self._parsed_for_domain(src):
                faced.add(frozenset((c["arms"][0], c["controls"][0])))

        # 1) EVOLVE: this domain's supported winners challenge candidates they have not faced yet.
        # Capped at k//2 and interleaved so each winner gets one proposal before any gets a second.
        winners = []
        for c in self._parsed_for_domain(supported):
            for w in c["arms"]:
                if w in pool and w not in winners:
                    winners.append(w)
        cap = max(1, k // 2)
        if winners:
            queues = {w: [b for b in cands if b != w] for w in winners}
            progressed = True
            while len(out) < cap and progressed:
                progressed = False
                for w in winners:
                    if len(out) >= cap:
                        break
                    q = queues[w]
                    while q:
                        b = q.pop(0)
                        if frozenset((w, b)) in faced:
                            continue
                        h = self._pair(w, b, "evolve", parent="",
                                       rationale=f"evolve the supported winner {w} on "
                                                 f"{self.domain.name}/{self.objective} against {b}")
                        if h.statement in seen:
                            continue
                        seen.add(h.statement)
                        faced.add(frozenset((w, b)))
                        out.append(h)
                        progressed = True
                        break

        # 2) EXPLORE: a deterministic, round-dependent spread of untried DIRECTED pairs. A directed
        # statement already in `seen` is skipped, as is the reverse of a supported statement (B > A is
        # known false once A > B is supported); the reverse of a refuted statement is NOT skipped —
        # refuting A > B does not establish B > A, so it stays testable. Then sweep the whole directed-
        # pair space, so an empty result means every directed pair has been proposed (not that the
        # hashed draws happened to miss one).
        supported_reverse = {(c["controls"][0], c["arms"][0]) for c in self._parsed_for_domain(supported)}

        def _try(a: str, b: str) -> bool:
            if a == b or (a, b) in supported_reverse:
                return False
            h = self._pair(a, b, "domain")
            if h.statement in seen:
                return False
            seen.add(h.statement)
            out.append(h)
            return True

        for i in range(n * n):
            if len(out) >= k:
                break
            _try(cands[_h(round, i, "a") % n], cands[_h(round, i, "b") % n])

        if len(out) < k and n >= 2:
            ordered = [(a, b) for a in range(n) for b in range(n) if a != b]
            m = len(ordered)                                  # n*(n-1)
            start = _h(round, "sweep") % m
            for j in range(m):
                if len(out) >= k:
                    break
                a, b = ordered[(start + j) % m]
                _try(cands[a], cands[b])

        return out[:k]
