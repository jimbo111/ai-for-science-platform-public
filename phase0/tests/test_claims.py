"""DomainHypothesisGenerator: domain-scoped evolve, valid pool, real pair coverage."""
from __future__ import annotations

import warnings

import pytest

from aiscience.discovery.claims import DomainHypothesisGenerator
from aiscience.discovery.designer import parse_claim
from aiscience.discovery.simulator import StubSimulator
from aiscience.platform.domains import Domain


def _chem(n=8, noise=0.0):
    sim = StubSimulator(noise=noise, landscape="structured")
    cands = [f"C{i}" for i in range(n)]
    return Domain("chemistry", sim, cands, list(sim.objectives()), "stub")


def _stmts(hyps):
    return [h.statement for h in hyps]


def _pairs(hyps):
    return {frozenset((c["arms"][0], c["controls"][0]))
            for c in (parse_claim(h.statement) for h in hyps) if c}


def test_evolve_stays_inside_the_generators_own_domain():
    gen = DomainHypothesisGenerator(_chem())
    hyps = gen.generate(k=8, round=0,
                        supported=["M3 > M0 on quality in materials"])   # other domain's winner
    assert all("M3" not in s for s in _stmts(hyps))                      # was 'M3 > C0 ...'


def test_evolve_skips_refuted_pairs_and_the_supported_pair_both_ways():
    gen = DomainHypothesisGenerator(_chem())
    hyps = gen.generate(k=8, round=0,
                        refuted=["C0 > C1 on quality in chemistry"],
                        supported=["C1 > C5 on quality in chemistry"])
    evolve = [h for h in hyps if h.op == "evolve"]
    # evolve must not re-test a faced pair in either direction (before: 'C1 > C0' was proposal 1)
    assert frozenset(("C0", "C1")) not in _pairs(evolve)                 # reverse of refuted
    # the supported comparison is never re-proposed by any op, in either direction
    assert frozenset(("C1", "C5")) not in _pairs(hyps)
    assert "C5 > C1 on quality in chemistry" not in _stmts(hyps)         # reverse of supported


def test_evolve_leaves_room_for_exploration():
    gen = DomainHypothesisGenerator(_chem())
    hyps = gen.generate(k=8, round=0, supported=["C1 > C5 on quality in chemistry"])
    ops = [h.op for h in hyps]
    assert ops.count("domain") >= 4                                      # evolve capped at k//2
    assert ops.count("evolve") <= 4


def test_explore_reaches_every_directed_pair_before_returning_empty():
    gen = DomainHypothesisGenerator(_chem(n=3))                          # 3*2 = 6 ordered pairs
    seen: set[str] = set()
    collected: list[str] = []
    for r in range(20):
        hyps = gen.generate(k=8, round=r, seen=set(seen))
        if not hyps:
            break
        for h in hyps:
            seen.add(h.statement)
            collected.append(h.statement)
    assert len(set(collected)) == 6                                      # all 6 directed pairs
    assert gen.generate(k=8, round=99, seen=set(seen)) == []             # exhausted -> empty


def test_pool_is_filtered_by_validity_and_warns_when_too_few_remain():
    class _OnlyC0(StubSimulator):
        def is_valid(self, candidate):
            return candidate == "C0"
    dom = Domain("chemistry", _OnlyC0(), [f"C{i}" for i in range(8)],
                 list(StubSimulator().objectives()), "stub")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        gen = DomainHypothesisGenerator(dom)
        assert gen.generate(k=8, round=0) == []
    assert any("chemistry" in str(x.message) for x in w)


def test_evolve_hypotheses_have_empty_parent():
    gen = DomainHypothesisGenerator(_chem())
    hyps = gen.generate(k=8, round=0, supported=["C1 > C5 on quality in chemistry"])
    evolved = [h for h in hyps if h.op == "evolve"]
    assert evolved
    assert all(h.parent == "" for h in evolved)
    assert all("C1" in h.rationale for h in evolved)                    # winner named in rationale


def test_each_statement_is_parsed_once_and_results_match_a_fresh_generator(monkeypatch):
    # The research program hands the whole ledger stream to generate() every round, so the
    # generator memoizes parse_claim per statement; the proposals must not change.
    from aiscience.discovery import claims
    supported = ["C1 > C5 on quality in chemistry", "M3 > M0 on quality in materials"]
    refuted = ["C0 > C1 on quality in chemistry", "free text that is not a claim"]

    def rounds(make):
        seen, out = {"C2 > C3 on quality in chemistry"}, []
        for r in range(4):
            got = _stmts(make().generate(k=8, round=r, supported=supported, refuted=refuted, seen=seen))
            out.append(got)
            seen |= set(got)
        return out

    expected = rounds(lambda: DomainHypothesisGenerator(_chem()))    # a fresh generator per round
    calls = []
    real = claims.parse_claim
    monkeypatch.setattr(claims, "parse_claim", lambda s: calls.append(s) or real(s))
    gen = DomainHypothesisGenerator(_chem())
    assert rounds(lambda: gen) == expected                            # one generator, reused
    assert calls and len(calls) == len(set(calls))                    # each statement parsed once
    for s, c in gen._parsed.items():                                  # the cached claims are unmutated
        assert c == real(s)
