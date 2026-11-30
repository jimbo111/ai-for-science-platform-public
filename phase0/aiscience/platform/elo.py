"""Elo-style pairwise ranking (Phase 2, architecture 04 §Elo) — rank hypotheses /
candidates by PAIRWISE comparison rather than a single scalar score.

Keyless by default (a deterministic comparator); swap in an LLM judge
`comparator(a, b) -> 1.0 if a is better, 0.0 if b, 0.5 tie` for hypothesis text.

Two ways to turn matches into ratings:

* `rank_expected` (what the campaign leaderboard uses) is order-free: an item's
  score is its MEAN comparator score against every other item, mapped to the Elo
  scale (base + 400 log10(s / (1 - s))). It plays every pair, does not depend on
  input order, and for a belief comparator with equal standard deviations its
  order equals the order of the means.
* `rank` / `rank_detailed` run a SEQUENTIAL tournament on a rotating schedule:
  each round pairs item i with i+off (off cycles 1..n-1, so rounds beyond n-1
  replay pairings), each item plays two matches per round (one in a round whose
  offset is n/2), and ratings are updated match by match. The result depends on
  the schedule and on the input order: with a belief comparator and equal
  standard deviations its order departed from the mean order on 203 of 300
  random ten-item boards (means uniform on [0, 1) drawn from random.Random(0),
  every std 0.2, default rounds=6; 203 again with std 0.05). Treat it as a noisy
  aggregate, not as extra information.

What the matches are made of matters more than the arithmetic:

* `belief_comparator` / `rank_by_belief` score a match with the **probability of
  superiority** between two `Belief` estimates, P(a > b) = Phi((mu_a - mu_b) /
  sqrt(sd_a^2 + sd_b^2)). The estimates come from ORACLE outcomes (the in-silico
  simulator / scoring function), so the rating is anchored to measurements rather
  than to a model's opinion of itself (architecture 11: an LLM-judged tournament
  can only rank hypotheses by how convincing they sound). An uncertain lead gives
  a soft outcome (near 0.5), so unequal uncertainties CAN reorder items relative
  to their means (a tight runner-up above a one-observation leader).
* `rank_by_value` / `value_comparator` (kept for backward compatibility) use a
  hard 0/1 comparator on a scalar and ignore uncertainty. Through the sequential
  tournament the result is NOT the same as `sorted(items, key=value_fn)`: the
  schedule leaves it out of sort order on most boards of ten or more items.
* For hypothesis TEXT (no oracle), pass a judge comparator to `rank` — and treat
  the result as self-judged.

`rank_detailed` adds four opt-in mechanisms (with all of them off its ratings equal
`rank`'s):
  * ASYMMETRIC K — a comparator may return `(score, weight)`; the weight scales K
    so a match decided by a real experimental outcome moves ratings more than one
    decided by a cheap LLM debate.
  * RATING DEVIATION (RD) — rd0 x rd_decay^(decisive matches), floored at rd_min.
    It never feeds the rating update and depends only on how many weighted
    matches an item played, so in a full schedule it is the same number for every
    item (it is a match counter, not a per-item uncertainty) unless the integrity
    penalty below inflates it.
  * POSITION-BIAS DEBIAS — `swap_average` judges both (a,b) and (b,a) and averages,
    so a stochastic judge that favours the first slot can't tilt the result.
  * CITATION-INTEGRITY PENALTY — an `integrity` map docks rating points and
    inflates RD for items whose citations are fabricated/unverified.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping

from aiscience.reasoning.belief import Estimate

_MIN_COMBINED_SD = 1e-6


class EloRanker:
    def __init__(self, k: float = 32.0, base: float = 1500.0, *,
                 rd0: float = 350.0, rd_decay: float = 0.92, rd_min: float = 30.0,
                 penalty_scale: float = 150.0):
        self.k = k
        self.base = base
        self.rd0 = rd0                # initial rating deviation (Glicko-style uncertainty)
        self.rd_decay = rd_decay      # each decisive match shrinks RD toward rd_min
        self.rd_min = rd_min          # floor: a heavily-tested item keeps a little uncertainty
        self.penalty_scale = penalty_scale   # Elo points a fully-fabricated citation set costs

    def rank(self, items, comparator, *, rounds: int = 6) -> list[tuple[str, float]]:
        """Sequential tournament on a deterministic rotating schedule (see the module docstring:
        about 2 x `rounds` matches per item, order-dependent). Returns [(item, rating)] sorted
        desc. Delegates to rank_detailed with every enrichment off, so ratings are identical."""
        return [(x, r) for x, r, _ in self.rank_detailed(items, comparator, rounds=rounds)]

    def rank_detailed(self, items, comparator, *, rounds: int = 6, swap_average: bool = False,
                      integrity=None) -> list[tuple[str, float, float]]:
        """Tournament returning [(item, rating, rating_deviation)] sorted by rating desc.

        With all keyword args at their defaults the ratings equal `rank`'s (weight 1.0, no penalty,
        RD is tracked but never feeds the rating update). See the module docstring for the opt-in
        mechanisms (asymmetric K via a `(score, weight)` comparator, swap_average, integrity)."""
        items = list(dict.fromkeys(items))
        n = len(items)
        if n == 0:
            return []
        R = {x: self.base for x in items}
        RD = {x: self.rd0 for x in items}
        if n == 1:
            r, rd = self._penalize(items[0], R[items[0]], RD[items[0]], integrity)
            return [(items[0], r, rd)]
        for rnd in range(rounds):
            off = 1 + (rnd % (n - 1))     # in [1, n-1] -> never ≡0 mod n, so no self-pairing
            seen: set = set()
            for i in range(n):
                j = (i + off) % n
                pair = (i, j) if i < j else (j, i)
                # when off == n/2 (even n) the schedule pairs i with i+n/2 for every i, so each
                # pair recurs twice in the round; play it once. For off != n/2 nothing is
                # skipped, so non-degenerate rounds are unchanged.
                if pair in seen:
                    continue
                seen.add(pair)
                a, b = items[i], items[j]
                sa, w = self._verdict(comparator, a, b, swap_average)   # score in [0,1], K weight
                # saturate the expected-score exponent: a large evidence weight (or a runaway rating
                # gap) could otherwise overflow 10**x. ±50 already means a ~certain result, so this
                # never changes a real outcome — a normal rating gap keeps the exponent within ~±5.
                exp = max(-50.0, min(50.0, (R[b] - R[a]) / 400.0))
                ea = 1.0 / (1.0 + 10 ** exp)
                k = self.k * w
                R[a] += k * (sa - ea)
                R[b] += k * ((1.0 - sa) - (1.0 - ea))
                # only a DECISIVE (non-zero-weight) match reduces each player's uncertainty; a
                # zero-weight match carried no evidence, so it must not shrink RD (Glicko intuition)
                if w > 0.0:
                    RD[a] = max(self.rd_min, RD[a] * self.rd_decay)
                    RD[b] = max(self.rd_min, RD[b] * self.rd_decay)
        out = []
        for x in items:
            r, rd = self._penalize(x, R[x], RD[x], integrity)
            out.append((x, r, rd))
        return sorted(out, key=lambda t: -t[1])

    def rank_expected(self, items, comparator) -> list[tuple[str, float]]:
        """Order-free rating: for each item, s = the mean comparator score (through `_verdict`, so
        a `(score, weight)` comparator works; the weight is ignored) against EVERY other item;
        rating = base + 400 * log10(s / (1 - s)), with s clamped to [1e-6, 1 - 1e-6] so a
        certain sweep stays finite. Returns [(item, rating)] sorted by rating desc, then item.
        Every pair is judged, so the result does not depend on the input order; a single item
        gets `base`. Cost: n x (n - 1) comparator calls."""
        items = list(dict.fromkeys(items))
        n = len(items)
        if n == 0:
            return []
        if n == 1:
            return [(items[0], self.base)]
        out = []
        for a in items:
            # fsum is exactly rounded, so the result does not depend on the summation order either
            s = math.fsum(self._verdict(comparator, a, b, False)[0] for b in items if b != a) / (n - 1)
            s = min(max(s, 1e-6), 1.0 - 1e-6)
            out.append((a, self.base + 400.0 * math.log10(s / (1.0 - s))))
        return sorted(out, key=lambda t: (-t[1], t[0]))

    @staticmethod
    def _verdict(comparator, a, b, swap_average: bool) -> tuple[float, float]:
        """Resolve a match to (score_for_a in [0,1], K weight). A comparator may return a bare score
        (weight 1.0) or a (score, weight) pair. `swap_average` judges both orders and averages
        P(a>b) with 1-P(b>a) to cancel a first-slot bias (a flip pulls the score toward a 0.5 draw)."""
        def _split(res):
            if isinstance(res, tuple):
                return float(res[0]), float(res[1])
            return float(res), 1.0
        sa, w = _split(comparator(a, b))
        if swap_average:
            sb, _ = _split(comparator(b, a))
            sa = 0.5 * (sa + (1.0 - sb))
        return max(0.0, min(1.0, sa)), max(0.0, w)

    def _penalize(self, item, rating: float, rd: float, integrity) -> tuple[float, float]:
        """Apply the citation-integrity penalty: for f = (fabricated + 0.5*unverified)/total in
        [0,1], dock f*penalty_scale rating points and inflate RD (shakier provenance = less
        trustworthy rating). No-op when `integrity` is absent or f<=0."""
        if not integrity:
            return rating, rd
        f = max(0.0, min(1.0, float(integrity.get(item, 0.0))))
        if f <= 0.0:
            return rating, rd
        return rating - f * self.penalty_scale, min(self.rd0, rd + f * self.rd0)

    # --- uncertainty-aware (preferred) -------------------------------------------

    @staticmethod
    def belief_comparator(estimates: Mapping[str, Estimate]) -> Callable[[str, str], float]:
        """Soft comparator from Belief estimates: cmp(a, b) = P(a > b) under
        independent Normals, Phi((mu_a - mu_b) / sqrt(sd_a^2 + sd_b^2)).
        Combined sd is floored at 1e-6 (two point-estimates still compare cleanly);
        an item without an estimate is a 0.5 tie against anything."""
        def cmp(a: str, b: str) -> float:
            ea, eb = estimates.get(a), estimates.get(b)
            if ea is None or eb is None:
                return 0.5
            sd = max(math.sqrt(ea.std * ea.std + eb.std * eb.std), _MIN_COMBINED_SD)
            z = (ea.mean - eb.mean) / sd
            return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
        return cmp

    def rank_by_belief(self, items: Iterable[str], estimates: Mapping[str, Estimate],
                       *, rounds: int = 6) -> list[tuple[str, float]]:
        """Elo over oracle-grounded Belief estimates (see module docstring)."""
        return self.rank(items, self.belief_comparator(estimates), rounds=rounds)

    # --- scalar (backward compatibility) -----------------------------------------

    @staticmethod
    def value_comparator(value_fn):
        """A deterministic hard comparator from a scalar value function (higher =
        better). It ignores uncertainty and carries no information beyond the values
        themselves. Prefer `belief_comparator` when Belief estimates are available."""
        def cmp(a, b):
            va, vb = value_fn(a), value_fn(b)
            return 1.0 if va > vb else (0.0 if va < vb else 0.5)
        return cmp

    def rank_by_value(self, items, value_fn, *, rounds: int = 6):
        """Kept for backward compatibility: the sequential tournament with a hard value
        comparator. It is NOT equivalent to sorting by `value_fn` (the schedule leaves most
        boards of ten or more items out of sort order); use sorted(...) for a sort, or
        `rank_expected(items, value_comparator(value_fn))`, whose order equals the sort with
        ties broken by name. Prefer `rank_by_belief`."""
        return self.rank(items, self.value_comparator(value_fn), rounds=rounds)

    def rank_by_value_detailed(self, items, value_fn, *, rounds: int = 6, integrity=None):
        """Value-comparator tournament returning [(item, rating, rd)] — the uncertainty-aware
        variant of rank_by_value, with an optional citation-integrity penalty."""
        return self.rank_detailed(items, self.value_comparator(value_fn), rounds=rounds,
                                  integrity=integrity)
