"""Null calibration of the exported discovery path.

`platform.campaign.DiscoveryCampaign` runs `DiscoveryLoop(sim, replicates=2).run(...,
rounds=5, early_stop=False)` and exports the stat gate's `p_bonferroni`. Under a global null
that p-value must be (super-)uniform: P(p <= a) <= a up to Monte-Carlo noise. A single run that
asserts zero promotions cannot see a sub-uniform gate; this test measures the distribution,
so it fails when the gate's tail is anti-conservative (e.g. a normal tail at 2 replicates)."""
import math
import random

from aiscience.discovery.loop import DiscoveryLoop
from aiscience.discovery.simulator import StubSimulator


class FlatSim(StubSimulator):
    """Global null: every candidate has the same true value; only the noise differs."""

    def true_value(self, candidate, objective="quality"):
        return 0.5


def _null_pvalues(n_runs: int, seed: int) -> list[float]:
    rng = random.Random(seed)
    loop = DiscoveryLoop(FlatSim(noise=0.2), replicates=2)
    ps = []
    for _ in range(n_runs):
        cands = [f"c{rng.randint(0, 10 ** 9)}", f"c{rng.randint(0, 10 ** 9)}"]
        d = loop.run(cands, objective="quality", rounds=5, batch=2, seed0=rng.randint(0, 10 ** 6),
                     early_stop=False)
        ps.append(d.stat_gate["p_bonferroni"])
    return ps


def test_null_gate_pvalues_are_calibrated_on_the_campaign_path():
    n = 4000
    ps = _null_pvalues(n, 20261125)
    for a in (0.05, 0.10):
        rate = sum(1 for p in ps if p <= a) / n
        bound = a + 3 * math.sqrt(a * (1 - a) / n)          # nominal + 3 binomial s.e.
        assert rate <= bound, f"P(p_bonferroni <= {a}) = {rate:.4f} > {bound:.4f} under the null"
