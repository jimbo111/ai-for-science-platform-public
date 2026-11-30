"""Phase 1 — the closed discovery loop (Simulator + Belief + Scheduler).

All core tests use the deterministic StubSimulator (keyless/offline); the real
RDKit chemistry path is importorskip'd.
"""
from __future__ import annotations

import pytest

from aiscience.discovery.loop import DiscoveryLoop
from aiscience.discovery.simulator import StubSimulator


# ---- Simulator ----
def test_stub_simulator_deterministic_with_seed_noise():
    sim = StubSimulator(noise=0.1)
    # true_value is fixed per candidate; evaluate is deterministic per (candidate, seed)
    assert sim.true_value("mol-x", "quality") == sim.true_value("mol-x", "quality")
    assert sim.evaluate("mol-x", seed=1) == sim.evaluate("mol-x", seed=1)
    assert sim.evaluate("mol-x", seed=1) != sim.evaluate("mol-x", seed=2)   # different draw
    # noise=0 collapses evaluate onto the true value
    s0 = StubSimulator(noise=0.0)
    assert s0.evaluate("mol-x", seed=5) == s0.true_value("mol-x", "quality")
    assert s0.is_valid("CCO") and not s0.is_valid("   ")


# ---- Loop: optimization correctness ----
def test_loop_finds_best_candidate_noiseless():
    sim = StubSimulator(noise=0.0)
    cands = [f"mol-{i}" for i in range(20)]
    truth = max(cands, key=lambda c: sim.true_value(c, "quality"))
    d = DiscoveryLoop(sim, replicates=2).run(cands, objective="quality", rounds=3, batch=6)
    assert d.best == truth                                   # discovers the true argmax
    assert abs(d.estimate.mean - sim.true_value(truth, "quality")) < 1e-9
    assert d.estimate.std < 1e-6                             # noiseless -> certain


def test_loop_active_learning_reduces_uncertainty():
    sim = StubSimulator(noise=0.1)
    cands = [f"m{i}" for i in range(16)]
    d = DiscoveryLoop(sim, replicates=3, exploration=1.0).run(
        cands, objective="quality", rounds=5, batch=6, early_stop=False)
    # the leader was re-tested across rounds (budget spent where it matters)...
    assert d.estimate.n > 3
    # ...so its belief uncertainty tightened
    assert d.estimate.std < 0.1
    assert d.evaluations > len(cands)                        # more evals than a single pass


# ---- Loop: content-addressed scheduler cache ----
class _CountingSim(StubSimulator):
    def __init__(self, noise=0.05):
        super().__init__(noise)
        self.calls = 0

    def evaluate(self, candidate, *, objective="quality", seed=0):
        self.calls += 1
        return super().evaluate(candidate, objective=objective, seed=seed)


def test_repeated_identical_run_measures_again_with_the_same_result():
    # each run() has its own scheduler: a repeated identical run calls the oracle again (no
    # loop-lifetime cache replays results), and the seed-deterministic stub gives the
    # same report
    sim = _CountingSim()
    loop = DiscoveryLoop(sim, replicates=2, max_concurrent=4)
    cands = [f"c{i}" for i in range(10)]
    d1 = loop.run(cands, objective="quality", rounds=3, batch=4, seed0=0, early_stop=False)
    first = sim.calls
    assert first > 0
    d2 = loop.run(cands, objective="quality", rounds=3, batch=4, seed0=0, early_stop=False)
    assert sim.calls == 2 * first
    assert (d1.best, d1.estimate, d1.stat_gate) == (d2.best, d2.estimate, d2.stat_gate)


# ---- Loop: critique gate and caveats ----
def test_loop_drops_invalid_candidates():
    d = DiscoveryLoop(StubSimulator(noise=0.0)).run(
        ["good-a", "good-b", "", "   "], objective="quality", rounds=2)
    assert d.best in ("good-a", "good-b")
    assert any("invalid" in c.lower() for c in d.caveats)


def test_loop_surfaces_caveats_and_human_gate():
    d = DiscoveryLoop(StubSimulator(noise=0.0)).run(["a", "b", "c"], objective="quality", rounds=1)
    joined = " ".join(d.caveats).lower()
    assert "in-silico" in joined and "false-discovery" in joined   # A1 + A2 surfaced
    assert d.gate == "pending-human-review"                        # never auto-accepted
    assert d.next_experiment in ("a", "b", "c")                    # suggests the next test


def test_loop_handles_all_invalid():
    d = DiscoveryLoop(StubSimulator(noise=0.0)).run(["", "  "], objective="quality", rounds=2)
    assert d.best == "" and d.evaluations == 0 and d.caveats


def test_loop_records_provenance(tmp_path):
    from aiscience.governance.provenance import RunLog
    log = RunLog(tmp_path)
    DiscoveryLoop(StubSimulator(noise=0.0), log=log).run(["a", "b"], objective="quality", rounds=1)
    assert any(e["event"] == "discover" for e in log.tail(5))


# ---- Copilot facade ----
def test_copilot_discover(tmp_path):
    from aiscience.app import Copilot
    from aiscience.config import Settings
    s = Settings()
    s.data_dir = tmp_path / ".aiscience"
    cop = Copilot(s, auto_index=False)                       # discovery needs no corpus index
    d = cop.discover("quality", rounds=3)
    assert d.best                                            # found a best from the default library
    assert d.estimate.n > 0
    assert any(e["event"] == "discover" for e in cop.log.tail(5))


# ---- Phase 1.1: candidate generation (guided search) ----
def test_null_generator_is_rank_only():
    d = DiscoveryLoop(StubSimulator(noise=0.0)).run(["a", "b", "c"], objective="quality", rounds=3)
    assert d.generated == 0                                   # default = no search, just ranking


def test_generation_grows_pool_and_never_hurts():
    from aiscience.discovery.generators import StringMutationGenerator
    sim = StubSimulator(noise=0.0)
    seed = ["seed-A", "seed-B", "seed-C"]
    base = DiscoveryLoop(sim, replicates=2).run(
        list(seed), objective="quality", rounds=4, batch=4, early_stop=False)
    gen = DiscoveryLoop(sim, replicates=2, generator=StringMutationGenerator(), generate_k=6).run(
        list(seed), objective="quality", rounds=4, batch=4, early_stop=False)
    assert gen.generated > 0                                  # searched beyond the seed pool
    # generation explores a superset, and `best` is always a tested candidate, so it can't lose
    assert sim.true_value(gen.best, "quality") >= sim.true_value(base.best, "quality")
    assert any("guided search" in c for c in gen.caveats)     # the caveat is reported


class _RecordingGenerator:
    """Proposes k deterministic distinct candidates and records how many were asked for."""
    name = "recording"

    def __init__(self):
        self.last_k = 0

    def reset(self, seed=0):
        pass

    def propose(self, leaders, k):
        self.last_k = k
        return [f"gen-{i:03d}" for i in range(k)]


def test_screening_over_generates_then_admits_acquisition_top_only():
    # Phase 1.3: with screen_factor=F the loop proposes generate_k*F candidates (a wide
    # net), scores them with the belief's cheap predict (NO oracle calls), and admits
    # only the top generate_k by acquisition into the expensive pool.
    from aiscience.discovery.surrogate import GPBelief, HashFeaturizer
    sim = StubSimulator(noise=0.0, landscape="structured")
    gen = _RecordingGenerator()
    loop = DiscoveryLoop(sim, replicates=2, generator=gen, generate_k=5, screen_factor=4,
                         belief_factory=lambda: GPBelief(HashFeaturizer(128), noise=0.05))
    d = loop.run(["seed-A", "seed-B", "seed-C"], objective="quality", rounds=3, batch=4,
                 early_stop=False)
    assert gen.last_k == 20                       # proposed generate_k * screen_factor = 5*4
    assert d.screened > 0                         # candidates were screened OUT (not admitted)
    # only the acquisition-top were admitted to the pool each generating round
    assert d.generated <= 5 * (d.rounds - 1)      # <= generate_k per generating round
    assert any("screen" in c.lower() for c in d.caveats)


def test_screen_factor_one_is_unchanged_behavior():
    # Default screen_factor=1: propose exactly generate_k, no screening (back-compat).
    gen = _RecordingGenerator()
    DiscoveryLoop(StubSimulator(noise=0.0), generator=gen, generate_k=6).run(
        ["a", "b"], objective="quality", rounds=2, batch=2, early_stop=False)
    assert gen.last_k == 6                         # proposed exactly generate_k, no over-generation


def test_screening_is_a_true_noop_for_a_nongeneralizing_belief():
    # Screening only makes sense when the belief can predict UNSEEN candidates.
    # The default SimpleBelief returns a flat prior for unseen ones, so screening it would be
    # arbitrary AND would falsely claim "surrogate-screened OUT". With a non-generalizing
    # belief, screen_factor must collapse to 1: propose generate_k, no over-generation, no
    # false caveat.
    gen = _RecordingGenerator()
    d = DiscoveryLoop(StubSimulator(noise=0.0), generator=gen, generate_k=6, screen_factor=8).run(
        ["a", "b", "c"], objective="quality", rounds=3, batch=4, early_stop=False)
    assert gen.last_k == 6                         # NOT 6*8 — no over-generation without a real surrogate
    assert d.screened == 0
    assert not any("screened out" in c.lower() for c in d.caveats)  # no false "screened OUT" claim


def test_screened_generation_beats_unscreened_at_equal_budget():
    # Phase 1.3 proof (architecture/18 deferred item): at EQUAL oracle budget, GP-screened
    # generation (over-generate -> cheap GP filter -> evaluate the surrogate's top) finds a
    # higher-value optimum than unscreened generation, on the structured oracle where the GP
    # can generalize. Asserted on the mean over seeds (per-seed is noisy; the mean is stable).
    import random
    from aiscience.discovery.generators import StringMutationGenerator
    from aiscience.discovery.surrogate import GPBelief, HashFeaturizer

    def best_value(seed, screen_factor):
        rng = random.Random(seed)
        pool = [f"s{seed}-{rng.randint(0, 99999):05d}" for _ in range(8)]
        sim = StubSimulator(noise=0.04, landscape="structured")
        d = DiscoveryLoop(sim, replicates=2, generator=StringMutationGenerator(),
                          generate_k=6, screen_factor=screen_factor,
                          belief_factory=lambda: GPBelief(HashFeaturizer(128), noise=0.05)).run(
            list(pool), objective="quality", rounds=6, batch=6, seed0=0, early_stop=False)
        return sim.true_value(d.best, "quality"), d.evaluations

    unscreened, screened, budgets = [], [], set()
    for s in range(12):
        u, bu = best_value(s, 1)
        v, bv = best_value(s, 8)
        unscreened.append(u); screened.append(v); budgets.add(bu); budgets.add(bv)
    assert len(budgets) == 1                      # equal oracle budget (screening spends no oracle calls)
    assert sum(screened) / 12 > sum(unscreened) / 12   # the surrogate filter finds a better optimum


def test_multimodal_landscape_has_multiple_separated_peaks():
    from aiscience.discovery.simulator import StubSimulator, _MM_ANCHORS
    sim = StubSimulator(landscape="multimodal")
    peaks = [sim.true_value(a, "quality") for a in _MM_ANCHORS]
    assert all(0.0 <= p <= 1.0 for p in peaks)
    assert all(p > 0.6 for p in peaks)                       # each anchor is a real peak
    assert max(peaks) - min(peaks) > 0.05                    # distinct heights (one is global-best)
    assert sim.true_value("qwxyz-off-peak-nonsense", "quality") < min(peaks)   # valleys between peaks


def _mean_pairwise_sim(belief, batch):
    sims = [belief.similarity(batch[i], batch[j])
            for i in range(len(batch)) for j in range(i + 1, len(batch))]
    return sum(sims) / len(sims) if sims else 0.0


def test_batch_diversity_selects_less_redundant_batch():
    # q-acquisition (doc 14 §C): pure-UCB fills a batch from the single best CLUSTER
    # (near-duplicates); diversity (local penalization) spreads it across distinct regions.
    from aiscience.discovery.surrogate import GPBelief, HashFeaturizer
    b = GPBelief(HashFeaturizer(128), noise=0.02)
    clusters = {"AAAAAAAA": 0.90, "MMMMMMMM": 0.86, "ZZZZZZZZ": 0.82}   # 3 well-separated regions
    cands = []
    for base, val in clusters.items():
        for i in range(6):                                 # near-duplicate members per cluster
            c = base[:7] + "ABMNYZ"[i]
            b.register(c); b.update(c, val); cands.append(c)
    beliefs = {"quality": b}

    loop_plain = DiscoveryLoop(StubSimulator(), batch_diversity=0.0)
    loop_div = DiscoveryLoop(StubSimulator(), batch_diversity=0.8)
    pure = loop_plain._select_batch(beliefs, ["quality"], [1.0], cands, 3)
    div = loop_div._select_batch(beliefs, ["quality"], [1.0], cands, 3)

    assert len(pure) == len(div) == 3
    assert _mean_pairwise_sim(b, div) < _mean_pairwise_sim(b, pure)   # diversity = less redundant
    # diversity covers all 3 distinct clusters; pure-UCB concentrates on the best one
    assert len({c[:7] for c in div}) > len({c[:7] for c in pure})


def test_batch_diversity_incremental_matches_bruteforce():
    # perf refactor: the running-max local-penalization (O(k*n)) must select EXACTLY the same
    # batch as the brute-force max-over-selected (O(k^2*n)) it replaces.
    import math

    from aiscience.discovery.surrogate import GPBelief, HashFeaturizer
    b = GPBelief(HashFeaturizer(128), noise=0.02)
    cands = []
    for base, val in {"AAAAAAAA": 0.9, "MMMMMMMM": 0.86, "ZZZZZZZZ": 0.82, "QQQQQQQQ": 0.8}.items():
        for i in range(5):
            c = base[:7] + "ABMNY"[i]
            b.register(c); b.update(c, val); cands.append(c)
    beliefs = {"quality": b}
    loop = DiscoveryLoop(StubSimulator(), batch_diversity=0.7)
    got = loop._select_batch(beliefs, ["quality"], [1.0], cands, 6)

    # brute-force reference (the original O(k^2 n) logic). Use the SAME batched UCB source
    # _select_batch consumes (_ucb_map) so this isolates the penalization algorithm — per-candidate
    # _ucb differs from the batched predict at the 1e-16 level, which flips selection among exact
    # value-ties (two candidates sharing a base value), and that numeric source is not what this
    # test verifies.
    ucb = loop._ucb_map(beliefs, ["quality"], [1.0], cands)
    sim = b.similarity
    remaining = sorted(cands, key=lambda c: ucb[c], reverse=True)
    ref: list = []
    while remaining and len(ref) < 6:
        best, best_score = remaining[0], -math.inf
        for c in remaining:
            pen = max((sim(c, s) for s in ref), default=0.0)
            sc = ucb[c] - 0.7 * pen
            if sc > best_score:
                best, best_score = c, sc
        ref.append(best); remaining.remove(best)
    assert got == ref


def test_batch_diversity_zero_is_pure_ucb():
    # default batch_diversity=0 -> exact top-batch-by-UCB (back-compat)
    from aiscience.discovery.surrogate import GPBelief, HashFeaturizer
    b = GPBelief(HashFeaturizer(64), noise=0.02)
    for c, v in [("aaa", 0.9), ("bbb", 0.5), ("ccc", 0.7), ("ddd", 0.3)]:
        b.register(c); b.update(c, v)
    beliefs = {"quality": b}
    loop = DiscoveryLoop(StubSimulator(), batch_diversity=0.0)
    got = loop._select_batch(beliefs, ["quality"], [1.0], ["aaa", "bbb", "ccc", "ddd"], 2)
    want = sorted(["aaa", "bbb", "ccc", "ddd"],
                  key=lambda c: loop._ucb(beliefs, ["quality"], [1.0], c), reverse=True)[:2]
    assert got == want


def test_string_mutation_generator_produces_valid_distinct():
    from aiscience.discovery.generators import StringMutationGenerator
    g = StringMutationGenerator()
    out = g.propose(["HELLO", "WORLD"], 6)
    assert len(out) == 6 and all(o for o in out)             # non-empty mutations
    assert any(o not in ("HELLO", "WORLD") for o in out)    # actually mutated


def test_rdkit_synthesizability_gate_rejects_charged_exotic():
    pytest.importorskip("rdkit")
    from aiscience.discovery.simulator import RDKitSimulator
    sim = RDKitSimulator(noise=0.0)
    odd = "COC1=CC=C2C=C([P-1](C)C(=O)O)C=CC2=C1"          # SELFIES-valid but charged P (odd)
    assert sim.is_valid(odd)                                # RDKit parses it...
    assert not sim.is_synthesizable(odd)                    # ...but the synth gate rejects it
    assert sim.is_synthesizable("CC(=O)Oc1ccccc1C(=O)O")    # aspirin passes


def test_selfies_generation_valid_molecules():
    pytest.importorskip("selfies")
    pytest.importorskip("rdkit")
    from aiscience.discovery.generators import SelfiesMutationGenerator
    from aiscience.discovery.simulator import RDKitSimulator
    sim = RDKitSimulator(noise=0.0)
    out = SelfiesMutationGenerator().propose(["CC(=O)Oc1ccccc1C(=O)O"], 5)   # mutate aspirin
    assert out and all(sim.is_valid(s) for s in out)        # every proposal is a real molecule


# ---- Phase 1.1: LLM-proposed candidates (the AutoResearch insight) ----
class _CannedLLM:
    name = "canned"
    def __init__(self, text):
        self._t = text
        self.calls = 0
    def complete(self, prompt, *, max_tokens=512, temperature=0.0):
        self.calls += 1
        return self._t


def test_llm_generator_parses_messy_output():
    from aiscience.discovery.generators import LLMGenerator
    llm = _CannedLLM("1. cand-X\n- cand-Y\n  * cand-Z \n`cand-W`\n\ncand-X")  # markers, dup, blank
    assert LLMGenerator(llm).propose(["seed"], 5) == ["cand-X", "cand-Y", "cand-Z", "cand-W"]


def test_llm_generator_robust_to_failure_and_empty():
    from aiscience.discovery.generators import LLMGenerator

    class _Boom:
        name = "boom"
        def complete(self, *a, **k):
            raise RuntimeError("LLM down")
    assert LLMGenerator(_Boom()).propose(["a"], 3) == []         # error -> [] (never crashes the loop)
    assert LLMGenerator(_CannedLLM("x")).propose([], 3) == []    # no leaders -> []
    assert LLMGenerator(_CannedLLM("x")).propose(["a"], 0) == []  # k=0 -> []


def test_llm_generator_grows_pool_in_loop():
    from aiscience.discovery.generators import LLMGenerator
    sim = StubSimulator(noise=0.0)
    llm = _CannedLLM("alpha\nbeta\ngamma\ndelta")
    d = DiscoveryLoop(sim, generator=LLMGenerator(llm), generate_k=4).run(
        ["seed-1", "seed-2"], objective="quality", rounds=3, early_stop=False)
    assert d.generated >= 1 and llm.calls > 0                    # LLM proposals entered the pool


# ---- Real chemistry (optional) ----
def test_rdkit_simulator_real_chemistry():
    pytest.importorskip("rdkit")
    from aiscience.discovery.library import default_library
    from aiscience.discovery.simulator import RDKitSimulator

    sim = RDKitSimulator(noise=0.0)
    assert sim.is_valid("CC(=O)Oc1ccccc1C(=O)O")             # aspirin parses
    assert not sim.is_valid("not_a_molecule((")              # garbage rejected
    assert 0.0 <= sim.true_value("CC(=O)Oc1ccccc1C(=O)O", "qed") <= 1.0
    d = DiscoveryLoop(sim, replicates=2).run(default_library(), objective="qed", rounds=3)
    assert d.best and 0.0 <= d.estimate.mean <= 1.0


def test_structured_landscape_is_feature_smooth():
    import random
    from aiscience.discovery.simulator import StubSimulator
    sim = StubSimulator(landscape="structured")
    base = "molecule_scaffold_core"
    v0 = sim.true_value(base, "quality")
    near = [sim.true_value(base + str(i), "quality") for i in range(20)]      # share most trigrams
    rng = random.Random(0)
    far = [sim.true_value(f"unrelated_{rng.randint(0, 99999)}", "quality") for _ in range(20)]
    near_dev = sum(abs(v - v0) for v in near) / len(near)
    far_dev = sum(abs(v - v0) for v in far) / len(far)
    assert near_dev < far_dev                                                 # feature-smooth landscape
    assert all(0.0 <= v <= 1.0 for v in near + far)
    # default landscape unchanged + deterministic
    assert StubSimulator().true_value("x", "quality") == StubSimulator().true_value("x", "quality")
    assert sim.true_value("x", "quality") == sim.true_value("x", "quality")


def _random_search(sim, pool, budget, replicates):
    obs, n, seed, i = {}, 0, 0, 0
    order = list(pool)
    while n < budget:
        c = order[i % len(order)]; i += 1
        vals = obs.setdefault(c, [])
        for _ in range(replicates):
            seed += 1
            vals.append(sim.evaluate(c, objective="quality", seed=seed)); n += 1
            if n >= budget:
                break
    return max(obs, key=lambda c: sum(obs[c]) / len(obs[c]))


def test_gp_loop_is_more_sample_efficient_than_random_on_structured_oracle():
    import random
    from aiscience.discovery.simulator import StubSimulator
    from aiscience.discovery.surrogate import GPBelief, HashFeaturizer
    gp_regret, rand_regret = [], []
    for t in range(6):
        rng = random.Random(t)
        pool = [f"t{t}-cand-{rng.randint(0, 99999):05d}" for _ in range(24)]
        sim = StubSimulator(noise=0.05, landscape="structured")
        opt = max(sim.true_value(c, "quality") for c in pool)
        d = DiscoveryLoop(sim, replicates=2, belief_factory=lambda: GPBelief(HashFeaturizer(128), noise=0.05)).run(
            list(pool), objective="quality", rounds=5, batch=6, seed0=0, early_stop=False)
        rb = _random_search(sim, pool, d.evaluations, 2)               # SAME budget
        gp_regret.append(opt - sim.true_value(d.best, "quality"))
        rand_regret.append(opt - sim.true_value(rb, "quality"))
    mean_gp = sum(gp_regret) / len(gp_regret)
    mean_rand = sum(rand_regret) / len(rand_regret)
    assert mean_gp < mean_rand                          # AL+GP reaches a better optimum at equal budget
    assert mean_gp < 0.10                               # ...and is near the true optimum


# ---- Multi-objective confidence is about the scalarised winner ----
class _VecSim(StubSimulator):
    def __init__(self, table, noise=0.02):
        super().__init__(noise=noise, objectives=("q1", "q2"))
        self._t = table

    def true_value(self, candidate, objective="q1"):
        return self._t[candidate][0 if objective == "q1" else 1]


def test_specialists_do_not_make_a_compromise_winner_confident():
    # A leads q1, B leads q2, each by a wide margin; the reported best is the equal-weight
    # compromise M, whose lead over N is 0.02. Per-objective confident_enough() said True and
    # stopped the run after one round.
    t = {"A": (0.95, 0.05), "B": (0.05, 0.95), "M": (0.55, 0.55), "N": (0.50, 0.52), "P": (0.3, 0.3)}
    d = DiscoveryLoop(_VecSim(t)).run(list(t), objectives=["q1", "q2"], rounds=10)
    assert d.best == "M"
    assert d.confident is False and d.rounds > 1


def test_specialists_vs_tied_compromise_is_not_confident():
    t = {"X": (1.0, 0.0), "Y": (0.0, 1.0), "Z": (0.52, 0.52)}
    d = DiscoveryLoop(_VecSim(t, noise=0.001)).run(list(t), objectives=["q1", "q2"], rounds=4)
    assert d.best == "Z" and d.confident is False


def test_clear_compromise_winner_is_confident_and_stops_early():
    t = {"A": (0.95, 0.05), "B": (0.05, 0.95), "M": (0.9, 0.9), "N": (0.50, 0.52), "P": (0.3, 0.3)}
    d = DiscoveryLoop(_VecSim(t)).run(list(t), objectives=["q1", "q2"], rounds=10)
    assert d.best == "M" and d.confident is True and d.rounds < 10


def test_multiobjective_prereg_names_the_scalarised_stopping_rule(tmp_path):
    import json

    from aiscience.governance.provenance import RunLog
    log = RunLog(tmp_path)
    t = {"A": (0.9, 0.9), "B": (0.1, 0.1)}
    DiscoveryLoop(_VecSim(t), log=log).run(list(t), objectives=["q1", "q2"], rounds=2)
    pre = [e for e in log.tail(20) if e["event"] == "preregister"]
    stopping = json.dumps(pre[-1])
    assert "scalarised confident_enough" in stopping and "z=2" in stopping


def test_run_log_records_the_gp_noise_estimate(tmp_path):
    from aiscience.discovery.surrogate import GPBelief, HashFeaturizer
    from aiscience.governance.provenance import RunLog
    log = RunLog(tmp_path)
    DiscoveryLoop(StubSimulator(noise=0.2), replicates=3, log=log,
                  belief_factory=lambda: GPBelief(HashFeaturizer())).run(
        [f"c{i}" for i in range(8)], objective="quality", rounds=1)
    rec = [e for e in log.tail(5) if e["event"] == "discover"][-1]
    assert rec["fit_noise"] is not None and 0.05 < rec["fit_noise"] < 0.5
    assert rec["fit_jitter_scale"] >= 1.0
    log2 = RunLog(tmp_path / "simple")
    DiscoveryLoop(StubSimulator(noise=0.0), log=log2).run(["a", "b"], objective="quality", rounds=1)
    rec2 = [e for e in log2.tail(5) if e["event"] == "discover"][-1]
    assert rec2["fit_noise"] is None


class _CountingGenerator:
    """Wraps a generator and counts propose() calls."""
    def __init__(self, inner):
        self.inner = inner
        self.name = inner.name
        self.calls = 0

    def reset(self, seed=0):
        self.inner.reset(seed)

    def propose(self, leaders, k):
        self.calls += 1
        return self.inner.propose(leaders, k)


def test_pool_al_generates_every_non_final_round():
    # When the belief was confident but an untested candidate was still promising, pool-AL
    # `continue`d past the generation/pruning block, so those rounds proposed nothing
    from aiscience.discovery.generators import StringMutationGenerator
    from aiscience.discovery.surrogate import GPBelief, HashFeaturizer
    gen = _CountingGenerator(StringMutationGenerator())
    d = DiscoveryLoop(StubSimulator(noise=0.02, landscape="structured"), replicates=2, seed_size=6,
                      generator=gen, generate_k=4,
                      belief_factory=lambda: GPBelief(HashFeaturizer(64))).run(
        [f"cand{i:03d}" for i in range(60)], objective="quality", rounds=8, batch=4, early_stop=True)
    assert gen.calls == d.rounds - 1


# ---- Multi-objective weight schedule ----
def test_weights_tile_the_two_objective_simplex():
    from collections import Counter

    from aiscience.discovery.loop import _weights
    ws = [_weights(2, r) for r in range(1000)]
    deciles = Counter(min(int(w[0] * 10), 9) for w in ws)
    assert all(50 <= deciles.get(k, 0) <= 150 for k in range(10)), deciles   # was: four empty deciles
    common = Counter(tuple(round(x, 3) for x in w) for w in ws).most_common(1)[0][1]
    assert common < 10                                                     # was 499 x [1/3, 2/3]


@pytest.mark.parametrize("m", range(1, 7))
def test_weights_are_positive_normalised_and_deterministic(m):
    from aiscience.discovery.loop import _weights
    for r in range(200):
        w = _weights(m, r)
        assert len(w) == m and all(x > 0 for x in w) and abs(sum(w) - 1.0) < 1e-9
        assert w == _weights(m, r)
    if m == 1:
        assert all(_weights(1, r) == [1.0] for r in range(20))


def test_multiobjective_prereg_names_the_scalarisation(tmp_path):
    from aiscience.governance.provenance import RunLog
    log = RunLog(tmp_path)
    t = {"A": (0.9, 0.9), "B": (0.1, 0.1)}
    DiscoveryLoop(_VecSim(t), log=log).run(list(t), objectives=["q1", "q2"], rounds=1)
    pre = [e for e in log.tail(20) if e["event"] == "preregister"][-1]
    assert "linear-kronecker-v2" in str(pre)
    log1 = RunLog(tmp_path / "single")
    DiscoveryLoop(StubSimulator(), log=log1).run(["a", "b"], objective="quality", rounds=1)
    pre1 = [e for e in log1.tail(20) if e["event"] == "preregister"][-1]
    assert "scalarisation" not in str(pre1)                 # single-objective plans are unchanged


# ---- One identity per LWE config in the loop ----
def test_lwe_spellings_of_one_config_are_one_candidate():
    from aiscience.discovery.lwe import LWEAttackSimulator
    spellings = ["n=80,h=3", "h=3,n=80", "n=80,h=3,q=3329", "N=80,H=3", "n=80.0,h=3", " n = 80 , h = 3 "]
    sim = LWEAttackSimulator()
    assert all(sim.is_valid(c) for c in spellings)
    d = DiscoveryLoop(sim, replicates=3).run(spellings + ["n=40,h=2"], objective="crack", rounds=2)
    assert d.stat_gate["n_compared"] == 2                     # was 7
    assert d.pool_size == 2
    assert {c for c, _, _ in d.leaderboard} == {"n=80,h=3", "n=40,h=2"}
    assert any("5 candidate(s) were spelling variants" in c for c in d.caveats)


def test_simulator_without_canonical_keeps_raw_spellings():
    d = DiscoveryLoop(StubSimulator(noise=0.01)).run(["a", "A", " a"], objective="quality", rounds=1)
    assert d.pool_size == 3 and not any("spelling variants" in c for c in d.caveats)


# ---- Knobs that had no effect are reported ----
def test_ignored_screen_factor_and_batch_diversity_are_caveated():
    from aiscience.discovery.generators import StringMutationGenerator
    d = DiscoveryLoop(StubSimulator(noise=0.05), screen_factor=4, batch_diversity=0.8,
                      generator=StringMutationGenerator()).run(
        [f"c{i}" for i in range(8)], objective="quality", rounds=2, batch=4)
    assert sum("screen_factor=4 was ignored" in c for c in d.caveats) == 1
    assert sum("batch_diversity=0.8 was ignored" in c for c in d.caveats) == 1


def test_generalizing_surrogate_gets_no_ignored_knob_caveat():
    from aiscience.discovery.generators import StringMutationGenerator
    from aiscience.discovery.surrogate import GPBelief, HashFeaturizer
    d = DiscoveryLoop(StubSimulator(noise=0.05), screen_factor=4, batch_diversity=0.8,
                      generator=StringMutationGenerator(),
                      belief_factory=lambda: GPBelief(HashFeaturizer(64))).run(
        [f"c{i}" for i in range(8)], objective="quality", rounds=2, batch=4)
    assert not any("was ignored" in c for c in d.caveats)


def test_single_fidelity_oracle_says_fidelity_was_ignored():
    class _OneFid(StubSimulator):
        name = "onefid"
        supports_fidelity = False

    d = DiscoveryLoop(_OneFid(noise=0.01), replicates=2, confirm_fidelity="high").run(
        ["a", "b", "c"], objective="quality", rounds=2)
    assert any("fidelity settings were ignored: the onefid oracle has a single fidelity" in c
               for c in d.caveats)
    assert not any("confirmed at" in c for c in d.caveats)


# ---- Distinct generated count, multiplicity wording ----
def test_generated_counts_distinct_candidates_after_pruning(monkeypatch):
    from aiscience.discovery.generators import StringMutationGenerator
    from aiscience.reasoning.belief import SimpleBelief
    seen: set = set()
    real = SimpleBelief.register

    def spy(self, candidate, **kw):
        seen.add(candidate)
        return real(self, candidate, **kw)
    monkeypatch.setattr(SimpleBelief, "register", spy)
    seeds = [f"s{i:02d}" for i in range(12)]
    for gk, mp in ((8, 20), (8, 14), (12, 14)):          # generated was 48/47/70 vs 43/40/61 distinct
        seen.clear()
        d = DiscoveryLoop(StubSimulator(noise=0.05), replicates=2, generator=StringMutationGenerator(),
                          generate_k=gk, max_pool=mp).run(
            list(seeds), objective="quality", rounds=8, batch=4, early_stop=False)
        assert d.generated == len(seen - set(seeds))
        assert not any("out of a pool of" in c for c in d.caveats)
        assert any("remain in the live pool" in c for c in d.caveats)
