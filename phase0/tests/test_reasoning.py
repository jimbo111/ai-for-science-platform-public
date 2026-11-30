"""Tests for the two foundational shapes (Belief, ExperimentScheduler) and
grounded hypothesis generation."""
from __future__ import annotations

from aiscience.reasoning.belief import SimpleBelief
from aiscience.reasoning.hypotheses import HypothesisGenerator
from aiscience.reasoning.scheduler import Experiment, ExperimentScheduler, demo_runner


# ---- Belief (the world-model "whiteboard") ----
def test_belief_predict_update_and_uncertainty_shrinks():
    b = SimpleBelief()
    b.register("A", prior_mean=0.5, prior_std=0.5)
    e0 = b.predict("A")
    assert e0.n == 0 and e0.std > 0
    for v in (0.8, 0.82, 0.79, 0.81):
        b.update("A", v)
    e1 = b.predict("A")
    assert e1.n == 4
    assert abs(e1.mean - 0.805) < 0.05
    assert e1.std < e0.std            # uncertainty shrinks with observations


def test_belief_most_informative_next_and_confidence():
    b = SimpleBelief()
    for c in ("A", "B", "C"):
        b.register(c, prior_mean=0.0, prior_std=1.0)
    assert b.most_informative_next() in {"A", "B", "C"}   # picks an uncertain one
    assert not b.confident_enough()
    for _ in range(10):
        b.update("A", 0.9)
        b.update("B", 0.1)
        b.update("C", 0.1)
    assert b.confident_enough()       # leader clearly ahead + low uncertainty


# ---- ExperimentScheduler (the parallel, content-addressed shape) ----
def test_simple_belief_reports_unbiased_sem():
    # predict().std was the BIASED MLE SEM sqrt(popvar/n), understating the SE by
    # sqrt((n-1)/n) -> it inflated the A2 gate's t-statistic -> realized type-I ~0.06 vs 0.05 at
    # small replicates (and fed the federated FDR ledger). Use the Bessel-corrected unbiased SEM.
    import math
    b = SimpleBelief(); b.register("x")
    vals = [0.4, 0.6, 0.5, 0.55, 0.45]
    for v in vals:
        b.update("x", v)
    n = len(vals); m = sum(vals) / n
    unbiased_sem = math.sqrt(sum((x - m) ** 2 for x in vals) / (n - 1) / n)
    assert abs(b.predict("x").std - unbiased_sem) < 1e-12


def test_belief_rejects_non_finite_observations():
    # A NaN/inf from a failed oracle poisoned the belief — predict()
    # returned mean=std=nan, and the confidence gate ('nan > max_std' is False) then flipped
    # to confident=True on garbage. Non-finite observations must be rejected, not absorbed.
    import math
    b = SimpleBelief()
    b.register("x", prior_mean=0.5, prior_std=0.5)
    for v in (float("nan"), float("inf"), float("-inf")):
        b.update("x", v)
    assert b.count("x") == 0                       # nothing absorbed
    e = b.predict("x")
    assert math.isfinite(e.mean) and math.isfinite(e.std)
    assert b.confident_enough() is False           # never 'confident' on a poisoned/empty arm
    b.update("x", 0.6)                              # a valid value after the bad ones still works
    assert b.count("x") == 1 and math.isfinite(b.predict("x").mean)


def test_gp_belief_rejects_non_finite_observations():
    import math

    from aiscience.discovery.surrogate import GPBelief, HashFeaturizer
    g = GPBelief(HashFeaturizer(32))
    g.register("x"); g.update("x", float("nan")); g.update("x", float("inf"))
    assert g.count("x") == 0
    g.update("x", 0.7)
    assert g.count("x") == 1 and math.isfinite(g.predict("x").mean)


def test_idempotency_key_includes_inputs_not_just_params():
    base = dict(domain="chem", simulator_id="sim", params={"x": 1}, seed=0)
    e1 = Experiment(**base, inputs={"structure": "AAA"})
    e2 = Experiment(**base, inputs={"structure": "BBB"})  # only input file differs
    assert e1.idempotency_key != e2.idempotency_key       # the 11 §C3 fix
    e3 = Experiment(**base, inputs={"structure": "AAA"})
    assert e1.idempotency_key == e3.idempotency_key       # deterministic


def test_idempotency_key_canonicalizes_sets_deterministically():
    # json.dumps(..., default=str) stringified a set in HASH
    # order, so identical content hashed differently across processes (PYTHONHASHSEED), breaking
    # the content-addressed-cache guarantee. A set param must canonicalize to its sorted form,
    # so it hashes identically to the equivalent sorted list (hashseed-independent).
    e_set = Experiment(domain="d", simulator_id="s", params={"tags": {"b", "a", "c"}}, seed=0)
    e_list = Experiment(domain="d", simulator_id="s", params={"tags": ["a", "b", "c"]}, seed=0)
    assert e_set.idempotency_key == e_list.idempotency_key


def test_scheduler_caches_and_runs_parallel():
    sched = ExperimentScheduler(runner=demo_runner, max_concurrent=4)
    exps = [Experiment(domain="d", simulator_id="s", params={"x": i}) for i in range(6)]
    r1 = sched.run(exps)
    assert len(r1) == 6 and all(r.ok and not r.cached for r in r1)
    r2 = sched.run(exps)                                   # identical -> cache hits
    assert all(r.cached for r in r2)
    # results are deterministic for a given key
    assert {r.key: r.output["objective"] for r in r1} == {r.key: r.output["objective"] for r in r2}


def test_scheduler_parallel_path_overlaps_runner_calls():
    # the test above is named for parallelism but never observed it: count the runner calls that
    # are in flight at once (each sleeps briefly so overlapping threads are seen) and require >1.
    import threading
    import time
    lock = threading.Lock()
    state = {"now": 0, "peak": 0}

    def slow_runner(exp):
        with lock:
            state["now"] += 1
            state["peak"] = max(state["peak"], state["now"])
        time.sleep(0.05)
        with lock:
            state["now"] -= 1
        return {"objective": float(exp.params["x"])}

    sched = ExperimentScheduler(runner=slow_runner, max_concurrent=4)
    res = sched.run([Experiment(domain="d", simulator_id="s", params={"x": i}) for i in range(8)])
    assert all(r.ok for r in res)
    assert 1 < state["peak"] <= 4                          # overlapped, and capped by max_concurrent


def test_scheduler_cache_is_isolated_from_caller_mutation():
    # The cache handed out its stored output dict BY REFERENCE, so a caller mutating a
    # returned result corrupted the cache (and every future hit) for that key. Deep copy protects
    # NESTED mutables too, so a runner returning {"trace": [...]} is safe.
    def nested_runner(exp):
        return {"objective": 1.0, "trace": [1, 2, 3]}
    sched = ExperimentScheduler(runner=nested_runner, max_concurrent=2)
    e = Experiment(domain="d", simulator_id="s", params={"x": 1})
    r1 = sched.run([e])[0]
    r1.output["objective"] = 999.0                    # caller mutates its own result (top level)...
    r1.output["trace"].append(999)                    # ...and a nested structure
    r2 = sched.run([e])[0]                             # identical -> cache hit
    assert r2.cached and r2.output["objective"] == 1.0 and r2.output["trace"] == [1, 2, 3]


def test_scheduler_dedup_runs_each_unique_key_once():
    import threading
    calls = {"n": 0}
    lock = threading.Lock()

    def counting(exp):
        with lock:
            calls["n"] += 1
        return {"objective": 1.0}

    sched = ExperimentScheduler(runner=counting, max_concurrent=8)
    # 3 unique experiments, each duplicated 3x in the batch
    base = [Experiment(domain="d", simulator_id="s", params={"x": i}) for i in range(3)]
    batch = base * 3
    results = sched.run(batch)
    assert len(results) == len(batch) == 9          # results align to input order
    assert calls["n"] == 3                          # each unique key ran exactly once
    # duplicates share the same key + output
    assert results[0].key == results[3].key == results[6].key


def test_scheduler_isolates_runner_errors():
    def bad(exp):
        raise ValueError("boom")
    sched = ExperimentScheduler(runner=bad, max_concurrent=2)
    res = sched.run([Experiment(domain="d", simulator_id="s", params={"x": 1})])
    assert len(res) == 1 and not res[0].ok and "boom" in res[0].error


def test_scheduler_serial_path_matches_parallel(monkeypatch):
    # Parallel=False runs the batch serially (no thread pool) for in-process/cheap oracles.
    # It must be behaviourally identical to the parallel path: same outputs, dedup, ordering, errors.
    def runner(exp):
        if exp.params["x"] == 2:
            raise ValueError("boom")
        return {"objective": exp.params["x"] / 10.0}
    base = [Experiment(domain="d", simulator_id="s", params={"x": i}) for i in range(4)]
    batch = base * 2                                     # duplicates across the batch
    par = ExperimentScheduler(runner=runner, max_concurrent=8, parallel=True).run(batch)
    ser = ExperimentScheduler(runner=runner, max_concurrent=8, parallel=False).run(batch)
    assert [r.output for r in par] == [r.output for r in ser]
    assert [r.key for r in par] == [r.key for r in ser]       # same order + dedup
    assert [r.ok for r in par] == [r.ok for r in ser]         # the x==2 error is isolated either way
    # a cheap in-process simulator wires the loop's scheduler to the serial path
    from aiscience.discovery.loop import DiscoveryLoop
    from aiscience.discovery.simulator import StubSimulator
    assert getattr(StubSimulator(), "cheap", False) is True
    assert DiscoveryLoop(StubSimulator()).scheduler.parallel is False



# ---- One bad experiment never kills the batch ----

import pytest


@pytest.mark.parametrize("parallel", [True, False])
def test_scheduler_unkeyable_experiment_is_an_isolated_error(parallel):
    sched = ExperimentScheduler(runner=lambda e: {"objective": 1.0}, max_concurrent=4, parallel=parallel)
    good = [Experiment(domain="d", simulator_id="s", params={"x": i}) for i in range(2)]
    bad = Experiment(domain="d", simulator_id="s", params={"x": object()})
    res = sched.run([good[0], bad, good[1]])
    assert len(res) == 3
    assert res[0].ok and res[2].ok
    assert not res[1].ok and res[1].error.startswith("unkeyable: TypeError")
    assert res[1].key == "unkeyable:1" and res[1].experiment is bad
    # a tuple dict key and mixed int/str dict keys are now canonicalisable, not errors
    odd = [Experiment(domain="d", simulator_id="s", params={(1, 2): "a"}),
           Experiment(domain="d", simulator_id="s", params={1: "a", "b": 2})]
    assert all(r.ok for r in sched.run(odd))


@pytest.mark.parametrize("parallel", [True, False])
def test_scheduler_uncopyable_output_is_returned_not_cached(parallel):
    import threading
    calls = {"n": 0}
    lock = threading.Lock()

    def runner(exp):
        with lock:
            calls["n"] += 1
        out = {"objective": float(exp.params["x"])}
        if exp.params["x"] == 1:
            out["lock"] = threading.Lock()            # cannot be deep-copied
        return out
    sched = ExperimentScheduler(runner=runner, max_concurrent=4, parallel=parallel)
    exps = [Experiment(domain="d", simulator_id="s", params={"x": i}) for i in range(3)]
    res = sched.run(exps)
    assert len(res) == 3 and all(r.ok for r in res)
    assert [r.output["objective"] for r in res] == [0.0, 1.0, 2.0]
    again = sched.run(exps)                            # the uncopyable one was not cached -> re-runs
    assert [r.cached for r in again] == [True, False, True]
    assert calls["n"] == 4


@pytest.mark.parametrize("parallel", [True, False])
def test_scheduler_runner_mutating_params_does_not_break_map_back(parallel):
    def runner(exp):
        exp.params["fidelity"] = "high"               # mutates the key's input
        return {"objective": 1.0}
    sched = ExperimentScheduler(runner=runner, max_concurrent=4, parallel=parallel)
    exps = [Experiment(domain="d", simulator_id="s", params={"x": i}) for i in range(2)]
    res = sched.run(exps)
    assert len(res) == 2 and all(r.ok for r in res)


@pytest.mark.parametrize("parallel", [True, False])
def test_scheduler_non_mapping_output_is_an_error(parallel):
    sched = ExperimentScheduler(runner=lambda e: None if e.params["x"] == 0 else {"objective": 1.0},
                                max_concurrent=4, parallel=parallel)
    res = sched.run([Experiment(domain="d", simulator_id="s", params={"x": i}) for i in range(2)])
    assert not res[0].ok and "expected dict" in res[0].error
    assert res[1].ok


@pytest.mark.parametrize("parallel", [True, False])
def test_scheduler_duplicate_results_are_independent(parallel):
    sched = ExperimentScheduler(runner=lambda e: {"objective": 1.0, "trace": [1]},
                                max_concurrent=4, parallel=parallel)
    e1 = Experiment(domain="d", simulator_id="s", params={"x": 1})
    e2 = Experiment(domain="d", simulator_id="s", params={"x": 1})   # same key, different object
    e3 = Experiment(domain="d", simulator_id="s", params={"x": 2})
    r = sched.run([e1, e2, e3])
    assert r[0] is not r[1] and r[0].key == r[1].key
    assert r[0].experiment is e1 and r[1].experiment is e2
    r[0].output["trace"].append(99)
    assert r[1].output["trace"] == [1]


# ---- Explicit, type-tagged canonical idempotency key ----

def _key(params, **kw):
    return Experiment(domain=kw.pop("domain", "d"), simulator_id="s", params=params, **kw).idempotency_key


def test_idempotency_key_distinguishes_large_arrays():
    np = pytest.importorskip("numpy")
    a = np.zeros(5000)
    b = a.copy()
    b[2500] = 1.0                                     # str() elides the middle of both
    assert _key({"a": a}) != _key({"a": b})
    assert _key({"a": a}) == _key({"a": a.copy()})
    assert _key({"a": a}) != _key({"a": a.astype("float32")})


def test_idempotency_key_distinguishes_types_str_conflated():
    from decimal import Decimal
    assert _key({"v": b"ab"}) != _key({"v": "b'ab'"})
    assert _key({"v": Decimal("1.5")}) != _key({"v": "1.5"})
    assert _key({1: "a"}) != _key({"1": "a"})
    assert _key({"x": 1}, domain="A") != _key({"x": 1}, domain="B")
    # a user dict that looks like a tagged form does not collide with it
    import hashlib
    assert _key({"v": b"ab"}) != _key({"v": {"__bytes__": hashlib.sha256(b"ab").hexdigest()}})


def test_idempotency_key_domain_prevents_cross_domain_cache_hit():
    sched = ExperimentScheduler(runner=lambda e: {"objective": 1.0 if e.domain == "A" else 2.0})
    a = Experiment(domain="A", simulator_id="s", params={"x": 1})
    b = Experiment(domain="B", simulator_id="s", params={"x": 1})
    sched.run([a])
    rb = sched.run([b])[0]
    assert not rb.cached and rb.output["objective"] == 2.0


def test_idempotency_key_numpy_scalar_equals_python_scalar():
    np = pytest.importorskip("numpy")
    assert _key({"v": np.int64(5)}) == _key({"v": 5})
    assert _key({"v": np.float64(1.5)}) == _key({"v": 1.5})
    assert _key({"v": 5}, seed=np.int64(3)) == _key({"v": 5}, seed=3)


def test_idempotency_key_mixed_set_is_hashseed_independent(tmp_path):
    import os
    import pathlib
    import subprocess
    import sys
    src = pathlib.Path(__file__).resolve().parents[1] / "aiscience" / "reasoning" / "scheduler.py"
    code = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('sched_probe', {str(src)!r})\n"
        "m = importlib.util.module_from_spec(spec); sys.modules['sched_probe'] = m\n"
        "spec.loader.exec_module(m)\n"
        "print(m.Experiment(domain='d', simulator_id='s', params={'s': {1, '1', 2, '2', 3, '3'}}).idempotency_key)\n"
    )
    keys = set()
    for seed in range(8):
        env = dict(os.environ, PYTHONHASHSEED=str(seed))
        out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
        keys.add(out.stdout.strip())
    assert len(keys) == 1


def test_idempotency_key_rejects_unknown_objects():
    with pytest.raises(TypeError, match="object"):
        _key({"v": object()})
    sched = ExperimentScheduler(runner=lambda e: {"objective": 1.0})
    r1 = sched.run([Experiment(domain="d", simulator_id="s", params={"v": object()})])[0]
    assert not r1.ok and "unkeyable" in r1.error


def test_canonicalize_is_public():
    from aiscience.reasoning import scheduler
    assert scheduler.canonicalize((1, {"b": {2, 1}})) == [1, {"b": [1, 2]}]


# ---- Grounded hypothesis generation ----
def test_hypotheses_grounded_and_scored(retriever):
    gen = HypothesisGenerator(retriever, retriever.llm)
    belief = SimpleBelief()
    hyps = gen.generate("improve catalyst yield", n=3, belief=belief)
    assert hyps
    for h in hyps:
        assert h.supporting                       # tied to real citations
        assert 0.0 <= h.novelty <= 1.0
        assert 0.0 <= h.feasibility <= 1.0
        assert h.kind == "association"            # default label (11 §A4)
    # ranked by score, descending
    assert all(hyps[i].score >= hyps[i + 1].score for i in range(len(hyps) - 1))
    # registered into the world-model
    assert belief.predict(hyps[0].statement).std > 0


def test_hypotheses_relevance_floor_blocks_offcorpus(retriever):
    # A goal with no relevant evidence yields NO grounded hypotheses (no filler)
    gen = HypothesisGenerator(retriever, retriever.llm)
    assert gen.generate("qwerty zxcvb asdfgh nonsense unrelated goal", n=3) == []


def test_hypothesis_diversity_gate_drops_near_duplicates(retriever):
    # borrowed feature (AI co-scientist proximity/diversity): a near-duplicate paraphrase of a
    # higher-scored hypothesis is dropped so `hypothesize` returns distinct directions. The default
    # threshold is conservative on the lexical stub (distinct grounded hypotheses never reach it);
    # a semantic-scale threshold demonstrates the merge deterministically keyless.
    from aiscience.types import Hypothesis
    gen = HypothesisGenerator(retriever, retriever.llm)

    def _h(stmt, feas):
        return Hypothesis(statement=stmt, rationale="", supporting=["k"], novelty=0.5,
                          feasibility=feas, kind="association")

    hyps = [
        _h("Test whether adding a cobalt co-catalyst improves the CO2 reduction yield", 0.9),
        _h("Test whether adding a cobalt co-catalyst improves CO2 reduction yields", 0.8),   # paraphrase
        _h("Test whether a graph neural network predicts protein folding stability", 0.7),   # distinct
    ]
    # default threshold: nothing dropped (the paraphrase sits below it on the lexical stub)
    assert len(gen._diversify(hyps)) == 3
    # at a semantic-scale threshold the paraphrase is merged into the higher-scored one; distinct stays
    kept = gen._diversify(hyps, cos_threshold=0.85)
    assert [h.statement for h in kept] == [hyps[0].statement, hyps[2].statement]
    # never empties and preserves score order
    assert gen._diversify([hyps[0]]) == [hyps[0]]


def test_diversity_gate_skipped_on_lexical_stub_but_applied_on_semantic(retriever):
    # On the lexical stub, boilerplate pushes even DISTINCT grounded
    # hypotheses to ~0.96 cosine, so there is no safe threshold — generate() must SKIP the gate for a
    # stub embedder (keep every distinct idea) and apply it only for a real (semantic) embedder.
    gen = HypothesisGenerator(retriever, retriever.llm)
    assert getattr(retriever.store.embedder, "name", "stub") == "stub"
    hyps = gen.generate("improve catalyst yield for CO2 reduction", n=5)
    assert len({h.statement for h in hyps}) == len(hyps)        # all distinct; none dropped by cosine

    # with a stubbed SEMANTIC embedder (paraphrases -> ~1.0, distinct -> low) the gate DOES prune
    import numpy as np

    class _SemanticEmb:
        name = "api"

        def embed_query(self, texts):
            # map each statement to a unit vector by a coarse topic bucket, so paraphrases of one
            # topic collide (cosine 1.0) while distinct topics are orthogonal
            def vec(t):
                topic = "cobalt" if "cobalt" in t.lower() else ("gnn" if "graph" in t.lower() else "other")
                base = {"cobalt": [1.0, 0, 0], "gnn": [0, 1.0, 0], "other": [0, 0, 1.0]}[topic]
                return base
            return np.asarray([vec(t) for t in texts], dtype=float)

    from aiscience.types import Hypothesis
    orig = retriever.store.embedder
    retriever.store.embedder = _SemanticEmb()
    try:
        h = [Hypothesis(statement=s, rationale="", supporting=["k"], novelty=0.5, feasibility=f,
                        kind="association")
             for s, f in [("Add a cobalt co-catalyst to lift CO2 yield", 0.9),
                          ("Introduce cobalt as a co-catalyst for higher CO2 yield", 0.8),  # paraphrase
                          ("Use a graph neural network to predict binding", 0.7)]]
        kept = gen._diversify(h)
        assert [x.statement for x in kept] == [h[0].statement, h[2].statement]   # paraphrase pruned
    finally:
        retriever.store.embedder = orig


def test_llm_hypotheses_drop_ungrounded_and_hallucinated_citations():
    # The LLM path scraped citations from free text with no grounding check, so it
    # emitted ungrounded hypotheses (no parseable key) and accepted HALLUCINATED keys verbatim.
    # Now: keep only keys present in the retrieved evidence; drop a hypothesis grounding in none.
    from aiscience.knowledge.ingest import build_chunks
    from aiscience.knowledge.retrieval import Retriever
    from aiscience.knowledge.store import InMemoryVectorStore
    from aiscience.models.embeddings import StubEmbedder
    from aiscience.reasoning.hypotheses import HypothesisGenerator
    from aiscience.types import Paper
    papers = [Paper(id="arxiv:2305.14259", arxiv_id="2305.14259",
                    title="Bayesian optimization for catalyst reaction yield",
                    abstract="Bayesian optimization improves catalyst reaction yield efficiently.")]
    store = InMemoryVectorStore(StubEmbedder(128))
    store.index(papers, build_chunks(papers))

    class _LLM:
        name = "openai"

        def score_relevance(self, q, p):
            return 8.0

        def summarize_for_query(self, q, p, max_words=60):
            return p[:60]

        def complete(self, prompt, *, max_tokens=512, temperature=0.0):
            return ("1. Fake hypothesis citing nothing parseable.\n\n"
                    "2. Hallucinated citation hypothesis 9999.12345 and 10.9999/fake.2026.\n\n"
                    "3. Grounded hypothesis supported by 2305.14259.")
    hyps = HypothesisGenerator(Retriever(store, _LLM()), _LLM()).generate(
        "bayesian optimization for catalyst reaction yield", n=5)
    assert hyps                                               # the grounded hypothesis survives
    for h in hyps:
        assert h.supporting == ["2305.14259"]                # only the REAL retrieved key; no hallucination
    assert all("9999.12345" not in h.supporting for h in hyps)


def test_llm_hypotheses_group_fields_split_by_blank_lines():
    # double-check regression (real-model): a 3B writer puts a BLANK LINE between every labelled field,
    # so a blank-line block split shattered ONE hypothesis into single-field fragments — the statement
    # and its CITES landed in different fragments and BOTH were dropped, so hypothesize silently returned
    # nothing. Splitting at HYPOTHESIS: labels keeps each hypothesis's fields (and its cites) together.
    from aiscience.knowledge.ingest import build_chunks
    from aiscience.knowledge.retrieval import Retriever
    from aiscience.knowledge.store import InMemoryVectorStore
    from aiscience.models.embeddings import StubEmbedder
    from aiscience.reasoning.hypotheses import HypothesisGenerator
    from aiscience.types import Paper
    papers = [Paper(id="a", arxiv_id="2405.17440", title="CataLM", abstract="catalyst design with LLMs"),
              Paper(id="b", arxiv_id="2407.04877", title="Active learning for catalysts",
                    abstract="active learning discovers electrocatalysts")]
    store = InMemoryVectorStore(StubEmbedder(128))
    store.index(papers, build_chunks(papers))

    class _LLM:
        name = "openai"
        def score_relevance(self, q, p): return 8.0
        def summarize_for_query(self, q, p, max_words=60): return p[:60]
        def complete(self, prompt, *, max_tokens=512, temperature=0.0):
            # fields separated by BLANK LINES, hypotheses too — the ambiguous real-3B shape
            return ("HYPOTHESIS: Domain adaptation improves CataLM.\n\nMECHANISM: better generalization.\n\n"
                    "CITES: 2405.17440\n\nKIND: association\n\n"
                    "HYPOTHESIS: Active learning finds catalysts faster.\n\nCITES: 2407.04877\n\nKIND: association")
    hyps = HypothesisGenerator(Retriever(store, _LLM()), _LLM()).generate("catalyst design", n=2)
    assert len(hyps) == 2                                     # both survived (fields grouped with their cites)
    assert {k for h in hyps for k in h.supporting} == {"2405.17440", "2407.04877"}
    assert all(h.statement and "CITES" not in h.statement for h in hyps)


def test_field_does_not_read_a_sibling_field_as_the_hypothesis():
    # double-check regression: a re.M `\s*` after the label crossed the newline and slurped the NEXT
    # field's line in as this field's value, so a 'HYPOTHESIS:' with the sentence on a later line read
    # the MECHANISM/CITES line as the hypothesis. _field must stop at a sibling field label.
    from aiscience.reasoning.hypotheses import _field, _clean_statement
    assert _field("HYPOTHESIS:\nMECHANISM: chaperones lower misfolding.", "HYPOTHESIS") == ""
    assert _field("HYPOTHESIS:\nCITES: 2303.03543", "HYPOTHESIS") == ""
    assert _field("HYPOTHESIS:\nHybrid retrievers improve accuracy.\nMECHANISM: x", "HYPOTHESIS") \
        == "Hybrid retrievers improve accuracy."
    # a block with no real hypothesis text yields no statement (the caller drops it) — not a mislabel
    assert _clean_statement("HYPOTHESIS:\nMECHANISM: chaperones lower misfolding.") == ""


def test_clean_statement_keeps_abbreviations_intact():
    # A naive first-sentence split truncated real-LLM statements at internal abbreviation
    # periods ("e.g.", "i.e.", "et al."), and the mangled string became the statement, dedup key,
    # novelty-embedded text, AND belief-register key. The abbreviation-aware splitter re-joins them.
    from aiscience.reasoning.hypotheses import _clean_statement
    assert _clean_statement("Adding a co-catalyst (e.g. Pd) increases the reaction yield.") \
        == "Adding a co-catalyst (e.g. Pd) increases the reaction yield."
    assert _clean_statement("The approach of Smith et al. improves binding affinity.") \
        == "The approach of Smith et al. improves binding affinity."
    # a genuine two-sentence block still reduces to the first sentence
    assert _clean_statement("Hybrid retrievers improve accuracy. A second claim follows.") \
        == "Hybrid retrievers improve accuracy."


def test_llm_hypothesis_grounds_a_punctuation_adjacent_doi():
    # double-check regression: broadening the citation regex dropped the \b anchors, so the greedy DOI
    # arm swallowed a trailing '.'/',' and then failed the EXACT retrieved_keys match — re-dropping the
    # legitimate hypotheses the broadening was meant to keep. A DOI followed by punctuation must ground.
    from aiscience.knowledge.ingest import build_chunks
    from aiscience.knowledge.retrieval import Retriever
    from aiscience.knowledge.store import InMemoryVectorStore
    from aiscience.models.embeddings import StubEmbedder
    from aiscience.reasoning.hypotheses import HypothesisGenerator
    from aiscience.types import Paper
    papers = [Paper(id="d", doi="10.1016/j.cell.2020.01.001",
                    title="Chaperone-assisted folding", abstract="chaperones reduce protein misfolding")]
    store = InMemoryVectorStore(StubEmbedder(128))
    store.index(papers, build_chunks(papers))

    class _LLM:
        name = "openai"
        def score_relevance(self, q, p): return 8.0
        def summarize_for_query(self, q, p, max_words=60): return p[:60]
        def complete(self, prompt, *, max_tokens=512, temperature=0.0):
            return ("HYPOTHESIS: Chaperones reduce misfolding rate.\n"
                    "CITES: 10.1016/j.cell.2020.01.001.\nKIND: association")   # trailing period
    hyps = HypothesisGenerator(Retriever(store, _LLM()), _LLM()).generate("protein folding", n=2)
    assert hyps and hyps[0].supporting == ["10.1016/j.cell.2020.01.001"]      # grounded, punctuation stripped


def test_hypothesize_negative_n_returns_empty_not_garbage(retriever):
    # a negative n produced inconsistent partial/garbage output (2 hypotheses via the CLI,
    # [] via the API) because of a [: -n] slice. Clamp n>=0 at the boundary so both paths agree.
    from aiscience.reasoning.hypotheses import HypothesisGenerator
    from aiscience.models.gateway import StubLLM
    gen = HypothesisGenerator(retriever, StubLLM())
    assert gen.generate("bayesian optimization for catalyst yield", n=-2) == []
    assert gen.generate("bayesian optimization for catalyst yield", n=0) == []


def test_llm_hypotheses_label_kind_and_clean_statement():
    # The old code labeled EVERY hypothesis kind="mechanism" (the substring
    # 'mechanism' always appears — the prompt asks for it), used the raw multi-line block (markdown +
    # headers) as the statement, and set a fixed boilerplate rationale. Now: KIND is read from the
    # model's explicit flag (default association), the statement is the clean hypothesis sentence, and
    # the rationale is built from the model's mechanism/test + the grounding titles.
    from aiscience.knowledge.ingest import build_chunks
    from aiscience.knowledge.retrieval import Retriever
    from aiscience.knowledge.store import InMemoryVectorStore
    from aiscience.models.embeddings import StubEmbedder
    from aiscience.reasoning.hypotheses import HypothesisGenerator
    from aiscience.types import Paper
    papers = [Paper(id="arxiv:2305.14259", arxiv_id="2305.14259",
                    title="Bayesian optimization for catalyst reaction yield",
                    abstract="Bayesian optimization improves catalyst reaction yield efficiently.")]
    store = InMemoryVectorStore(StubEmbedder(128))
    store.index(papers, build_chunks(papers))

    class _LLM:
        name = "openai"

        def score_relevance(self, q, p):
            return 8.0

        def summarize_for_query(self, q, p, max_words=60):
            return p[:60]

        def complete(self, prompt, *, max_tokens=512, temperature=0.0):
            return (
                "### Hypothesis 1: Association\n"
                "HYPOTHESIS: Bayesian optimization raises catalyst reaction yield versus grid search.\n"
                "MECHANISM: acquisition functions concentrate sampling near high-yield regions.\n"
                "TEST: compare final yield at equal evaluation budget.\n"
                "CITES: 2305.14259\n"
                "KIND: association\n"
            )
    hyps = HypothesisGenerator(Retriever(store, _LLM()), _LLM()).generate(
        "bayesian optimization for catalyst reaction yield", n=3)
    assert hyps
    h = hyps[0]
    # kind defaults to association even though 'mechanism' appears in the MECHANISM line
    assert h.kind == "association"
    # statement is the clean one-line hypothesis, not the markdown header or the whole block
    assert h.statement == "Bayesian optimization raises catalyst reaction yield versus grid search."
    assert "###" not in h.statement and "HYPOTHESIS:" not in h.statement
    # rationale is informative (mechanism/grounding), not the old fixed boilerplate
    assert h.rationale != "LLM KG-CoI over retrieved evidence"
    assert "2305.14259" in h.rationale


def test_novelty_is_clamped_to_unit_interval():
    # Novelty = 1 - max_similarity was only lower-clamped; real signed embeddings
    # give cosine in [-1,1], so an anti-correlated statement (s<0) gave novelty>1 -> score>1.
    from aiscience.knowledge.retrieval import Retriever
    from aiscience.reasoning.hypotheses import HypothesisGenerator

    class _NegStore:                                           # mimics a signed-embedding store
        def max_similarity_batch(self, texts):
            return [-0.4 for _ in texts]                       # anti-correlated -> 1-(-0.4)=1.4 unclamped
    gen = HypothesisGenerator.__new__(HypothesisGenerator)
    gen.retriever = type("R", (), {"store": _NegStore()})()
    assert gen._novelties(["a", "b"]) == [1.0, 1.0]           # clamped to 1.0, not 1.4


def test_hypotheses_degrade_to_extractive_on_llm_failure(store):
    # a real-LLM endpoint that raises on complete() must not crash `hypothesize`; degrade to the
    # grounded extractive fallback so it still returns cited hypotheses (self-host reliability).
    from aiscience.knowledge.retrieval import Retriever
    from aiscience.reasoning.hypotheses import HypothesisGenerator

    class _FlakyLLM:
        name = "openai"                                   # non-stub -> takes the LLM branch
        def complete(self, *a, **k):
            raise RuntimeError("endpoint down")
        def score_relevance(self, q, p):
            return 8.0
        def summarize_for_query(self, q, p, max_words=60):
            return p[:60]

    gen = HypothesisGenerator(Retriever(store, _FlakyLLM()), _FlakyLLM())
    hyps = gen.generate("bayesian optimization for catalyst yield", n=3)
    assert len(hyps) >= 1                                 # degraded, not crashed
    assert all(h.supporting for h in hyps)                # still grounded / cited


def test_llm_hypotheses_dedupe_supporting_citations():
    # extensive real-model run (qwen2.5:3b): the model repeats a key inline AND in a trailing
    # "Supporting Citation Key:" line, so `supporting` held duplicates (['2305.14259','2305.14259'])
    # -- which ALSO inflated the feasibility grounding count (len(supporting)). De-dup, order-preserving.
    from aiscience.knowledge.ingest import build_chunks
    from aiscience.knowledge.retrieval import Retriever
    from aiscience.knowledge.store import InMemoryVectorStore
    from aiscience.models.embeddings import StubEmbedder
    from aiscience.reasoning.hypotheses import HypothesisGenerator
    from aiscience.types import Paper
    papers = [Paper(id="arxiv:2305.14259", arxiv_id="2305.14259",
                    title="Bayesian optimization for catalyst reaction yield",
                    abstract="Bayesian optimization improves catalyst reaction yield efficiently.")]
    store = InMemoryVectorStore(StubEmbedder(128))
    store.index(papers, build_chunks(papers))

    class _LLM:
        name = "openai"

        def score_relevance(self, q, p):
            return 8.0

        def summarize_for_query(self, q, p, max_words=60):
            return p[:60]

        def complete(self, prompt, *, max_tokens=512, temperature=0.0):
            return ("1. Test whether bayesian optimization improves catalyst yield [2305.14259]. "
                    "Supporting Citation Key: [2305.14259].")
    hyps = HypothesisGenerator(Retriever(store, _LLM()), _LLM()).generate(
        "bayesian optimization for catalyst reaction yield", n=3)
    assert hyps
    assert hyps[0].supporting == ["2305.14259"]           # de-duplicated (was ['...','...'])


def test_extractive_feasibility_grounds_on_citation_count_not_word_count():
    # hardening: _extractive fed _feasibility a WORD count (len(summary.split())) as evidence_count,
    # while the LLM path feeds a CITATION count (len(supporting)). Same parameter, different scale ->
    # the extractive grounding term saturated to ~1.0 for any summary >3 words, inflating feasibility
    # and making it non-comparable across paths. It must use the citation count (1 here).
    from aiscience.reasoning.hypotheses import HypothesisGenerator
    from aiscience.types import Chunk, Hit, Paper
    gen = HypothesisGenerator.__new__(HypothesisGenerator)          # _extractive is pure over hits
    # 8-word summary; neither summary nor goal contains a 'measurable' cue -> measurable term = 0.4
    long_summary = "alpha beta gamma delta epsilon zeta eta theta"
    hit = Hit(chunk=Chunk(id="c", paper_id="p", text=long_summary),
              paper=Paper(id="p", title="t", abstract=""), score=1.0, summary=long_summary)
    h = gen._extractive("explore the space", [hit], n=1)[0]
    # one citation -> grounding = min(1, 1/3) = 0.333 -> feasibility = 0.6*0.4 + 0.4*0.333 = 0.373
    # (the word-count bug gave grounding=1.0 -> feasibility 0.64).
    assert h.supporting == [hit.paper.cite_key] and len(h.supporting) == 1
    assert h.feasibility == 0.373


# ---- Only labelled field text grounds an LLM hypothesis --------------------------------------

_RC04_PAPERS = [
    ("2301.00001", "Bayesian optimization for catalyst yield",
     "Bayesian optimization improves palladium catalyst yield with fewer experiments."),
    ("2301.00002", "Ligand screening for catalyst yield",
     "Ligand screening increases palladium catalyst yield in cross-coupling reactions."),
    ("2301.00003", "Microwave heating for catalyst yield",
     "Microwave heating raises catalyst yield through uniform heating in flow reactors."),
]
_RC04_GOAL = "improve palladium catalyst yield"


def _rc04_generate(raw, papers=None, n=5, goal=_RC04_GOAL):
    """Run HypothesisGenerator over a small store with a non-stub LLM whose completion is `raw`."""
    from aiscience.knowledge.ingest import build_chunks
    from aiscience.knowledge.retrieval import Retriever
    from aiscience.knowledge.store import InMemoryVectorStore
    from aiscience.models.embeddings import StubEmbedder
    from aiscience.types import Paper
    if papers is None:
        papers = [Paper(id=f"arxiv:{a}", arxiv_id=a, title=t, abstract=ab) for a, t, ab in _RC04_PAPERS]
    store = InMemoryVectorStore(StubEmbedder(128))
    store.index(papers, build_chunks(papers))

    class _LLM:
        name = "openai"
        def score_relevance(self, q, p): return 8.0
        def summarize_for_query(self, q, p, max_words=60): return p
        def complete(self, prompt, *, max_tokens=512, temperature=0.0):
            return raw(prompt) if callable(raw) else raw
    return HypothesisGenerator(Retriever(store, _LLM()), _LLM()).generate(goal, n=n)


_RC04_BLOCK = ("HYPOTHESIS: Ligand screening with Bayesian optimization raises palladium catalyst yield.\n"
               "MECHANISM: acquisition picks ligands that stabilise the active species.\n"
               "TEST: compare yield at an equal experiment budget.\n"
               "CITES: 2301.00001\n"
               "KIND: association\n")
_RC04_STMT = "Ligand screening with Bayesian optimization raises palladium catalyst yield."


def test_llm_hypotheses_ignore_a_citing_preamble():
    raw = ("Based on 2301.00001 and 2301.00002 and 2301.00003, here are three hypotheses that "
           "combine palladium catalyst yield findings:\n\n" + _RC04_BLOCK)
    hyps = _rc04_generate(raw)
    assert [h.statement for h in hyps] == [_RC04_STMT]
    assert hyps[0].supporting == ["2301.00001"]


def test_llm_hypotheses_ignore_a_trailing_sources_footer():
    raw = _RC04_BLOCK + "\nSources used across all hypotheses: 2301.00001, 2301.00002, 2301.00003\n"
    hyps = _rc04_generate(raw)
    assert [h.statement for h in hyps] == [_RC04_STMT]
    assert hyps[0].supporting == ["2301.00001"]


def test_llm_hypotheses_ignore_a_sources_footer_with_no_blank_line():
    raw = _RC04_BLOCK + "Sources used across all hypotheses: 2301.00001, 2301.00002, 2301.00003\n"
    hyps = _rc04_generate(raw)
    assert [h.statement for h in hyps] == [_RC04_STMT]
    assert hyps[0].supporting == ["2301.00001"]


def test_llm_hypotheses_ignore_an_unrecognised_note_label():
    raw = ("HYPOTHESIS: Ligand screening raises palladium catalyst yield in cross-coupling.\n"
           "CITES: 2301.00002\n"
           "KIND: association\n"
           "Note: see also 2301.00001 and 2301.00003 for context")
    hyps = _rc04_generate(raw)
    assert [h.statement for h in hyps] == [
        "Ligand screening raises palladium catalyst yield in cross-coupling."]
    assert hyps[0].supporting == ["2301.00002"]


@pytest.mark.parametrize("footer", [
    "Sources used across all hypotheses: 2301.00001, 2301.00002, 2301.00003\n",
    "All of these draw on 2301.00001, 2301.00002 and 2301.00003.\n",   # not label-like: the rule ends it
])
@pytest.mark.parametrize("rule", ["---", "***", "___"])
def test_llm_hypotheses_ignore_a_footer_after_a_markdown_rule(rule, footer):
    hyps = _rc04_generate(_RC04_BLOCK + rule + "\n" + footer)
    assert [h.statement for h in hyps] == [_RC04_STMT]
    assert hyps[0].supporting == ["2301.00001"]


def test_llm_cites_url_continuation_is_not_read_as_a_label():
    raw = ("HYPOTHESIS: Ligand screening raises palladium catalyst yield in cross-coupling.\n"
           "CITES:\nhttps://arxiv.org/abs/2301.00002\nKIND: association\n")
    hyps = _rc04_generate(raw)
    assert [h.supporting for h in hyps] == [["2301.00002"]]


def test_llm_bulleted_fields_still_ground_and_parse():
    raw = ("HYPOTHESIS: Ligand screening raises palladium catalyst yield in cross-coupling.\n"
           "- CITES: 2301.00002\n- KIND: proposed-mechanism\n")
    hyps = _rc04_generate(raw)
    assert [(h.supporting, h.kind, h.generator) for h in hyps] == [
        (["2301.00002"], "proposed-mechanism", "llm")]


def test_llm_unlabelled_hypothesis_saying_here_is_is_kept():
    raw = ("1. The palladium catalyst studied here is stabilised by ligand screening which raises "
           "yield [2301.00002].")
    hyps = _rc04_generate(raw)
    assert [h.generator for h in hyps] == ["llm"]
    assert hyps[0].supporting == ["2301.00002"]
    assert hyps[0].statement.startswith("The palladium catalyst studied here is stabilised")


def test_llm_unlabelled_lead_in_is_skipped():
    raw = ("Sure, here are two hypotheses grounded in 2301.00001 and 2301.00003\n\n"
           "1. Ligand screening raises palladium catalyst yield in cross-coupling [2301.00002].")
    hyps = _rc04_generate(raw)
    assert [(h.statement, h.supporting, h.generator) for h in hyps] == [
        ("Ligand screening raises palladium catalyst yield in cross-coupling [2301.00002].",
         ["2301.00002"], "llm")]


@pytest.mark.parametrize("label", [
    "Hypothesis 1.", "Hypothesis 1)", "**Hypothesis 1.**", "**Hypothesis 1:**", "**Hypothesis 1**:",
    "Hypothesis 1:", "HYPOTHESIS:", "1. Hypothesis:", "### Hypothesis 1:",
])
def test_llm_every_hypothesis_label_form_gives_a_clean_statement(label):
    raw = (f"{label} Ligand screening raises palladium catalyst yield in cross-coupling.\n"
           "Cites: 2301.00002\n"
           "Kind: association\n")
    hyps = _rc04_generate(raw)
    assert [(h.statement, h.supporting, h.generator) for h in hyps] == [
        ("Ligand screening raises palladium catalyst yield in cross-coupling.", ["2301.00002"], "llm")]


@pytest.mark.parametrize("label", ["Hypothesis 1.", "**Hypothesis 1**:", "**Hypothesis 1:**"])
def test_llm_hypothesis_label_with_the_statement_on_the_next_line(label):
    raw = (f"{label}\nLigand screening raises palladium catalyst yield in cross-coupling.\n"
           "Cites: 2301.00002\nKind: association\n")
    hyps = _rc04_generate(raw)
    assert [(h.statement, h.supporting, h.generator) for h in hyps] == [
        ("Ligand screening raises palladium catalyst yield in cross-coupling.", ["2301.00002"], "llm")]


def test_llm_echoed_evidence_header_is_not_a_hypothesis():
    raw = ("Relevant prior work: [2301.00001] Bayesian optimization improves palladium catalyst yield "
           "with fewer experiments.\n\n"
           "1. Microwave heating combined with ligand screening raises palladium catalyst yield "
           "[2301.00003].")
    hyps = _rc04_generate(raw)
    assert hyps
    assert not any(h.statement.lower().startswith("relevant prior work") for h in hyps)
    assert all(h.supporting == ["2301.00003"] for h in hyps)


def test_llm_numbered_hypothesis_labels_with_blank_lines_between_fields():
    raw = ("Hypothesis 1: Ligand screening raises palladium catalyst yield in cross-coupling.\n\n"
           "Mechanism: better ligands stabilise the catalyst.\n\n"
           "Cites: 2301.00002\n\n"
           "Kind: association\n\n"
           "Hypothesis 2: Microwave heating raises palladium catalyst yield in flow reactors.\n\n"
           "Cites: 2301.00003\n\n"
           "Kind: association\n")
    hyps = _rc04_generate(raw)
    got = {h.statement: h.supporting for h in hyps}
    assert got == {
        "Ligand screening raises palladium catalyst yield in cross-coupling.": ["2301.00002"],
        "Microwave heating raises palladium catalyst yield in flow reactors.": ["2301.00003"],
    }
    assert all(not h.statement.startswith("Test whether") for h in hyps)   # not the extractive fallback


def test_llm_bare_citation_id_on_its_own_line_is_not_split_off():
    raw = ("1. Ligand screening raises palladium catalyst yield in cross-coupling.\n"
           "Cites:\n2301.00002\n"
           "2. Microwave heating raises palladium catalyst yield in flow reactors.\n"
           "Cites:\n2301.00003\n")
    hyps = _rc04_generate(raw)
    got = {h.statement: h.supporting for h in hyps}
    assert got == {
        "Ligand screening raises palladium catalyst yield in cross-coupling.": ["2301.00002"],
        "Microwave heating raises palladium catalyst yield in flow reactors.": ["2301.00003"],
    }


def test_llm_cites_value_on_the_next_line_after_a_label_only_line():
    raw = ("HYPOTHESIS: Ligand screening raises palladium catalyst yield in cross-coupling.\n"
           "CITES:\n\n2301.00002\n\nKIND: association\n")
    hyps = _rc04_generate(raw)
    assert [(h.statement, h.supporting) for h in hyps] == [
        ("Ligand screening raises palladium catalyst yield in cross-coupling.", ["2301.00002"])]


def test_llm_upper_case_doi_matches_the_stored_lower_case_key():
    from aiscience.types import Paper
    papers = [Paper(id="doi:x", doi="10.1016/s2589-7500(20)30192-8",
                    title="Deep learning for palladium catalyst yield",
                    abstract="Deep learning predicts palladium catalyst yield from reaction conditions.")]
    raw = ("HYPOTHESIS: Deep learning yield predictions raise palladium catalyst yield when used for screening.\n"
           "CITES: 10.1016/S2589-7500(20)30192-8\nKIND: association\n")
    hyps = _rc04_generate(raw, papers=papers)
    assert [h.supporting for h in hyps] == [["10.1016/s2589-7500(20)30192-8"]]
    assert not hyps[0].statement.startswith("Test whether")


def test_llm_supporting_order_is_independent_of_hash_seed():
    import os
    import subprocess
    import sys
    from pathlib import Path
    code = (
        "import sys; sys.path.insert(0, 'tests')\n"
        "from test_reasoning import _rc04_generate\n"
        "from aiscience.types import Paper\n"
        "papers = [Paper(id=f'pmid:{i}', title=f'Palladium catalyst yield study {i}',\n"
        "                abstract=f'Palladium catalyst yield improves with ligand {i} screening.')\n"
        "          for i in range(1, 6)]\n"
        "raw = ('HYPOTHESIS: Ligand screening raises palladium catalyst yield across studies.\\n'\n"
        "       'CITES: pmid:5, pmid:3, pmid:1, pmid:4, pmid:2\\nKIND: association\\n')\n"
        "print(_rc04_generate(raw, papers=papers)[0].supporting)\n"
    )
    root = Path(__file__).resolve().parents[1]
    outs = set()
    for seed in ("1", "2", "3", "4"):
        env = {**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": str(root)}
        r = subprocess.run([sys.executable, "-c", code], cwd=root, env=env,
                           capture_output=True, text=True, check=True)
        outs.add(r.stdout.strip().splitlines()[-1])
    assert len(outs) == 1, outs
    assert outs.pop().count("pmid:") == 5


# ---- Every completion failure degrades to extractive, and the path that ran is reported -------

def _rc06_raise(prompt):
    raise RuntimeError("endpoint down")


_RC06_GOOD = ("HYPOTHESIS: Bayesian optimization raises palladium catalyst reaction yield over grid search.\n"
              "CITES: [1]\nKIND: association\n")


@pytest.mark.parametrize("behaviour, expected", [
    (_rc06_raise, "extractive-fallback:llm-error"),
    (lambda p: None, "extractive-fallback:empty-completion"),
    (lambda p: "", "extractive-fallback:empty-completion"),
    (lambda p: "   \n\t ", "extractive-fallback:empty-completion"),
    (lambda p: b"HYPOTHESIS: bytes [1]", "extractive-fallback:llm-error"),
    (lambda p: {"text": "HYPOTHESIS: a dict [1]"}, "extractive-fallback:llm-error"),
    (lambda p: "HYPOTHESIS: Catalysts could be improved somehow by better methods.\nKIND: association",
     "extractive-fallback:no-grounded-hypothesis"),
    (lambda p: _RC06_GOOD, "llm"),
])
def test_hypothesis_generator_reports_the_path_that_ran(store, behaviour, expected):
    from aiscience.knowledge.retrieval import Retriever
    from aiscience.models.gateway import StubLLM

    class _LLM:
        name = "openai"                                   # non-stub -> takes the LLM branch
        def complete(self, prompt, *, max_tokens=512, temperature=0.0):
            return behaviour(prompt)

    goal = "bayesian optimization for catalyst yield"
    hyps = HypothesisGenerator(Retriever(store, StubLLM()), _LLM()).generate(goal, n=3)
    assert hyps and all(h.supporting for h in hyps)
    assert {h.generator for h in hyps} == {expected}
    extractive = HypothesisGenerator(Retriever(store, StubLLM()), StubLLM()).generate(goal, n=3)
    if expected.startswith("extractive-fallback"):
        # the same grounded hypotheses the keyless path gives, only marked as a fallback
        assert [h.statement for h in hyps] == [h.statement for h in extractive]
    else:
        assert [h.statement for h in hyps] == [
            "Bayesian optimization raises palladium catalyst reaction yield over grid search."]
    assert {h.generator for h in extractive} == {"extractive"}
