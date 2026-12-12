"""End-to-end: Copilot indexes a temp corpus and answers/hypothesizes keyless,
writing provenance — the Phase-0 exit-criteria smoke test."""
from __future__ import annotations

import json

from aiscience.app import Copilot
from aiscience.config import Settings


def _settings(tmp_path) -> Settings:
    recs = [
        {"title": "Bayesian optimization of fast-charging protocols", "arxiv_id": "e.1", "year": 2020,
         "abstract": "Closed-loop machine learning optimizes battery fast-charging, improving "
                     "charging rate while reducing degradation across many experiments."},
        {"title": "Self-driving laboratories for materials", "arxiv_id": "e.2", "year": 2023,
         "abstract": "Autonomous experimentation platforms accelerate materials discovery via "
                     "active learning and Bayesian optimization."},
        {"title": "Graph neural network force fields", "arxiv_id": "e.3", "year": 2022,
         "abstract": "Equivariant graph neural networks act as fast accurate surrogates for "
                     "molecular dynamics simulation."},
    ]
    corpus = tmp_path / "papers.json"
    corpus.write_text(json.dumps(recs), encoding="utf-8")
    s = Settings()
    s.corpus_path = corpus
    s.data_dir = tmp_path / ".aiscience"
    return s


def test_copilot_ask_and_log(tmp_path):
    cop = Copilot(_settings(tmp_path))
    assert cop.store.size > 0
    ans = cop.ask("how to optimize battery charging", k=3)
    assert ans.hits
    assert ans.hits[0].paper.arxiv_id == "e.1"
    assert "[P1]" in ans.text
    # provenance recorded (index + ask)
    events = [e["event"] for e in cop.log.tail(10)]
    assert "index" in events and "ask" in events


def test_screen_factor_wired_from_settings():
    from aiscience.app import Copilot
    from aiscience.config import Settings
    s = Settings()
    s.screen_factor = 5
    s.batch_diversity = 0.7
    cop = Copilot(s, auto_index=False)
    assert cop.discovery.screen_factor == 5          # settings -> the discovery loop
    assert cop.discovery.batch_diversity == 0.7


def test_generate_llm_with_stub_falls_back_not_inject_marker():
    # AISCI_GENERATE=llm with the default stub LLM selected LLMGenerator, whose proposals
    # were the stub's marker string -> junk in the candidate pool. Must fall back (mirror verifier).
    from aiscience.discovery.generators import LLMGenerator, build_generator
    from aiscience.discovery.simulator import StubSimulator
    from aiscience.models.gateway import StubLLM
    s = Settings()
    s.generate = "llm"
    gen = build_generator(s, StubSimulator(), StubLLM())
    assert not isinstance(gen, LLMGenerator)         # fell back, no stub-marker injection


def test_cli_prints_evaluation_cost(capsys):
    # the discover CLI must surface the expensive-evaluation count (the cost active
    # learning minimizes on an expensive oracle) — regression lock for cli._print_discovery.
    from aiscience.app import Copilot
    from aiscience.cli import _print_discovery
    from aiscience.config import Settings
    cop = Copilot(Settings(), auto_index=False)
    d = cop.discover(candidates=["a", "b", "c", "d"], rounds=2, batch=3)
    _print_discovery(d)
    out = capsys.readouterr().out
    assert "evaluations" in out.lower()
    assert str(d.evaluations) in out


def test_copilot_hypothesize_populates_belief(tmp_path):
    cop = Copilot(_settings(tmp_path))
    hyps = cop.hypothesize("accelerate materials discovery", n=3)
    assert hyps and all(h.supporting for h in hyps)
    # the world-model now holds the candidates with uncertainty
    est = cop.belief.predict(hyps[0].statement)
    assert est.std > 0
    assert any(e["event"] == "hypothesize" for e in cop.log.tail(10))


# ---- The configuration line reports what was built, not only what was requested ----

def test_effective_summary_shows_reranker_fallback(tmp_path, monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)    # cross-encoder unavailable
    s = _settings(tmp_path)
    s.rerank = "cross-encoder"
    cop = Copilot(s)                                                    # indexes the 3-paper corpus
    assert cop.reranker.name == "none"
    eff = cop.effective_summary()
    assert "rerank=cross-encoder->none" in eff
    assert "->" not in s.summary()            # the requested-only line hides the fallback
    # the run log's provenance record is the effective line
    idx = [e for e in cop.log.tail(10) if e["event"] == "index"][-1]
    assert "rerank=cross-encoder->none" in idx["config"]


def test_effective_summary_shows_generator_fallback():
    s = Settings()
    s.generate = "llm"                         # the stub LLM cannot generate -> mutation fallback
    cop = Copilot(s, auto_index=False)
    assert cop.discovery.generator.name != "llm"
    assert f"generate=llm->{cop.discovery.generator.name}" in cop.effective_summary()


def test_effective_summary_default_has_no_fallback_marker():
    cop = Copilot(Settings(), auto_index=False)
    eff = cop.effective_summary()
    assert "->" not in eff and "verify=stub" in eff and "rerank=none" in eff
    assert "EXTERNAL" not in eff
    assert str(cop.settings.corpus_path) in eff
    assert str(cop.settings.corpus_path) not in cop.effective_summary(show_urls=False)


def test_cli_ask_prints_effective_config(tmp_path, monkeypatch, capsys):
    import sys
    from aiscience.cli import main
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    s = _settings(tmp_path)
    monkeypatch.setenv("AISCI_CORPUS", str(s.corpus_path))
    monkeypatch.setenv("AISCI_DATA_DIR", str(s.data_dir))
    monkeypatch.setenv("AISCI_RERANK", "cross-encoder")
    assert main(["ask", "how to optimize battery charging", "-k", "2"]) == 0
    assert "rerank=cross-encoder->none" in capsys.readouterr().err


# ---- Full-text fetch uses data_dir/pdfcache, the pacing setting, and logs counts ----

def test_index_passes_fulltext_cache_sleep_and_logs_stats(tmp_path, monkeypatch):
    from aiscience.knowledge import fulltext
    seen = {}

    def fake(papers, *, limit=None, cache_dir=None, sleep=None, stats=None, **kw):
        seen.update(limit=limit, cache_dir=cache_dir, sleep=sleep)
        stats.update(fetched=1, cached=2, failed=0, invalid=0, not_attempted=0, stopped="")
        return []

    monkeypatch.setattr(fulltext, "build_fulltext_chunks", fake)
    s = _settings(tmp_path)
    s.fulltext, s.fulltext_limit, s.fulltext_sleep = True, 3, 2.5
    cop = Copilot(s)
    assert seen == {"limit": 3, "cache_dir": s.data_dir / "pdfcache", "sleep": 2.5}
    idx = [e for e in cop.log.tail(10) if e["event"] == "index"][-1]
    assert idx["fulltext"]["fetched"] == 1 and idx["fulltext"]["cached"] == 2


# ---- A corrupt kg.json is moved aside with a clear error ----

def test_corrupt_kg_is_moved_aside_with_a_clear_error(tmp_path):
    import pytest
    s = _settings(tmp_path)
    s.data_dir.mkdir(parents=True)
    kg_path = s.data_dir / "kg.json"
    kg_path.write_text('{"nodes": {"a": {"type": "finding"', encoding="utf-8")   # truncated write
    cop = Copilot(s, auto_index=False)
    with pytest.raises(ValueError) as ei:
        cop.kg
    moved = list(s.data_dir.glob("kg.json.corrupt-*"))
    assert len(moved) == 1 and str(moved[0]) in str(ei.value) and str(kg_path) in str(ei.value)
    assert not kg_path.exists()
    assert cop.kg.findings() == []                     # the next access starts an empty graph


# ---- Discover without candidates needs a molecule-scoring oracle ----

def test_discover_uses_the_builtin_pool_of_the_oracles_problem_class():
    import pytest
    from aiscience.platform.domains import _LWE_LIBRARY
    s = Settings()
    s.sim = "lwe"
    cop = Copilot(s, auto_index=False)
    # no candidates given: the LWE configuration pool, not the molecule library
    d = cop.discover("crack", rounds=1, batch=3)
    assert d.best in _LWE_LIBRARY
    d = cop.discover("crack", candidates=["n=40,h=1,beta=40", "n=48,h=2,beta=35", "n=400,h=40,beta=20"],
                     rounds=1, batch=2)
    assert d.best
    # an oracle whose problem class ships no pool still refuses rather than scoring molecules
    class _Astronomy:
        name, domain = "telescope", "astronomy"

        def objectives(self):
            return ["seeing"]

    cop.simulator = _Astronomy()
    with pytest.raises(ValueError, match="astronomy oracle with no built-in"):
        cop.discover()


# ---- Misspelt names and out-of-range counts raise instead of being substituted ----

def test_discover_drops_repeated_objectives():
    cop = Copilot(Settings(), auto_index=False)
    cands = [f"c{i}" for i in range(12)]
    one = cop.discover("quality", candidates=cands, rounds=2, batch=3)
    twice = cop.discover("quality, quality", candidates=cands, rounds=2, batch=3)
    assert twice.objectives == ["quality"] and twice.evaluations == one.evaluations


def test_facade_range_checks():
    import pytest
    cop = Copilot(Settings(), auto_index=False)
    for call in (lambda: cop.discover(candidates=["a"], rounds=0),
                 lambda: cop.discover(candidates=["a"], batch=0),
                 lambda: cop.discover(" , ", candidates=["a"]),
                 lambda: cop.ask("q", k=0),
                 lambda: cop.hypothesize("g", n=0),
                 lambda: cop.campaign(["optimization"], rounds=0),
                 lambda: cop.federated("optimization", rounds=0),
                 lambda: cop.research("g", rounds=0, domains=["chemistry"]),
                 lambda: cop.research("g", domains=["chemistry"], budget_evaluations=0),
                 lambda: cop.research("g", domains=["chemistry"], budget_seconds=0)):
        with pytest.raises(ValueError):
            call()
    assert not cop._indexed                     # rejected before the corpus was indexed


def _cli(monkeypatch, capsys, tmp_path, argv):
    from aiscience.cli import main
    monkeypatch.setenv("AISCI_DATA_DIR", str(tmp_path / "d"))
    rc = main(argv)
    return rc, capsys.readouterr().err


import pytest  # noqa: E402


@pytest.mark.parametrize("argv,needle", [
    (["research", "g", "--domains", "chemistry,chemsitry", "--rounds", "1"], "unknown domain"),
    (["research", "g", "--domains", "", "--rounds", "1"], "expected at least one domain"),
    (["research", "g", "--rounds", "0"], "rounds"),
    (["campaign", "chemistry", "--objective", "qualty", "--rounds", "2"], "objective"),
    (["campaign", "chemistry", "--rounds", "0"], "rounds"),
    (["discover", ","], "objective"),
    (["discover", "--rounds", "0"], "rounds"),
    (["discover", "--batch", "0"], "batch"),
    (["federated", "chemsitry"], "chemsitry"),
    (["federated", "--rounds", "0"], "rounds"),
    (["ask", "q", "-k", "0"], "argument -k: must be 1 or more"),
    (["hypothesize", "g", "-n", "0"], "argument -n: must be 1 or more"),
])
def test_cli_rejects_bad_arguments(monkeypatch, capsys, tmp_path, argv, needle):
    rc, err = _cli(monkeypatch, capsys, tmp_path, argv)
    assert rc == 2 and needle in err, err
    assert not (tmp_path / "d" / "ledger.json").exists()


def test_cli_campaign_notes_substituted_objective(monkeypatch, capsys, tmp_path):
    rc, err = _cli(monkeypatch, capsys, tmp_path,
                   ["campaign", "chemistry", "biology", "--objective", "quality", "--rounds", "2"])
    assert rc == 0
    assert "note: [biology]" in err and "'quality'" in err
    assert "note: [chemistry]" not in err


# ---- The run log records what the trust layer and the generator reported --------------

def test_ask_log_records_verifier_failures_and_degraded_reason(tmp_path):
    cop = Copilot(_settings(tmp_path))
    ans = cop.ask("how to optimize battery charging", k=3)
    rec = [e for e in cop.log.tail(10) if e["event"] == "ask"][-1]
    assert rec["verifier_failures"] == ans.verifier_failures == 0
    assert rec["degraded_reason"] == ans.degraded_reason


def test_hypothesize_log_records_the_generator(tmp_path):
    cop = Copilot(_settings(tmp_path))
    hyps = cop.hypothesize("improve battery charging", n=2)
    rec = [e for e in cop.log.tail(10) if e["event"] == "hypothesize"][-1]
    assert hyps and rec["generator"] == hyps[0].generator == "extractive"


# ---- Discover, campaign and federated build their loops through one builder ----------

def test_discover_campaign_federated_build_identical_loops(tmp_path, monkeypatch):
    from aiscience import app as app_mod
    from aiscience.discovery.loop import DiscoveryLoop
    calls = []

    class Recorder(DiscoveryLoop):
        def __init__(self, sim, **kw):
            calls.append(kw)
            super().__init__(sim, **kw)

    monkeypatch.setattr(app_mod, "DiscoveryLoop", Recorder)
    s = _settings(tmp_path)
    s.screen_factor, s.batch_diversity, s.seed_size, s.confirm_top = 3, 0.4, 4, 2
    cop = Copilot(s, auto_index=False)
    cop.campaign(["chemistry"], rounds=1)
    cop.federated("chemistry", n_sites=2, rounds=1)
    assert len(calls) >= 3                       # __init__ (discover) + campaign + federated sites

    def shape(kw):                                # the objects are per-simulator; compare their kind
        return {k: (type(v).__name__ if k in ("belief_factory", "generator", "log") else v)
                for k, v in kw.items()}
    first = shape(calls[0])
    assert all(shape(kw) == first for kw in calls[1:]), [shape(kw) for kw in calls]
    assert first["screen_factor"] == 3 and first["batch_diversity"] == 0.4
    assert first["seed_size"] == 4 and first["confirm_top"] == 2


# ---- The retrieval stack is built on first use -----------------------------------------

def _cli_env(monkeypatch, tmp_path):
    s = _settings(tmp_path)
    monkeypatch.setenv("AISCI_CORPUS", str(s.corpus_path))
    monkeypatch.setenv("AISCI_DATA_DIR", str(s.data_dir))
    monkeypatch.delenv("AISCI_ENV_FILE", raising=False)
    return s


def test_cli_log_needs_no_llm_or_embedder(tmp_path, monkeypatch, capsys):
    from aiscience.cli import main
    s = _cli_env(monkeypatch, tmp_path)
    from aiscience.governance.provenance import RunLog
    RunLog(s.data_dir).record("ask", {"question": "q"})
    monkeypatch.setenv("AISCI_LLM", "openai")             # external, no key: build_llm refuses
    monkeypatch.delenv("AISCI_LLM_API_KEY", raising=False)
    monkeypatch.setenv("AISCI_EMBED", "sentence")
    monkeypatch.setitem(__import__("sys").modules, "sentence_transformers", None)
    assert main(["log", "-n", "1"]) == 0
    out = capsys.readouterr().out
    assert "  ask  " in out and '"q"' in out


def test_campaign_and_discover_never_build_the_embedder(tmp_path, monkeypatch, capsys):
    from aiscience import app as app_mod
    from aiscience.cli import main
    _cli_env(monkeypatch, tmp_path)

    def no_embedder(settings):
        raise ImportError("No module named 'sentence_transformers'", name="sentence_transformers")
    monkeypatch.setattr(app_mod, "build_embedder", no_embedder)
    assert main(["campaign", "biology", "--rounds", "1"]) == 0
    assert main(["discover", "--rounds", "1", "--batch", "2"]) == 0
    assert main(["federated", "--rounds", "1", "--sites", "2"]) == 0
    assert main(["ask", "battery charging"]) == 2       # the stack's error surfaces at first use
    assert "sentence_transformers" in capsys.readouterr().err


def test_cli_info_does_not_index_or_log(tmp_path, monkeypatch, capsys):
    from aiscience.cli import main
    from aiscience.knowledge.store import InMemoryVectorStore
    s = _cli_env(monkeypatch, tmp_path)
    calls = []
    orig = InMemoryVectorStore.index
    monkeypatch.setattr(InMemoryVectorStore, "index",
                        lambda self, *a, **kw: (calls.append(1), orig(self, *a, **kw))[1])
    assert main(["info"]) == 0
    out = capsys.readouterr().out
    assert "config:" in out and "corpus: 3 papers" in out
    assert calls == []
    runlog = s.data_dir / "runlog.jsonl"
    assert not runlog.exists() or '"index"' not in runlog.read_text(encoding="utf-8")
    assert main(["info", "--index"]) == 0                # the old behaviour, on request
    assert calls and "chunks from 3 papers" in capsys.readouterr().out
    assert '"event": "index"' in runlog.read_text(encoding="utf-8")


def test_retrieval_stack_is_lazy_built_once_and_thread_safe(tmp_path, monkeypatch):
    import threading
    from aiscience import app as app_mod
    built = []
    real = app_mod.build_embedder

    def counting(settings):
        built.append(1)
        return real(settings)
    monkeypatch.setattr(app_mod, "build_embedder", counting)
    cop = Copilot(_settings(tmp_path), auto_index=False)
    assert built == [] and cop._stack is None
    assert "verify=stub" in cop.effective_summary()      # requested values; nothing built
    assert built == []
    barrier = threading.Barrier(8)
    seen = []

    def grab():
        barrier.wait()
        seen.append(cop.retriever)
    ts = [threading.Thread(target=grab) for _ in range(8)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert built == [1] and len({id(r) for r in seen}) == 1
    assert cop.retriever.store is cop.store and cop.store.embedder is cop.embedder
    assert cop.hypotheses.retriever is cop.retriever
    assert cop.retriever.refine_rounds == cop.settings.refine_rounds
    other = object()
    cop.reranker = other                                  # a component can still be swapped in
    assert cop.reranker is other and cop.retriever is seen[0]


def test_effective_summary_build_names_the_fallback_before_indexing(tmp_path, monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    s = _settings(tmp_path)
    s.rerank = "cross-encoder"
    cop = Copilot(s, auto_index=False)
    assert "rerank=cross-encoder:" in cop.effective_summary()          # not built: requested
    assert "rerank=cross-encoder->none" in cop.effective_summary(build=True)
    assert not cop._indexed


# ---- Research passes should_stop and on_progress through ----------

def test_research_passes_should_stop_and_on_progress_to_the_program(tmp_path, monkeypatch):
    from aiscience.platform import program
    seen = {}
    real_run = program.ResearchProgram.run

    def spy(self, goal, **kw):
        seen.update(kw)
        return real_run(self, goal, **kw)
    monkeypatch.setattr(program.ResearchProgram, "run", spy)
    cop = Copilot(_settings(tmp_path), auto_index=False)
    stop = lambda: True                                   # noqa: E731 - halts at the first check
    updates = []
    r = cop.research("find a better stub molecule", rounds=2, domains=["chemistry"],
                     should_stop=stop, on_progress=updates.append)
    assert seen["should_stop"] is stop and seen["on_progress"] == updates.append
    assert r.stopped_reason == "cancelled"


def test_cli_research_prints_a_line_per_finished_round(tmp_path, monkeypatch, capsys):
    from aiscience.cli import _round_line, main
    assert _round_line({"phase": "testing", "round": 1, "rounds": 2}) is None
    line = _round_line({"phase": "round done", "round": 2, "rounds": 5, "evaluations": 412,
                        "budget_evaluations": 2000, "seconds": 72, "budget_seconds": 600,
                        "tested": 16, "promoted": 1})
    assert line.startswith("round 2 of 5 finished") and "412 of 2,000 evaluations" in line
    assert "1:12 of 10:00" in line and "16 claim(s) tested" in line
    _cli_env(monkeypatch, tmp_path)
    assert main(["research", "find a better stub molecule", "--domains", "chemistry",
                 "--rounds", "2", "--budget", "200"]) == 0
    err = capsys.readouterr().err
    assert "round 1 of 2 finished" in err
