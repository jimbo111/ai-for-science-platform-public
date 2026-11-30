"""Config validation + privacy-egress detection."""
from __future__ import annotations

import re

import pytest

from aiscience.config import Settings


def test_unknown_selectors_raise_instead_of_silently_disabling_a_gate(monkeypatch):
    # #4: a typo in any closed-set selector must fail loudly, not fall back to the keyless
    # stub (which would silently disable the trust verifier / swap the oracle).
    for var, bad in [("AISCI_VERIFY", "nil"), ("AISCI_SIM", "rdket"), ("AISCI_EMBED", "apifoo"),
                     ("AISCI_STORE", "qdrnt"), ("AISCI_SURROGATE", "gpp"),
                     ("AISCI_GENERATE", "mutat"), ("AISCI_CONFIRM_FIDELITY", "hi"),
                     ("AISCI_FINAL_SORT", "blnd")]:
        monkeypatch.setenv(var, bad)
        with pytest.raises(ValueError):
            Settings()
        monkeypatch.delenv(var)
    Settings()                                            # all-default config is valid


def test_embed_external_uses_sound_host_parsing(monkeypatch):
    # #6: substring matching let 'localhost.evil.com' masquerade as local; parse the host exactly.
    monkeypatch.setenv("AISCI_EMBED", "api")

    def ext(url):
        monkeypatch.setenv("AISCI_EMBED_BASE_URL", url)
        return Settings().embed_external

    assert ext("http://localhost.evil.com/v1") is True    # NOT fooled by the substring
    assert ext("http://localhost:11434/v1") is False      # real loopback (local Ollama)
    assert ext("http://127.0.0.1:11434/v1") is False      # loopback IP
    assert ext("http://10.0.0.5:11434/v1") is False       # RFC1918 private network = local
    assert ext("https://api.openai.com/v1") is True       # public hostname = external egress


def test_embed_schemeless_base_url_is_rejected_and_blank_takes_the_default(monkeypatch):
    # A scheme-less URL was once classed as LOCAL, later as EXTERNAL (asking for a key).
    # Settings now rejects it outright, naming the variable; blank = the default.
    from aiscience.config import _host_is_external
    monkeypatch.setenv("AISCI_EMBED", "api")

    def ext(url):
        monkeypatch.setenv("AISCI_EMBED_BASE_URL", url)
        return Settings().embed_external
    for bad in ("api.openai.com/v1", "evil.com:11434", "localhost:11434/v1"):
        monkeypatch.setenv("AISCI_EMBED_BASE_URL", bad)
        with pytest.raises(ValueError, match="AISCI_EMBED_BASE_URL needs a scheme"):
            Settings()
    assert ext("") is False                               # blank -> the local Ollama default
    assert Settings().embed_base_url == "http://localhost:11434/v1"
    assert ext("http://localhost:11434/v1") is False      # the scheme-bearing local default still local
    # the host test itself stays conservative for a scheme-less URL
    assert _host_is_external("api.openai.com/v1") is True
    # the URL of an embedder that is not used is not checked
    monkeypatch.setenv("AISCI_EMBED", "stub")
    monkeypatch.setenv("AISCI_EMBED_BASE_URL", "localhost:11434")
    Settings()


def test_embed_external_false_when_not_api(monkeypatch):
    monkeypatch.setenv("AISCI_EMBED", "stub")
    assert Settings().embed_external is False


def test_multimodal_landscape_is_a_valid_selector(monkeypatch):
    # The simulator implements a 'multimodal' landscape but the _SELECTORS whitelist
    # rejected it, making it unreachable via env. It must be accepted (and 'random'/'structured' too).
    for v in ("random", "structured", "multimodal"):
        monkeypatch.setenv("AISCI_SIM_LANDSCAPE", v)
        assert Settings().sim_landscape == v


def test_vina_center_and_box_parsed_from_env(monkeypatch):
    # AISCI_VINA_CENTER wires the docking-box center that VinaSimulator requires
    # (it fails loudly without one). Parsed "x,y,z" -> float tuple; box-size + exhaustiveness too.
    monkeypatch.setenv("AISCI_VINA_CENTER", "10.0, 20.5, -3")
    monkeypatch.setenv("AISCI_VINA_BOX_SIZE", "18,18,22")
    monkeypatch.setenv("AISCI_VINA_EXHAUSTIVENESS", "16")
    s = Settings()
    assert s.vina_center == (10.0, 20.5, -3.0)
    assert s.vina_box_size == (18.0, 18.0, 22.0)
    assert s.vina_exhaustiveness == 16


def test_vina_center_defaults_to_none_so_the_guard_still_fires(monkeypatch):
    monkeypatch.delenv("AISCI_VINA_CENTER", raising=False)
    s = Settings()
    assert s.vina_center is None                    # unset -> fail-loud default preserved
    assert s.vina_box_size == (20.0, 20.0, 20.0)    # sensible default box
    assert s.vina_exhaustiveness == 8


def test_vina_center_malformed_env_raises(monkeypatch):
    # a malformed center must stop start-up, naming the variable (not become None)
    monkeypatch.setenv("AISCI_VINA_CENTER", "not,a,number")
    with pytest.raises(ValueError, match="AISCI_VINA_CENTER"):
        Settings()


def test_vina_center_rejects_wrong_arity_and_non_finite(monkeypatch):
    # hardening: a docking-box center MUST be exactly 3 FINITE floats. A 2/4-tuple builds a
    # malformed box; a nan/inf center would dock into nowhere. Each raises, naming the variable.
    for bad in ("1,2", "1,2,3,4", "1,2,nan", "1,2,inf", "nan,nan,nan"):
        monkeypatch.setenv("AISCI_VINA_CENTER", bad)
        with pytest.raises(ValueError, match="AISCI_VINA_CENTER"):
            Settings()
    monkeypatch.setenv("AISCI_VINA_CENTER", "1.0,2.0,3.0")
    assert Settings().vina_center == (1.0, 2.0, 3.0)          # a valid 3-tuple is kept


def test_vina_box_size_rejects_wrong_arity_and_non_positive(monkeypatch):
    # '20,20' must not be replaced by the default 20 A cube (docking in a box the operator did not
    # ask for), and a negative or zero side is rejected
    for bad in ("20,20", "-5,20,20", "0,20,20"):
        monkeypatch.setenv("AISCI_VINA_BOX_SIZE", bad)
        with pytest.raises(ValueError, match="AISCI_VINA_BOX_SIZE"):
            Settings()


def test_vina_exhaustiveness_malformed_raises(monkeypatch):
    monkeypatch.setenv("AISCI_VINA_EXHAUSTIVENESS", "abc")
    with pytest.raises(ValueError, match="AISCI_VINA_EXHAUSTIVENESS"):
        Settings()


def test_blank_numeric_env_takes_the_default(monkeypatch):
    # blank-but-set is "unset": it takes the default (bare int('') would raise).
    for var in ("AISCI_MAX_CONCURRENT", "AISCI_EMBED_DIM", "AISCI_FULLTEXT_LIMIT", "AISCI_SCREEN_FACTOR",
                "AISCI_CONFIRM_TOP", "AISCI_SEED_SIZE", "AISCI_SIM_LOGP_TARGET", "AISCI_BATCH_DIVERSITY",
                "AISCI_VINA_CENTER", "AISCI_VINA_BOX_SIZE", "AISCI_FULLTEXT_SLEEP",
                "AISCI_FINAL_SORT", "AISCI_SORT_ALPHA"):
        monkeypatch.setenv(var, "  ")
    s = Settings()
    assert s.max_concurrent == 8 and s.embed_dim == 256 and s.fulltext_limit == 50
    assert s.screen_factor == 1 and s.confirm_top == 0 and s.seed_size == 0
    assert s.sim_logp_target == 2.5 and s.batch_diversity == 0.0 and s.fulltext_sleep == 8.0
    assert s.vina_center is None and s.vina_box_size == (20.0, 20.0, 20.0)
    assert s.final_sort == "relevance" and s.sort_alpha == 0.5


# A malformed numeric raises instead of falling back to the default, so a typo cannot change what
# ran (pool-AL off, full-text cap removed, ...). Selector typos raise from the same Settings() call.
@pytest.mark.parametrize("var, bad", [
    ("AISCI_SEED_SIZE", "1O"), ("AISCI_SCREEN_FACTOR", "4x"), ("AISCI_REFINE_ROUNDS", "two"),
    ("AISCI_FULLTEXT_LIMIT", "50 papers"), ("AISCI_MAX_CONCURRENT", "eight"),
    ("AISCI_VINA_EXHAUSTIVENESS", "1e2"), ("AISCI_SIM_LOGP_TARGET", "3,0"),
    ("AISCI_VINA_BOX_SIZE", "20,20"), ("AISCI_VINA_BOX_SIZE", "-5,20,20"),
    ("AISCI_BATCH_DIVERSITY", "-3"), ("AISCI_BATCH_DIVERSITY", "high"), ("AISCI_FULLTEXT", "ture"),
    ("AISCI_VINA_CENTER", "1,2"), ("AISCI_VINA_CENTER", "nan,0,0"), ("AISCI_EMBED_DIM", "2.5e2"),
    ("AISCI_LLM_SEED", "one"), ("AISCI_CONFIRM_TOP", "x"), ("AISCI_FULLTEXT_SLEEP", "-1"),
    ("AISCI_FULLTEXT_SLEEP", "soon"), ("AISCI_SORT_ALPHA", "half"), ("AISCI_SORT_ALPHA", "1.5"),
    ("AISCI_SORT_ALPHA", "-0.1"), ("AISCI_SORT_ALPHA", "nan"), ("AISCI_FINAL_SORT", "fused"),
])
def test_malformed_numeric_or_boolean_env_raises_naming_the_variable(monkeypatch, var, bad):
    monkeypatch.setenv(var, bad)
    with pytest.raises(ValueError, match=var):
        Settings()


def test_cli_reports_malformed_numeric_env_cleanly(monkeypatch, capsys):
    from aiscience.cli import main
    monkeypatch.setenv("AISCI_SEED_SIZE", "1O")
    assert main(["info"]) == 2
    assert "error: AISCI_SEED_SIZE" in capsys.readouterr().err


def test_rerank_typo_raises_instead_of_silently_disabling(monkeypatch):
    # a typo'd AISCI_RERANK fell through to NoOp, silently running without the reranker
    # the operator asked for. It must fail loudly like the other selectors.
    for bad in ("crossencoder", "cross-encdoer", "bge2"):
        monkeypatch.setenv("AISCI_RERANK", bad)
        with pytest.raises(ValueError, match="RERANK"):
            Settings()
    for good in ("none", "cross-encoder", "ce", "bge"):
        monkeypatch.setenv("AISCI_RERANK", good)
        assert Settings().rerank == good


def test_fulltext_boolean_tokens_are_strict(monkeypatch):
    # 'off', 'OFF', 'FALSE' and 'No' disable fulltext; on tokens enable it, and anything else
    # ('disable', 'n', 'garbage', 'ture') raises.
    for off in ("off", "OFF", "FALSE", "No", "0", "false", "", " "):
        monkeypatch.setenv("AISCI_FULLTEXT", off)
        assert Settings().fulltext is False, off
    for on in ("1", "true", "yes", "on", "TRUE", "On", " yes "):
        monkeypatch.setenv("AISCI_FULLTEXT", on)
        assert Settings().fulltext is True, on
    for bad in ("disable", "n", "garbage", "ture", "2"):
        monkeypatch.setenv("AISCI_FULLTEXT", bad)
        with pytest.raises(ValueError, match="AISCI_FULLTEXT"):
            Settings()


def test_fulltext_limit_defaults_to_a_bounded_batch(monkeypatch):
    # unset is a bounded batch, not 0 = every arXiv paper (tens of thousands of PDF fetches per run)
    monkeypatch.delenv("AISCI_FULLTEXT_LIMIT", raising=False)
    monkeypatch.delenv("AISCI_FULLTEXT_SLEEP", raising=False)
    s = Settings()
    assert s.fulltext_limit == 50 and s.fulltext_sleep == 8.0
    monkeypatch.setenv("AISCI_FULLTEXT_LIMIT", "0")             # all, explicitly
    monkeypatch.setenv("AISCI_FULLTEXT_SLEEP", "0.5")
    s = Settings()
    assert s.fulltext_limit == 0 and s.fulltext_sleep == 0.5


def test_out_of_range_numeric_config_raises_cleanly(monkeypatch):
    # AISCI_EMBED_DIM=0 crashed deep in the embedder (ZeroDivisionError). Out-of-range
    # numeric knobs must raise the same clean ValueError the selectors do.
    for var, bad in (("AISCI_EMBED_DIM", "0"), ("AISCI_EMBED_DIM", "-5"),
                     ("AISCI_MAX_CONCURRENT", "0"), ("AISCI_SEED_SIZE", "-1")):
        monkeypatch.setenv(var, bad)
        with pytest.raises(ValueError, match="out of range"):
            Settings()
        monkeypatch.delenv(var)
    monkeypatch.setenv("AISCI_LLM_SEED", "-1")                 # -1 is the documented "disable" sentinel
    assert Settings().llm_seed == -1


def test_env_float_rejects_non_finite(monkeypatch):
    # a non-finite scalar (nan/inf) silently poisoned an objective target / weight.
    # It now raises, naming the variable, instead of silently taking the default.
    for bad in ("nan", "inf", "-inf", "NaN", "Infinity"):
        for var in ("AISCI_SIM_LOGP_TARGET", "AISCI_BATCH_DIVERSITY"):
            monkeypatch.setenv(var, bad)
            with pytest.raises(ValueError, match=var):
                Settings()
            monkeypatch.delenv(var)


# --- local-host classification ---------------------------------------------------------

_COMPOSE_ENV = {
    "AISCI_STORE": "qdrant", "AISCI_QDRANT_URL": "http://qdrant:6333",
    "AISCI_EMBED": "api", "AISCI_EMBED_BASE_URL": "http://ollama:11434/v1",
    "AISCI_EMBED_MODEL": "nomic-embed-text", "AISCI_LLM": "custom",
    "AISCI_LLM_BASE_URL": "http://ollama:11434/v1", "AISCI_LLM_MODEL": "qwen2.5:3b-instruct",
    "AISCI_VERIFY": "llm",
}


def _set_env(monkeypatch, env):
    for k, v in env.items():
        monkeypatch.setenv(k, v)


def test_compose_stack_with_local_hosts_is_local_and_keyless(monkeypatch):
    # docker-compose.yml's real-stack block reaches ollama/qdrant by service name; with the
    # allowlist those are local, so the self-hosted LLM needs no key
    from aiscience.models.gateway import OpenAICompatLLM, build_llm
    _set_env(monkeypatch, _COMPOSE_ENV)
    monkeypatch.delenv("AISCI_LLM_API_KEY", raising=False)
    monkeypatch.setenv("AISCI_LOCAL_HOSTS", "ollama, Qdrant")
    s = Settings()
    assert s.external is False and s.embed_external is False and s.store_external is False
    assert "EXTERNAL" not in s.summary()
    assert isinstance(build_llm(s), OpenAICompatLLM)


def test_compose_stack_without_local_hosts_is_external(monkeypatch):
    _set_env(monkeypatch, _COMPOSE_ENV)
    monkeypatch.delenv("AISCI_LOCAL_HOSTS", raising=False)
    s = Settings()
    assert s.external is True and s.embed_external is True and s.store_external is True
    assert "EXTERNAL" in s.summary()


@pytest.mark.parametrize("url, allow, external", [
    ("http://localhost./v1", "", False),
    ("http://x.localhost/v1", "", False),
    ("http://host.docker.internal:11434/v1", "", False),
    ("http://localhost.evil.com/v1", "", True),
    ("http://ollama:11434/v1", "", True),                    # single-label names are not auto-trusted
    ("http://ollama:11434/v1", "ollama", False),
    ("http://ollama.:11434/v1", "ollama", False),
    ("http://ollama.evil.com/v1", "ollama", True),           # exact entry is not a suffix
    ("http://ollama.default.svc.cluster.local/v1", ".svc.cluster.local", False),
    ("http://svc.cluster.local.evil.com/v1", ".svc.cluster.local", True),
    ("http://100.64.1.2:8000/v1", "", True),                 # CGNAT is not RFC1918
    ("http://100.64.1.2:8000/v1", "100.64.0.0/10", False),   # IP-network entry
    ("http://[2002:808:808::1]/v1", "", True),               # 6to4 of 8.8.8.8 (was local)
    ("http://[2002:a00:1::1]/v1", "", False),                # 6to4 of 10.0.0.1
    ("http://[2001:0:4136:e378:8000:63bf:3fff:fdd2]/v1", "", True),   # Teredo (was local)
    ("http://[::ffff:8.8.8.8]/v1", "", True),                # IPv4-mapped public
    ("http://[::1]:8000/v1", "", False),
])
def test_host_is_external(monkeypatch, url, allow, external):
    from aiscience.config import _host_is_external
    monkeypatch.setenv("AISCI_LOCAL_HOSTS", allow)
    assert _host_is_external(url) is external


# --- Settings honours LLM keyword arguments and verify=llm needs an LLM ----------

def test_llm_keyword_arguments_win_over_env_and_preset(monkeypatch):
    monkeypatch.delenv("AISCI_LLM_BASE_URL", raising=False)
    monkeypatch.delenv("AISCI_LOCAL_HOSTS", raising=False)
    s = Settings(llm="custom", llm_base_url="https://api.example.com/v1", llm_model="m")
    assert s.llm_base_url == "https://api.example.com/v1" and s.llm_model == "m"
    assert s.external is True                                 # was labelled local (localhost preset)
    # a caller-supplied external=False cannot hide an external host
    assert Settings(llm="custom", llm_base_url="https://api.example.com/v1", external=False).external
    # env still beats the preset when no argument is given
    monkeypatch.setenv("AISCI_LLM_BASE_URL", "http://10.0.0.5:9000/v1")
    s = Settings(llm="custom")
    assert s.llm_base_url == "http://10.0.0.5:9000/v1" and s.external is False


def test_stub_llm_is_never_external():
    s = Settings(llm="stub", external=True, llm_base_url="https://api.example.com/v1")
    assert s.external is False and s.llm_base_url == "" and s.llm_model == ""
    assert "offline" in s.summary() and "EXTERNAL" not in s.summary()


def test_verify_llm_without_a_real_llm_raises(monkeypatch):
    monkeypatch.delenv("AISCI_LLM", raising=False)
    monkeypatch.setenv("AISCI_VERIFY", "llm")
    with pytest.raises(ValueError, match="AISCI_VERIFY=llm needs a real LLM"):
        Settings()
    monkeypatch.setenv("AISCI_LLM", "vllm")
    assert Settings().verify == "llm"                         # with a self-hosted LLM it is fine


# --- Qdrant target and summary --------------------------------------------------

@pytest.mark.parametrize("url, kind", [
    (":memory:", "memory"), ("memory", "memory"),
    ("./q", "path"), ("q", "path"), ("../q", "path"), ("~/q", "path"), ("data/q", "path"),
    ("/abs/q", "path"),
    ("http://h:6333", "server"), ("https://abc.cloud.qdrant.io:6333", "server"),
    ("localhost:6333", "server"),
])
def test_qdrant_target(url, kind):
    import os
    from aiscience.config import qdrant_target
    k, v = qdrant_target(url)
    assert k == kind
    if kind == "path":
        assert os.path.isabs(v) and "~" not in v
    elif kind == "server":
        assert v == url


def test_summary_reports_qdrant_mode_and_remote_store_egress(monkeypatch):
    monkeypatch.delenv("AISCI_LOCAL_HOSTS", raising=False)
    monkeypatch.setenv("AISCI_STORE", "qdrant")
    for url, want, ext in ((":memory:", "store=qdrant(memory)", False),
                           ("./qdrant_data", "store=qdrant(path:/", False),
                           ("http://localhost:6333", "store=qdrant(server:http://localhost:6333)", False),
                           ("localhost:6333", "store=qdrant(server:localhost:6333)", False),
                           ("https://abc.cloud.qdrant.io:6333", "store=qdrant(server:https://abc", True)):
        monkeypatch.setenv("AISCI_QDRANT_URL", url)
        s = Settings()
        assert want in s.summary(), (url, s.summary())
        assert s.store_external is ext, url
        assert ("EXTERNAL" in s.summary()) is ext, url
    s = Settings()
    assert "abc.cloud" not in s.summary(show_urls=False) and "qdrant(server)" in s.summary(show_urls=False)


def test_summary_flags_external_embedder(monkeypatch):
    monkeypatch.setenv("AISCI_EMBED", "api")
    monkeypatch.setenv("AISCI_EMBED_BASE_URL", "https://api.openai.com/v1")
    out = Settings().summary()
    assert "embed=api" in out and "EXTERNAL" in out


def test_default_summary_has_no_external_marker_and_keeps_known_substrings():
    out = Settings().summary()
    assert "EXTERNAL" not in out
    for sub in ("llm=stub", "offline", "embed=stub", "store=memory", "verify=stub", "rerank=none",
                "sim=stub", "corpus="):
        assert sub in out, sub
    for absent in ("surrogate=", "generate=", "seed_size=", "refine=", "screen_factor=", "fidelity=",
                   "final_sort="):
        assert absent not in out, absent


def test_summary_shows_non_default_discovery_and_retrieval_knobs(monkeypatch):
    for k, v in {"AISCI_SURROGATE": "gp", "AISCI_GENERATE": "mutate", "AISCI_SCREEN_FACTOR": "4",
                 "AISCI_BATCH_DIVERSITY": "0.8", "AISCI_SEED_SIZE": "5", "AISCI_REFINE_ROUNDS": "2",
                 "AISCI_FIDELITY": "low", "AISCI_CONFIRM_FIDELITY": "high", "AISCI_CONFIRM_TOP": "3",
                 "AISCI_RERANK": "ce", "AISCI_LLM": "vllm"}.items():
        monkeypatch.setenv(k, v)
    out = Settings().summary()
    for sub in ("surrogate=gp", "generate=mutate", "screen_factor=4", "batch_diversity=0.8",
                "seed_size=5", "refine=2", "fidelity=low", "confirm_fidelity=high", "confirm_top=3",
                "rerank=ce:BAAI/bge-reranker-v2-m3", "self-hosted:vllm:Qwen/Qwen3-32B"):
        assert sub in out, (sub, out)


def test_final_sort_selector_and_alpha(monkeypatch):
    # The opt-in blend final sort is a validated selector, shown in summary() only when it is
    # not the default; its weight must lie in [0, 1].
    monkeypatch.setenv("AISCI_FINAL_SORT", "blend")
    monkeypatch.setenv("AISCI_SORT_ALPHA", "0.3")
    s = Settings()
    assert (s.final_sort, s.sort_alpha) == ("blend", 0.3)
    assert "final_sort=blend(alpha=0.3)" in s.summary()
    for alpha in ("0", "1"):                                   # both ends are valid
        monkeypatch.setenv("AISCI_SORT_ALPHA", alpha)
        assert Settings().sort_alpha == float(alpha)
    monkeypatch.setenv("AISCI_FINAL_SORT", "relevance")
    monkeypatch.setenv("AISCI_SORT_ALPHA", "0.9")              # moot under relevance: not printed
    assert "final_sort" not in Settings().summary()
    with pytest.raises(ValueError, match="AISCI_SORT_ALPHA"):
        Settings(sort_alpha=1.01)
    with pytest.raises(ValueError, match="AISCI_FINAL_SORT"):
        Settings(final_sort="rrf")


def test_summary_prints_requested_to_effective_when_a_builder_fell_back(monkeypatch):
    monkeypatch.setenv("AISCI_LLM", "vllm")
    monkeypatch.setenv("AISCI_VERIFY", "llm")
    monkeypatch.setenv("AISCI_RERANK", "cross-encoder")
    monkeypatch.setenv("AISCI_GENERATE", "llm")
    s = Settings()
    out = s.summary(verify_effective="stub", rerank_effective="none", generate_effective="string-mutate")
    assert "verify=llm->stub" in out and "rerank=cross-encoder->none" in out
    assert "generate=llm->string-mutate" in out
    # matching effective names print the requested value unchanged (aliases count as a match)
    monkeypatch.setenv("AISCI_RERANK", "bge")
    monkeypatch.setenv("AISCI_GENERATE", "mutate")
    s = Settings()
    out = s.summary(verify_effective="llm", rerank_effective="cross-encoder",
                    generate_effective="selfies-mutate")
    assert "->" not in out and "verify=llm" in out and "generate=mutate" in out
    assert s.summary() == s.summary()                         # pure: no state changes between calls


def test_summary_can_hide_urls(monkeypatch):
    monkeypatch.setenv("AISCI_LLM", "custom")
    monkeypatch.setenv("AISCI_LLM_BASE_URL", "http://10.1.2.3:8000/v1")
    s = Settings()
    assert "10.1.2.3" in s.summary() and "10.1.2.3" not in s.summary(show_urls=False)
    assert str(s.corpus_path) not in s.summary(show_urls=False)


# --- result-schema fields and their defaults ----------------------

def test_answer_and_hypothesis_schema_fields_default_to_current_behaviour():
    import dataclasses
    from aiscience.types import Answer, Hypothesis
    a = Answer(question="q", text="t")
    assert (a.verifier_failures, a.degraded_reason, a.reranker, a.reranker_failed) == (0, "", "", False)
    assert a.degraded is False
    h = Hypothesis(statement="s", rationale="r")
    assert h.generator == "" and h.kind == "association"
    assert [f.name for f in dataclasses.fields(Hypothesis)][-1] == "generator"


# --- the env references stay in step with the code ------------------------------------

def _env_example_lines():
    from pathlib import Path
    return (Path(__file__).resolve().parents[1] / ".env.example").read_text().splitlines()


def test_env_example_lists_every_selector_value():
    from aiscience import config
    lines = _env_example_lines()
    for key, allowed in config._SELECTORS.items():
        name = f"AISCI_{key.upper()}"
        named = [ln for ln in lines if re.search(rf"\b{name}\b", ln)]
        assert named, f"{name} missing from .env.example"
        for val in allowed - {""}:
            assert any(re.search(rf"(?<![\w-]){re.escape(val)}(?![\w-])", ln) for ln in named), \
                f"{name} value {val!r} is not on any .env.example line naming {name}"
    llm_lines = [ln for ln in lines if re.search(r"\bAISCI_LLM\b", ln)]
    for prov in config.PROVIDERS:
        assert any(re.search(rf"\b{prov}\b", ln) for ln in llm_lines), f"AISCI_LLM preset {prov} missing"


def test_config_docstring_and_env_example_name_every_env_var():
    import inspect
    from aiscience import config
    src = inspect.getsource(config).replace(config.__doc__, "")
    names = set(re.findall(r"AISCI_[A-Z_]*[A-Z]", src))
    assert names, "no AISCI_* names found in config.py"
    env_text = "\n".join(_env_example_lines())
    for n in sorted(names):
        assert re.search(rf"\b{n}\b", config.__doc__), f"{n} missing from config.py's docstring"
        assert re.search(rf"\b{n}\b", env_text), f"{n} missing from .env.example"


# --- connecting a local model: the ollama preset, scheme errors, missing extra ----------

def test_ollama_llm_preset_is_local_ollama(monkeypatch):
    for var in ("AISCI_LLM_BASE_URL", "AISCI_LLM_MODEL", "AISCI_LOCAL_HOSTS", "AISCI_LLM_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    s = Settings(llm="ollama")
    assert s.llm_base_url == "http://localhost:11434/v1" and s.llm_model == "qwen2.5:3b-instruct"
    assert s.external is False
    assert "self-hosted:ollama:qwen2.5:3b-instruct" in s.summary()
    from aiscience.models.gateway import OpenAICompatLLM, build_llm
    assert isinstance(build_llm(s), OpenAICompatLLM)            # keyless
    monkeypatch.setenv("AISCI_LLM", "ollama")
    monkeypatch.setenv("AISCI_VERIFY", "llm")
    assert Settings().verify == "llm"


def test_embed_ollama_is_an_alias_of_api_with_the_ollama_defaults(monkeypatch):
    monkeypatch.delenv("AISCI_EMBED_BASE_URL", raising=False)
    monkeypatch.delenv("AISCI_EMBED_MODEL", raising=False)
    monkeypatch.setenv("AISCI_EMBED", "ollama")
    s = Settings()
    assert s.embed == "api"
    assert s.embed_base_url == "http://localhost:11434/v1" and s.embed_model_api == "nomic-embed-text"
    assert s.embed_external is False
    assert "embed=api:nomic-embed-text" in s.summary()
    # explicit values still win over the alias's defaults
    monkeypatch.setenv("AISCI_EMBED_BASE_URL", "http://10.0.0.9:11434/v1")
    monkeypatch.setenv("AISCI_EMBED_MODEL", "mxbai-embed-large")
    s = Settings()
    assert s.embed_base_url == "http://10.0.0.9:11434/v1" and s.embed_model_api == "mxbai-embed-large"
    from aiscience.models.embeddings import OpenAICompatEmbedder, build_embedder
    assert isinstance(build_embedder(s), OpenAICompatEmbedder)


@pytest.mark.parametrize("url", ["localhost:11434", "localhost:11434/v1", "ollama:11434/v1",
                                 "api.openai.com/v1"])
def test_llm_base_url_without_a_scheme_says_so(monkeypatch, url):
    # the error names the missing scheme instead of classifying the host as external and asking
    # for AISCI_LLM_API_KEY
    monkeypatch.delenv("AISCI_LLM_API_KEY", raising=False)
    monkeypatch.setenv("AISCI_LLM", "custom")
    monkeypatch.setenv("AISCI_LLM_BASE_URL", url)
    with pytest.raises(ValueError, match="AISCI_LLM_BASE_URL needs a scheme") as ei:
        Settings()
    msg = str(ei.value)
    assert "API_KEY" not in msg and "http://localhost:11434/v1" in msg and repr(url) in msg


@pytest.mark.parametrize("llm", ["custom", "ollama"])
def test_llm_base_url_blank_or_padded_is_stripped(monkeypatch, llm):
    # the docstring says blank means "use the default": a whitespace-only value is blank too
    for var in ("AISCI_LLM_MODEL", "AISCI_LOCAL_HOSTS", "AISCI_LLM_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("AISCI_LLM", llm)
    monkeypatch.setenv("AISCI_LLM_BASE_URL", "   ")
    s = Settings()
    from aiscience.config import PROVIDERS
    assert s.llm_base_url == PROVIDERS[llm][0] and s.external is False
    monkeypatch.setenv("AISCI_LLM_BASE_URL", " http://localhost:11434/v1 ")
    assert Settings().llm_base_url == "http://localhost:11434/v1"
    assert Settings(llm=llm, llm_base_url="  http://127.0.0.1:8000/v1\t").llm_base_url == \
        "http://127.0.0.1:8000/v1"


def test_missing_httpx_names_the_serve_extra(monkeypatch):
    import sys
    from aiscience.models.embeddings import OpenAICompatEmbedder
    from aiscience.models.gateway import OpenAICompatLLM, build_llm
    monkeypatch.setitem(sys.modules, "httpx", None)            # `import httpx` now raises ImportError
    for var in ("AISCI_LLM_BASE_URL", "AISCI_LOCAL_HOSTS"):
        monkeypatch.delenv(var, raising=False)
    with pytest.raises(ImportError, match=r"AISCI_LLM=ollama needs the serve extra.*\.\[serve\]"):
        build_llm(Settings(llm="ollama"))
    with pytest.raises(ImportError, match=r"needs the serve extra.*\.\[serve\]"):
        OpenAICompatLLM("http://localhost:11434/v1", "m")
    with pytest.raises(ImportError, match=r"AISCI_EMBED=api needs the serve extra.*\.\[serve\]"):
        OpenAICompatEmbedder("http://localhost:11434/v1", "nomic-embed-text")
