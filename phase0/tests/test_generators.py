"""Candidate generators: reproducibility, line cleaning, failure accounting, mode validation."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from aiscience.discovery import generators
from aiscience.discovery.generators import (LLMGenerator, NullGenerator, StringMutationGenerator,
                                            build_generator)
from aiscience.discovery.simulator import RDKitSimulator, StubSimulator

_PHASE0 = Path(__file__).resolve().parents[1]


class _Canned:
    name = "canned"

    def __init__(self, text):
        self.text = text

    def complete(self, prompt, *, max_tokens=512, temperature=0.0):
        return self.text


class _Boom:
    name = "boom"

    def complete(self, prompt, *, max_tokens=512, temperature=0.0):
        raise RuntimeError("connection refused")


def test_selfies_proposals_do_not_depend_on_pythonhashseed():
    pytest.importorskip("selfies")
    snippet = ("from aiscience.discovery.generators import SelfiesMutationGenerator\n"
               "from aiscience.discovery.library import default_library\n"
               "g = SelfiesMutationGenerator(); g.reset(0)\n"
               "print(g.propose(default_library()[:5], 6))\n")
    outs = []
    for seed in ("1", "2", "3"):
        env = {**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": str(_PHASE0)}
        r = subprocess.run([sys.executable, "-c", snippet], env=env, cwd=_PHASE0,
                           capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, r.stderr
        outs.append(r.stdout)
    assert outs[0] == outs[1] == outs[2]


def test_llm_line_cleaner_strips_markers_not_candidate_characters():
    llm = _Canned("1. CCO\n- CCN\n5555A\n*CC\n1.5\n2) c1ccccc1")
    assert LLMGenerator(llm).propose(["seed"], 10) == ["CCO", "CCN", "5555A", "*CC", "1.5", "c1ccccc1"]


def test_llm_generator_counts_errors_and_keeps_the_last_one():
    g = LLMGenerator(_Boom())
    assert g.errors == 0 and g.last_error == ""
    assert g.propose(["a"], 3) == []
    assert g.propose(["a"], 3) == []
    assert g.errors == 2 and "connection refused" in g.last_error
    ok = LLMGenerator(_Canned("x\ny"))
    assert ok.propose(["a"], 2) == ["x", "y"] and ok.errors == 0


def test_build_generator_warns_when_selfies_is_missing(monkeypatch, capsys):
    monkeypatch.setattr(generators, "_has_selfies", lambda: False)
    try:
        sim = RDKitSimulator()
    except ImportError:
        sim = SimpleNamespace(domain="chemistry")
    gen = build_generator(SimpleNamespace(generate="mutate"), sim)
    assert isinstance(gen, StringMutationGenerator)
    err = capsys.readouterr().err
    assert "selfies" in err and "pip install selfies" in err


def _chem_sim():
    try:
        return RDKitSimulator()
    except ImportError:
        return SimpleNamespace(domain="chemistry")


def test_build_generator_real_llm_ignores_missing_selfies(monkeypatch, capsys):
    monkeypatch.setattr(generators, "_has_selfies", lambda: False)
    gen = build_generator(SimpleNamespace(generate="llm"), _chem_sim(), _Canned("CCO"))
    assert isinstance(gen, LLMGenerator)
    err = capsys.readouterr().err
    assert "selfies" not in err.lower() and "falling back" not in err


class _StubLLM:
    name = "stub"

    def complete(self, prompt, *, max_tokens=512, temperature=0.0):
        return "[stub]"


@pytest.mark.parametrize("llm", [None, _StubLLM()])
def test_build_generator_llm_without_real_model_warns_selfies(monkeypatch, capsys, llm):
    monkeypatch.setattr(generators, "_has_selfies", lambda: False)
    gen = build_generator(SimpleNamespace(generate="llm"), _chem_sim(), llm)
    assert isinstance(gen, StringMutationGenerator)
    err = capsys.readouterr().err
    assert "no self-hosted LLM" in err and "pip install selfies" in err


def test_build_generator_no_selfies_warning_off_chemistry(monkeypatch, capsys):
    monkeypatch.setattr(generators, "_has_selfies", lambda: False)
    gen = build_generator(SimpleNamespace(generate="mutate"), StubSimulator())
    assert isinstance(gen, StringMutationGenerator)
    assert "selfies" not in capsys.readouterr().err


@pytest.mark.parametrize("mode", ["MUTATE", "mutation", "", "llm "])
def test_build_generator_rejects_unknown_modes(mode):
    with pytest.raises(ValueError, match="AISCI_GENERATE"):
        build_generator(SimpleNamespace(generate=mode), StubSimulator())


def test_build_generator_known_modes():
    assert isinstance(build_generator(SimpleNamespace(generate="none"), StubSimulator()), NullGenerator)
    assert isinstance(build_generator(SimpleNamespace(), StubSimulator()), NullGenerator)
    assert isinstance(build_generator(SimpleNamespace(generate="mutate"), StubSimulator()),
                      StringMutationGenerator)
    assert isinstance(build_generator(SimpleNamespace(generate="llm"), StubSimulator(), _Canned("x")),
                      LLMGenerator)
