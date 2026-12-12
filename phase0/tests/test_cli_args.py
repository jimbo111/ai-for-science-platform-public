"""The CLI's parser: help that explains each command, and argument checks that fail
before any Copilot or index is built, the comma-separated --domains, and a clean Ctrl-C."""
from __future__ import annotations

import json
import time
from types import SimpleNamespace

import pytest

from aiscience import cli, config

COMMANDS = ("info", "ask", "hypothesize", "discover", "campaign", "research", "federated", "log")


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    """An empty .env and a private data dir, so a developer's settings never reach these tests."""
    empty = tmp_path / "empty.env"
    empty.write_text("", encoding="utf-8")
    monkeypatch.setenv("AISCI_ENV_FILE", str(empty))
    monkeypatch.setattr(config, "ENV_FILE", None)
    monkeypatch.setenv("AISCI_DATA_DIR", str(tmp_path / "d"))
    monkeypatch.delenv("AISCI_DEBUG", raising=False)
    monkeypatch.delenv("AISCI_SIM", raising=False)


class _NoCopilot:
    """Stands in for Copilot where a test asserts nothing is built."""
    built = 0

    def __init__(self, *a, **kw):
        type(self).built += 1
        raise AssertionError("a Copilot was built before the arguments were checked")


@pytest.fixture
def no_copilot(monkeypatch):
    _NoCopilot.built = 0
    monkeypatch.setattr(cli, "Copilot", _NoCopilot)
    return _NoCopilot


# ---- Help ---------------------------------------------------------------------------

def test_top_level_help_describes_every_command(capsys, no_copilot):
    assert cli.main(["-h"]) == 0
    out = capsys.readouterr().out
    for phrase in ("show the active models and corpus size",
                   "answer a question from the paper corpus with citations",
                   "propose ranked, literature-grounded hypotheses",
                   "run one in-silico screening loop",
                   "screen several domains with significance, replication and safety gates",
                   "run a budgeted propose-test-replicate program",
                   "simulate N private sites",
                   "show the most recent audit-log entries"):
        assert phrase in " ".join(out.split()), phrase
    for c in COMMANDS:
        assert c in out
    assert "architecture/" not in out
    assert "AISCI_DATA_DIR" in out and "Examples" in out
    assert no_copilot.built == 0


def test_bare_command_prints_help_and_exits_0(capsys, no_copilot):
    assert cli.main([]) == 0
    out = capsys.readouterr().out
    assert out.startswith("usage: aiscience") and "show the active models" in out


def test_version(capsys):
    from aiscience import __version__
    assert cli.main(["--version"]) == 0
    assert __version__ in capsys.readouterr().out


def test_help_command_prints_a_commands_help(capsys, no_copilot):
    assert cli.main(["help", "ask"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("usage: aiscience ask") and "passages to retrieve and cite" in out
    assert cli.main(["help"]) == 0
    assert "show the most recent audit-log entries" in capsys.readouterr().out


def test_discover_help_lists_the_simulators_objectives(capsys, no_copilot):
    assert cli.main(["discover", "-h"]) == 0
    out = " ".join(capsys.readouterr().out.split())
    assert "quality" in out and "comma-separate several" in out
    assert "candidates tested per round (default: 8)" in out


def test_domain_help_lists_each_domain_with_its_objectives(capsys, no_copilot):
    for cmd in ("research", "campaign", "federated"):
        assert cli.main([cmd, "-h"]) == 0
        out = " ".join(capsys.readouterr().out.split())
        for dom in ("chemistry (quality", "optimization (", "biology ("):
            assert dom in out, (cmd, dom)


def test_dependence_help_matches_its_default(capsys):
    assert cli.main(["federated", "-h"]) == 0
    out = " ".join(capsys.readouterr().out.split())
    assert "'independent' = Benjamini-Hochberg" in out and "'arbitrary' = Benjamini-Yekutieli" in out
    assert "(default: independent)" in out
    assert "(default: None)" not in out


def test_help_survives_a_broken_configuration(capsys, monkeypatch, no_copilot):
    monkeypatch.setenv("AISCI_SIM", "bogus")            # load() raises: the guard must hold
    assert cli.main(["discover", "-h"]) == 0
    out = " ".join(capsys.readouterr().out.split())
    assert "not available with the current configuration (unknown AISCI_SIM='bogus'" in out
    assert cli.main(["research", "-h"]) == 0
    assert "usage: aiscience research" in capsys.readouterr().out


def test_help_fallback_names_the_real_cause(capsys, monkeypatch, no_copilot):
    monkeypatch.setenv("AISCI_EMBED", "bogus")          # load() raises over AISCI_EMBED, not AISCI_SIM
    assert cli.main(["discover", "-h"]) == 0
    out = " ".join(capsys.readouterr().out.split())
    assert "not available with the current configuration (unknown AISCI_EMBED='bogus'" in out
    assert "AISCI_SIM" not in out
    monkeypatch.delenv("AISCI_EMBED")
    # An oracle whose problem class ships no candidate pool: the settings load, build_domains
    # refuses, and the help has to name that cause rather than a load failure. AISCI_SIM=lwe is
    # not such a value any more — it has the cryptography domain.
    from aiscience.discovery import simulator as sim_mod

    class _Astronomy:
        name, domain = "telescope", "astronomy"

        def objectives(self):
            return ["seeing"]

    monkeypatch.setattr(sim_mod, "build_simulator", lambda settings=None: _Astronomy())
    assert cli.main(["research", "-h"]) == 0
    out = " ".join(capsys.readouterr().out.split())
    assert "not available with the current configuration (AISCI_SIM=stub is a astronomy" in out
    assert "could not be loaded" not in out


def test_lwe_help_lists_the_cryptography_domain(capsys, monkeypatch, no_copilot):
    monkeypatch.setenv("AISCI_SIM", "lwe")              # loads and has a home domain now
    assert cli.main(["research", "-h"]) == 0
    out = " ".join(capsys.readouterr().out.split())
    assert "cryptography (crack)" in out
    assert "not available with the current configuration" not in out


def test_an_empty_string_default_is_not_shown(capsys):
    assert cli.main(["campaign", "-h"]) == 0
    out = capsys.readouterr().out
    assert "(default: )" not in out and "--goal GOAL" in out


@pytest.fixture
def builds(monkeypatch):
    """Counts simulator and domain builds (the help lists are the only CLI path to them here)."""
    from aiscience.discovery import simulator
    from aiscience.platform import domains
    calls = []
    real_sim, real_dom = simulator.build_simulator, domains.build_domains
    monkeypatch.setattr(simulator, "build_simulator", lambda s: (calls.append("sim"), real_sim(s))[1])
    monkeypatch.setattr(domains, "build_domains", lambda s: (calls.append("dom"), real_dom(s))[1])
    return calls


def test_building_the_parser_builds_no_simulator(builds):
    cli._parser()
    cli._parser().parse_args(["log"])
    with pytest.raises(SystemExit):
        cli._parser().parse_args(["ask", "q", "-k", "0"])
    assert builds == []                                 # the lists are built only to print help


def _placeholder_actions(parser):
    """(parser, action) for every argument whose help holds a placeholder, subcommands included."""
    out = []
    for name, sp in parser.commands.items():
        for action in sp._actions:
            if action.help and (cli._OBJECTIVES in action.help or cli._DOMAINS in action.help):
                out.append((sp, action))
    return out


def test_help_validation_outside_format_help_builds_nothing(builds):
    # Python 3.14's add_argument validates every help string through the formatter
    # (ArgumentParser._check_help -> _expand_help -> _get_help_string). Drive that path directly,
    # on any Python, so an eager fill would show up here as a build.
    parser = cli._parser()
    found = _placeholder_actions(parser)
    assert {a.dest for _, a in found} >= {"objective", "domains", "domain"}
    for sp, action in found:
        if hasattr(sp, "_check_help"):
            sp._check_help(action)
        fmt = sp._get_formatter()
        assert cli._OBJECTIVES in fmt._expand_help(action) or cli._DOMAINS in fmt._expand_help(action)
        fmt._get_help_string(action)
    assert builds == []
    assert cli.main(["discover", "-h"]) == 0            # while printing help they are filled
    assert "sim" in builds


# ---- Argument checks before any build -------------------------------------------------

@pytest.mark.parametrize("argv,needle", [
    (["ask", "q", "-k", "0"], "must be 1 or more (got 0)"),
    (["ask", "q", "-k", "-3"], "must be 1 or more (got -3)"),
    (["ask", "q", "-k", "two"], "must be a whole number"),
    (["hypothesize", "g", "-n", "0"], "must be 1 or more"),
    (["log", "-n", "0"], "must be 1 or more"),
    (["discover", "--rounds", "0"], "argument --rounds: must be 1 or more"),
    (["discover", "--batch", "0"], "argument --batch: must be 1 or more"),
    (["campaign", "--rounds", "0"], "argument --rounds"),
    (["federated", "--sites", "0"], "argument --sites: must be 1 or more"),
    (["research", "g", "--budget", "0"], "argument --budget: must be 1 or more"),
    (["research", "g", "--budget-seconds", "0"], "argument --budget-seconds"),
    (["research", "g", "--q", "1.5"], "q is the false-discovery rate"),
    (["research", "g", "--q", "0"], "between 0 and 1, exclusive"),
    (["research", "g", "--q", "nan"], "between 0 and 1, exclusive"),
    (["research", "g", "--domains", ""], "expected at least one domain"),
    (["research", "g", "--domains", " , "], "expected at least one domain"),
])
def test_bad_argument_exits_2_before_any_build(capsys, no_copilot, argv, needle):
    t0 = time.monotonic()
    assert cli.main(argv) == 2
    err = capsys.readouterr().err
    assert needle in err, err
    assert "Traceback" not in err
    assert no_copilot.built == 0 and time.monotonic() - t0 < 2


@pytest.mark.parametrize("argv,needle", [
    (["ask", "   "], "error: the question is empty"),
    (["hypothesize", ""], "error: the goal is empty"),
    (["research", " "], "error: the goal is empty"),
])
def test_blank_question_or_goal_is_rejected_before_any_build(capsys, no_copilot, argv, needle):
    assert cli.main(argv) == 2
    assert needle in capsys.readouterr().err
    assert no_copilot.built == 0


def test_domains_take_a_comma_list_so_the_goal_can_follow():
    args = cli._parser().parse_args(["research", "--domains", "biology,chemistry", "find helical peptides"])
    assert args.domains == ["biology", "chemistry"] and args.goal == "find helical peptides"
    args = cli._parser().parse_args(["research", "g", "--domains", " chemistry , "])
    assert args.domains == ["chemistry"]
    assert cli._parser().parse_args(["research", "g"]).domains is None


def test_space_separated_domains_no_longer_parse_as_two_domains(capsys):
    assert cli.main(["research", "g", "--domains", "chemistry", "biology"]) == 2
    assert "unrecognized arguments: biology" in capsys.readouterr().err
    assert cli.main(["research", "-h"]) == 0
    assert "--domains chemistry,biology" in " ".join(capsys.readouterr().out.split())


def test_comma_domains_reach_the_facade(monkeypatch):
    seen = {}

    class Spy:
        def __init__(self, settings=None, *, auto_index=True):
            pass

        def effective_summary(self, **kw):
            return "spy"

        def research(self, goal, **kw):
            seen.update(kw, goal=goal)
            raise ValueError("stop here")

    monkeypatch.setattr(cli, "Copilot", Spy)
    assert cli.main(["research", "--domains", "biology,chemistry", "the goal", "--rounds", "1"]) == 2
    assert seen["domains"] == ["biology", "chemistry"] and seen["goal"] == "the goal"


def test_research_literature_checks_domains_before_indexing(monkeypatch, capsys):
    from aiscience.app import Copilot

    def no_index(self):
        raise AssertionError("indexed before the domain check")
    monkeypatch.setattr(Copilot, "index", no_index)
    assert cli.main(["research", "g", "--literature", "--domains", "chemsitry"]) == 2
    assert "unknown domain" in capsys.readouterr().err


# ---- The index-build banner and Ctrl-C ----------------------------------------------

def _spy(monkeypatch, events, *, ask=None, research=None, index=None):
    class Spy:
        def __init__(self, settings=None, *, auto_index=True):
            events.append(("init", auto_index))
            self.llm = SimpleNamespace(name="stub")

        def effective_summary(self, **kw):
            return "spy-config"

        def index(self):
            events.append(("index",))
            if index:
                index()
            return 0

        def ask(self, q, k=6):
            events.append(("ask",))
            return ask()

        def hypothesize(self, goal, n=5):
            events.append(("hypothesize",))
            return []

        def research(self, goal, **kw):
            return research()

    monkeypatch.setattr(cli, "Copilot", Spy)


@pytest.mark.parametrize("cmd", ["ask", "hypothesize"])
def test_ask_and_hypothesize_announce_the_index_build(monkeypatch, capsys, cmd):
    events = []

    def stop():
        raise ValueError("stop here")
    _spy(monkeypatch, events, ask=stop)
    rc = cli.main([cmd, "battery charging"])
    err = capsys.readouterr().err
    assert rc == (2 if cmd == "ask" else 0)
    assert events[0] == ("init", False) and events[1] == ("index",) and events[2] == (cmd,)
    i_cfg, i_idx, i_ready = (err.index("config: spy-config"), err.index("Indexing the corpus"),
                             err.index("ready in "))
    assert i_cfg < i_idx < i_ready


def test_ctrl_c_exits_130_without_a_traceback(monkeypatch, capsys):
    def interrupt():
        raise KeyboardInterrupt
    _spy(monkeypatch, [], index=interrupt)
    assert cli.main(["ask", "battery charging"]) == 130
    err = capsys.readouterr().err
    assert "interrupted" in err and "Traceback" not in err
    assert "ledger" not in err


def test_ctrl_c_in_research_names_the_ledger(monkeypatch, capsys, tmp_path):
    def interrupt():
        raise KeyboardInterrupt
    d = tmp_path / "d"
    d.mkdir()
    (d / "ledger.json").write_text(json.dumps({"entries": []}), encoding="utf-8")
    _spy(monkeypatch, [], research=interrupt)
    assert cli.main(["research", "g"]) == 130
    err = capsys.readouterr().err
    assert "interrupted" in err and str(d / "ledger.json") in err and "Traceback" not in err


def test_ctrl_c_reraises_under_aisci_debug(monkeypatch):
    def interrupt():
        raise KeyboardInterrupt
    _spy(monkeypatch, [], index=interrupt)
    monkeypatch.setenv("AISCI_DEBUG", "1")
    with pytest.raises(KeyboardInterrupt):
        cli.main(["ask", "battery charging"])
