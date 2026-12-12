"""The `boundary` command: pool construction, argument types, output and its caveats."""
import argparse

import pytest

from aiscience import cli


def _args(**kw):
    base = {"pool": None, "n": None, "h": None, "beta": None, "secret": None, "attack": "proxy",
            "budget": 240, "batch": 1, "threshold": 0.5, "surrogate": "beta", "q": 0.1,
            "dependence": "independent", "margin": False}
    base.update(kw)
    return argparse.Namespace(cmd="boundary", **base)


# ---- --n / --h accept a list, a range, or both ----
def test_int_spec_reads_lists_ranges_and_both():
    assert cli.int_spec("24,32,48") == [24, 32, 48]
    assert cli.int_spec("1-5") == [1, 2, 3, 4, 5]
    assert cli.int_spec("1-3,8") == [1, 2, 3, 8]
    assert cli.int_spec(" 7 ") == [7]
    assert cli.int_spec("0") == [0]                       # h = 0 is a valid LWE config
    assert cli.int_spec("3,1,3,2") == [1, 2, 3]           # sorted and de-duplicated
    assert cli.int_spec("5-5") == [5]


@pytest.mark.parametrize("text", ["", "   ", ",", "abc", "1-x", "-4", "5-1", "1-99999", "1,,-2"])
def test_int_spec_rejects_what_it_cannot_read(text):
    with pytest.raises(argparse.ArgumentTypeError):
        cli.int_spec(text)


def test_config_list_splits_on_semicolons_because_configs_hold_commas():
    assert cli.config_list("n=24,h=1;n=32,h=2") == ["n=24,h=1", "n=32,h=2"]
    assert cli.config_list(" n=24,h=1 ; ; n=32,h=2 ") == ["n=24,h=1", "n=32,h=2"]
    with pytest.raises(argparse.ArgumentTypeError):
        cli.config_list("  ;  ")


def test_threshold_has_its_own_message_not_the_fdr_one():
    assert cli.unit_interval("0.5") == 0.5
    for bad in ("1.5", "0", "1", "nan", "inf", "x"):
        with pytest.raises(argparse.ArgumentTypeError, match="crack probability"):
            cli.unit_interval(bad)


# ---- the pool ----
def test_pool_defaults_to_the_cryptography_domains_configs():
    from aiscience.platform.domains import _LWE_LIBRARY
    assert cli._boundary_pool(_args()) == list(_LWE_LIBRARY)


def test_explicit_pool_wins_and_is_deduplicated():
    pool = cli._boundary_pool(_args(pool=["n=24,h=1", "n=24,h=1", "n=32,h=2"],
                                    n=[48], h=[3], beta=5))
    assert pool == ["n=24,h=1", "n=32,h=2"]


def test_a_sweep_is_the_cross_product_and_drops_h_above_n():
    assert cli._boundary_pool(_args(n=[24, 32], h=[1, 2])) == [
        "n=24,h=1", "n=24,h=2", "n=32,h=1", "n=32,h=2"]
    # h > n is not a valid LWE configuration, so it never enters the pool
    assert cli._boundary_pool(_args(n=[2, 24], h=[1, 3])) == ["n=2,h=1", "n=24,h=1", "n=24,h=3"]
    assert cli._boundary_pool(_args(n=[8], h=[2], beta=5, secret="ternary")) == [
        "n=8,h=2,secret=ternary,beta=5"]


def test_a_half_specified_sweep_is_an_error_rather_than_a_guess():
    with pytest.raises(ValueError, match="needs both --n and --h"):
        cli._boundary_pool(_args(n=[24]))
    with pytest.raises(ValueError, match="needs both --n and --h"):
        cli._boundary_pool(_args(h=[1]))
    # --beta/--secret cannot silently rewrite the built-in pool
    with pytest.raises(ValueError, match="describe a sweep"):
        cli._boundary_pool(_args(beta=5))
    with pytest.raises(ValueError, match="describe a sweep"):
        cli._boundary_pool(_args(secret="ternary"))
    with pytest.raises(ValueError, match="h > n"):
        cli._boundary_pool(_args(n=[10, 12], h=[20, 22]))


# ---- help ----
def test_help_describes_both_attack_tiers(capsys):
    assert cli.main(["boundary", "-h"]) == 0
    out = " ".join(capsys.readouterr().out.split())
    assert "no attack runs" in out                        # the proxy tier is labelled as such
    assert "toy parameters only" in out                   # and so is the real one
    assert "--margin" in out and "secret weight" in out
    assert "boundary" in cli._COMMANDS


def test_boundary_is_listed_in_the_top_level_help(capsys):
    assert cli.main(["-h"]) == 0
    assert "boundary" in capsys.readouterr().out


# ---- a real run, end to end ----
def test_run_maps_a_boundary_and_prints_the_caveat(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("AISCI_DATA_DIR", str(tmp_path))
    rc = cli.main(["boundary", "--pool", "n=16,h=1;n=16,h=2;n=24,h=6", "--budget", "40",
                   "--batch", "2", "--attack", "baseline"])
    assert rc == 0
    out = capsys.readouterr()
    text = out.out
    assert "boundary map @ threshold=0.50" in text
    assert "frontier" in text or "config" in text
    # the honesty line is not optional
    assert "not a hardness estimate" in text
    assert "unsupported at this budget, not safe" in text
    # the run context names the tier that ran, on stdout's first line
    assert "oracle=lwe (brute-force sparse-secret search)" in text
    assert "Benjamini-Hochberg over the config pool" in text
    # and the audit log recorded it
    log = (tmp_path / "runlog.jsonl").read_text(encoding="utf-8")
    assert '"boundary"' in log


def test_margin_is_printed_only_when_asked(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("AISCI_DATA_DIR", str(tmp_path))
    assert cli.main(["boundary", "--pool", "n=16,h=1;n=16,h=2", "--budget", "24"]) == 0
    assert "attack-reach margin" not in capsys.readouterr().out
    assert cli.main(["boundary", "--pool", "n=16,h=1;n=16,h=2", "--budget", "24",
                     "--margin"]) == 0
    text = capsys.readouterr().out
    assert "attack-reach margin" in text
    assert "ML-KEM-768" in text
    assert "not a security margin" in text
    assert "placeholder crack formula (no attack ran)" in text    # the proxy tier is named


def test_invalid_configs_are_reported_not_silently_dropped(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("AISCI_DATA_DIR", str(tmp_path))
    assert cli.main(["boundary", "--pool", "n=16,h=1;bogus;h=3", "--budget", "16"]) == 0
    err = capsys.readouterr().err
    assert "2 of 3 configs were not valid LWE configurations" in err


def test_a_bad_attack_tier_is_refused_by_the_facade():
    from aiscience.app import Copilot
    from aiscience.config import Settings
    cop = Copilot(Settings(), auto_index=False)
    with pytest.raises(ValueError, match="attack must be 'proxy' or 'baseline'"):
        cop.boundary(["n=16,h=1"], attack="salsa")


def test_duplicate_spellings_are_reported_as_merged_not_as_invalid(tmp_path, capsys, monkeypatch):
    """A collapsed duplicate is not a typo, and saying so sends the reader hunting for one."""
    monkeypatch.setenv("AISCI_DATA_DIR", str(tmp_path))
    assert cli.main(["boundary", "--pool", "n=32,h=1;h=1,n=32;n=32,h=1,q=3329",
                     "--budget", "12"]) == 0
    err = capsys.readouterr().err
    assert "2 of 3 configs were duplicate spellings" in err
    assert "were not valid LWE configurations" not in err


def test_an_explicitly_empty_pool_is_refused_not_silently_replaced():
    """pool=None means the built-in library; pool=[] is a caller error."""
    from aiscience.app import Copilot
    from aiscience.config import Settings
    cop = Copilot(Settings(), auto_index=False)
    with pytest.raises(ValueError, match="pool is empty"):
        cop.boundary([], budget=8)


def test_a_baseline_run_keeps_the_configured_oracles_cheap_tier():
    """--attack baseline swaps in the real attack; it must NOT drop an injected difficulty_fn.

    The cheap tier drives the surrogate and the conformal calibration, so dropping an injected
    estimator here would silently calibrate the placeholder in the one mode that runs an attack.
    """
    from aiscience.app import Copilot
    from aiscience.config import Settings
    from aiscience.discovery.lwe import LWEAttackSimulator
    calls = []

    def difficulty(cfg):
        calls.append(cfg)
        return 0.5

    cop = Copilot(Settings(), auto_index=False)
    cop.simulator = LWEAttackSimulator(difficulty_fn=difficulty)
    cop.boundary(["n=16,h=1,beta=5", "n=16,h=6,beta=5"], budget=12, attack="baseline")
    assert calls, "the injected difficulty_fn was discarded when a backend was requested"


def test_federated_falls_back_when_the_oracle_removes_the_chemistry_slot(monkeypatch, tmp_path):
    """AISCI_SIM=lwe registers no chemistry domain, so a hard-coded default would break the
    no-argument call on a registry that is otherwise fine."""
    from aiscience.app import Copilot
    from aiscience.config import Settings
    monkeypatch.setenv("AISCI_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("AISCI_SIM", "lwe")
    cop = Copilot(Settings(), auto_index=False)
    result = cop.federated(None, n_sites=2, rounds=1)     # must not raise "unknown domain"
    assert result.site_results
