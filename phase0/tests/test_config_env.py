"""Explicit .env loading: config.load_env_file() and the .env.example format."""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from aiscience import config
from aiscience.config import Settings, _parse_env_file, load_env_file

PHASE0 = Path(__file__).resolve().parents[1]


@pytest.fixture
def clean_env(monkeypatch, tmp_path):
    """Run in an empty working directory with os.environ and config.ENV_FILE restored afterwards
    (load_env_file writes os.environ directly, outside monkeypatch's bookkeeping)."""
    saved = dict(os.environ)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config, "ENV_FILE", None)
    for var in ("AISCI_ENV_FILE", "AISCI_SIM", "AISCI_SURROGATE", "AISCI_MAX_CONCURRENT"):
        os.environ.pop(var, None)
    yield tmp_path
    os.environ.clear()
    os.environ.update(saved)


def test_dotenv_in_the_working_directory_is_loaded_and_inline_comment_cut(clean_env):
    (clean_env / ".env").write_text("# a comment\n\nAISCI_SIM=rdkit # note\n"
                                    "export AISCI_SURROGATE='gp'\n", encoding="utf-8")
    got = load_env_file()
    assert got == (clean_env / ".env").resolve() and config.ENV_FILE == got
    assert os.environ["AISCI_SIM"] == "rdkit" and os.environ["AISCI_SURROGATE"] == "gp"
    assert Settings().sim == "rdkit"


def test_real_environment_wins_over_the_file(clean_env):
    os.environ["AISCI_SIM"] = "stub"
    (clean_env / ".env").write_text("AISCI_SIM=rdkit\nAISCI_MAX_CONCURRENT=3\n", encoding="utf-8")
    load_env_file()
    assert os.environ["AISCI_SIM"] == "stub" and os.environ["AISCI_MAX_CONCURRENT"] == "3"


def test_no_dotenv_returns_none_and_changes_nothing(clean_env):
    before = dict(os.environ)
    assert load_env_file() is None and config.ENV_FILE is None
    assert dict(os.environ) == before


def test_aisci_env_file_names_the_file_and_a_missing_one_raises(clean_env):
    other = clean_env / "conf" / "site.env"
    other.parent.mkdir()
    other.write_text("AISCI_SIM=shape\n", encoding="utf-8")
    (clean_env / ".env").write_text("AISCI_SIM=rdkit\n", encoding="utf-8")
    os.environ["AISCI_ENV_FILE"] = str(other)
    assert load_env_file() == other.resolve() and os.environ["AISCI_SIM"] == "shape"
    os.environ["AISCI_ENV_FILE"] = str(clean_env / "missing.env")
    with pytest.raises(ValueError, match="AISCI_ENV_FILE"):
        load_env_file()
    with pytest.raises(ValueError, match="no such file"):
        load_env_file(clean_env / "also-missing.env")


def test_malformed_line_raises_with_its_line_number_and_applies_nothing(clean_env):
    (clean_env / ".env").write_text("AISCI_SIM=rdkit\n# ok\nAISCI_LLM_API_KEY sk-secret\n",
                                    encoding="utf-8")
    with pytest.raises(ValueError, match="line 3") as ei:
        load_env_file()
    assert "sk-secret" not in str(ei.value)               # the line may hold a key: not echoed
    assert "AISCI_SIM" not in os.environ and config.ENV_FILE is None


@pytest.mark.parametrize("line, value", [
    ('K="a # b"', "a # b"),
    ("K='x' # trailing", "x"),
    ("K=http://h/v1#frag", "http://h/v1#frag"),          # '#' without whitespace before it stays
    ("K=", ""),
    ("K = spaced  ", "spaced"),
    ("export K=v", "v"),
])
def test_parser_values(tmp_path, line, value):
    p = tmp_path / "e.env"
    p.write_text(line + "\n", encoding="utf-8")
    assert _parse_env_file(p) == {"K": value}


@pytest.mark.parametrize("line", ['K="unclosed', "K='x' junk", "=v", "1K=v", "K V"])
def test_parser_rejects(tmp_path, line):
    p = tmp_path / "e.env"
    p.write_text("A=1\n" + line + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 2"):
        _parse_env_file(p)


def test_utf8_bom_is_dropped(clean_env):
    (clean_env / ".env").write_bytes(b"\xef\xbb\xbfAISCI_SIM=rdkit\n")
    load_env_file()
    assert os.environ["AISCI_SIM"] == "rdkit"


def test_non_utf8_file_raises_naming_the_file_without_its_content(clean_env):
    p = clean_env / "bad.env"
    p.write_bytes(b"K=\xff\n")
    with pytest.raises(ValueError) as ei:
        load_env_file(p)
    msg = str(ei.value)
    assert "bad.env" in msg and "UTF-8" in msg
    assert "K=" not in msg and "\xff" not in msg and "\ufffd" not in msg
    assert "K" not in os.environ and config.ENV_FILE is None


def test_a_later_call_without_a_file_clears_env_file(clean_env):
    p = clean_env / "site.env"
    p.write_text("AISCI_SIM=rdkit\n", encoding="utf-8")
    assert load_env_file(p) == p.resolve() and config.ENV_FILE == p.resolve()
    empty = clean_env / "empty"
    empty.mkdir()
    os.chdir(empty)                       # clean_env's monkeypatch.chdir restores the directory
    assert load_env_file() is None and config.ENV_FILE is None
    assert "env-file=" not in Settings().summary()


def test_summary_names_the_env_file(clean_env):
    assert "env-file=" not in Settings().summary()
    (clean_env / ".env").write_text("AISCI_SIM=rdkit\n", encoding="utf-8")
    load_env_file()
    s = Settings()
    assert s.summary().endswith(f" | env-file={(clean_env / '.env').resolve()}")
    assert s.summary(show_urls=False).endswith(" | env-file=.env")
    assert str(clean_env) not in s.summary(show_urls=False)


def test_importing_config_or_building_settings_does_not_read_dotenv(tmp_path):
    (tmp_path / ".env").write_text("AISCI_SIM=rdkit\n", encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if not k.startswith("AISCI_")}
    env["PYTHONPATH"] = str(PHASE0)
    code = ("import os; from aiscience import config; s = config.Settings(); "
            "print(os.environ.get('AISCI_SIM'), s.sim, config.ENV_FILE)")
    out = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env,
                         capture_output=True, text=True, check=True).stdout.split()
    assert out == ["None", "stub", "None"]


def _example_assignments():
    """Every `# AISCI_X=value` line of .env.example with its leading '# ' removed: what a user gets
    by uncommenting it."""
    lines = (PHASE0 / ".env.example").read_text(encoding="utf-8").splitlines()
    return [m.group(1) for ln in lines if (m := re.match(r"#\s?((?:export\s+)?AISCI_[A-Z_]+=.*)$", ln))]


def test_env_example_has_no_inline_comment_after_a_value():
    lines = (PHASE0 / ".env.example").read_text(encoding="utf-8").splitlines()
    assert not [ln for ln in lines if re.match(r"^[A-Z_]+=.*\s#", ln)]
    assigned = _example_assignments()
    assert len(assigned) > 40
    bad = [a for a in assigned if re.search(r"\s#", a) or re.search(r"\sAISCI_", a)]
    assert not bad, f"uncommenting these lines would load a comment or a second variable: {bad}"


def test_uncommented_env_example_parses_to_plain_values(tmp_path):
    p = tmp_path / "all.env"
    p.write_text("\n".join(_example_assignments()) + "\n", encoding="utf-8")
    values = _parse_env_file(p)
    assert values["AISCI_LLM"] in config.PROVIDERS and values["AISCI_EMBED"] in config._SELECTORS["embed"]
    for key, val in values.items():
        assert "#" not in val and not re.search(r"\s", val), (key, val)
