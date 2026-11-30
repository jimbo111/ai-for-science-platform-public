"""The suite is hermetic: the caller's AISCI_*/AI4SCI_* variables never reach a
test, and the default data dir is the test's own tmp_path (conftest._hermetic_env)."""
import os
from pathlib import Path

from aiscience.config import Settings


def test_caller_environment_is_scrubbed():
    leaked = [k for k in os.environ
              if k.startswith(("AISCI_", "AI4SCI_")) and k != "AISCI_DATA_DIR"]
    assert leaked == []


def test_default_data_dir_is_under_tmp_path(tmp_path):
    d = Settings().data_dir
    assert d != Path(".aiscience")
    assert Path(d).resolve().is_relative_to(tmp_path.resolve())


def test_default_settings_use_the_shipped_defaults():
    # With the shell scrubbed, a default Settings() is the keyless/offline stack.
    s = Settings()
    assert s.sim == "stub" and s.verify == "stub"
