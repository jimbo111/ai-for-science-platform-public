"""name_of finds a library molecule from its canonical SMILES (rdkit-gated)."""
import pytest

from aiscience.discovery.library import DEFAULT_MOLECULES, name_of


def test_exact_spelling_maps_to_name():
    assert name_of(DEFAULT_MOLECULES["caffeine"]) == "caffeine"


def test_canonical_spelling_maps_to_name():
    pytest.importorskip("rdkit")
    assert name_of("Cn1c(=O)c2c(ncn2C)n(C)c1=O") == "caffeine"


def test_unknown_smiles_is_returned_unchanged():
    assert name_of("CCCCCCCCCCCCCCCCCCCC") == "CCCCCCCCCCCCCCCCCCCC"
