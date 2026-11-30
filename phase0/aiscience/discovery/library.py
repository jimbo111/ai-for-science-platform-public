"""A small built-in candidate library so `discover` runs out of the box.

Real (valid) SMILES for well-known molecules — with the RDKit oracle these have
genuine QED/logP values (drug-like ones score high, tiny solvents low); with the
stub oracle they're just opaque candidate strings. Swap in your own pool via the
`candidates=` argument to DiscoveryLoop.run / Copilot.discover.
"""
from __future__ import annotations

DEFAULT_MOLECULES: dict[str, str] = {
    "aspirin":         "CC(=O)Oc1ccccc1C(=O)O",
    "caffeine":        "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "ibuprofen":       "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
    "paracetamol":     "CC(=O)Nc1ccc(O)cc1",
    "naproxen":        "COc1ccc2cc(C(C)C(=O)O)ccc2c1",
    "salicylic_acid":  "O=C(O)c1ccccc1O",
    "diphenhydramine": "CN(C)CCOC(c1ccccc1)c1ccccc1",
    "warfarin":        "CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O",
    "nicotine":        "CN1CCCC1c1cccnc1",
    "metformin":       "CN(C)C(=N)NC(=N)N",
    "phenol":          "Oc1ccccc1",
    "toluene":         "Cc1ccccc1",
    "benzene":         "c1ccccc1",
    "ethanol":         "CCO",
    "acetic_acid":     "CC(=O)O",
    "glucose":         "OCC1OC(O)C(O)C(O)C1O",
}


def default_library() -> list[str]:
    return list(DEFAULT_MOLECULES.values())


def name_of(smiles: str) -> str:
    """Reverse-lookup a friendly name for a library SMILES (else the SMILES)."""
    for n, s in DEFAULT_MOLECULES.items():
        if s == smiles:
            return n
    # Oracles that canonicalise (rdkit, shape, vina) report the canonical
    # spelling, so match on canonical form too when RDKit is available.
    try:
        from .simulator import canonical_smiles
        c = canonical_smiles(smiles)
        for n, s in DEFAULT_MOLECULES.items():
            if canonical_smiles(s) == c:
                return n
    except ImportError:
        pass
    return smiles
