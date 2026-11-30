"""Ledger and knowledge-graph payloads (routes/_payload_claims.py, routes/knowledge.py): the
oracle that scored each claim, the claim detail fields and the graph summary,
readable candidate names in chemistry claims and the /ledger FDR description.

The payload functions are plain (no fastapi); the route cases use the `real_api` fixture."""
from __future__ import annotations

import json

import pytest

from aiscience.discovery.library import DEFAULT_MOLECULES
from aiscience.platform.domains import build_domains
from aiscience.platform.knowledge_graph import InMemoryKG
from aiscience.reasoning.ledger import HypothesisLedger
from aiscience.routes._payload_claims import (_entry_claim, _entry_dict, _promoted_row,
                                              kg_payload, ledger_payload)

NAPROXEN, PARACETAMOL = DEFAULT_MOLECULES["naproxen"], DEFAULT_MOLECULES["paracetamol"]
UNNAMED = "CCCCCCCCCC"                       # a valid SMILES that is not in the library


def _claim(arms, controls, domain="chemistry", objective="quality", **kw):
    return {"arms": list(arms), "controls": list(controls), "objective": objective,
            "domain": domain, **kw}


def _ledger(tmp_path, *, oracle="stub", fdr=None):
    """A saved ledger: one tested chemistry claim (oracle name `oracle`, '' = an old file), one
    untested free-text statement and one tested optimization claim."""
    led = HypothesisLedger()
    chem = led.add("naproxen beats paracetamol", claim=_claim([NAPROXEN], [PARACETAMOL]),
                   op="domain", round=1)
    led.record_test(chem.id, p=0.01, effect=0.2, n=8, design_hash="abc123", arm_mean=0.7,
                    oracle=oracle)
    led.entries[chem.id].supporting = ["arxiv:2001.00001"]
    led.entries[chem.id].notes = ["pre-registered"]
    led.add("free-text literature idea", op="generate")
    opt = led.add("x beats y on ackley",
                  claim=_claim(["0.1,0.2,0.3,0.4"], ["0.9,0.9,0.9,0.9"], domain="optimization",
                               objective="ackley"), op="domain")
    led.record_test(opt.id, p=0.4, effect=0.01, n=8, design_hash="def", oracle=oracle and "benchmark")
    if fdr is not None:
        led.meta["fdr"] = fdr
    path = tmp_path / "ledger.json"
    led.save(path)
    return path, chem.id, opt.id


def _by_statement(body):
    return {e["statement"]: e for e in body["entries"]}


# ---------------- The oracle per claim ----------------
def test_entry_names_the_stored_oracle(tmp_path):
    path, _, _ = _ledger(tmp_path)
    rows = _by_statement(ledger_payload(path))
    assert rows["naproxen beats paracetamol"]["oracle"] == {
        "name": "stub", "kind": "placeholder", "assumed": False,
        "label": rows["naproxen beats paracetamol"]["oracle"]["label"]}
    assert "placeholder" in rows["naproxen beats paracetamol"]["oracle"]["label"]
    assert rows["x beats y on ackley"]["oracle"]["kind"] == "benchmark"
    assert rows["free-text literature idea"]["oracle"] is None          # nothing tested it


def test_an_old_entry_without_an_oracle_reads_the_current_registry_as_assumed(tmp_path):
    path, _, _ = _ledger(tmp_path, oracle="")
    raw = json.loads(path.read_text())
    for d in raw["entries"]:
        d.pop("oracle", None)                     # a file written before the field existed
    path.write_text(json.dumps(raw))
    rows = _by_statement(ledger_payload(path, registry=build_domains()))
    chem = rows["naproxen beats paracetamol"]["oracle"]
    assert chem["name"] == "stub" and chem["kind"] == "placeholder" and chem["assumed"] is True
    assert rows["x beats y on ackley"]["oracle"]["kind"] == "benchmark"
    # without a registry the oracle of an old tested entry is unknown, still marked assumed
    rows = _by_statement(ledger_payload(path))
    assert rows["naproxen beats paracetamol"]["oracle"]["kind"] == "unknown"
    assert rows["naproxen beats paracetamol"]["oracle"]["assumed"] is True


def test_a_registry_that_cannot_be_built_only_leaves_old_oracles_unknown(tmp_path):
    path, _, _ = _ledger(tmp_path, oracle="")

    def broken():
        raise ValueError("AISCI_SIM=lwe is a lattice oracle")
    rows = _by_statement(ledger_payload(path, registry=broken))
    assert rows["naproxen beats paracetamol"]["oracle"]["kind"] == "unknown"


def test_the_registry_is_built_only_when_an_entry_needs_it(tmp_path):
    path, _, _ = _ledger(tmp_path)
    calls = []

    def reg():
        calls.append(1)
        return build_domains()
    ledger_payload(path, registry=reg)
    assert calls == []                       # every tested entry stored its oracle


def test_a_promoted_row_carries_the_oracle(tmp_path):
    path, chem_id, _ = _ledger(tmp_path)
    led = HypothesisLedger.load(path)
    row = _promoted_row(led.entries[chem_id])
    assert row["oracle"]["name"] == "stub" and row["oracle"]["kind"] == "placeholder"


def test_an_unrecognised_stored_oracle_name_is_unknown_not_guessed(tmp_path):
    path, _, _ = _ledger(tmp_path, oracle="my-lab-assay")
    rows = _by_statement(ledger_payload(path, registry=build_domains()))
    assert rows["naproxen beats paracetamol"]["oracle"] == {
        "name": "my-lab-assay", "kind": "unknown", "assumed": False,
        "label": rows["naproxen beats paracetamol"]["oracle"]["label"]}


def _hand_edit(path, **fields):
    """Set `fields` on every entry of the saved ledger file, as a person editing it would."""
    raw = json.loads(path.read_text())
    for d in raw["entries"]:
        d.update(fields)
    path.write_text(json.dumps(raw))


class _CustomSim:
    name, kind = "my-lab-assay", "physics"


class _CustomDomain:
    simulator = _CustomSim()


def test_a_stored_custom_oracle_does_not_depend_on_other_entries(tmp_path):
    """A stored name known only to the registry gets the same oracle dict whether or not some
    other tested entry lacks a stored oracle."""
    registry = {"chemistry": _CustomDomain()}

    def entry_oracle(with_old_entry):
        led = HypothesisLedger()
        e = led.add("naproxen beats paracetamol", claim=_claim([NAPROXEN], [PARACETAMOL]))
        led.record_test(e.id, p=0.01, effect=0.2, n=8, design_hash="a", oracle="my-lab-assay")
        if with_old_entry:
            old = led.add("an older tested claim", claim=_claim([UNNAMED], [PARACETAMOL]))
            led.record_test(old.id, p=0.3, effect=0.0, n=8, design_hash="b", oracle="")
        path = tmp_path / f"ledger-{with_old_entry}.json"
        led.save(path)
        return _by_statement(ledger_payload(path, registry=lambda: registry))[
            "naproxen beats paracetamol"]["oracle"]

    alone, beside_old = entry_oracle(False), entry_oracle(True)
    assert alone == beside_old
    assert alone["name"] == "my-lab-assay" and alone["kind"] == "physics"
    assert alone["assumed"] is False


def test_a_built_in_stored_oracle_ignores_a_registry_simulator_of_the_same_name(tmp_path):
    class Fake:
        name, kind = "stub", "physics"

    class D:
        simulator = Fake()
    path, chem_id, _ = _ledger(tmp_path, oracle="")      # the ackley entry stays without one,
    raw = json.loads(path.read_text())                   # so the registry is built
    for d in raw["entries"]:
        if d["id"] == chem_id:
            d["oracle"] = "stub"
    path.write_text(json.dumps(raw))
    rows = _by_statement(ledger_payload(path, registry={"chemistry": D()}))
    assert rows["naproxen beats paracetamol"]["oracle"]["kind"] == "placeholder"


# ---------------- Claim detail fields ----------------
def test_entry_carries_the_detail_fields(tmp_path):
    path, chem_id, _ = _ledger(tmp_path)
    led = HypothesisLedger.load(path)
    e = led.entries[chem_id]
    row = _entry_dict(e)
    assert row["n"] == 8 and row["design_hash"] == "abc123" and row["parent"] is None
    assert row["notes"] == ["pre-registered"] and row["supporting"] == ["arxiv:2001.00001"]
    assert row["created"] == e.created and row["bh_significant"] is None
    json.dumps(row)                                          # JSON-serialisable as served


@pytest.mark.parametrize("field", ["notes", "supporting"])
@pytest.mark.parametrize("value, shown", [("hello", ["hello"]), (5, ["5"]), (None, []),
                                          (["a", "b"], ["a", "b"])])
def test_hand_edited_list_fields_are_shown_not_split_or_raised(tmp_path, field, value, shown):
    path, _, _ = _ledger(tmp_path)
    _hand_edit(path, **{field: value})
    body = ledger_payload(path)                       # a numeric value does not raise
    assert all(e[field] == shown for e in body["entries"])
    json.dumps(body)


# ---------------- Candidate names ----------------
def test_chemistry_claim_names_its_library_molecules():
    class E:
        claim = _claim([NAPROXEN, UNNAMED], [PARACETAMOL])
    c = _entry_claim(E())
    assert c["arm_labels"] == ["naproxen", None] and c["control_labels"] == ["paracetamol"]
    assert c["arms"] == [NAPROXEN, UNNAMED]                  # the SMILES stay as they were


def test_non_chemistry_claim_has_no_labels():
    class E:
        claim = _claim(["0.1,0.2"], ["0.3,0.4"], domain="optimization", objective="ackley")
    c = _entry_claim(E())
    assert c["arm_labels"] is None and c["control_labels"] is None


# ---------------- The FDR family on /ledger ----------------
def test_ledger_payload_describes_the_fdr_family(tmp_path):
    path, _, _ = _ledger(tmp_path, fdr={"q": 0.1, "holdout_alpha": 0.05})
    fdr = ledger_payload(path)["fdr"]
    assert fdr == {"method": "Benjamini-Hochberg", "q": 0.1, "family_size": 2, "holdout_alpha": 0.05}
    path, _, _ = _ledger(tmp_path)
    fdr = ledger_payload(path)["fdr"]
    assert fdr["q"] is None and fdr["holdout_alpha"] is None and fdr["family_size"] == 2


def test_a_missing_ledger_reports_an_empty_fdr_family(tmp_path):
    body = ledger_payload(tmp_path / "missing.json")
    assert body["entries"] == [] and body["fdr"]["family_size"] == 0


# ---------------- /kg ----------------
def _kg():
    g = InMemoryKG()
    g.add_claim(statement="CC beats the pool", domain="chemistry", objective="quality",
                arms=["CC"], effect=0.1, p=0.01, status="promoted", arm_mean=0.9)
    g.add_claim(statement="other beats the pool", domain="nowhere", objective="quality",
                arms=["X"], effect=0.1, p=0.01, status="promoted", arm_mean=0.4)
    return g


def test_kg_stats_name_campaign_findings_and_count_scored_objectives():
    body = kg_payload(_kg(), registry=build_domains())
    stats = body["stats"]
    assert "findings" not in stats and stats["campaign_findings"] == 0
    assert stats["scored_objectives"] == len(body["findings"]) == 2


def test_kg_cards_name_the_registry_oracle_as_assumed():
    body = kg_payload(_kg(), registry=build_domains())
    cards = {c["domain"]: c for c in body["findings"]}
    assert cards["chemistry"]["oracle"]["kind"] == "placeholder"
    assert cards["chemistry"]["oracle"]["assumed"] is True
    assert cards["nowhere"]["oracle"]["kind"] == "unknown"      # domain not registered now
    assert cards["chemistry"]["best"] == [["CC", 0.9]]


# ---------------- routes ----------------
def _run(real_api):
    import time
    r = real_api.post("/research", json={"goal": "improve catalyst yield", "rounds": 1,
                                         "domains": ["chemistry"],
                                         "budget_evaluations": 300})
    assert r.status_code in (200, 202), r.text
    jid = r.json()["job_id"]
    deadline = time.time() + 120
    while time.time() < deadline:
        j = real_api.get(f"/jobs/{jid}").json()
        if j["status"] in ("done", "error", "cancelled"):
            break
        time.sleep(0.05)
    assert j["status"] == "done", j
    return j["result"]


def test_routes_serve_oracle_detail_labels_and_fdr(real_api):
    pytest.importorskip("fastapi")
    res = _run(real_api)
    assert res["promoted"], res
    for row in res["promoted"]:
        assert row["oracle"]["kind"] == "placeholder" and row["oracle"]["assumed"] is False
        assert len(row["claim"]["arm_labels"]) == len(row["claim"]["arms"])
        # the default pool is the molecule library, so every candidate has a name
        assert all(row["claim"]["arm_labels"]) and all(row["claim"]["control_labels"])
    body = real_api.get("/ledger").json()
    tested = [e for e in body["entries"] if e["p"] is not None]
    assert tested and all(e["oracle"]["name"] == "stub" for e in tested)
    assert {"n", "design_hash", "parent", "notes", "supporting", "created",
            "bh_significant"} <= set(body["entries"][0])
    assert body["fdr"]["family_size"] == len(tested)
    assert body["fdr"]["q"] is not None                   # the research program bound it
    kg = real_api.get("/kg").json()
    assert "findings" not in kg["stats"]
    assert kg["findings"] and kg["stats"]["scored_objectives"] == len(kg["findings"])
    assert all(c["oracle"]["assumed"] is True for c in kg["findings"])
