"""Run and domain payloads: what a research run covered in each selected domain, the FDR
description of the job result, and the objective direction, oracle kind and oracle label on
/domains."""
from __future__ import annotations

import dataclasses
import time

from aiscience.platform.program import ProgramResult
from aiscience.reasoning.ledger import LedgerEntry
from aiscience.routes._payload_runs import _program_result_dict
from aiscience.surface import coverage_text, literature_counts, run_coverage


class _Sim:
    def __init__(self, kind=None, name="sim"):
        self.name = name
        if kind is not None:
            self.kind = kind


class _Dom:
    def __init__(self, name, objectives, kind=None):
        self.name, self.objectives, self.simulator = name, list(objectives), _Sim(kind)


def _e(i, domain=None, objective="quality", status="designed", p=None, op="domain"):
    claim = None if domain is None else {"kind": "superiority", "domain": domain, "objective": objective,
                                         "arms": ["A"], "controls": ["B"]}
    return LedgerEntry(id=f"h{i}", statement=f"s{i}", claim=claim, status=status, p=p, op=op)


DOMS = {"chemistry": _Dom("chemistry", ["quality"], "placeholder"),
        "biology": _Dom("biology", ["hydrophobicity", "charge", "helix"], "heuristic")}


# ---- surface.run_coverage / literature_counts / coverage_text ----

def test_run_coverage_counts_per_selected_domain():
    added = [_e(1, "chemistry", status="promoted", p=0.01), _e(2, "chemistry", status="unsupported", p=0.4),
             _e(3, "biology", "hydrophobicity"), _e(4, "biology", "hydrophobicity")]
    rows = run_coverage(added, DOMS)
    assert rows == [
        {"domain": "chemistry", "objective": "quality", "oracle_kind": "placeholder",
         "tested": 2, "promoted": 1, "waiting": 0},
        {"domain": "biology", "objective": "hydrophobicity", "oracle_kind": "heuristic",
         "tested": 0, "promoted": 0, "waiting": 2}]


def test_run_coverage_counts_earlier_entries_tested_or_promoted_this_run():
    # an entry an earlier run designed, tested now; another replicated (promoted) now
    earlier_tested = _e(9, "chemistry", status="unsupported", p=0.3)
    earlier_promoted = _e(8, "chemistry", status="promoted", p=0.01)
    added = [_e(1, "chemistry", status="supported", p=0.02)]
    rows = run_coverage(added, DOMS, tested=[added[0], earlier_tested], promoted=[earlier_promoted])
    chem = rows[0]
    assert (chem["tested"], chem["promoted"], chem["waiting"]) == (2, 1, 0)
    assert sum(r["tested"] for r in rows) == 2


def test_run_coverage_zero_row_for_an_idle_domain_and_objective_order():
    added = [_e(1, "biology", "helix", status="unsupported", p=0.5),
             _e(2, "biology", "charge", status="unsupported", p=0.5)]
    rows = run_coverage(added, DOMS)
    assert [(r["domain"], r["objective"]) for r in rows] == [
        ("chemistry", "quality"), ("biology", "charge"), ("biology", "helix")]
    assert rows[0]["tested"] == rows[0]["waiting"] == 0


def test_run_coverage_names_only_unknown_domain_and_free_text():
    added = [_e(1, "optimization", "ackley", status="unsupported", p=0.2), _e(2, None, status="untestable"),
             _e(3, "chemistry", status="unsupported", p=0.9)]
    rows = run_coverage(added, ["chemistry"])
    assert rows == [
        {"domain": "chemistry", "objective": "quality", "oracle_kind": "unknown", "tested": 1,
         "promoted": 0, "waiting": 0},
        {"domain": "optimization", "objective": "ackley", "oracle_kind": "unknown", "tested": 1,
         "promoted": 0, "waiting": 0}]
    # a selected domain with no entries and no known objectives still gets a row
    assert run_coverage([], ["biology"])[0]["objective"] == ""


def test_run_coverage_and_literature_counts_accept_a_generator():
    # a one-shot iterable must be read once: the waiting count is taken after the tested pass
    rows = run_coverage((_e(i, "chemistry") for i in range(3)), {"chemistry": DOMS["chemistry"]})
    assert [(r["domain"], r["objective"], r["tested"], r["waiting"]) for r in rows] == [
        ("chemistry", "quality", 0, 3)]
    gen = (_e(i, None, status="untestable", op="generate") for i in range(2))
    assert literature_counts(gen) == {"proposed": 2, "untestable": 2}


def test_literature_counts_and_coverage_text():
    added = [_e(1, None, status="untestable", op="generate"), _e(2, None, status="duplicate", op="generate"),
             _e(3, "chemistry", status="designed", op="generate"), _e(4, "chemistry", op="domain")]
    assert literature_counts(added) == {"proposed": 3, "untestable": 1}
    assert literature_counts([]) == {"proposed": 0, "untestable": 0}
    assert coverage_text({"domain": "chemistry", "objective": "quality", "tested": 8, "promoted": 6,
                          "waiting": 0}) == "chemistry / quality: 8 tested, 6 promoted"
    assert coverage_text({"domain": "biology", "objective": "hydrophobicity", "tested": 0, "promoted": 0,
                          "waiting": 8}) == "biology / hydrophobicity: 0 tested, 8 designed, not tested yet (a later run tests them)"


# ---- the job result ----

def _result(**extra):
    res = ProgramResult(goal="g", rounds_run=1, summary={"tested": 3, "total": 4}, tested_new=2)
    for k, v in extra.items():
        setattr(res, k, v)        # also works before ProgramResult declares these fields
    return res


def test_job_result_carries_coverage_literature_and_fdr():
    a = _e(1, "chemistry", status="promoted", p=0.01)
    b = _e(2, "biology", "helix", status="unsupported", p=0.5)
    lit = _e(3, None, status="untestable", op="generate")
    fdr = {"method": "Benjamini-Hochberg", "q": 0.1, "family_size": 3, "holdout_alpha": 0.05}
    out = _program_result_dict(_result(entries_new=[a, b, lit], tested_entries_new=[a, b], promoted_new=[a],
                                       domains=DOMS, fdr=fdr))
    assert [(r["domain"], r["objective"], r["tested"], r["promoted"]) for r in out["coverage"]] == [
        ("chemistry", "quality", 1, 1), ("biology", "helix", 1, 0)]
    assert out["literature"] == {"proposed": 1, "untestable": 1}
    assert out["fdr"] == fdr and out["fdr"] is not fdr
    assert "adjusted_p" not in str(out)        # no BH-adjusted p is returned


def test_job_result_without_run_detail_reports_null():
    # a result that does not carry the selection or this run's entries (an older ProgramResult
    # or a test double) gets null, never an empty coverage that reads as "nothing tested"
    res = ProgramResult(goal="g", rounds_run=1, summary={})
    for name in ("domains", "entries_new", "tested_entries_new", "fdr"):
        if hasattr(res, name):
            setattr(res, name, {} if name in ("domains", "fdr") else [])
    out = _program_result_dict(res)
    assert out["coverage"] is None and out["literature"] is None and out["fdr"] is None


# ---- through the API ----

def test_domains_name_the_oracle_and_the_objective_direction(real_api):
    body = {d["name"]: d for d in real_api.get("/domains").json()}
    chem = body["chemistry"]
    assert chem["oracle_kind"] == "placeholder" and chem["oracle_label"].startswith("placeholder oracle")
    assert body["optimization"]["oracle_kind"] == "benchmark"
    assert body["biology"]["oracle_kind"] == "heuristic"
    ack = body["optimization"]["objective_info"]["ackley"]
    assert ack["higher_is_better"] is True and "1/(1+f)" in ack["label"] and ack["scale"] == "0-1"
    for d in body.values():
        assert set(d["objective_info"]) == set(d["objectives"])


def _wait(client, jid, timeout=120):
    deadline = time.time() + timeout
    while time.time() < deadline:
        body = client.get(f"/jobs/{jid}").json()
        if body["status"] not in ("queued", "running", "cancelling"):
            return body
        time.sleep(0.05)
    raise AssertionError(f"job {jid} did not finish")


def test_job_over_all_domains_reports_coverage_and_fdr(real_api):
    fields = {f.name for f in dataclasses.fields(ProgramResult)}
    assert {"domains", "entries_new", "tested_entries_new", "fdr"} <= fields
    jid = real_api.post("/research", json={"goal": "improve catalyst yield", "rounds": 1,
                                           "budget_evaluations": 2000}).json()["job_id"]
    job = _wait(real_api, jid)
    assert job["status"] == "done", job
    r = job["result"]
    assert [row["domain"] for row in r["coverage"]][:3] == ["chemistry", "optimization", "biology"]
    assert ({row["domain"] for row in r["coverage"]}
            == {"chemistry", "optimization", "biology", "cryptography"})
    assert sum(row["tested"] for row in r["coverage"]) == r["tested"] > 0
    assert all(row["tested"] > 0 for row in r["coverage"])
    assert sum(row["promoted"] for row in r["coverage"]) == len(r["promoted"])
    assert {row["oracle_kind"] for row in r["coverage"] if row["domain"] == "chemistry"} == {"placeholder"}
    assert r["literature"] == {"proposed": 0, "untestable": 0}
    fdr = r["fdr"]
    assert fdr["method"] == "Benjamini-Hochberg" and fdr["q"] == 0.1 and fdr["holdout_alpha"] == 0.05
    assert fdr["family_size"] == r["ledger"]["counts"]["tested"]
