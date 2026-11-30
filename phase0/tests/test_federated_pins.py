"""Pins for the federated frontier that the statistical tests elsewhere left loose:
claim-level online FDR under corroboration, the legacy snapshot file without dedup tokens, and the
refusal to resume a ledger under a different guarantee."""
from __future__ import annotations

import json
import math
import random

import pytest

from aiscience.federated.frontier import FederatedFrontier
from aiscience.federated.records import FederatedRecord, RedactionPolicy


def _rec(site, cand, p, *, accepted=True, policy=RedactionPolicy.SHARED):
    return FederatedRecord(site=site, domain="chem", objective="qed", candidate=cand, pvalue=p,
                           score=0.5, accepted=accepted).redacted(policy)


def test_online_frontier_controls_claim_level_fdr_under_corroboration():
    # True claims are reported by 8 sites each, nulls by one. The frontier tests each CLAIM once
    # (its first report) and records the rest display-only, so the announced set's FDR stays <= q.
    # Testing every (claim, site) pair and promoting on the union inflated the claim-level FDR.
    rng = random.Random(7)
    q, trials = 0.10, 2000
    fdp_sum = 0.0
    found = 0
    for trial in range(trials):
        reports = []
        for k in range(5):
            for s in range(8):
                z = rng.gauss(3.0, 1.0)
                reports.append((f"s{s}", f"T{trial}-{k}", 0.5 * math.erfc(z / math.sqrt(2.0))))
        reports += [(f"n{k}", f"N{trial}-{k}", rng.random()) for k in range(45)]
        rng.shuffle(reports)
        fr = FederatedFrontier(q=q, online=True)
        for site, cand, p in reports:
            fr.ingest(_rec(site, cand, p))
        announced = [r.candidate for r in fr.promoted_records()]
        false = sum(1 for c in announced if c.startswith("N"))
        fdp_sum += false / max(1, len(announced))
        found += any(c.startswith("T") for c in announced)
        assert fr.ledger.t == 50                             # 50 claims tested, not 85 reports
    assert fdp_sum / trials <= q
    assert found / trials > 0.5                              # it promotes, so the bound is not vacuous


def test_legacy_snapshot_file_without_counted_does_not_recount_a_site(tmp_path):
    # Files written before 'counted' existed carry the FULL `sites` map; load rebuilds the dedup
    # tokens from it, so re-ingesting the same site's report on resume adds no evidence.
    fr = FederatedFrontier()
    fr.ingest(_rec("A", "mol1", 0.01))
    fr.ingest(_rec("B", "mol1", 0.02))
    path = tmp_path / "legacy.json"
    fr.save(path)
    data = json.loads(path.read_text())
    del data["counted"]
    data["sites"] = {c: {"A": RedactionPolicy.SHARED, "B": RedactionPolicy.SHARED}
                     for c in data["sites"]}                 # legacy files stored every site
    path.write_text(json.dumps(data))
    loaded = FederatedFrontier.load(path)
    (cid,) = loaded.ledger.claims
    before = dict(loaded.ledger.claims[cid])
    loaded.ingest(_rec("A", "mol1", 0.01))                   # the same measurement, re-sent
    assert loaded.ledger.claims[cid]["count"] == before["count"] == 2
    assert loaded.ledger.claims[cid]["pvalue"] == before["pvalue"]
    loaded.ingest(_rec("C", "mol1", 0.03))                   # a genuinely new site still counts
    assert loaded.ledger.claims[cid]["count"] == 3


def test_resuming_a_snapshot_ledger_with_online_raises(tmp_path, monkeypatch):
    from aiscience.app import Copilot
    monkeypatch.setenv("AISCI_DATA_DIR", str(tmp_path))
    path = tmp_path / "ledger.json"
    Copilot(auto_index=False).federated("chemistry", n_sites=2, rounds=2, frontier_path=path)
    assert path.exists()
    with pytest.raises(ValueError, match="online"):
        Copilot(auto_index=False).federated("chemistry", n_sites=2, rounds=2, online=True,
                                            frontier_path=path)
