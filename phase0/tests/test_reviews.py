"""Human review of promoted claims (aiscience/reviews.py, routes/reviews.py).

A review is appended to <data_dir>/reviews.jsonl and never touches ledger.json; the API records one
only for a promoted entry (404 unknown id, 409 not promoted, 422 bad body), writes a 'review'
run-log event, and GET /reviews returns the latest review per entry and the number awaiting one."""
from __future__ import annotations

import json
import threading
from types import SimpleNamespace

import pytest

from aiscience import reviews
from aiscience.governance.provenance import RunLog
from aiscience.reasoning.ledger import HypothesisLedger, LedgerEntry


# ---------------------------------------------------------------- the store
def test_add_appends_and_latest_wins(tmp_path):
    r1 = reviews.add(tmp_path, "h1", "approved", note="looks right", reviewer="Ada", ts=100.0)
    r2 = reviews.add(tmp_path, "h1", "rejected", note="  wrong control  ", ts=200.0)
    reviews.add(tmp_path, "h2", "approved", ts=150.0)
    assert r1 == {"entry_id": "h1", "decision": "approved", "note": "looks right",
                  "reviewer": "Ada", "ts": 100.0}
    assert r2["note"] == "wrong control" and r2["reviewer"] == ""
    lines = (tmp_path / "reviews.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3 and json.loads(lines[0]) == r1          # both h1 lines remain
    latest = reviews.latest(tmp_path)
    assert latest["h1"] == r2 and latest["h2"]["decision"] == "approved"
    assert [r["entry_id"] for r in reviews.records(tmp_path)] == ["h1", "h1", "h2"]


def test_no_file_means_no_reviews(tmp_path):
    assert reviews.records(tmp_path / "absent") == [] and reviews.latest(tmp_path / "absent") == {}


@pytest.mark.parametrize("kw", [
    {"decision": "approve"}, {"decision": "Approved"}, {"decision": ""}, {"decision": None},
    {"note": "x" * (reviews.NOTE_MAX + 1)}, {"reviewer": "y" * (reviews.REVIEWER_MAX + 1)},
    {"note": 3}, {"entry_id": ""}, {"entry_id": "   "},
])
def test_bad_fields_raise_and_write_nothing(tmp_path, kw):
    args = {"entry_id": "h1", "decision": "approved", **kw}
    with pytest.raises(reviews.ReviewError):
        reviews.add(tmp_path, args.pop("entry_id"), args.pop("decision"), **args)
    assert not (tmp_path / "reviews.jsonl").exists()


def test_reviewer_is_one_line_and_limits_count_after_trimming(tmp_path):
    r = reviews.add(tmp_path, "h1", "approved", reviewer="  Ada \n Lovelace ",
                    note="\n" + "n" * reviews.NOTE_MAX + "\n")
    assert r["reviewer"] == "Ada Lovelace" and len(r["note"]) == reviews.NOTE_MAX


def test_bad_lines_are_skipped_not_fatal(tmp_path, caplog):
    reviews.add(tmp_path, "h1", "approved", ts=1.0)
    with open(tmp_path / "reviews.jsonl", "a", encoding="utf-8") as f:
        f.write('{"entry_id": "h1", "decision": "rejec')           # a torn line
        f.write("\n" + json.dumps({"entry_id": "h1", "decision": "maybe", "ts": 2.0}) + "\n")
        f.write(json.dumps({"entry_id": "h2", "decision": "rejected", "ts": True}) + "\n")
        f.write("\n[1, 2]\n")
    reviews.add(tmp_path, "h3", "rejected", ts=3.0)
    assert [r["entry_id"] for r in reviews.records(tmp_path)] == ["h1", "h3"]
    assert reviews.latest(tmp_path)["h1"]["decision"] == "approved"
    assert "skipped 4 line(s)" in caplog.text


def test_concurrent_adds_keep_every_line_whole(tmp_path):
    def worker(i):
        for j in range(25):
            reviews.add(tmp_path, f"h{i}", "approved", note=f"{i}-{j} " + "z" * 1500)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(reviews.records(tmp_path)) == 200


def test_awaiting_review_lists_unreviewed_promoted_entries():
    entries = [LedgerEntry(id="a", statement="A", status="promoted"),
               LedgerEntry(id="b", statement="B", status="promoted"),
               LedgerEntry(id="c", statement="C", status="supported")]
    out = reviews.awaiting_review(entries, {"b": {"decision": "rejected"}})
    assert [e.id for e in out] == ["a"]


# ---------------------------------------------------------------- the API
pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from aiscience import api  # noqa: E402


@pytest.fixture
def client(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    cop = SimpleNamespace(settings=SimpleNamespace(data_dir=data_dir), log=RunLog(data_dir))
    monkeypatch.setattr(api, "_copilot", cop)
    led = HypothesisLedger()
    led.entries["h1"] = LedgerEntry(id="h1", statement="X beats Y", status="promoted", p=0.01,
                                    holdout_p=0.02, effect=0.3, round=1)
    led.entries["h2"] = LedgerEntry(id="h2", statement="Z beats W", status="promoted", p=0.02,
                                    holdout_p=0.03, effect=0.2, round=1)
    led.entries["h3"] = LedgerEntry(id="h3", statement="Q is better", status="unsupported", p=0.4)
    led.save(data_dir / "ledger.json")
    c = TestClient(api.app)
    c.data_dir = data_dir
    return c


def test_review_of_a_promoted_entry_is_stored_and_listed(client):
    before = (client.data_dir / "ledger.json").read_bytes()
    assert client.get("/reviews").json() == {"latest": {}, "awaiting_review": 2}
    r = client.post("/ledger/h1/review", json={"decision": "approved", "note": "checked the assay",
                                               "reviewer": "Ada"})
    assert r.status_code == 201, r.text
    rec = r.json()
    assert {k: rec[k] for k in ("entry_id", "decision", "note", "reviewer")} == {
        "entry_id": "h1", "decision": "approved", "note": "checked the assay", "reviewer": "Ada"}
    assert isinstance(rec["ts"], float)
    body = client.get("/reviews").json()
    assert body == {"latest": {"h1": rec}, "awaiting_review": 1}
    # the statistical record is untouched, and /ledger has no review field
    assert (client.data_dir / "ledger.json").read_bytes() == before
    ledger = client.get("/ledger").json()
    assert all("review" not in e for e in ledger["entries"])
    assert ledger["counts"]["promoted"] == 2


def test_two_reviews_latest_wins_and_both_lines_remain(client):
    client.post("/ledger/h1/review", json={"decision": "approved"})
    second = client.post("/ledger/h1/review", json={"decision": "rejected", "note": "re-read"}).json()
    assert client.get("/reviews").json()["latest"]["h1"] == second
    lines = (client.data_dir / "reviews.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(x)["decision"] for x in lines] == ["approved", "rejected"]
    # a rejection is a review too: h1 no longer awaits one
    assert client.get("/reviews").json()["awaiting_review"] == 1


def test_review_records_a_run_log_event(client):
    client.post("/ledger/h2/review", json={"decision": "rejected", "reviewer": "Bo"})
    events = [e for e in RunLog(client.data_dir).tail(10) if e.get("event") == "review"]
    assert len(events) == 1
    assert {k: events[0][k] for k in ("entry_id", "decision", "reviewer")} == {
        "entry_id": "h2", "decision": "rejected", "reviewer": "Bo"}


def test_unknown_entry_is_404(client):
    r = client.post("/ledger/nope/review", json={"decision": "approved"})
    assert r.status_code == 404 and "nope" in r.json()["detail"]
    assert not (client.data_dir / "reviews.jsonl").exists()


def test_no_ledger_file_is_404(client):
    (client.data_dir / "ledger.json").unlink()
    assert client.post("/ledger/h1/review", json={"decision": "approved"}).status_code == 404
    assert client.get("/reviews").json() == {"latest": {}, "awaiting_review": 0}


def test_entry_that_is_not_promoted_is_409(client):
    r = client.post("/ledger/h3/review", json={"decision": "approved"})
    assert r.status_code == 409 and "unsupported" in r.json()["detail"]
    assert not (client.data_dir / "reviews.jsonl").exists()


@pytest.mark.parametrize("body", [
    {"decision": "approve"}, {"decision": "APPROVED"}, {}, {"decision": None},
    {"decision": "approved", "note": "x" * (reviews.NOTE_MAX + 1)},
    {"decision": "approved", "reviewer": "y" * (reviews.REVIEWER_MAX + 1)},
    {"decision": "approved", "reviewr": "typo"},
])
def test_bad_body_is_422(client, body):
    assert client.post("/ledger/h1/review", json=body).status_code == 422
    assert not (client.data_dir / "reviews.jsonl").exists()


def test_malformed_ledger_is_500(client):
    (client.data_dir / "ledger.json").write_text("{not json", encoding="utf-8")
    assert client.post("/ledger/h1/review", json={"decision": "approved"}).status_code == 500
    assert client.get("/reviews").status_code == 500


def test_token_guards_the_review_routes(client, monkeypatch):
    monkeypatch.setenv("AISCI_API_TOKEN", "s3cret")
    assert client.post("/ledger/h1/review", json={"decision": "approved"}).status_code == 401
    assert client.get("/reviews").status_code == 401
    ok = client.post("/ledger/h1/review", json={"decision": "approved"},
                     headers={"Authorization": "Bearer s3cret"})
    assert ok.status_code == 201
