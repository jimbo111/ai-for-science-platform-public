"""GET /log: the recent run-log activity as [{ts, event, summary}], built by
aiscience.surface.summarise_event, with no payload beyond that summary."""
from __future__ import annotations

import json

import pytest

pytest.importorskip("fastapi")

from aiscience.governance.provenance import RunLog  # noqa: E402
from aiscience.surface import summarise_event  # noqa: E402


def _scalar(v):
    return v is None or isinstance(v, (str, int, float, bool))


def test_log_is_empty_before_anything_ran_and_builds_nothing(real_api):
    r = real_api.get("/log")
    assert r.status_code == 200 and r.json() == []
    assert real_api.api._copilot is None                    # reading the log starts no build
    assert not real_api.data_dir.exists()                   # and creates no data dir


def test_after_an_ask_the_newest_event_is_that_ask(real_api):
    q = "Bayesian optimization catalyst yield"
    assert real_api.post("/ask", json={"question": q, "k": 3}).status_code == 200
    rows = real_api.get("/log").json()
    assert [r["event"] for r in rows] == ["index", "ask"]
    newest = rows[-1]
    assert set(newest) == {"ts", "event", "summary"}
    assert q in newest["summary"] and "grounding" in newest["summary"]
    assert isinstance(newest["ts"], (int, float))
    # no payload: every value is a scalar, and the run log's citations/config never appear
    assert all(_scalar(v) for r in rows for v in r.values())
    assert "citations" not in newest["summary"] and "config" not in rows[0]["summary"]


def test_review_round_and_design_read_as_sentences(real_api):
    log = RunLog(real_api.data_dir)
    log.record("review", {"entry_id": "h:646b5ae0c115", "decision": "approved", "reviewer": "R. Tester",
                          "note": "n"})
    log.record("preregister", {"hash": "preg:cf4ede28d87e8999", "plan": {"seed0": 1}})
    log.record("program_round", {"goal": "stable binders", "round": 1, "proposed": 0, "tested": 4})
    rows = real_api.get("/log").json()
    assert [r["summary"] for r in rows] == ["Approved h:646b5ae0c115 by R. Tester",
                                            "Pre-registered design preg:cf4ede28d87e8999",
                                            'Round 2: 0 proposed, "stable binders"']


def test_n_limits_the_rows_to_the_newest(real_api):
    log = RunLog(real_api.data_dir)
    for i in range(30):
        log.record("review", {"entry": f"e{i}", "verdict": "ok"}, ts=1000.0 + i)
    rows = real_api.get("/log", params={"n": 5}).json()
    assert len(rows) == 5
    assert [r["ts"] for r in rows] == [1025.0, 1026.0, 1027.0, 1028.0, 1029.0]
    assert rows[-1]["summary"] == summarise_event({"entry": "e29", "verdict": "ok"})
    assert len(real_api.get("/log").json()) == 20               # the default
    assert len(real_api.get("/log", params={"n": 200}).json()) == 30


@pytest.mark.parametrize("n", [0, -1, 201, "x"])
def test_n_out_of_range_is_422(real_api, n):
    assert real_api.get("/log", params={"n": n}).status_code == 422


def test_a_malformed_record_still_reads(real_api):
    real_api.data_dir.mkdir(parents=True)
    path = real_api.data_dir / "runlog.jsonl"
    path.write_text("\n".join([
        json.dumps({"ts": "yesterday", "event": 7, "a": 1, "b": {"nested": True}}),
        "{torn line",
        '{"ts": NaN, "event": "ask", "question": "q"}',
        json.dumps([1, 2]),
    ]) + "\n", encoding="utf-8")
    r = real_api.get("/log")
    assert r.status_code == 200, r.text
    rows = r.json()
    assert len(rows) == 3                                        # the torn line is skipped
    assert rows[0] == {"ts": None, "event": "",
                       "summary": summarise_event({"ts": "yesterday", "event": 7, "a": 1,
                                                   "b": {"nested": True}})}
    assert "nested" not in rows[0]["summary"]
    assert rows[1]["ts"] is None and rows[1]["event"] == "ask" and '"q"' in rows[1]["summary"]
    assert rows[2]["event"] == "" and rows[2]["ts"] is None


def test_a_line_torn_inside_a_multibyte_character_is_skipped(real_api):
    real_api.data_dir.mkdir(parents=True)
    path = real_api.data_dir / "runlog.jsonl"
    good = json.dumps({"ts": 1.0, "event": "ask", "question": "café"}, ensure_ascii=False)
    raw = good.encode("utf-8")
    torn = raw[:raw.index("é".encode("utf-8")) + 1]               # cut inside the 2-byte 'é'
    path.write_bytes(raw + b"\n" + torn + b"\n" + raw + b"\n")
    r = real_api.get("/log")
    assert r.status_code == 200, r.text
    assert [row["ts"] for row in r.json()] == [1.0, 1.0]          # the torn line is skipped


def test_a_configuration_error_is_a_json_500(real_api, monkeypatch):
    monkeypatch.setenv("AISCI_LLM", "no-such-provider")
    r = real_api.get("/log")
    assert r.status_code == 500
    assert r.json()["detail"].startswith("configuration error:") and "AISCI_LLM" in r.json()["detail"]


def test_the_token_guards_the_log(real_api, monkeypatch):
    monkeypatch.setenv("AISCI_API_TOKEN", "secret")
    assert real_api.get("/log").status_code == 401
    assert real_api.get("/log", headers={"Authorization": "Bearer secret"}).status_code == 200
