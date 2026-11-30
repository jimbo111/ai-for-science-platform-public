"""Append-only provenance/audit log robustness (governance/provenance.py)."""
from __future__ import annotations

import json

from aiscience.governance.provenance import RunLog


def test_tail_skips_corrupt_line_instead_of_crashing(tmp_path):
    # hardening: tail() ran json.loads on every line with no try/except, so ONE corrupt or partially
    # interleaved line (O_APPEND is not atomic for large payloads; a crash/disk-full can also leave a
    # torn line) crashed the entire `log` CLI read — printing NONE of the readable audit history.
    log = RunLog(tmp_path)
    log.record("ask", {"q": "one"})
    with open(log.path, "a", encoding="utf-8") as f:
        f.write("{ this is not valid json\n")                # a corrupt / partial line
    log.record("hypothesize", {"q": "two"})
    out = log.tail()                                          # must NOT raise
    assert [e["q"] for e in out] == ["one", "two"]           # corrupt line skipped, valid entries kept


def test_tail_empty_when_no_log(tmp_path):
    assert RunLog(tmp_path).tail() == []


def test_tail_nonpositive_n_returns_nothing(tmp_path):
    # tail(0) sliced [-0:] == the WHOLE list, dumping the entire log instead of nothing.
    log = RunLog(tmp_path)
    for i in range(5):
        log.record("ask", {"i": i})
    assert log.tail(0) == []
    assert log.tail(-3) == []
    assert [e["i"] for e in log.tail(2)] == [3, 4]           # positive n still works


def test_tail_skips_a_line_torn_inside_a_multibyte_character(tmp_path):
    # A crash mid-write can cut a line inside a UTF-8 sequence. tail() read the file in strict
    # utf-8, so that one line raised UnicodeDecodeError and GET /log and `cli log` both failed.
    log = RunLog(tmp_path)
    log.record("ask", {"q": "one"})
    torn = json.dumps({"q": "café"}, ensure_ascii=False).encode("utf-8")
    with open(log.path, "ab") as f:
        f.write(torn[:torn.index("é".encode("utf-8")) + 1] + b"\n")   # first byte of 'é' only
    log.record("hypothesize", {"q": "two – ü"})
    out = log.tail()                                          # must NOT raise
    assert [e["q"] for e in out] == ["one", "two – ü"]        # torn line skipped, others intact
    assert [e["q"] for e in log.tail(2)] == ["two – ü"]       # n counts lines, the torn one too
