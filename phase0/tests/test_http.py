"""Retry/backoff for the OpenAI-compatible HTTP clients (B1). Uses httpx's
MockTransport so no server/network is touched; sleep is stubbed to a no-op."""
from __future__ import annotations

import pytest

httpx = pytest.importorskip("httpx")

from aiscience.models._http import post_json   # noqa: E402

_NOSLEEP = lambda _s: None   # noqa: E731


def _client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler), base_url="http://test")


def test_retries_transient_429_then_succeeds():
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(429, headers={"retry-after": "0"})
        return httpx.Response(200, json={"ok": True})

    r = post_json(_client(handler), "/x", {"a": 1}, base_delay=0.0, sleep=_NOSLEEP)
    assert r.json() == {"ok": True}
    assert calls["n"] == 3                       # 2 retries, then success


def test_gives_up_after_max_attempts_and_raises():
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        return httpx.Response(503)

    with pytest.raises(httpx.HTTPStatusError):
        post_json(_client(handler), "/x", {}, max_attempts=3, base_delay=0.0, sleep=_NOSLEEP)
    assert calls["n"] == 3                        # exactly max_attempts, no more


def test_does_not_retry_4xx_client_error():
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        return httpx.Response(401, json={"error": "bad key"})

    with pytest.raises(httpx.HTTPStatusError):
        post_json(_client(handler), "/x", {}, base_delay=0.0, sleep=_NOSLEEP)
    assert calls["n"] == 1                        # 401 is deterministic -> fail fast


def test_retry_after_is_capped():
    # a hostile/misconfigured 'Retry-After: 100000' must not hang the worker
    slept = []

    def handler(req):
        return httpx.Response(503, headers={"retry-after": "100000"})
    with pytest.raises(httpx.HTTPStatusError):
        post_json(_client(handler), "/x", {}, max_attempts=2, base_delay=0.0, max_delay=5.0,
                  sleep=lambda s: slept.append(s))
    assert slept and all(s <= 5.0 for s in slept)            # never slept the 100000


def test_negative_or_nan_retry_after_does_not_crash_sleep():
    # a negative 'Retry-After' reached time.sleep (which raises on a negative delay),
    # crashing the worker mid-retry. It must be clamped to a non-negative delay; a NaN falls back.
    slept = []
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(503, headers={"retry-after": "-1"})
        if calls["n"] == 2:
            return httpx.Response(503, headers={"retry-after": "nan"})
        return httpx.Response(200, json={"ok": 1})
    r = post_json(_client(handler), "/x", {}, max_attempts=4, base_delay=0.5, max_delay=8.0,
                  sleep=lambda s: slept.append(s))
    assert r.json() == {"ok": 1}
    assert slept and all(s >= 0.0 for s in slept)            # never a negative sleep
    assert slept[0] == 0.0                                    # the negative header clamped to 0


def test_retries_transport_error_then_succeeds():
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        if calls["n"] < 2:
            raise httpx.ConnectError("connection refused")
        return httpx.Response(200, json={"ok": 1})

    r = post_json(_client(handler), "/x", {}, base_delay=0.0, sleep=_NOSLEEP)
    assert calls["n"] == 2 and r.status_code == 200


def test_deadline_stops_retrying_a_hung_endpoint():
    # With no total deadline a hung endpoint cost every attempt's full read timeout (4 x 60 s
    # plus backoff per call). With a deadline, no retry starts once the next sleep would pass it.
    now = {"t": 0.0}
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        now["t"] += 60.0                                  # each attempt hangs for the read timeout
        raise httpx.ReadTimeout("hung", request=req)

    def sleep(s):
        now["t"] += s
    with pytest.raises(httpx.ReadTimeout):
        post_json(_client(handler), "/x", {}, max_attempts=4, deadline=90.0,
                  clock=lambda: now["t"], sleep=sleep)
    assert calls["n"] == 2                                # 60 s, sleep, 120 s > 90 s -> stop
    assert now["t"] < 125.0


def test_deadline_bounds_retry_after_sleeps():
    slept = []
    now = {"t": 0.0}
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        return httpx.Response(429, headers={"retry-after": "5"}, json={"error": "slow down"})

    def sleep(s):
        slept.append(s)
        now["t"] += s
    with pytest.raises(httpx.HTTPStatusError, match="429"):
        post_json(_client(handler), "/x", {}, max_attempts=4, deadline=7.0,
                  clock=lambda: now["t"], sleep=sleep)
    assert slept == [5.0] and calls["n"] == 2             # the second 5 s sleep would pass 7 s


def test_no_deadline_keeps_full_retry_cycle():
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        raise httpx.ConnectError("refused", request=req)
    with pytest.raises(httpx.ConnectError):
        post_json(_client(handler), "/x", {}, base_delay=0.0, sleep=_NOSLEEP)
    assert calls["n"] == 4


def test_client_error_carries_status_and_server_text():
    # httpx's raise_for_status says only "Client error '404 Not Found' for url ...", so a
    # wrong model name looked exactly like an outage. The server's own message must be kept.
    def handler(req):
        return httpx.Response(404, json={"error": 'model "qwen" not found, try pulling it first'})
    with pytest.raises(httpx.HTTPStatusError) as ei:
        post_json(_client(handler), "/chat/completions", {}, sleep=_NOSLEEP)
    msg = str(ei.value)
    assert "404" in msg and "not found, try pulling it first" in msg
    assert "http://test/chat/completions" in msg
    assert ei.value.response.status_code == 404           # still a normal HTTPStatusError


def test_server_text_in_error_is_truncated():
    def handler(req):
        return httpx.Response(400, text="E" * 5000)
    with pytest.raises(httpx.HTTPStatusError) as ei:
        post_json(_client(handler), "/x", {}, sleep=_NOSLEEP)
    assert str(ei.value).count("E") <= 310


def test_per_request_timeout_is_passed_through():
    seen = {}

    def handler(req):
        seen["timeout"] = req.extensions.get("timeout")
        return httpx.Response(200, json={"ok": 1})
    post_json(_client(handler), "/x", {}, timeout=httpx.Timeout(3.0), sleep=_NOSLEEP)
    assert seen["timeout"]["read"] == 3.0
