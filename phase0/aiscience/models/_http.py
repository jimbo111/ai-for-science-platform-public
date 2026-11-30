"""Shared HTTP retry/backoff for the OpenAI-compatible gateway + embedder.

A single transient blip (HTTP 429 / 5xx / timeout / dropped connection) must not
sink a whole answer or a corpus index. POSTs retry with exponential backoff +
jitter, honoring a `Retry-After` header (capped). Non-retryable 4xx (e.g. 401 bad
key, 404 unknown model) fail fast with an `httpx.HTTPStatusError` whose message
carries the status code and the first 300 characters of the server's response
body, so a misconfiguration can be told apart from an outage. An optional total
`deadline` stops retrying once the next sleep would pass it.
"""
from __future__ import annotations

import random
import time

_RETRYABLE_STATUS = {429, 500, 502, 503, 504}


def _retry_after(resp, fallback: float, cap: float) -> float:
    """Use the server's Retry-After (seconds) if it gave one, else our backoff —
    but NEVER longer than `cap`, so a hostile/misconfigured 'Retry-After: 100000'
    can't hang the worker (and tie up a thread in the RCS pool) for hours."""
    ra = resp.headers.get("retry-after")
    if ra:
        try:
            # clamp to [0, cap]: a negative/NaN 'Retry-After' (hostile or buggy server) must not
            # reach time.sleep (which raises on a negative delay and crashes the worker mid-retry).
            v = float(ra)
            return max(0.0, min(v, cap)) if v == v else fallback   # v==v drops NaN
        except (ValueError, OverflowError):
            return fallback
    return max(0.0, fallback)


def _raise_for_status(resp, url: str) -> None:
    """Raise httpx.HTTPStatusError for a non-2xx response, with the status and the server's
    own error text in the message (httpx's raise_for_status omits the body, so '404 model not
    found, try pulling it first' and an outage looked the same)."""
    import httpx
    code = resp.status_code
    if 200 <= code < 300:
        return
    try:
        req = resp.request
        where = str(req.url)
    except RuntimeError:                         # a Response built without a request
        req, where = None, url
    try:
        body = (resp.text or "")[:300]
    except Exception:  # noqa: BLE001 - undecodable body: the status alone still says enough
        body = ""
    raise httpx.HTTPStatusError(f"HTTP {code} from {where}: {body}",
                                request=req, response=resp)


def post_json(client, url: str, payload: dict, *, max_attempts: int = 4,
              base_delay: float = 0.5, max_delay: float = 8.0, sleep=time.sleep,
              deadline: float | None = None, clock=time.monotonic, timeout=None):
    """POST `payload` as JSON, retrying transient failures. Returns the (status-
    checked) httpx.Response; raises the underlying httpx error if every attempt
    fails or the failure is non-retryable.

    `deadline` (seconds, None = no limit) bounds the whole call: before each sleep, if the
    time elapsed since the first attempt plus the planned delay would pass it, the last
    error is raised instead of retrying. It does not cut short a request in flight — the
    client's own timeout bounds that. `timeout`, when given, is passed to `client.post` as a
    per-request override. `sleep` and `clock` are injectable for tests."""
    import httpx  # lazy (same optional dep as the callers)

    start = clock()

    def _past_deadline(delay: float) -> bool:
        return deadline is not None and (clock() - start) + delay > deadline

    kwargs = {"timeout": timeout} if timeout is not None else {}
    last_exc: Exception | None = None
    for attempt in range(max_attempts):
        final = attempt == max_attempts - 1
        backoff = min(max_delay, base_delay * (2 ** attempt)) + random.uniform(0, base_delay)
        try:
            resp = client.post(url, json=payload, **kwargs)
        except httpx.TransportError as e:        # timeouts, connection/read errors
            last_exc = e
            if final or _past_deadline(backoff):
                raise
            sleep(backoff)
            continue
        if resp.status_code in _RETRYABLE_STATUS and not final:
            delay = _retry_after(resp, backoff, cap=max_delay)
            if not _past_deadline(delay):
                sleep(delay)
                continue
        _raise_for_status(resp, url)             # non-retryable 4xx, final attempt, or deadline
        return resp

    if last_exc is not None:                     # pragma: no cover - defensive
        raise last_exc
    raise RuntimeError("post_json: exhausted retries without a response")
