"""Pytest helper for DOM-level UI tests: runs one case of tests/web_harness.js under node.

A UI test file imports from here and never edits the harness:

    from webui import requires_node, run_case, find, find_all, text_of, EL

    @requires_node
    def test_something():
        r = run_case("js/ask.js", "trustPanel", [{"verifier": "stub", "grounding": 0.5}])
        assert "50%" in r["text"]

run_case returns the harness output (see the header of web_harness.js for every field and case
option). When node is not on PATH, run_case calls pytest.skip, so the test that called it is
skipped at that point; mark tests (or a whole file, via pytestmark) with `requires_node` to skip
them before they run instead. No npm package is needed."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Iterator

import pytest

HARNESS = Path(__file__).resolve().parent / "web_harness.js"
NODE = shutil.which("node")
requires_node = pytest.mark.skipif(NODE is None, reason="node is not on PATH")

# Argument markers the harness turns into things JSON cannot carry.
EL = {"$el": "div"}                      # a fresh element appended to document.body (a screen mount)


def js_set(items) -> dict:
    """A JavaScript Set of these values."""
    return {"$set": list(items)}


def js_fn(name: str) -> dict:
    """A function that records each call's arguments under result['calls'][name]."""
    return {"$fn": name}


class HarnessError(AssertionError):
    """The harness did not produce output, the case's call or an action threw, an event listener
    threw, or a promise rejection went unhandled."""


def _node_env(tz: str | None) -> dict[str, str]:
    """The environment for the harness process: the caller's, with the two settings that decide
    what a screen renders pinned, so a result does not depend on the machine running the suite.

    LC_ALL gives node the en-US number format that `int()` in web/js/dom.js produces through a bare
    toLocaleString(), which the assertions are written against; without it a German locale renders
    '67.717' and about twenty cases across the web tests fail. TZ is left to the caller's zone
    unless a case asks for one, because cases in test_web_research.py assert local-time formatting
    and are meant to run in whatever zone the developer is in."""
    env = {**os.environ, "LC_ALL": "C"}
    if tz is not None:
        env["TZ"] = tz
    return env


def run_case(module: str, export: str, args=(), fetch: dict | None = None, *,
             allow_error: bool = False, timeout: float = 30, tz: str | None = None,
             **options: Any) -> dict:
    """Import `module` (a path under aiscience/web/, e.g. 'js/ask.js'), call `export` with `args`
    and return the harness output as a dict.

    `fetch` maps '<path>' or '<METHOD> <path>' to a response ({'status', 'body'} / {'text'} /
    {'reject': msg}) or a list of them used in order. Other keyword options go into the case as
    they are: page, url, media, storage, now, advance_ms, actions, imports.

    `tz` runs node with that TZ (an IANA name such as 'Pacific/Auckland'), so a test can pin the
    zone a screen renders in instead of inheriting the machine's. Screen output that is meant to
    be the same everywhere should not change with it; see test_web_timezone.py.

    Raises HarnessError, unless allow_error=True, when the export or an action throws (the
    output's 'error' holds the exception's name and message), when an event listener threw (the
    harness catches it as a browser would and lists it under 'listener_errors') or when a promise
    rejection went unhandled ('rejections'). With allow_error=True the output is returned as it
    is."""
    if NODE is None:
        pytest.skip("node is not on PATH")
    case = {"module": module, "export": export, "args": list(args), "fetch": fetch or {}, **options}
    proc = subprocess.run([NODE, str(HARNESS)], input=json.dumps(case), capture_output=True,
                          text=True, timeout=timeout, env=_node_env(tz))
    lines = proc.stdout.strip().splitlines()
    try:
        out = json.loads(lines[-1]) if lines else None
    except json.JSONDecodeError:
        out = None
    if proc.returncode != 0 or not isinstance(out, dict):
        raise HarnessError(f"web_harness.js failed (exit {proc.returncode}).\nstdout: {proc.stdout[-2000:]}"
                           f"\nstderr: {proc.stderr[-2000:]}")
    if allow_error:
        return out
    if not out.get("ok"):
        err = out.get("error") or {}
        raise HarnessError(f"{module}:{export} threw {err.get('name')}: {err.get('message')}\n{err.get('stack', '')}")
    listener_errors = out.get("listener_errors") or []
    if listener_errors:
        first = listener_errors[0]
        raise HarnessError(f"{module}:{export}: a '{first.get('type')}' listener threw {first.get('name')}: "
                           f"{first.get('message')} ({len(listener_errors)} listener error(s) in all)")
    rejections = out.get("rejections") or []
    if rejections:
        raise HarnessError(f"{module}:{export}: unhandled promise rejection: {rejections[0]} "
                           f"({len(rejections)} in all)")
    return out


# ---------------------------------------------------------------- tree helpers
def _walk(tree) -> Iterator[dict]:
    if isinstance(tree, dict):
        yield tree
        for c in tree.get("children", ()):
            yield from _walk(c)


def _classes(node: dict) -> list[str]:
    return node.get("attrs", {}).get("class", "").split()


def find_all(tree, tag: str | None = None, cls: str | None = None, **attrs: str) -> list[dict]:
    """Every element in `tree` (itself included) with this tag, class and attribute values.
    Attribute names use '_' for '-' (aria_label= matches aria-label)."""
    want = {k.replace("_", "-"): v for k, v in attrs.items()}
    return [n for n in _walk(tree)
            if (tag is None or n.get("tag") == tag)
            and (cls is None or cls in _classes(n))
            and all(n.get("attrs", {}).get(k) == v for k, v in want.items())]


def find(tree, tag: str | None = None, cls: str | None = None, **attrs: str) -> dict:
    """The first element find_all() returns; fails the test when there is none."""
    hits = find_all(tree, tag, cls, **attrs)
    assert hits, f"no <{tag or '*'}> with class={cls!r} attrs={attrs!r} in the rendered tree"
    return hits[0]


def text_of(tree) -> str:
    """textContent of a tree (or a text-node string)."""
    if isinstance(tree, str):
        return tree
    if not isinstance(tree, dict):
        return ""
    return "".join(text_of(c) for c in tree.get("children", ()))
