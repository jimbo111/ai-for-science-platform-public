"""Static checks of the container recipe (no docker daemon needed): the image ships what the
API reads at run time, and .dockerignore keeps it in the build context while dropping local
environments, secrets and scratch files."""
from __future__ import annotations

import json
import re
import shlex
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DOCKERFILE = ROOT / "Dockerfile"
DOCKERIGNORE = ROOT / ".dockerignore"


def _copies() -> list[tuple[list[str], str]]:
    """(sources, destination) for each single-line COPY instruction of the Dockerfile."""
    out = []
    for line in DOCKERFILE.read_text(encoding="utf-8").splitlines():
        if line.split(maxsplit=1)[:1] == ["COPY"]:
            args = [a for a in shlex.split(line)[1:] if not a.startswith("--")]
            out.append((args[:-1], args[-1]))
    return out


def _rule_regex(pattern: str) -> re.Pattern:
    # Docker's matcher, in short: anchored at the context root, "*" and "?" stay inside one path
    # segment, "**" spans any number of segments, and a matching directory excludes its contents.
    rx, i = "", 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            rx, i = rx + "(?:.*/)?", i + 3
        elif pattern.startswith("**", i):
            rx, i = rx + ".*", i + 2
        elif pattern[i] == "*":
            rx, i = rx + "[^/]*", i + 1
        elif pattern[i] == "?":
            rx, i = rx + "[^/]", i + 1
        else:
            rx, i = rx + re.escape(pattern[i]), i + 1
    return re.compile(rx + "(?:/.*)?")


def _rules() -> list[tuple[bool, re.Pattern]]:
    rules = []
    for line in DOCKERIGNORE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        negate = line.startswith("!")
        rules.append((negate, _rule_regex(line.lstrip("!").strip("/"))))
    return rules


def _excluded(path: str) -> bool:
    excluded = False
    for negate, rx in _rules():                   # the last matching rule wins
        if rx.fullmatch(path):
            excluded = not negate
    return excluded


def test_image_copies_categories_beside_the_corpus():
    dest = [d for srcs, d in _copies() if "papers/categories.json" in srcs]
    assert dest == ["/app/papers/"], _copies()
    shards = [d for srcs, d in _copies() if "papers/papers-*.json" in srcs]
    assert shards == dest                          # the API reads it beside AISCI_CORPUS


def test_context_keeps_what_the_image_copies():
    for path in ("papers/categories.json", "papers/papers-0001.json", "phase0/pyproject.toml",
                 "phase0/aiscience/api.py", "phase0/aiscience/web/app.js", "Dockerfile"):
        assert not _excluded(path), path


def test_context_drops_local_environments_and_secrets():
    for path in ("phase0/.venv/bin/python", ".venv/lib/x.py", "phase0/aiscience.egg-info/PKG-INFO",
                 ".env", ".env.local", "phase0/.env", "secrets/token", "phase0/corpus.pkl",
                 "deploy/server.key", "tls/cert.pem", "papers/branch-queries-2026-11.json",
                 "phase0/result_matrix.json", "discoveries/x.md", "tasks/t.json", ".github/workflows/ci.yml",
                 "phase0/.aiscience/kg.json", ".git/HEAD"):
        assert _excluded(path), path
    assert not _excluded(".env.example")
    # a negation of a path no rule excludes is a no-op; none should linger
    assert "!Dockerfile" not in DOCKERIGNORE.read_text(encoding="utf-8")


def test_api_reads_the_collector_titles_from_categories_json():
    api = pytest.importorskip("aiscience.api")
    cats = json.loads((ROOT / "papers" / "categories.json").read_text(encoding="utf-8"))
    labels = api._category_labels(ROOT / "papers" / "papers.json")
    assert labels == {k: v["title"] for k, v in cats.items()}
    assert labels["07_llm-reasoning-agents"] == "LLM Reasoning, Tools & Multi-Agent Frameworks"
