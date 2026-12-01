"""Static checks on the web UI files (aiscience/web/): the ES-module graph resolves, index.html
loads app.js as a module with no inline script or style and modulepreloads exactly app.js and
web/js/*.js, no module writes markup from strings, every file ships in the package, the server
serves the modules as JavaScript, and (when node is on PATH) every module parses as an ES module.
None of these needs a browser."""
from __future__ import annotations

import fnmatch
import re
import shutil
import subprocess
import tomllib
from html.parser import HTMLParser
from pathlib import Path

import pytest

PHASE0 = Path(__file__).resolve().parents[1]
WEB = PHASE0 / "aiscience" / "web"
ENTRY = WEB / "app.js"

# import x from './a.js' / import { x } from "./a.js" / import './a.js' / export { x } from './a.js' /
# import('./a.js')
_IMPORT = re.compile(r"""(?:^|[\s;])(?:import|export)\b[^'";]*?\bfrom\s*(['"])(?P<a>[^'"]+)\1"""
                     r"""|(?:^|[\s;])import\s*(['"])(?P<b>[^'"]+)\3"""
                     r"""|\bimport\(\s*(['"])(?P<c>[^'"]+)\5\s*\)""", re.M)
_FORBIDDEN = ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function")


def _ui_scripts() -> list[Path]:
    """Every .js file of the UI except third-party code under web/vendor/."""
    return sorted(p for p in WEB.rglob("*.js") if "vendor" not in p.relative_to(WEB).parts)


def _modules() -> list[Path]:
    return [ENTRY, *sorted((WEB / "js").glob("*.js"))]


def _imports(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    return [m.group("a") or m.group("b") or m.group("c") for m in _IMPORT.finditer(text)]


def _rel(p: Path) -> str:
    return p.relative_to(WEB).as_posix()


def test_the_ui_is_split_into_modules():
    names = {p.name for p in _modules()}
    assert {"app.js", "dom.js", "api.js", "forms.js", "health.js", "ask.js", "hypothesize.js",
            "research.js", "library.js", "knowledge.js"} <= names
    assert _imports(ENTRY), "app.js imports no module"


@pytest.mark.parametrize("path", _modules(), ids=_rel)
def test_every_import_is_relative_and_resolves(path):
    for spec in _imports(path):
        assert spec.startswith(("./", "../")), f"{_rel(path)}: import {spec!r} is not a relative path"
        assert spec.endswith(".js"), f"{_rel(path)}: import {spec!r} has no .js suffix (browsers need it)"
        target = (path.parent / spec).resolve()
        assert target.is_file(), f"{_rel(path)}: import {spec!r} does not exist"
        assert target.is_relative_to(WEB.resolve()), f"{_rel(path)}: import {spec!r} leaves web/"


def _graph() -> dict[Path, set[Path]]:
    return {p.resolve(): {(p.parent / s).resolve() for s in _imports(p)} for p in _modules()}


def test_dependency_direction():
    graph = _graph()
    js = (WEB / "js").resolve()
    for src, targets in graph.items():
        assert ENTRY.resolve() not in targets, f"{src.name} imports app.js; use a document event"
    assert graph[js / "dom.js"] == set(), "dom.js is the leaf module and imports nothing"
    assert js / "health.js" not in graph[js / "api.js"], "api.js must not import health.js"
    # no cycles: a depth-first walk from every module never returns to a module on its stack
    def walk(node, stack):
        assert node not in stack, "import cycle: " + " -> ".join(p.name for p in [*stack, node])
        for nxt in graph.get(node, ()):
            walk(nxt, [*stack, node])
    for node in graph:
        walk(node, [])


def test_every_module_is_reachable_from_app_js():
    graph = _graph()
    seen, todo = set(), [ENTRY.resolve()]
    while todo:
        node = todo.pop()
        if node not in seen:
            seen.add(node)
            todo.extend(graph.get(node, ()))
    orphans = sorted(_rel(p) for p in _modules() if p.resolve() not in seen)
    assert orphans == [], f"modules that app.js never loads: {orphans}"


class _Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.scripts: list[dict] = []
        self.preloads: list[str] = []
        self.inline_script = False
        self.style_tags = 0
        self.style_attrs: list[str] = []
        self.handler_attrs: list[str] = []
        self._in_script = False

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "script":
            self.scripts.append(a)
            self._in_script = True
        if tag == "link" and a.get("rel") == "modulepreload":
            self.preloads.append(a.get("href"))
        if tag == "style":
            self.style_tags += 1
        if "style" in a:
            self.style_attrs.append(tag)
        self.handler_attrs += [f"{tag}[{k}]" for k in a if k.startswith("on")]

    def handle_endtag(self, tag):
        if tag == "script":
            self._in_script = False

    def handle_data(self, data):
        if self._in_script and data.strip():
            self.inline_script = True


def test_index_loads_app_js_as_a_module_without_inline_code():
    page = _Page()
    page.feed((WEB / "index.html").read_text(encoding="utf-8"))
    assert page.scripts == [{"type": "module", "src": "/static/app.js"}]
    assert not page.inline_script, "index.html has an inline script"
    assert page.style_tags == 0 and page.style_attrs == [], "index.html has inline style"
    assert page.handler_attrs == [], f"inline event handlers: {page.handler_attrs}"


def test_index_preloads_exactly_the_first_load_modules():
    # Every module app.js loads is fetched at once instead of one import level per round trip; the
    # list must name app.js and each web/js/*.js (all of them are in the first-load graph, see
    # test_every_module_is_reachable_from_app_js) and nothing else (lottie loads on demand).
    page = _Page()
    page.feed((WEB / "index.html").read_text(encoding="utf-8"))
    assert page.preloads == ["/static/" + _rel(p) for p in _modules()]


@pytest.mark.parametrize("path", _ui_scripts(), ids=_rel)
def test_no_markup_from_strings(path):
    # All server text goes through textContent; none of these may appear, even in a comment.
    text = path.read_text(encoding="utf-8")
    found = [t for t in _FORBIDDEN if t in text]
    assert found == [], f"{_rel(path)} uses {found}"


def _package_patterns() -> list[str]:
    data = tomllib.loads((PHASE0 / "pyproject.toml").read_text(encoding="utf-8"))
    return data["tool"]["setuptools"]["package-data"]["aiscience"]


def _matches(rel: str, pattern: str) -> bool:
    # setuptools globs package data: '*' stops at '/', so the part counts must agree.
    parts, pats = rel.split("/"), pattern.split("/")
    return len(parts) == len(pats) and all(fnmatch.fnmatchcase(a, b) for a, b in zip(parts, pats))


def test_every_web_file_ships_in_the_package():
    # The image installs the package non-editable; a file no pattern matches is missing there.
    patterns = _package_patterns()
    files = [p for p in WEB.rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    unshipped = [_rel(p) for p in files
                 if not any(_matches("web/" + _rel(p), pat) for pat in patterns)]
    assert unshipped == [], f"not covered by package-data {patterns}: {unshipped}"


def test_package_data_pattern_semantics():
    assert _matches("web/app.js", "web/*")
    assert not _matches("web/js/dom.js", "web/*")
    assert _matches("web/js/dom.js", "web/js/*")


def test_server_serves_every_module_as_javascript():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from aiscience import api

    client = TestClient(api.app)
    for path in _modules():
        r = client.get("/static/" + _rel(path))
        assert r.status_code == 200, _rel(path)
        assert "javascript" in r.headers["content-type"], (_rel(path), r.headers["content-type"])


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not on PATH")
@pytest.mark.parametrize("path", _ui_scripts(), ids=_rel)
def test_module_parses_as_an_es_module(path):
    # `node --check file.js` decides CommonJS vs module per file and version; reading the source from
    # stdin with --input-type=module checks it as a module on every node version.
    r = subprocess.run(["node", "--input-type=module", "--check"], input=path.read_text(encoding="utf-8"),
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, f"{_rel(path)}:\n{r.stderr}"


# ---------------------------------------------------------------- styles.css structure
_CSS = WEB / "styles.css"
PAGE_BLOCKS = ("ask-hypothesize", "research", "knowledge", "library-about")


def _css() -> str:
    return _CSS.read_text(encoding="utf-8")


def test_stylesheet_ends_with_the_four_page_blocks():
    # Each page package owns one block (and the legacy section of the same key above it). The
    # blocks close the file in this order; a package's rules sit between its two markers.
    css = _css()
    assert css.endswith(f"/* == end: {PAGE_BLOCKS[-1]} == */\n")
    at = -1
    for k in PAGE_BLOCKS:
        assert css.count(f"/* == page: {k} == */") == 1 and css.count(f"/* == end: {k} == */") == 1
        opened, closed = css.index(f"/* == page: {k} == */"), css.index(f"/* == end: {k} == */")
        assert at < opened < closed
        at = closed
        heading = (f"/* ---------- legacy: {k} (owned by that page package; it may move rules from here into its block)"
                   " ---------- */")
        assert _css().count(heading) == 1, k
        # the legacy sections sit after every shared rule, just before the blocks
        assert _css().index(heading) > _css().index("/* ---------- phone (760 px and below)")


def _block(css: str, opener: str) -> dict[str, str]:
    start = css.index(opener) + len(opener)
    depth, i = 1, start
    while depth:
        depth += {"{": 1, "}": -1}.get(css[i], 0)
        i += 1
    body = css[start:i - 1]
    return dict(re.findall(r"(--[\w-]+)\s*:\s*([^;]+);", body))


def test_dark_tokens_are_the_same_for_the_media_query_and_the_pinned_theme():
    css = _css()
    media = _block(css, ':root:not([data-theme="light"]) {')
    pinned = _block(css, ':root[data-theme="dark"] {')
    assert media and media == pinned
    light = _block(css, ":root {")
    assert set(media) <= set(light), set(media) - set(light)


def test_shell_breakpoint_and_tokens():
    css = _css()
    assert "@media (max-width: 960px)" in css
    light = _block(css, ":root {")
    for name, value in {"--bg": "#f3f3ef", "--border": "#d2d2ca", "--accent-hover": "#0b574a", "--fs-base": "15px",
                        "--measure": "68ch", "--form-w": "760px", "--content-w": "1120px", "--content-wide": "1440px",
                        "--control-h": "36px", "--radius": "6px"}.items():
        assert light.get(name) == value, (name, light.get(name))
