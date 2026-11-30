"""The Lottie foundation of the web UI: the vendored player, the seven animation files and
js/anim.js (mountAnim).

File checks need nothing; the server checks need fastapi; the mountAnim cases run js/anim.js in the
node DOM harness (tests/webui.py) with a fake window.lottie that records what the module asks of
the player, and skip without node. tests/ui/check_anim.js runs the real player in a browser."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from urllib.parse import quote

import pytest

from webui import requires_node, run_case

PHASE0 = Path(__file__).resolve().parents[1]
WEB = PHASE0 / "aiscience" / "web"
PLAYER = WEB / "vendor" / "lottie_light.min.js"
PLAYER_SHA256 = "9588432bec30c8ef8200bac4a67d8aaad881047bc2a6c9fa624d90ec96402410"
SLUGS = ["scan-rows", "ask-grounding", "research-loop", "outcome-promoted", "outcome-unsupported",
         "outcome-refuted", "empty-ledger"]
REDUCE = "(prefers-reduced-motion: reduce)"


def _anim(slug: str) -> dict:
    return json.loads((WEB / "anim" / f"{slug}.json").read_text(encoding="utf-8"))


def _classes(node, out: set[str]) -> set[str]:
    if isinstance(node, dict):
        if isinstance(node.get("cl"), str):
            out.add(node["cl"])
        for v in node.values():
            _classes(v, out)
    elif isinstance(node, list):
        for v in node:
            _classes(v, out)
    return out


# ---------------------------------------------------------------- the vendored player
def test_player_is_the_pinned_lottie_web_light_build():
    data = PLAYER.read_bytes()
    assert hashlib.sha256(data).hexdigest() == PLAYER_SHA256
    text = data.decode("utf-8")
    assert "5.13.0" in text
    # script-src 'self' without 'unsafe-eval': the build must not evaluate strings.
    assert "eval(" not in text and "new Function" not in text


def test_player_licence_is_beside_it():
    lic = (WEB / "vendor" / "LICENSE.lottie-web").read_text(encoding="utf-8")
    assert "MIT License" in lic and "Permission is hereby granted" in lic


# ---------------------------------------------------------------- the animation files
def test_anim_directory_holds_exactly_the_seven_files():
    assert sorted(p.name for p in (WEB / "anim").iterdir()) == sorted(f"{s}.json" for s in SLUGS)
    assert sorted(p.name for p in (WEB / "vendor").iterdir()) == ["LICENSE.lottie-web", "lottie_light.min.js"]


@pytest.mark.parametrize("slug", SLUGS)
def test_anim_file_is_small_and_its_static_frame_is_in_range(slug):
    path = WEB / "anim" / f"{slug}.json"
    assert path.stat().st_size < 40 * 1024
    data = _anim(slug)
    ip, op = data["ip"], data["op"]
    meta = data["meta"]
    # op itself renders nothing, so a resting frame is in [ip, op).
    assert ip <= meta["static_frame"] < op
    assert isinstance(meta.get("loop"), bool)
    for f in list((meta.get("static_frames") or {}).values()) + list(meta.get("rest_frames") or []):
        assert ip <= f < op, (slug, f)


def test_research_loop_declares_its_state_frames():
    meta = _anim("research-loop")["meta"]
    assert set(meta["static_frames"]) == {"queued", "running", "retrying"}
    assert meta["rest_frames"] and meta["static_frames"]["retrying"] in meta["rest_frames"]


@pytest.mark.parametrize("slug", SLUGS)
def test_anim_layer_classes_are_styled(slug):
    css = (WEB / "styles.css").read_text(encoding="utf-8")
    classes = _classes(_anim(slug), set())
    assert classes, f"{slug}: no layer carries a class, so its colours cannot follow the theme"
    for cl in classes:
        assert cl.startswith("lx-"), (slug, cl)
        assert re.search(r"\." + re.escape(cl) + r"(?![\w-])", css), f"{slug}: styles.css has no rule for .{cl}"


# ---------------------------------------------------------------- served by the app
def test_server_serves_player_and_animations_with_the_csp():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from aiscience import api

    client = TestClient(api.app)
    csp = api.SECURITY_HEADERS["content-security-policy"]
    r = client.get("/static/vendor/lottie_light.min.js")
    assert r.status_code == 200
    assert "javascript" in r.headers["content-type"]
    assert r.headers["content-security-policy"] == csp
    assert hashlib.sha256(r.content).hexdigest() == PLAYER_SHA256
    for slug in SLUGS:
        r = client.get(f"/static/anim/{slug}.json")
        assert r.status_code == 200, slug
        assert r.headers["content-type"].startswith("application/json"), (slug, r.headers["content-type"])
        assert r.headers["content-security-policy"] == csp
        assert r.json()["meta"] == _anim(slug)["meta"]
    assert client.get("/static/js/anim.js").headers["content-type"].startswith(("text/javascript", "application/javascript"))


# ---------------------------------------------------------------- mountAnim in the DOM harness
_FAKE = r"""
export const log = [];
export const items = [];
const tick = () => new Promise((r) => setTimeout(r, 0));
export async function settle() { for (let i = 0; i < 5; i++) await tick(); }
/* A stand-in for window.lottie: records what anim.js asks of the player. */
export const fakeLottie = {
  loadAnimation(p) {
    const d = p.animationData;
    log.push(`load ${d.nm} renderer=${p.renderer} loop=${p.loop} autoplay=${p.autoplay}`);
    p.container.append(document.createElement('svg'));
    const item = { isLoaded: true, currentFrame: 0, totalFrames: d.op - d.ip, loop: p.loop, isPaused: true,
      name: d.nm, container: p.container,
      play() { log.push(`${d.nm} play`); this.isPaused = false; },
      pause() { log.push(`${d.nm} pause`); this.isPaused = true; },
      goToAndStop(f, isFrame) { log.push(`${d.nm} stop ${f} ${isFrame}`); this.currentFrame = f; this.isPaused = true; },
      destroy() { log.push(`${d.nm} destroy`); p.container.replaceChildren(); },
      addEventListener() {} };
    items.push(item);
    return item;
  },
};
export function host(id) {
  const h = document.createElement('span');
  h.setAttribute('class', 'lx lx-96');
  h.id = id;
  document.body.append(h);
  return h;
}
"""


def _scenario(body: str) -> str:
    """An inline module that imports js/anim.js and the fake player and exports run()."""
    code = (f"import {{ mountAnim }} from {json.dumps((WEB / 'js' / 'anim.js').as_uri())};\n{_FAKE}\n"
            f"export async function run() {{\n{body}\n}}\n")
    return "data:text/javascript," + quote(code)


def _files(*slugs: str) -> dict:
    return {f"/static/anim/{s}.json": {"status": 200, "text": (WEB / "anim" / f"{s}.json").read_text(encoding="utf-8")}
            for s in slugs}


def _names() -> dict:
    """The nm of each file, which the fake player logs."""
    return {s: _anim(s)["nm"] for s in SLUGS}


def _fetched(out: dict) -> list[str]:
    return [f["path"] for f in out["fetches"]]


@requires_node
def test_mount_injects_the_player_once_and_applies_calls_made_before_it_loads():
    out = run_case(_scenario("""
      const a = host('a'), b = host('b'), c = host('c');
      const ha = mountAnim(a, 'research-loop');
      ha.goToAndStop(10);                       // before the player exists
      const hb = mountAnim(b, 'scan-rows');
      const scripts = [...document.head.childNodes].filter((n) => n.localName === 'script');
      const before = { scripts: scripts.length, src: scripts[0] && scripts[0].getAttribute('src'),
                       children: a.childNodes.length + b.childNodes.length };
      globalThis.lottie = fakeLottie;           // what the classic script defines
      scripts[0].dispatchEvent(new Event('load'));
      await settle();
      mountAnim(c, 'scan-rows');                // the file is cached: no second fetch
      await settle();
      return { before, log, aria: a.getAttribute('aria-hidden'), svgs: [a, b, c].map((h) => h.childNodes.length),
               scripts: [...document.head.childNodes].filter((n) => n.localName === 'script').length };
    """), "run", fetch=_files("research-loop", "scan-rows"))
    v, nm = out["value"], _names()
    assert v["before"] == {"scripts": 1, "src": "/static/vendor/lottie_light.min.js", "children": 0}
    assert v["scripts"] == 1
    assert v["svgs"] == [1, 1, 1] and v["aria"] == "true"
    log = v["log"]
    assert f"load {nm['research-loop']} renderer=svg loop=true autoplay=false" in log
    assert f"{nm['research-loop']} stop 10 true" in log
    assert f"{nm['research-loop']} play" not in log      # goToAndStop overrode autoplay
    assert log.count(f"{nm['scan-rows']} play") == 2
    assert sorted(_fetched(out)) == ["/static/anim/research-loop.json", "/static/anim/scan-rows.json"]
    assert out["console"] == []


@requires_node
def test_reduced_motion_never_plays_and_parks_on_the_static_frame():
    out = run_case(_scenario("""
      globalThis.lottie = fakeLottie;
      const h = mountAnim(host('a'), 'research-loop');
      const g = mountAnim(host('b'), 'outcome-promoted', { staticFrame: 5 });
      await settle();
      h.play();
      h.setState('queued');
      h.setState('running');
      return { log };
    """), "run", fetch=_files("research-loop", "outcome-promoted"), media={REDUCE: True})
    nm, meta = _names(), _anim("research-loop")["meta"]
    log = out["value"]["log"]
    assert not [x for x in log if x.endswith(" play")], log
    rl = [x for x in log if x.startswith(nm["research-loop"] + " stop")]
    assert rl == [f"{nm['research-loop']} stop {meta['static_frame']} true",      # mounted
                  f"{nm['research-loop']} stop {meta['static_frame']} true",      # play() is refused
                  f"{nm['research-loop']} stop {meta['static_frames']['queued']} true",
                  f"{nm['research-loop']} stop {meta['static_frames']['running']} true"]
    assert f"{nm['outcome-promoted']} stop 5 true" in log                         # the staticFrame option


@requires_node
def test_set_state_retrying_stops_on_the_nearest_rest_frame_and_marks_the_host():
    out = run_case(_scenario("""
      globalThis.lottie = fakeLottie;
      const a = host('a');
      const h = mountAnim(a, 'research-loop');
      await settle();
      const states = [];
      items[0].currentFrame = 40;
      h.setState('retrying');
      states.push(a.getAttribute('data-state'));
      items[0].currentFrame = 90;                // wraps round: frame 0 is nearer than 72
      h.setState('retrying');
      h.setState('running');
      states.push(a.getAttribute('data-state'));
      h.setState(null);
      states.push(a.getAttribute('data-state'));
      h.destroy();
      h.destroy();
      return { log, states, children: a.childNodes.length, after: a.getAttribute('data-state') };
    """), "run", fetch=_files("research-loop"))
    nm = _names()["research-loop"]
    v = out["value"]
    assert v["log"] == [f"load {nm} renderer=svg loop=true autoplay=false", f"{nm} play",
                        f"{nm} stop 48 true", f"{nm} stop 0 true", f"{nm} play", f"{nm} play", f"{nm} destroy"]
    assert v["states"] == ["retrying", "running", None]
    assert v["children"] == 0 and v["after"] is None


@requires_node
def test_a_player_that_fails_to_load_leaves_the_hosts_empty():
    out = run_case(_scenario("""
      const a = host('a');
      const h = mountAnim(a, 'scan-rows');
      const s = [...document.head.childNodes].find((n) => n.localName === 'script');
      s.dispatchEvent(new Event('error'));
      await settle();
      const b = host('b');
      const k = mountAnim(b, 'ask-grounding');   // the failure is remembered: no second script
      await settle();
      h.play(); h.pause(); h.goToAndStop(3); h.setState('retrying'); h.destroy(); h.destroy();
      k.destroy();
      return { children: a.childNodes.length + b.childNodes.length,
               scripts: [...document.head.childNodes].filter((n) => n.localName === 'script').length };
    """), "run", fetch=_files("scan-rows", "ask-grounding"))
    assert out["value"] == {"children": 0, "scripts": 0}
    assert out["console"] == []


@requires_node
def test_a_missing_file_or_a_bad_slug_leaves_the_host_empty():
    out = run_case(_scenario("""
      globalThis.lottie = fakeLottie;
      const a = host('a'), b = host('b');
      mountAnim(a, 'no-such-animation');
      mountAnim(b, '../styles');
      await settle();
      return { log, children: a.childNodes.length + b.childNodes.length };
    """), "run", fetch={"/static/anim/no-such-animation.json": {"status": 404, "body": {"detail": "Not Found"}}})
    assert out["value"] == {"log": [], "children": 0}
    assert _fetched(out) == ["/static/anim/no-such-animation.json"]      # the bad slug is never requested
    assert out["console"] == []


@requires_node
def test_destroy_before_loading_stops_the_mount():
    out = run_case(_scenario("""
      globalThis.lottie = fakeLottie;
      const a = host('a');
      const h = mountAnim(a, 'empty-ledger');
      h.destroy();
      await settle();
      h.destroy();
      return { log, children: a.childNodes.length };
    """), "run", fetch=_files("empty-ledger"))
    assert out["value"] == {"log": [], "children": 0}


@requires_node
def test_destroy_while_the_player_builds_the_svg_destroys_the_item():
    out = run_case(_scenario("""
      const loaded = [];
      globalThis.lottie = { loadAnimation(p) {
        const item = fakeLottie.loadAnimation(p);
        item.isLoaded = false;                    // DOMLoaded comes later
        item.addEventListener = (type, fn) => { if (type === 'DOMLoaded') loaded.push(fn); };
        return item;
      } };
      const a = host('a');
      const h = mountAnim(a, 'scan-rows');
      await settle();
      h.destroy();
      loaded.forEach((fn) => fn());               // a late DOMLoaded starts nothing
      h.play();
      return { log, children: a.childNodes.length };
    """), "run", fetch=_files("scan-rows"))
    nm = _names()["scan-rows"]
    assert out["value"] == {"log": [f"load {nm} renderer=svg loop=true autoplay=false", f"{nm} destroy"], "children": 0}
