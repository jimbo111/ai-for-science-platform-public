"""The About screen and its wiring.

- js/about.js under the node harness: the 'What is running' table with plain labels and effective
  values, the config line, corpus file and counts, data directory, recent activity from GET /log
  (newest first, local time) and the command-line list.
- index.html: an 'About' nav item, a one-line description under every nav item, #status-chip is a
  link to #about, and the banner says the page retries and keeps what was typed.
- app.js in a real browser (skips without node, the global playwright package or its browser):
  #about routes to the screen, the status chip leads there, and 'app:refresh' without a screen key
  re-fetches the screen showing."""
from __future__ import annotations

import datetime as dt
import subprocess
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import quote

import pytest

from test_ui_playwright import node_env, server  # noqa: F401 - browser fixtures, reused
from webui import EL, find, find_all, requires_node, run_case, text_of

WEB = Path(__file__).resolve().parents[1] / "aiscience" / "web"
LABELS = ("Language model", "Embeddings", "Claim check", "Oracle")
TS = 1767268800.0          # 2026-01-01T12:00:00Z

HEALTH = {
    "ok": True, "chunks": 9, "config": "llm=stub embed=stub verify=stub sim=stub corpus=papers.json",
    "corpus": {"papers": 3, "chunks": 9, "source": "papers.json"}, "data_dir": ".aiscience",
    "privacy": {"external": False, "llm_external": False, "embed_external": False, "store_external": False,
                "llm": "stub", "embed": "stub", "verify": "stub", "verify_requested": "llm",
                "rerank": "none", "rerank_requested": "none", "rerank_error": "", "sim": "stub"},
}
LOG = [{"ts": TS, "event": "index", "summary": "papers=3 chunks=9"},
       {"ts": TS + 60, "event": "ask", "summary": "which catalyst? grounding=1.00"}]


def mount(refresh: bool) -> str:
    """An inline module whose mount(main) renders the About screen into main and returns it,
    calling the router's refresh once when `refresh` is set."""
    url = (WEB / "js" / "about.js").as_uri()
    code = (f"import {{ renderAbout }} from '{url}';"
            "export function mount(main) { const s = renderAbout(main);"
            + (" s.refresh();" if refresh else "") + " return main; }")
    return "data:text/javascript," + quote(code)


def about(fetch=None, health=HEALTH, **kw):
    """renderAbout on a fresh mount, then health.js's 'health:update' with `health`, then the
    router's refresh (GET /log)."""
    actions = [{"do": "event", "target": "document", "type": "health:update", "detail": health}]
    return run_case(mount(refresh=True), "mount", [EL],
                    fetch={"/log?n=20": {"status": 200, "body": LOG}} if fetch is None else fetch,
                    actions=actions, **kw)


# ---------------------------------------------------------------- js/about.js
@requires_node
def test_about_names_what_is_running_in_plain_words():
    r = about()
    text = text_of(r["tree"])
    for label in LABELS:
        assert label in text
    assert "Nothing is sent off this machine." in text
    assert "stub (requested llm)" in text                  # the effective claim check, and what was asked
    assert HEALTH["config"] in text
    assert "papers.json" in text and ".aiscience" in text
    assert 'To use your own papers, set AISCI_CORPUS (see "Use your own papers" in the README).' in text
    assert [text_of(h) for h in find_all(r["tree"], "h2")] == ["What is running", "Recent activity",
                                                              "More on the command line"]
    assert "Show the raw configuration" in text              # the raw line sits in a disclosure
    assert "No language model is connected" in text         # demo mode, said in words


@requires_node
def test_about_says_which_side_sends_data_off_the_machine():
    privacy = {**HEALTH["privacy"], "external": True, "embed_external": True, "embed": "api"}
    r = about(health={**HEALTH, "privacy": privacy})
    assert "Data leaves this machine: embeddings." in text_of(r["tree"])
    rows = [[text_of(td) for td in find_all(tr, "td")] for tr in find_all(r["tree"], "tr")]
    picked = [[r[0], r[2], r[3]] for r in rows if len(r) == 4]
    assert ["Embeddings", "api", "yes"] in picked and ["Language model", "stub", "no"] in picked
    assert ["Oracle", "the simulator that scores candidates in Research"] in [r[:2] for r in rows if len(r) == 4]


@requires_node
def test_recent_activity_is_the_run_log_newest_first_in_local_time():
    r = about()
    assert [f for f in r["fetches"] if "/log" in str(f)], r["fetches"]
    region = find(r["tree"], role="region", aria_label="Recent activity")
    rows = [[text_of(td) for td in find_all(tr, "td")] for tr in find_all(region, "tr")][1:]
    assert [row[1] for row in rows] == ["Question answered", "Corpus indexed"]
    assert rows[0][2] == "which catalyst? grounding 1.00"
    assert rows[1][2] == "papers 3 passages 9"               # key=number pairs read as words
    # local time: the harness's node inherits this process's TZ
    assert str(dt.datetime.fromtimestamp(TS + 60).year) in rows[0][0]


@requires_node
def test_empty_and_failed_activity():
    assert "No activity logged yet." in text_of(about(fetch={"/log?n=20": {"status": 200, "body": []}})["tree"])
    r = about(fetch={"/log?n=20": {"status": 500, "body": {"detail": "configuration error: AISCI_X"}}})
    assert "configuration error: AISCI_X" in text_of(find(r["tree"], cls="error"))


@requires_node
def test_settings_wait_for_health_and_keep_the_last_payload_on_a_failed_load():
    before = run_case(mount(refresh=False), "mount", [EL])
    after = run_case(mount(refresh=False), "mount", [EL], actions=[
        {"do": "event", "target": "document", "type": "health:update", "detail": HEALTH},
        {"do": "event", "target": "document", "type": "health:update", "detail": None}])
    assert "Waiting for the server" in text_of(before["tree"])
    assert "Language model" in text_of(after["tree"])
    # a failed /health before any payload says so instead of waiting forever
    failed = run_case(mount(refresh=False), "mount", [EL], actions=[
        {"do": "event", "target": "document", "type": "health:update", "detail": None}])
    assert "has not reported its settings yet" in text_of(failed["tree"])


@requires_node
def test_the_command_line_list_names_only_commands_the_cli_has():
    from aiscience.cli import _COMMANDS
    r = about()
    listed = [text_of(c).removeprefix("aiscience ") for c in find_all(find(r["tree"], "ul"), "code")
              if text_of(c).startswith("aiscience ")]
    assert listed == ["discover", "campaign", "federated", "review", "log"]
    assert set(listed) <= set(_COMMANDS)
    # `review` is listed only once the command line has it
    assert ("review" in listed) == ("review" in _COMMANDS)


# ---------------------------------------------------------------- index.html
class _Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.nodes: list[tuple[str, dict]] = []
        self.stack: list[str] = []
        self.text: dict[int, str] = {}

    def handle_starttag(self, tag, attrs):
        self.nodes.append((tag, dict(attrs)))

    def handle_data(self, data):
        if self.nodes:
            self.text[len(self.nodes) - 1] = self.text.get(len(self.nodes) - 1, "") + data


def _page() -> _Page:
    p = _Page()
    p.feed((WEB / "index.html").read_text(encoding="utf-8"))
    return p


def test_index_has_an_about_item_and_a_description_under_every_nav_item():
    p = _page()
    routes = [a["data-route"] for tag, a in p.nodes if tag == "a" and "data-route" in a]
    assert routes == ["ask", "hypothesize", "research", "library", "knowledge", "about"]
    descs = [i for i, (tag, a) in enumerate(p.nodes) if a.get("class") == "nav-desc"]
    assert len(descs) == len(routes) and all(p.text.get(i, "").strip() for i in descs)


def test_status_chip_links_to_about_and_the_banner_says_it_retries():
    p = _page()
    chip = [(tag, a) for tag, a in p.nodes if a.get("id") == "status-chip"]
    assert chip == [("a", {"id": "status-chip", "class": "chip chip-muted", "href": "#about", "aria-live": "polite"})]
    banner = [i for i, (tag, a) in enumerate(p.nodes) if a.get("id") == "banner"][0]
    assert p.text[banner].strip() == ("Cannot reach the server. Checking again every 5 seconds. Your text is kept; "
                                      "send it again when the server is back.")


# ---------------------------------------------------------------- app.js in a browser
_BROWSER_CHECK = r"""
'use strict';
const { chromium } = require('playwright');
const BASE = process.env.AISCI_UI_URL;
const problems = [];
const check = (c, m) => { if (!c) problems.push(m); };
(async () => {
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage();
    page.setDefaultTimeout(30000);
    page.on('pageerror', (e) => problems.push('page error: ' + e.message));
    let logCalls = 0;
    page.on('request', (r) => { if (new URL(r.url()).pathname === '/log') logCalls++; });
    await page.goto(BASE + '/#ask');
    await page.locator('[data-screen="ask"] h1').waitFor();
    await page.waitForFunction(() => document.querySelector('#status-chip').textContent !== 'connecting');
    await page.click('#status-chip');
    const h1 = page.locator('[data-screen="about"] h1');
    await h1.waitFor();
    check(await h1.textContent() === 'About', 'about h1: ' + await h1.textContent());
    check(await page.evaluate(() => location.hash) === '#about', 'chip did not lead to #about');
    check(await page.getAttribute('.nav-list a[data-route="about"]', 'aria-current') === 'page', 'About is not the current nav item');
    check((await page.title()).startsWith('About'), 'title: ' + await page.title());
    const screen = page.locator('[data-screen="about"]');
    await screen.locator('text=Language model').first().waitFor();
    await screen.locator('[aria-label="Recent activity"], .empty').first().waitFor();
    const text = await screen.textContent();
    for (const s of ['Claim check', 'Oracle', 'papers.json', 'aiscience discover']) check(text.includes(s), 'missing: ' + s);
    const before = logCalls;
    await page.evaluate(() => document.dispatchEvent(new CustomEvent('app:refresh')));
    await page.waitForTimeout(1000);
    check(logCalls > before, "'app:refresh' without a key did not re-fetch the screen showing");
  } catch (e) { problems.push('exception: ' + e.message); }
  finally { await browser.close(); }
  if (problems.length) { console.log(problems.join('\n')); process.exit(1); }
  console.log('ok');
})();
"""


def test_about_route_chip_link_and_refresh_in_a_browser(node_env, server, tmp_path):  # noqa: F811
    script = tmp_path / "check_about.js"
    script.write_text(_BROWSER_CHECK, encoding="utf-8")
    r = subprocess.run(["node", str(script)], env=dict(node_env, AISCI_UI_URL=server["url"]),
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, f"{r.stdout}\n{r.stderr}\n{server['log'].read_text()[-3000:]}"
