"""The About screen and its wiring.

- js/about.js under the node harness: the trust notice and the demo-mode note before the
  three-column 'What is running' table (plain labels, effective values, what stays local), the
  config lines, the Data section (corpus file and counts, abstracts, data directory, the run log,
  a link to the Library), recent activity from GET /log under the line on what the run log keeps
  (newest first, short local time with the full time kept, rows past the eighth behind a phone-only
  'Show N more') and the command-line list in a closed disclosure.
- index.html: an 'About' nav item, a one-line description under every nav item, #status-chip is a
  link to #about, and the banner says the page retries and keeps what was typed.
- app.js in a real browser (skips without node, the global playwright package or its browser):
  #about routes to the screen, the status chip leads there, and 'app:refresh' without a screen key
  re-fetches the screen showing."""
from __future__ import annotations

import datetime as dt
import re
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
def component_rows(tree) -> list[list[str]]:
    """The body rows of the components table: [label, running, leaves this machine]."""
    region = find(tree, role="region", aria_label="What is running")
    out = []
    for tr in find_all(find(region, "tbody"), "tr"):
        tds = find_all(tr, "td")
        out.append([text_of(find(tds[0], "span", cls="comp-label")), text_of(tds[1]), text_of(tds[2])])
    return out


@requires_node
def test_about_names_what_is_running_in_plain_words():
    r = about()
    text = text_of(r["tree"])
    for label in LABELS:
        assert label in text
    assert "stub (requested llm)" in text                  # the effective claim check, and what was asked
    assert HEALTH["config"] in text
    assert "papers.json" in text and ".aiscience" in text
    assert 'To use your own papers, set AISCI_CORPUS (see "Use your own papers" in the README).' in text
    assert [text_of(h) for h in find_all(r["tree"], "h2")] == ["What is running", "Data", "Recent activity",
                                                              "Command line"]
    assert "Show the raw configuration" in text              # the raw line sits in a disclosure
    assert "No language model is connected" in text         # demo mode, said in words


@requires_node
def test_the_trust_notice_comes_first_then_demo_mode_then_the_table():
    r = about()
    sec = find_all(r["tree"], "section", cls="section")[0]
    stack = find(sec, "div", cls="stack")
    kids = [c for c in stack["children"] if isinstance(c, dict)]
    assert "warning" in kids[0]["attrs"]["class"] and "calm" in kids[0]["attrs"]["class"]
    assert text_of(find(kids[0], "b")) == "Nothing is sent off this machine."
    assert text_of(kids[0]).endswith("All 6 components below run locally.")
    assert kids[1]["attrs"]["class"] == "warning note demo-about"
    regions = [i for i, k in enumerate(kids) if k.get("attrs", {}).get("role") == "region"]
    assert regions and regions[0] > 1                        # the table follows both notices
    # the raw configuration closes the section, one code line per ' | ' part
    raw = find(kids[-1], "details", cls="raw-config")
    cfg = {**HEALTH, "config": "llm=stub (offline) | embed=stub | corpus=papers.json"}
    r = about(health=cfg)
    lines = [text_of(c) for c in find_all(find(r["tree"], "details", cls="raw-config"), "code")]
    assert lines == ["llm=stub (offline)", "embed=stub", "corpus=papers.json"]
    assert raw


@requires_node
def test_the_components_table_has_three_columns_and_says_what_stays_local():
    r = about()
    region = find(r["tree"], role="region", aria_label="What is running")
    assert [text_of(th) for th in find_all(region, "th")] == ["Component", "Running", "Leaves this machine"]
    assert "sends data off this machine" in text_of(find(region, "caption")).lower()
    rows = component_rows(r["tree"])
    assert rows == [
        ["Language model", "stubbuilt-in stand-in, no model", "no"],
        ["Embeddings", "stubbuilt-in stand-in, no model", "no"],
        ["Claim check", "stub (requested llm)built-in stand-in, no model", "no (runs on this machine)"],
        ["Reranker", "off", "no (runs on this machine)"],
        ["Vector store", "local", "no"],
        ["Oracle", "stubbuilt-in stand-in, no model", "no (runs on this machine)"]]
    assert "the simulator that scores candidates in Research" in text_of(region)
    assert "not reported by the server" not in text_of(r["tree"])
    # a side the payload does not flag prints '—' with a footnote
    privacy = {k: v for k, v in HEALTH["privacy"].items() if k != "embed_external"}
    r = about(health={**HEALTH, "privacy": privacy})
    assert component_rows(r["tree"])[1][2] == "—"
    assert "— not reported by the server" in text_of(r["tree"])


@requires_node
def test_about_says_which_side_sends_data_off_the_machine():
    privacy = {**HEALTH["privacy"], "external": True, "embed_external": True, "embed": "api", "verify": "llm",
               "verify_requested": "llm"}
    r = about(health={**HEALTH, "privacy": privacy})
    notice = find(r["tree"], "div", cls="warn")
    assert text_of(find(notice, "b")) == "Data leaves this machine: embeddings."
    rows = component_rows(r["tree"])
    assert ["Embeddings", "api", "yes"] in rows and ["Language model", "stubbuilt-in stand-in, no model", "no"] in rows
    assert ["Claim check", "llm", "no"] in rows             # an LLM claim check follows the LLM's flag
    yes = find(find(r["tree"], role="region", aria_label="What is running"), "span", cls="chip-warn")
    assert text_of(yes) == "yes"


@requires_node
def test_the_data_section_lists_the_corpus_and_links_to_the_library():
    r = about()
    data = find_all(r["tree"], "section", cls="section")[1]
    grid = find(data, "dl", cls="dl-grid")
    terms = [text_of(d) for d in find_all(grid, "dt")]
    values = [text_of(d) for d in find_all(grid, "dd")]
    assert terms == ["Corpus file", "Papers", "Passages", "Abstracts", "Data directory", "Run log"]
    assert values == ["papers.json", "3", "9", "—", ".aiscience", "kept in the data directory"]
    assert find(data, "a", href="#library") and "Browse the corpus in Library" in text_of(data)
    assert find(data, "div", cls="data-more")
    r = about(health={**HEALTH, "corpus": {**HEALTH["corpus"], "titles_only": True}})
    values = [text_of(d) for d in find_all(find(r["tree"], "dl", cls="dl-grid"), "dd")]
    assert values[3].startswith("not included in this copy")
    r = about(health={**HEALTH, "corpus": {**HEALTH["corpus"], "titles_only": False}})
    assert [text_of(d) for d in find_all(find(r["tree"], "dl", cls="dl-grid"), "dd")][3] == "included"


@requires_node
def test_recent_activity_is_the_run_log_newest_first_in_local_time():
    r = about()
    assert [f for f in r["fetches"] if "/log" in str(f)], r["fetches"]
    region = find(r["tree"], role="region", aria_label="Recent activity")
    rows = [[text_of(td) for td in find_all(tr, "td")] for tr in find_all(region, "tr")][1:]
    assert [row[1] for row in rows] == ["Question answered", "Corpus indexed"]
    assert rows[0][2] == "which catalyst? grounding 1.00"
    assert rows[1][2] == "papers 3 passages 9"               # key=number pairs read as words
    # local time: the harness's node inherits this process's TZ; the full date is the title and
    # visually hidden text, the visible time is short
    when = find_all(find(region, "tbody"), "td")[0]
    full = text_of(find(when, "span", cls="sr-only"))
    assert str(dt.datetime.fromtimestamp(TS + 60).year) in full
    shown = find(when, "span", aria_hidden="true")
    assert shown["attrs"]["title"] == full
    assert "shrink" in when["attrs"]["class"].split()
    assert "Showing the latest" not in text_of(r["tree"])


@requires_node
def test_short_times_name_today_and_yesterday():
    now = 1767268800000                                       # 2026-01-01T12:00:00Z
    local = dt.datetime.fromtimestamp(now / 1000)
    hm = lambda t: dt.datetime.fromtimestamp(t).strftime("%H:%M")  # noqa: E731
    assert run_case("js/about.js", "shortTime", [now / 1000, now])["value"] == f"Today {hm(now / 1000)}"
    y = (local - dt.timedelta(days=1)).timestamp()
    assert run_case("js/about.js", "shortTime", [y, now])["value"] == f"Yesterday {hm(y)}"
    old = (local - dt.timedelta(days=400)).timestamp()
    v = run_case("js/about.js", "shortTime", [old, now])["value"]
    assert str(dt.datetime.fromtimestamp(old).year) in v and v.endswith(hm(old))


@requires_node
def test_a_full_page_of_activity_says_how_to_see_more():
    from aiscience.cli import _COMMANDS
    rows = [{"ts": TS + i, "event": "ask", "summary": f"q{i}"} for i in range(20)]
    r = about(fetch={"/log?n=20": {"status": 200, "body": rows}})
    text = text_of(r["tree"])
    assert "Showing the latest 20 entries. aiscience log -n 100 prints more." in text
    assert "log" in _COMMANDS
    # rows past the eighth are marked for the phone layout, behind one 'Show 12 more' button
    region = find(r["tree"], role="region", aria_label="Recent activity")
    body_rows = find_all(find(region, "tbody"), "tr")
    assert ["activity-extra" in tr["attrs"].get("class", "") for tr in body_rows] == [False] * 8 + [True] * 12
    more = find(r["tree"], "button", cls="activity-more")
    assert text_of(more) == "Show 12 more" and more["attrs"]["aria-expanded"] == "false"


@requires_node
def test_the_run_log_note_sits_under_the_activity_heading():
    r = about()
    sec = find_all(r["tree"], "section", cls="section")[2]
    assert text_of(find(sec, "h2")) == "Recent activity"
    note = find(sec, "p", cls="run-log-note")
    assert text_of(note) == ("Questions, goals and reviews are saved in the run log in the data directory "
                             "on this machine.")
    # a short log has no 'Show more' and no extra rows
    assert find_all(r["tree"], "button", cls="activity-more") == []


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
    # the kept settings say when they were last reported
    stale = find(after["tree"], "p", cls="stale-health")
    assert re.fullmatch(r"Last reported at \d\d:\d\d; the server is not answering now\.", text_of(stale))
    # and the next good payload removes that line
    again = run_case(mount(refresh=False), "mount", [EL], actions=[
        {"do": "event", "target": "document", "type": "health:update", "detail": HEALTH},
        {"do": "event", "target": "document", "type": "health:update", "detail": None},
        {"do": "event", "target": "document", "type": "health:update", "detail": HEALTH}])
    assert find_all(again["tree"], "p", cls="stale-health") == []
    # a failed /health before any payload says so instead of waiting forever
    failed = run_case(mount(refresh=False), "mount", [EL], actions=[
        {"do": "event", "target": "document", "type": "health:update", "detail": None}])
    assert "has not reported its settings yet" in text_of(failed["tree"])


@requires_node
def test_the_command_line_list_names_only_commands_the_cli_has():
    from aiscience.cli import _COMMANDS
    r = about()
    details = find(r["tree"], "details", cls="cli-more")
    assert "open" not in details["attrs"]
    assert text_of(find(details, "summary")) == "More on the command line (5 commands)"
    listed = [text_of(c).removeprefix("aiscience ") for c in find_all(find(details, "dl", cls="cli"), "dt")]
    assert listed == ["discover", "campaign", "federated", "review", "log"]
    assert set(listed) <= set(_COMMANDS)
    # `review` is listed only once the command line has it
    assert ("review" in listed) == ("review" in _COMMANDS)
    # flags are code; a hyphenated word is not
    codes = [text_of(c) for c in find_all(find(details, "dl", cls="cli"), "code")]
    assert "--list" in codes and "-n" in codes and "-silico" not in codes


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
    assert p.nodes[banner + 1][0] == "span"
    assert p.text[banner + 1].strip() == "Cannot reach the server. Checking again every 5 seconds; your text is kept."
    # and a button that checks again at once
    assert p.nodes[banner + 2] == ("button", {"type": "button", "id": "banner-retry", "class": "link"})
    assert p.text[banner + 2].strip() == "Try now"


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
