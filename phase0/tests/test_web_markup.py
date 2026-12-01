"""Markup accessibility of the shared DOM helpers and of the Library and Hypothesize screens, the
shared status vocabulary of badge(), and the two presentational helpers the screens use for the
demo-mode notice and the oracle chip.

Every case runs a module in the node DOM harness (tests/webui.py) and skips without node."""
from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import quote

import pytest

from webui import EL, find, find_all, requires_node, run_case, text_of

pytestmark = requires_node

WEB = Path(__file__).resolve().parents[1] / "aiscience" / "web"
SUBMIT = {"do": "submit", "target": "form"}
NEW_TAB = " (opens in new tab)"


def module_url(name: str) -> str:
    return (WEB / "js" / name).as_uri()


def inline(code: str) -> str:
    return "data:text/javascript," + quote(code)


def classes(node) -> list[str]:
    return node.get("attrs", {}).get("class", "").split()


def headings(tree) -> list[dict]:
    return [n for n in find_all(tree) if n.get("tag") in ("h1", "h2", "h3", "h4")]


# ---------------------------------------------------------------- dom.js: badge vocabulary
@pytest.mark.parametrize("status, text", [
    ("refuted", "refuted (did not replicate)"),
    ("designed", "designed (awaiting test)"),
    ("cancelling", "stopping"),
    ("interrupted", "interrupted"),
    ("promoted", "promoted"),
    ("something-new", "something-new"),
])
def test_badge_keeps_the_class_and_prints_the_shared_wording(status, text):
    r = run_case("js/dom.js", "badge", [status])
    assert classes(r["tree"]) == ["chip", f"st-{status}"]
    assert r["text"] == text


def test_badge_label_map_is_not_fooled_by_object_prototype_names():
    assert run_case("js/dom.js", "badge", ["constructor"])["text"] == "constructor"


# ---------------------------------------------------------------- dom.js: new-tab links
def test_ext_link_says_it_opens_a_new_tab():
    r = run_case("js/dom.js", "extLink", ["https://arxiv.org/abs/2001.00001", "A paper"])
    a = r["tree"]
    assert a["tag"] == "a" and a["attrs"]["target"] == "_blank" and a["attrs"]["rel"] == "noopener noreferrer"
    assert a["attrs"]["href"] == "https://arxiv.org/abs/2001.00001"
    assert text_of(find(a, "span", cls="sr-only")) == NEW_TAB
    assert text_of(a) == "A paper" + NEW_TAB


def test_ext_link_keeps_extra_attributes_but_not_over_its_safety_ones():
    r = run_case("js/dom.js", "extLink", ["https://x.org/", "x", {"class": "chip", "target": "_self", "rel": ""}])
    attrs = r["tree"]["attrs"]
    assert attrs["class"] == "chip" and attrs["target"] == "_blank" and attrs["rel"] == "noopener noreferrer"


# ---------------------------------------------------------------- dom.js: table regions
_TABLE = """
import { table } from '%s';
const cols = [{ label: 'claim', render: (d) => d.c }, { label: 'p', num: true, render: (d) => String(d.p) }];
const rows = [{ data: { c: 'A > B', p: 0.01 } }];
export const labelled = () => table(cols, rows, 'Promoted claims');
export const unlabelled = () => table(cols, rows);
export const stacked = () => table(cols.concat({ label: '', render: () => 'x' }), rows, 'Ledger', { stack: true });
"""


def test_table_wrapper_is_a_named_focusable_region():
    mod = inline(_TABLE % module_url("dom.js"))
    wrap = run_case(mod, "labelled")["tree"]
    assert classes(wrap) == ["table-wrap"]
    assert wrap["attrs"]["role"] == "region" and wrap["attrs"]["tabindex"] == "0"
    assert wrap["attrs"]["aria-label"] == "Promoted claims"
    assert find(wrap, "table") and [text_of(th) for th in find_all(wrap, "th")] == ["claim", "p"]


def test_table_without_a_label_is_named_by_its_columns():
    # Existing two-argument callers keep working and still get a keyboard-reachable, named region.
    wrap = run_case(inline(_TABLE % module_url("dom.js")), "unlabelled")["tree"]
    assert wrap["attrs"]["role"] == "region" and wrap["attrs"]["tabindex"] == "0"
    assert wrap["attrs"]["aria-label"] == "Table: claim, p"


def test_table_cells_carry_their_column_label_and_stack_is_opt_in():
    mod = inline(_TABLE % module_url("dom.js"))
    wrap = run_case(mod, "labelled")["tree"]
    assert [td["attrs"]["data-label"] for td in find_all(wrap, "td")] == ["claim", "p"]
    stacked = run_case(mod, "stacked")["tree"]
    assert classes(stacked) == ["table-wrap", "table-stack"]
    assert stacked["attrs"]["role"] == "region" and stacked["attrs"]["aria-label"] == "Ledger"
    # a column without a label prints no label in the stacked rows
    assert [td["attrs"]["data-label"] for td in find_all(stacked, "td")] == ["claim", "p", ""]


# ---------------------------------------------------------------- dom.js: demo-mode notice
def test_demo_notice_shows_only_for_the_stub_language_model():
    r = run_case("js/dom.js", "demoModeNotice", [{"llm": "stub", "embed": "stub"}])
    assert r["text"].startswith("Demo mode: no language model is connected.")
    assert '"Connect a local model (Ollama)" in phase0/README.md' in r["text"]
    hyp = run_case("js/dom.js", "demoModeNotice", [{"llm": "stub"}, {"screen": "hypothesize", "titlesOnly": True}])["text"]
    assert "Hypotheses are built from sentences copied from the papers." in hyp and "Answers are" not in hyp
    assert "titles only (no abstracts)" in hyp
    assert find(r["tree"], "button")["attrs"]["type"] == "button"
    # a neutral standing note, not a warning: amber is kept for what changes how a result reads
    assert classes(r["tree"]) == ["warning", "note", "demo-notice"] and r["tree"]["attrs"]["role"] == "note"
    for privacy in ({"llm": "custom"}, {"llm": "openai"}, {}, None):
        assert run_case("js/dom.js", "demoModeNotice", [privacy])["value"] is None, privacy


_NOTICE = """
import { demoModeNotice } from '%s';
export function mount(privacy) {
  const n = demoModeNotice(privacy);
  if (n) document.body.append(n);
  return document.body;
}
export function blocked(privacy) {
  // Every storage call throws, as in a browser with site data blocked (the harness can still dump it).
  const deny = () => { throw new Error('denied'); };
  const store = { getItem: deny, setItem: deny, removeItem: deny, _dump: () => ({}) };
  Object.defineProperty(globalThis, 'sessionStorage', { configurable: true, get: () => store });
  return mount(privacy);
}
"""


def test_demo_notice_dismissal_is_remembered_for_the_tab():
    mod = inline(_NOTICE % module_url("dom.js"))
    r = run_case(mod, "mount", [{"llm": "stub"}], actions=[{"do": "click", "target": "button"}])
    assert "Demo mode" not in text_of(r["body"])          # removed on click
    assert r["storage"]["session"] == {"aisci.demoNoticeDismissed": "1"}
    r = run_case(mod, "mount", [{"llm": "stub"}], storage={"session": {"aisci.demoNoticeDismissed": "1"}})
    assert "Demo mode" not in text_of(r["body"])


def test_demo_notice_survives_blocked_storage():
    mod = inline(_NOTICE % module_url("dom.js"))
    r = run_case(mod, "blocked", [{"llm": "stub"}])
    assert "Demo mode" in text_of(r["body"])
    r = run_case(mod, "blocked", [{"llm": "stub"}], actions=[{"do": "click", "target": "button"}])
    assert "Demo mode" not in text_of(r["body"])


# ---------------------------------------------------------------- dom.js: oracle chip
def test_oracle_chip_flags_the_placeholder_oracle():
    r = run_case("js/dom.js", "oracleChip", [{"name": "stub", "kind": "placeholder", "label": "placeholder oracle: pseudo-random"}])
    assert classes(r["tree"]) == ["chip", "oracle", "chip-warn"] and r["text"] == "placeholder oracle"
    assert r["tree"]["attrs"]["title"] == "placeholder oracle: pseudo-random"
    # the label is not a tooltip only: it is the chip's accessible description too
    assert r["tree"]["attrs"]["aria-description"] == "placeholder oracle: pseudo-random"


def test_oracle_chip_names_any_other_oracle_by_a_short_kind_label():
    r = run_case("js/dom.js", "oracleChip", [{"name": "rdkit", "kind": "cheminformatics"}])
    assert classes(r["tree"]) == ["chip", "oracle"] and r["text"] == "computed descriptors"
    assert "title" not in r["tree"]["attrs"] and "aria-description" not in r["tree"]["attrs"]
    short = {"benchmark": "benchmark function", "heuristic": "sequence heuristic",
             "cheminformatics": "computed descriptors", "physics": "structure-based score"}
    for kind, text in short.items():
        r = run_case("js/dom.js", "oracleChip", [{"name": "n", "kind": kind, "label": "full label"}])
        assert r["text"] == text and r["tree"]["attrs"]["title"] == "full label", kind
    # no known kind: the name, then the kind, then 'unknown oracle'
    assert run_case("js/dom.js", "oracleChip", [{"name": "custom-sim", "kind": "unknown"}])["text"] == "custom-sim"
    assert run_case("js/dom.js", "oracleChip", [{"kind": "lab"}])["text"] == "lab"
    assert run_case("js/dom.js", "oracleChip", [{"kind": "unknown"}])["text"] == "unknown oracle"


def test_oracle_short_labels_cover_the_servers_oracle_kinds():
    import re

    from aiscience.surface import ORACLE_LABELS
    src = (WEB / "js" / "dom.js").read_text(encoding="utf-8")
    block = re.search(r"export const ORACLE_SHORT = \{(.*?)\};", src, re.S).group(1)
    assert set(re.findall(r"^\s*(\w+):", block, re.M)) == set(ORACLE_LABELS) - {"unknown"}
    for oracle in (None, "stub", 3):
        assert run_case("js/dom.js", "oracleChip", [oracle])["value"] is None, oracle


# ---------------------------------------------------------------- library.js: bars as a list
_STATS = {"papers": 3, "categories": [{"id": "03_experiment-design", "count": 2}, {"id": "04_sim", "count": 1}],
          "sources": [{"source": "arxiv", "count": 3}], "years": [{"year": 2020, "count": 1}, {"year": 2022, "count": 2}]}
_LIB = """
import { renderLibrary } from '%s';
export async function stats() {
  const m = document.createElement('div');
  document.body.append(m);
  await renderLibrary(m).refresh();
  return m;
}
"""


def test_category_and_source_bars_are_lists():
    r = run_case(inline(_LIB % module_url("library.js")), "stats", fetch={"/corpus/stats": {"body": _STATS}})
    lists = find_all(r["tree"], "ul", cls="bars")
    assert len(lists) == 2
    cats = lists[0]
    assert [c["tag"] for c in cats["children"]] == ["li", "li"]
    assert [text_of(li) for li in cats["children"]] == ["Experiment design2", "Sim1"]
    assert find_all(r["tree"], "div", cls="bars") == []


# ---------------------------------------------------------------- library.js: year chart
def bars_of(tree):
    return find(tree, "div", cls="years")["children"]


def year_label(col) -> dict:
    return find(col, "span", cls="year-label")


def test_year_chart_fills_gaps_so_the_axis_is_linear():
    r = run_case("js/library.js", "yearChart", [[{"year": 2021, "count": 4}, {"year": 2019, "count": 2}]])
    t = r["tree"]
    chart = find(t, "div", cls="years")
    assert chart["attrs"]["role"] == "img"
    assert chart["attrs"]["aria-label"] == "Papers by year, 2019-2021, peak 2021 with 4"
    cols = bars_of(t)
    assert [c["attrs"]["title"] for c in cols] == ["2019: 2 papers", "2020: 0 papers", "2021: 4 papers"]
    assert [find(c, "i")["attrs"]["style"] for c in cols] == ["height: 50%;", "height: 0%;", "height: 100%;"]
    details = find(t, "details")
    assert text_of(find(details, "summary")) == "Show as table"
    wrap = find(details, cls="table-wrap")
    assert wrap["attrs"]["role"] == "region" and wrap["attrs"]["aria-label"]
    body_rows = find(wrap, "tbody")["children"]
    assert [[text_of(td) for td in tr["children"]] for tr in body_rows] == [["2019", "2"], ["2020", "0"], ["2021", "4"]]


def test_year_chart_labels_every_fifth_year_and_the_ends():
    years = [{"year": y, "count": 1} for y in range(2001, 2013)]
    cols = bars_of(run_case("js/library.js", "yearChart", [years])["tree"])
    shown = [text_of(year_label(c)) for c in cols
             if "visibility" not in year_label(c).get("attrs", {}).get("style", "")]
    assert shown == ["2001", "2005", "2010", "2012"]
    assert len(cols) == 12                     # every year still has its column and its label text


def test_year_chart_mutes_future_dated_years():
    # The harness clock starts on 2026-01-01, so 2027 is in the future and 2026 is not.
    r = run_case("js/library.js", "yearChart", [[{"year": 2025, "count": 3}, {"year": 2027, "count": 1}]])
    cols = bars_of(r["tree"])
    assert [("future" in classes(c)) for c in cols] == [False, False, True]
    assert "future-dated record: check metadata" in cols[2]["attrs"]["title"].lower()
    assert classes(find(cols[2], "i")) == ["future"] and "opacity" not in find(cols[2], "i")["attrs"]["style"]
    assert "future" not in cols[1]["attrs"]["title"].lower()
    # the lighter bar is explained once, only when there is one
    assert text_of(find(r["tree"], "p", cls="year-legend")) == "Lighter bar: dated in the future, check the record."
    r = run_case("js/library.js", "yearChart", [[{"year": 2024, "count": 3}, {"year": 2025, "count": 1}]])
    assert find_all(r["tree"], "p", cls="year-legend") == []


def test_year_chart_groups_the_sparse_early_years_into_one_column():
    years = [{"year": 1982, "count": 1}, {"year": 1990, "count": 2}, {"year": 2010, "count": 3},
             {"year": 2020, "count": 400}, {"year": 2021, "count": 1000}]
    r = run_case("js/library.js", "yearChart", [years])
    chart = find(r["tree"], "div", cls="years")
    cols = chart["children"]
    # 1982..2010 hold less than 1% of the peak: one leading column, then 2020 and 2021
    assert [text_of(year_label(c)) for c in cols] == ["≤ 2010", "2020", "2021"]
    assert cols[0]["attrs"]["title"] == "2010 and earlier: 6 papers" and "early" in classes(cols[0])
    assert chart["attrs"]["aria-label"] == "Papers by year, 6 up to 2010, then 2020-2021, peak 2021 with 1,000"
    # the count sits above the peak (which is also the last bar)
    assert [text_of(b) for b in find_all(chart, "b", cls="year-count")] == ["1,000"]
    # the table keeps every year
    body = find(find(r["tree"], "details"), "tbody")["children"]
    assert [text_of(tr["children"][0]) for tr in body] == ["1982", "1990", "2010", "2020", "2021"]


def test_year_chart_does_not_fill_an_absurd_span():
    r = run_case("js/library.js", "yearChart", [[{"year": 1, "count": 1}, {"year": 2024, "count": 5}]])
    assert len(bars_of(r["tree"])) == 2


def test_year_chart_without_usable_years_is_an_empty_box():
    r = run_case("js/library.js", "yearChart", [[{"year": None, "count": 1}, None, {"year": "n/a"}]])
    assert classes(r["tree"]) == ["empty"] and r["text"] == "No year data."


# ---------------------------------------------------------------- library.js: hits and search
def test_hit_card_link_says_it_opens_a_new_tab():
    r = run_case("js/library.js", "hitCard", [{"title": "T", "url": "https://arxiv.org/abs/1"}])
    a = find(find(r["tree"], "h3"), "a")
    assert text_of(find(a, "span", cls="sr-only")) == NEW_TAB


def test_hit_card_shows_the_retrieval_score_when_there_is_no_relevance():
    # /corpus/search no longer runs the LLM relevance step: relevance is null, score is the fused score.
    # The score is not printed on screen: it is the rank's title and visually hidden text.
    r = run_case("js/library.js", "hitCard", [{"title": "T", "relevance": None, "score": 0.0328}, {"rank": 1}])
    assert text_of(find(r["tree"], "span", cls="sr-only")).strip() == "Retrieval score 0.033."
    assert find(r["tree"], "span", cls="hit-rank")["attrs"]["title"] == "Retrieval score 0.033"
    assert "relevance" not in r["text"]
    # A stored relevance is not shown either
    r = run_case("js/library.js", "hitCard", [{"title": "T", "relevance": 7.5, "score": 0.0328}])
    assert "7.5/10" not in r["text"] and "relevance" not in r["text"] and "Retrieval score 0.033" in r["text"]


def _search(hits, **kw):
    return run_case("js/library.js", "renderLibrary", [EL],
                    fetch={"/corpus/stats": {"body": {}}, "/corpus/search": {"body": {"hits": hits}}},
                    actions=[{"do": "input", "target": "input[name=q]", "value": "battery"}, SUBMIT], **kw)


def test_library_results_start_with_an_h2_and_announce_the_count():
    r = _search([{"title": "A", "url": "https://x.org/a"}, {"title": "B"}])
    mount = r["args"][0]
    section = find(mount, "section", cls="section")
    hs = headings(section)
    assert hs[0]["tag"] == "h2" and text_of(hs[0]) == "2 papers for “battery”"
    assert [h["tag"] for h in hs[1:]] == ["h3", "h3"]
    assert text_of(find(r["body"], "span", role="status")) == "Showing the 2 closest papers"
    assert r["fetches"][-1]["path"].endswith("/corpus/search?q=battery&k=10")


def test_library_no_match_is_said_in_the_status_and_the_results():
    r = _search([])
    mount = r["args"][0]
    assert text_of(find(find(mount, "section", cls="section"), "h2")) == "0 papers for “battery”"
    assert text_of(find(mount, cls="empty")) == "No matching papers."
    assert text_of(find(r["body"], "span", role="status")) == "No matching papers."


def test_library_never_asks_for_more_than_the_server_cap():
    # No result-count field: 10 first, then 'Show 10 more' up to SEARCH_MAX_K, the cap of
    # GET /corpus/search (a larger k is a 422).
    r = run_case("js/library.js", "renderLibrary", [EL], fetch={"/corpus/stats": {"body": {}}})
    assert find_all(r["args"][0], "input", name="k") == []
    assert run_case("js/library.js", "SEARCH_MAX_K")["value"] == 30
    page = {"hits": [{"title": f"P{i}"} for i in range(30)]}
    more = {"do": "click", "target": "button.more-hits"}
    r = run_case("js/library.js", "renderLibrary", [EL], fetch={"/corpus/stats": {"body": {}}, "/corpus/search": {"body": page}},
                 actions=[{"do": "input", "target": "input[name=q]", "value": "x"}, SUBMIT, more, more])
    ks = [int(f["path"].split("k=")[1].split("&")[0]) for f in r["fetches"] if "/corpus/search" in f["path"]]
    assert ks == [10, 20, 30] and find_all(r["args"][0], "button", cls="more-hits") == []


# ---------------------------------------------------------------- hypothesize.js
LONG = ("Selective covalent inhibition of the kinase hinge region with an acrylamide warhead improves "
        "selectivity without loss of potency across the panel")


def test_hypothesis_card_always_has_an_h3():
    r = run_case("js/hypothesize.js", "hypothesisCard", [{"statement": "Short claim"}, {"$set": []}])
    assert text_of(find(r["tree"], "h3")) == "Short claim"
    assert find_all(r["tree"], "p", cls="statement") == []


def test_long_hypothesis_is_its_h3_once():
    assert len(LONG) > 120
    r = run_case("js/hypothesize.js", "hypothesisCard", [{"statement": LONG}, {"$set": []}])
    assert text_of(find(r["tree"], "h3")) == LONG
    assert text_of(r["tree"]).count(LONG) == 1                       # not repeated under the heading


def test_support_link_says_it_opens_a_new_tab():
    r = run_case("js/hypothesize.js", "supportLink", ["2001.00001"])
    a = r["tree"]
    assert a["tag"] == "a" and classes(a) == ["ref"] and a["attrs"]["target"] == "_blank"
    assert a["attrs"]["href"] == "https://arxiv.org/abs/2001.00001"
    assert text_of(a) == "2001.00001" + NEW_TAB
    assert run_case("js/hypothesize.js", "supportLink", ["not-an-id"])["tree"]["tag"] == "span"


def test_hypothesize_results_start_with_an_h2():
    hyps = [{"statement": "H one", "score": 0.5}, {"statement": LONG, "score": 0.4}]
    r = run_case("js/hypothesize.js", "renderHypothesize", [EL],
                 fetch={"POST /hypothesize": {"body": {"goal": "G1", "hypotheses": hyps}}},
                 actions=[{"do": "input", "target": "textarea", "value": "G1"}, SUBMIT])
    out = find(r["args"][0], "section", cls="section")
    hs = headings(out)
    assert hs[0]["tag"] == "h2" and [h["tag"] for h in hs[1:]] == ["h3", "h3"]
    assert json.dumps(hs[0]).count("G1") == 1


# ---------------------------------------------------------------- dom.js: empty box, reduced motion
_EMPTY = """
import { emptyBox, prefersReducedMotion, reducedMotion } from '%s';
export const plain = () => emptyBox('Nothing yet.');
export const drawn = () => emptyBox('Nothing yet.', () => {});
export const motion = () => ({ live: prefersReducedMotion(), once: reducedMotion });
"""


def test_empty_box_takes_a_48_px_animation_host():
    mod = inline(_EMPTY % module_url("dom.js"))
    plain = run_case(mod, "plain")["tree"]
    assert classes(plain) == ["empty"] and text_of(plain) == "Nothing yet."
    drawn = run_case(mod, "drawn")["tree"]
    host = drawn["children"][0]
    assert host["attrs"]["class"] == "lx lx-48" and host["attrs"]["aria-hidden"] == "true"
    assert text_of(drawn) == "Nothing yet."


def test_prefers_reduced_motion_reads_the_setting():
    mod = inline(_EMPTY % module_url("dom.js"))
    assert run_case(mod, "motion")["value"] == {"live": False, "once": False}
    on = run_case(mod, "motion", media={"(prefers-reduced-motion: reduce)": True})["value"]
    assert on == {"live": True, "once": True}
