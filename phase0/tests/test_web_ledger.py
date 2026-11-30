"""The ledger table: js/ledger.js ledgerView under the node harness.

The default filter is 'promoted' when there are promoted entries; the filter follows the
'#knowledge/<filter>' hash; a text filter, a domain select, sortable p / effect / round headers,
50 rows at a time with 'Show 50 more'; a Details row per entry; the oracle column through
oracleChip; review controls on promoted rows joined with GET /reviews and an 'awaiting review'
chip; the status and op legends; an empty ledger links to #research."""
from __future__ import annotations

from webui import find, find_all, js_fn, requires_node, run_case, text_of

pytestmark = requires_node

STUB = {"name": "stub", "kind": "placeholder", "label": "placeholder oracle: pseudo-random", "assumed": False}
PEP = {"name": "peptide", "kind": "heuristic", "label": "sequence heuristic", "assumed": False}
STATUSES = ["promoted", "supported", "unsupported", "refuted", "designed"]


def entry(i: int, status: str = "unsupported", **kw) -> dict:
    e = {"id": f"h:{i:012x}", "statement": f"cand{i} > base{i} on quality in chemistry",
         "status": status, "p": None if status == "designed" else round(0.9 - i * 0.007, 4),
         "holdout_p": None, "effect": round((i % 7) * 0.1 - 0.3, 2), "round": i % 4, "op": "domain",
         "domain": "chemistry", "claim": None, "oracle": None if status == "designed" else STUB,
         "n": 0 if status == "designed" else 6, "design_hash": f"d{i:06x}", "parent": None,
         "notes": [], "supporting": [], "created": 1767268800.0 + i, "bh_significant": None}
    e.update(kw)
    return e


def ledger(entries) -> dict:
    counts = {s: sum(e["status"] == s for e in entries) for s in STATUSES}
    counts["total"] = len(entries)
    return {"counts": counts, "entries": entries}


def many(n=120) -> list:
    return [entry(i, STATUSES[i % 5]) for i in range(n)]


def view(led, *args, fetch=None, **kw):
    return run_case("js/ledger.js", "ledgerView", [led, *args], fetch=fetch or {}, **kw)


def data_rows(tree) -> list:
    return [tr for tr in find_all(tree, "tr") if "data-id" in tr.get("attrs", {})]


def ids(tree) -> list:
    return [tr["attrs"]["data-id"] for tr in data_rows(tree)]


def pressed(tree) -> list:
    return [b["attrs"]["data-status"] for b in find_all(tree, "button", aria_pressed="true")]


def reviews_body(latest=None):
    return {"GET /reviews": {"status": 200, "body": {"latest": latest or {}, "awaiting_review": 0}}}


# ---------------------------------------------------------------- default filter, legends
def test_default_filter_is_promoted_when_the_ledger_has_promoted_entries():
    led = ledger(many(20))
    r = view(led, fetch=reviews_body())
    assert pressed(r["tree"]) == ["promoted"]
    assert {e["status"] for e in led["entries"] if e["id"] in ids(r["tree"])} == {"promoted"}
    assert len(ids(r["tree"])) == 4


def test_default_filter_is_all_without_promoted_entries():
    led = ledger([entry(i, "unsupported") for i in range(3)])
    r = view(led)
    assert pressed(r["tree"]) == ["all"] and len(ids(r["tree"])) == 3
    assert not any(f["path"] == "/reviews" for f in r["fetches"])     # nothing to review


def test_status_and_op_legends_and_no_pending_review_intro():
    r = view(ledger([entry(1)]))
    assert ("promoted = BH-significant and replicated (in silico) · unsupported = not significant yet · "
            "refuted = did not replicate · designed = pre-registered, untested") in r["text"]
    assert "evolve / refine = derived from an earlier claim" in r["text"]
    assert "pending human review" not in r["text"]
    legend = r["text"].index("promoted = BH-significant")
    chips = r["text"].index("all 1")
    assert legend < chips                                         # the legend sits above the chips


def test_empty_ledger_links_to_research():
    r = view({"counts": {"total": 0}, "entries": []})
    link = find(find(r["tree"], cls="empty"), "a")
    assert link["attrs"]["href"] == "#research" and text_of(link) == "Start a research run"


# ---------------------------------------------------------------- the hash
def test_the_hash_selects_the_filter():
    r = view(ledger(many(20)), url="http://localhost:8080/#knowledge/refuted", fetch=reviews_body())
    assert pressed(r["tree"]) == ["refuted"]
    assert ids(r["tree"]) and all(i % 5 == 3 for i in (int(x[2:], 16) for x in ids(r["tree"])))


def test_an_explicit_filter_argument_wins_and_a_bad_one_falls_back():
    led = ledger(many(20))
    assert pressed(view(led, {"filter": "designed"}, fetch=reviews_body())["tree"]) == ["designed"]
    assert pressed(view(led, {"filter": "nonsense"}, fetch=reviews_body())["tree"]) == ["promoted"]


def test_a_route_argument_string_is_the_filter_when_the_hash_names_none():
    # knowledge.js passes the raw '#knowledge/<arg>' route argument as the second argument
    led = ledger(many(20))
    assert pressed(view(led, "refuted", fetch=reviews_body())["tree"]) == ["refuted"]
    assert pressed(view(led, "nonsense", fetch=reviews_body())["tree"]) == ["promoted"]
    assert pressed(view(led, "", fetch=reviews_body())["tree"]) == ["promoted"]


def test_the_live_knowledge_hash_wins_over_a_route_argument_string():
    # A filter chosen on the screen rewrites the hash; a later refresh (same route argument) keeps it.
    led = ledger(many(20))
    r = view(led, "refuted", url="http://localhost:8080/#knowledge/supported", fetch=reviews_body())
    assert pressed(r["tree"]) == ["supported"]

def test_choosing_a_filter_rewrites_the_knowledge_hash_only():
    led = ledger(many(20))
    r = view(led, url="http://localhost:8080/#knowledge", fetch=reviews_body(), actions=[
        {"do": "click", "target": 'button[data-status="supported"]'}])
    assert pressed(r["tree"]) == ["supported"]
    probe = view(led, url="http://localhost:8080/#knowledge", fetch=reviews_body(), actions=[
        {"do": "click", "target": 'button[data-status="supported"]'},
        {"do": "event", "target": "document", "type": "probe"}],
        imports=["data:text/javascript,document.addEventListener('probe', () => "
                 "document.body.setAttribute('data-hash', location.hash));"])
    assert probe["body"]["attrs"]["data-hash"] == "#knowledge/supported"
    other = view(led, url="http://localhost:8080/#research", fetch=reviews_body(), actions=[
        {"do": "click", "target": 'button[data-status="supported"]'},
        {"do": "event", "target": "document", "type": "probe"}],
        imports=["data:text/javascript,document.addEventListener('probe', () => "
                 "document.body.setAttribute('data-hash', location.hash));"])
    assert other["body"]["attrs"]["data-hash"] == "#research"


# ---------------------------------------------------------------- paging, text, domain, sort
def test_fifty_rows_then_show_more():
    led = ledger(many(120))
    r = view(led, {"filter": "all"}, fetch=reviews_body())
    assert len(ids(r["tree"])) == 50
    more = find(r["tree"], "button", data_more="")
    assert text_of(more) == "Show 50 more (70 remaining)"
    r = view(led, {"filter": "all"}, fetch=reviews_body(), actions=[{"do": "click", "target": "button[data-more]"}])
    assert len(ids(r["tree"])) == 100
    assert text_of(find(r["tree"], "button", data_more="")) == "Show 20 more (20 remaining)"
    r = view(led, {"filter": "all"}, fetch=reviews_body(), actions=[{"do": "click", "target": "button[data-more]"}] * 2)
    assert len(ids(r["tree"])) == 120 and find_all(r["tree"], "button", data_more="") == []


def test_text_filter_narrows_rows():
    led = ledger(many(120))
    r = view(led, {"filter": "all"}, fetch=reviews_body(),
             actions=[{"do": "input", "target": 'input[name="ledger-text"]', "value": "CAND11 "}])
    assert ids(r["tree"]) == [f"h:{i:012x}" for i in (11, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119)]
    assert "11 of 11 matching entries shown." in r["text"]


def test_domain_select_appears_with_two_domains_and_filters():
    entries = [entry(1), entry(2, domain="materials"), entry(3, domain="materials")]
    r = view(ledger(entries), actions=[{"do": "input", "target": 'select[name="ledger-domain"]', "value": "materials"}])
    assert ids(r["tree"]) == ["h:000000000002", "h:000000000003"]
    assert find_all(view(ledger([entry(1), entry(2)]))["tree"], "select") == []


def test_sorting_by_p_ascending_then_descending_with_untested_last():
    entries = [entry(1, p=0.5), entry(2, "designed"), entry(3, p=0.01), entry(4, p=0.2)]
    r = view(ledger(entries), actions=[{"do": "click", "target": 'button[data-sort="p"]'}])
    assert ids(r["tree"]) == ["h:000000000003", "h:000000000004", "h:000000000001", "h:000000000002"]
    th = [t for t in find_all(r["tree"], "th") if find_all(t, "button", data_sort="p")][0]
    assert th["attrs"]["aria-sort"] == "ascending"
    assert all("aria-sort" not in t["attrs"] for t in find_all(r["tree"], "th") if t is not th)
    r = view(ledger(entries), actions=[{"do": "click", "target": 'button[data-sort="p"]'}] * 2)
    assert ids(r["tree"]) == ["h:000000000001", "h:000000000004", "h:000000000003", "h:000000000002"]
    th = [t for t in find_all(r["tree"], "th") if find_all(t, "button", data_sort="p")][0]
    assert th["attrs"]["aria-sort"] == "descending"
    for key in ("effect", "round"):
        assert find_all(r["tree"], "button", data_sort=key)


# ---------------------------------------------------------------- details
def test_details_row_shows_the_stored_fields(monkeypatch):
    monkeypatch.setenv("TZ", "UTC")     # createdText formats local time; pin it for the node subprocess
    e = entry(7, "promoted", n=12, design_hash="abc123", parent="h:000000000001",
              notes=["refined from h:000000000001", "replicates 6 -> 12"],
              supporting=["2401.00001", "doi:10.1000/xyz#1", "https://example.org/p", "javascript:alert(1)", "smith2020"])
    r = view(ledger([entry(1), e]), {"filter": "all"}, fetch=reviews_body(),
             actions=[{"do": "click", "target": 'button[data-details="h:000000000007"]'}])
    detail = find(r["tree"], "tr", cls="detail")
    text = text_of(detail)
    assert "n per arm" not in text      # e.n is the total over every arm and control, not per arm
    for s in ("total samples", "12", "pre-registered design", "abc123", "refined from h:000000000001",
              "replicates 6 -> 12", "created", "2026-01-01"):
        assert s in text
    parent = find(detail, "a", data_parent="h:000000000001")
    assert parent["attrs"]["href"] == "#knowledge/entry/h%3A000000000001"
    hrefs = [a["attrs"]["href"] for a in find_all(detail, "a") if a["attrs"].get("target") == "_blank"]
    assert hrefs == ["https://arxiv.org/abs/2401.00001", "https://doi.org/10.1000/xyz%231", "https://example.org/p"]
    assert "javascript:alert(1)" in text and "smith2020" in text
    button = find(r["tree"], "button", data_details="h:000000000007")
    assert button["attrs"]["aria-expanded"] == "true" and button["attrs"]["aria-controls"] == detail["attrs"]["id"]


def test_a_lapsed_promoted_entry_is_marked_next_to_its_badge_and_in_details():
    note = "no longer BH-significant over the whole stream"
    led = ledger([entry(1, "promoted", bh_significant=False), entry(2, "promoted", bh_significant=True),
                  entry(3, "promoted", bh_significant=None)])
    r = view(led, {"filter": "all"}, fetch=reviews_body(), actions=[
        {"do": "click", "target": f'button[data-details="h:00000000000{i}"]'} for i in (1, 2, 3)])
    rows = {tr["attrs"]["data-id"]: tr for tr in data_rows(r["tree"])}
    assert note in text_of(rows["h:000000000001"])
    assert note not in text_of(rows["h:000000000002"]) and note not in text_of(rows["h:000000000003"])
    details = [text_of(d) for d in find_all(r["tree"], "tr", cls="detail")]
    assert len(details) == 3
    assert note in details[0] and note not in details[1] and note not in details[2]


def test_details_toggles_closed():
    r = view(ledger([entry(1), entry(2)]), actions=[{"do": "click", "target": 'button[data-details="h:000000000001"]'}] * 2)
    assert find_all(r["tree"], "tr", cls="detail") == []
    assert find(r["tree"], "button", data_details="h:000000000001")["attrs"]["aria-expanded"] == "false"


def test_parent_link_filters_to_the_parent_entry():
    child = entry(2, parent="h:000000000001")
    r = view(ledger([entry(1), child, entry(3)]), url="http://localhost:8080/#knowledge/all", actions=[
        {"do": "click", "target": 'button[data-details="h:000000000002"]'},
        {"do": "click", "target": 'a[data-parent="h:000000000001"]'}])
    assert ids(r["tree"]) == ["h:000000000001"]
    assert pressed(r["tree"]) == []
    assert "Showing entry h:000000000001 only." in r["text"]
    assert find_all(r["tree"], "tr", cls="detail")                 # its details open with it
    r = view(ledger([entry(1), child]), url="http://localhost:8080/#knowledge/entry/h%3A000000000002")
    assert ids(r["tree"]) == ["h:000000000002"]


# ---------------------------------------------------------------- oracle column
def test_placeholder_oracle_column_shows_even_when_constant():
    r = view(ledger([entry(1), entry(2)]))
    assert "oracle" in [text_of(t) for t in find_all(r["tree"], "th")]
    assert [text_of(c) for c in find_all(r["tree"], "span", cls="chip-warn")] == ["placeholder oracle"] * 2


def test_a_constant_real_oracle_hides_the_column_and_a_mix_shows_it():
    r = view(ledger([entry(1, oracle=PEP), entry(2, oracle=PEP)]))
    assert "oracle" not in [text_of(t) for t in find_all(r["tree"], "th")]
    r = view(ledger([entry(1, oracle=PEP), entry(2, oracle=STUB)]))
    assert "oracle" in [text_of(t) for t in find_all(r["tree"], "th")]


def test_claim_cell_renders_from_the_structured_claim():
    claim = {"arms": ["CCO"], "controls": ["CC"], "objective": "quality", "domain": "chemistry", "replicates": 6}
    r = view(ledger([entry(1, claim=claim, statement="free text")]))
    cell = find(r["tree"], "span", cls="claim")
    assert [text_of(c) for c in find_all(cell, "code")][:2] == ["CCO", "CC"]


def test_effect_is_signed_and_an_opposite_result_is_marked():
    led = ledger([entry(1, p=0.97, effect=-0.3), entry(2, p=0.4, effect=0.1), entry(3, p=0.5, effect=-0.001)])
    r = view(led, {"filter": "all"}, fetch=reviews_body())
    rows = {tr["attrs"]["data-id"]: text_of(tr) for tr in data_rows(r["tree"])}
    assert "-0.30" in rows["h:000000000001"] and "opposite direction observed" in rows["h:000000000001"]
    assert "+0.10" in rows["h:000000000002"] and "opposite direction observed" not in rows["h:000000000002"]
    assert "-0.00" not in rows["h:000000000003"] and "0.00" in rows["h:000000000003"]

# ---------------------------------------------------------------- reviews
def promoted_ledger():
    return ledger([entry(1, "promoted"), entry(2, "promoted"), entry(3, "unsupported")])


def test_promoted_rows_get_review_controls_joined_by_id():
    rec = {"entry_id": "h:000000000002", "decision": "approved", "note": "ok", "reviewer": "Ada", "ts": 1767268800.0}
    r = view(promoted_ledger(), {"filter": "all"}, fetch=reviews_body({"h:000000000002": rec}))
    rows = {tr["attrs"]["data-id"]: tr for tr in data_rows(r["tree"])}
    assert [text_of(b) for b in find_all(rows["h:000000000001"], "button", data_decision="approved")] == ["Approve"]
    assert find_all(rows["h:000000000002"], "button", data_decision="approved") == []
    assert "approved by Ada" in text_of(rows["h:000000000002"])
    assert find_all(rows["h:000000000003"], cls="review-controls") == []
    assert "awaiting review 1" in text_of(find(r["tree"], "button", data_status="awaiting"))
    assert "A review records a human decision. It does not change the statistics." in r["text"]


def test_awaiting_filter_from_the_hash_lists_unreviewed_promoted_entries():
    rec = {"entry_id": "h:000000000002", "decision": "rejected", "note": "", "reviewer": "", "ts": 1767268800.0}
    r = view(promoted_ledger(), url="http://localhost:8080/#knowledge/awaiting",
             fetch=reviews_body({"h:000000000002": rec}))
    assert pressed(r["tree"]) == ["awaiting"] and ids(r["tree"]) == ["h:000000000001"]


def test_saving_a_review_updates_the_awaiting_count():
    rec = {"entry_id": "h:000000000001", "decision": "approved", "note": "", "reviewer": "", "ts": 1767268800.0}
    r = view(promoted_ledger(), fetch={**reviews_body(), "POST /ledger/h%3A000000000001/review": {"status": 201, "body": rec}},
             actions=[{"do": "click", "target": 'tr[data-id="h:000000000001"] button[data-decision="approved"]'},
                      {"do": "submit", "target": "form"}])
    assert "awaiting review 1" in text_of(find(r["tree"], "button", data_status="awaiting"))
    assert "approved on" in text_of([tr for tr in data_rows(r["tree"]) if tr["attrs"]["data-id"] == "h:000000000001"][0])


def test_reviews_that_fail_to_load_hide_the_controls_and_say_so():
    r = view(promoted_ledger(), fetch={"GET /reviews": {"status": 500, "body": {"detail": "reviews.jsonl is unreadable"}}})
    assert find_all(r["tree"], cls="review-controls") == []
    assert "Reviews could not be loaded" in text_of(find(r["tree"], cls="error"))
    assert find_all(r["tree"], "button", data_status="awaiting") == []
    assert pressed(r["tree"]) == ["promoted"] and len(ids(r["tree"])) == 2


def test_given_reviews_are_used_without_a_request():
    r = view(promoted_ledger(), {"reviews": {"latest": {}}})
    assert not any(f["path"] == "/reviews" for f in r["fetches"])
    assert len(find_all(r["tree"], "button", data_decision="approved")) == 2
