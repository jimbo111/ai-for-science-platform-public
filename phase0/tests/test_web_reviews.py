"""The review controls: js/reviews.js under the node harness.

reviewControls(entry, review, {onSaved}) shows Approve / Reject for an unreviewed promoted entry and
opens a form that restates the decision and the claim and POSTs /ledger/<id>/review; Cancel and
Escape close it and return focus to the pressed button, and one form is open at a time. A reviewed
entry shows an 'approved' / 'rejected' badge, a '<name> · <date>' line ('no name given' without a
name), the note in a details element (or not, with noteInline false) and a 'Change' button. The
form says under its heading that a review does not change the statistics, warns when the
placeholder oracle scored the claim, and a recorded review is confirmed in the page notice with
focus on the row's Change button. fetchReviews() is GET /reviews."""
from __future__ import annotations

import datetime as dt

from pathlib import Path
from urllib.parse import quote

from webui import find, find_all, js_fn, requires_node, run_case, text_of

pytestmark = requires_node

NOTE = "A review records a human decision. It does not change the statistics."
PROMOTED = {"id": "h1", "status": "promoted", "statement": "X beats Y"}
TS = 1767268800.0          # 2026-01-01T12:00:00Z


def local_date(ts: float) -> str:
    return dt.datetime.fromtimestamp(ts).date().isoformat()       # node inherits this process's TZ


def controls(entry=PROMOTED, review=None, **kw):
    return run_case("js/reviews.js", "reviewControls", [entry, review, {"onSaved": js_fn("saved")}], **kw)


WEB = Path(__file__).resolve().parents[1] / "aiscience" / "web"
_TWO = """
import { reviewControls } from '%s';
export function two(a, b, opts) {
  const box = document.createElement('div');
  box.append(reviewControls(a, null, opts || {}), reviewControls(b, null, opts || {}));
  document.body.append(box);
  return box;
}
"""


def mounted(entries, opts=None, **kw):
    """Two review controls mounted side by side in the document (focus moves as in a browser)."""
    mod = "data:text/javascript," + quote(_TWO % (WEB / "js" / "reviews.js").as_uri())
    return run_case(mod, "two", [*entries, opts or {}], **kw)


def buttons(tree):
    return [text_of(b) for b in find_all(tree, "button")]


def test_unreviewed_promoted_entry_shows_both_buttons_named_after_the_claim():
    r = controls()
    assert buttons(r["tree"]) == ["Approve", "Reject"]
    assert NOTE not in r["text"]                                     # the ledger prints it once
    labels = [b["attrs"]["aria-label"] for b in find_all(r["tree"], "button")]
    assert all(l.startswith(("Approve: ", "Reject: ")) and len(l) > 10 for l in labels)
    assert find_all(r["tree"], "form") == []                       # the form opens on a click
    group = find(r["tree"], role="group")
    assert group["attrs"]["aria-label"]


def test_reviewed_entry_shows_the_decision_line_with_the_note_in_details():
    review = {"entry_id": "h1", "decision": "approved", "note": "Checked the assay.",
              "reviewer": "Ada", "ts": TS}
    r = controls(review=review)
    assert buttons(r["tree"]) == ["Change"]
    assert find(r["tree"], "button")["attrs"]["aria-label"] == "Change review: X beats Y"
    badge = find(r["tree"], "span", cls="chip")
    assert text_of(badge) == "approved" and "st-approved" in badge["attrs"]["class"]
    assert text_of(find(r["tree"], "p", cls="review-by")) == f"Ada · {local_date(TS)}"
    details = find(r["tree"], "details")
    assert text_of(find(details, "summary")) == "Note" and "Checked the assay." in text_of(details)
    # the ledger prints the note in its Details panel instead
    r = run_case("js/reviews.js", "reviewControls", [PROMOTED, review, {"noteInline": False}])
    assert find_all(r["tree"], "details") == [] and "Checked the assay." not in r["text"]
    # 'Change review' brings the Approve / Reject controls back
    r = controls(review=review, actions=[{"do": "click", "target": "button.change-review"}])
    assert buttons(r["tree"]) == ["Approve", "Reject"]


def test_rejected_without_a_name_or_note():
    r = controls(review={"entry_id": "h1", "decision": "rejected", "note": "", "reviewer": "", "ts": TS})
    badge = find(r["tree"], "span", cls="chip")
    assert text_of(badge) == "rejected" and "st-rejected" in badge["attrs"]["class"]
    assert text_of(find(r["tree"], "p", cls="review-by")) == f"no name given · {local_date(TS)}"
    assert find_all(r["tree"], "details") == []


def test_entries_that_are_not_promoted_get_nothing():
    for status in ("supported", "unsupported", "refuted", "designed"):
        r = controls(entry={**PROMOTED, "status": status})
        assert r["tree"] is None and r["value"] is None


def test_approve_opens_the_form_and_posting_shows_the_review():
    rec = {"entry_id": "h1", "decision": "approved", "note": "fine", "reviewer": "Ada", "ts": TS}
    r = controls(fetch={"POST /ledger/h1/review": {"status": 201, "body": rec}}, actions=[
        {"do": "click", "target": 'button[data-decision="approved"]'},
        {"do": "input", "target": "textarea", "value": "fine"},
        {"do": "input", "target": 'input[name="reviewer"]', "value": "Ada"},
        {"do": "submit", "target": "form"},
    ])
    posts = [f for f in r["fetches"] if f.get("method") == "POST"]
    assert len(posts) == 1 and posts[0]["path"] == "/ledger/h1/review"
    assert posts[0]["body"] == {"decision": "approved", "note": "fine", "reviewer": "Ada"}
    assert f"Ada · {local_date(TS)}" in r["text"]
    assert buttons(r["tree"]) == ["Change"] and find_all(r["tree"], "form") == []
    assert r["calls"]["saved"] and r["calls"]["saved"][0][0] == rec


def test_reject_form_limits_and_labels():
    r = controls(actions=[{"do": "click", "target": 'button[data-decision="rejected"]'}])
    form = find(r["tree"], "form")
    assert form["attrs"]["data-decision"] == "rejected"
    assert find(form, "textarea")["attrs"]["maxlength"] == "2000"
    assert find(form, "input", name="reviewer")["attrs"]["maxlength"] == "80"
    assert "not verified" in text_of(form)
    name = find(form, "input", name="reviewer")
    help_ = [p for p in find_all(form, "p", cls="help") if p["attrs"].get("id") == name["attrs"]["aria-describedby"]]
    assert [text_of(p) for p in help_] == ["Optional. Free text, not verified."]     # under the input, not in the label
    assert [text_of(l) for l in find_all(form, "label") if l["attrs"].get("for") == name["attrs"]["id"]] == ["Name"]
    what = find(form, "div", cls="review-what")
    assert text_of(find(what, "p")) == "Reject: X beats Y"
    assert text_of(find(what, "p", cls="help")) == ("A review records your decision next to the claim. "
                                                    "It does not change the statistics.")
    assert find_all(form, "div", cls="warning") == []                  # no placeholder oracle here
    assert "Record rejection" in buttons(form)
    reject = find(r["tree"], "button", data_decision="rejected")
    assert reject["attrs"]["aria-expanded"] == "true"


PLACEHOLDER_ENTRY = {**PROMOTED, "oracle": {"name": "stub", "kind": "placeholder", "label": "placeholder oracle: pseudo-random"}}


def test_a_placeholder_claim_carries_the_warning_and_both_buttons_stay_enabled():
    r = controls(entry=PLACEHOLDER_ENTRY, actions=[{"do": "click", "target": 'button[data-decision="approved"]'}])
    form = find(r["tree"], "form")
    warn = find(form, "div", cls="warning")
    assert "warn" in warn["attrs"]["class"].split()
    assert text_of(warn) == ("Scored by the placeholder oracle (random scores). This claim demonstrates the pipeline; "
                             "it is not evidence about these candidates.")
    kids = [c for c in form["children"] if isinstance(c, dict)]
    assert kids.index(warn) < kids.index(find(form, "div", cls="review-fields"))      # above the fields
    assert all("disabled" not in b["attrs"] for b in find_all(r["tree"], "button", data_decision="approved")
               + find_all(r["tree"], "button", data_decision="rejected"))
    assert "disabled" not in find(form, "button", type="submit")["attrs"]
    other = controls(entry={**PROMOTED, "oracle": {"name": "peptide", "kind": "heuristic", "label": "sequence heuristic"}},
                     actions=[{"do": "click", "target": 'button[data-decision="approved"]'}])
    assert find_all(other["tree"], "div", cls="warning") == []


def test_a_recorded_review_is_confirmed_and_focus_goes_to_change():
    for decision, lead in (("approved", "Approval recorded for"), ("rejected", "Rejection recorded for")):
        rec = {"entry_id": "h1", "decision": decision, "note": "", "reviewer": "", "ts": TS}
        r = mounted([PROMOTED, {**PROMOTED, "id": "h2"}], page=[["div", {"id": "notice", "hidden": ""}]],
                    fetch={"POST /ledger/h1/review": {"status": 201, "body": rec}},
                    actions=[{"do": "click", "target": f'button[data-decision="{decision}"]'},
                             {"do": "submit", "target": "form"}])
        notice = find(r["body"], "div", id="notice")
        assert "hidden" not in notice["attrs"]
        assert text_of(find(notice, "span")) == f"{lead} X beats Y."
        assert r["active"]["tag"] == "button" and r["active"]["text"] == "Change"
        assert "change-review" in r["active"]["class"]


def test_cancel_closes_the_form():
    r = controls(actions=[{"do": "click", "target": 'button[data-decision="approved"]'},
                          {"do": "click", "target": "button.link"}])
    assert find_all(r["tree"], "form") == [] and buttons(r["tree"]) == ["Approve", "Reject"]


def test_a_refused_review_keeps_the_form_and_shows_the_error():
    r = controls(fetch={"POST /ledger/h1/review": {"status": 409, "body": {
        "detail": "ledger entry 'h1' is 'refuted'; only promoted entries are reviewed"}}}, actions=[
        {"do": "click", "target": 'button[data-decision="approved"]'},
        {"do": "submit", "target": "form"},
    ])
    err = find(r["tree"], cls="error")
    assert "only promoted entries are reviewed" in text_of(err)
    form = find(r["tree"], "form")
    submit = find(form, "button", type="submit")
    assert "disabled" not in submit["attrs"]
    assert "saved" not in r["calls"] or r["calls"]["saved"] == []


def test_entry_id_is_escaped_in_the_path():
    r = controls(entry={**PROMOTED, "id": "a/b c"},
                 fetch={"POST /ledger/a%2Fb%20c/review": {"status": 201, "body": {
                     "entry_id": "a/b c", "decision": "approved", "note": "", "reviewer": "", "ts": TS}}},
                 actions=[{"do": "click", "target": 'button[data-decision="approved"]'},
                          {"do": "submit", "target": "form"}])
    assert [f["path"] for f in r["fetches"] if f.get("method") == "POST"] == ["/ledger/a%2Fb%20c/review"]
    assert text_of(find(r["tree"], "span", cls="st-approved")) == "approved"


def test_the_form_restates_the_claim_and_its_numbers():
    entry = {**PROMOTED, "p": 0.0061, "holdout_p": 0.0002, "effect": 0.243,
             "claim": {"arms": ["COc1"], "controls": ["CC(=O)N"], "objective": "quality", "domain": "chemistry",
                       "replicates": None, "arm_labels": ["naproxen"], "control_labels": ["paracetamol"]}}
    r = controls(entry=entry, actions=[{"do": "click", "target": 'button[data-decision="approved"]'}])
    what = find(r["tree"], "div", cls="review-what")
    assert text_of(find(what, "p")) == "Approve: naproxen > paracetamol (quality)"
    assert text_of(find(what, "p", cls="review-nums")) == "p 0.006 · held-out <0.001 · effect +0.24"
    assert find(r["tree"], "button", data_decision="approved")["attrs"]["aria-expanded"] == "true"


def test_escape_and_cancel_close_the_form_and_return_focus_to_the_pressed_button():
    for close in ({"do": "key", "target": "textarea", "key": "Escape"}, {"do": "click", "target": "form button.link"}):
        r = mounted([PROMOTED, {**PROMOTED, "id": "h2"}], actions=[
            {"do": "click", "target": 'button[data-decision="rejected"]'}, close])
        assert find_all(r["tree"], "form") == []
        assert r["active"]["tag"] == "button" and r["active"]["text"] == "Reject"


def test_one_review_form_is_open_at_a_time():
    r = mounted([PROMOTED, {**PROMOTED, "id": "h2", "statement": "Z beats W"}], actions=[
        {"do": "click", "target": 'button[data-decision="approved"]'},
        {"do": "click", "target": 'button[aria-label="Reject: Z beats W"]'}])
    forms = find_all(r["tree"], "form")
    assert len(forms) == 1 and forms[0]["attrs"]["data-decision"] == "rejected"
    expanded = [b["attrs"]["aria-label"] for b in find_all(r["tree"], "button", aria_expanded="true")]
    assert expanded == ["Reject: Z beats W"]


def test_a_mounted_form_goes_where_the_caller_puts_it():
    code = f"""
import {{ reviewControls }} from '{(WEB / "js" / "reviews.js").as_uri()}';
export function go() {{
  const slot = document.createElement('div'); slot.id = 'slot';
  const box = reviewControls({{ id: 'h1', status: 'promoted', statement: 'X beats Y' }}, null,
    {{ mountForm: (f) => slot.replaceChildren(...(f ? [f] : [])) }});
  document.body.append(box, slot);
  return document.body;
}}
"""
    r = run_case("data:text/javascript," + quote(code), "go", [], actions=[
        {"do": "click", "target": 'button[data-decision="approved"]'}])
    slot = find(r["tree"], "div", id="slot")
    assert find(slot, "form")["attrs"]["data-decision"] == "approved"
    assert find_all(find(r["tree"], "div", cls="review-controls"), "form") == []


def test_fetch_reviews_reads_get_reviews():
    body = {"latest": {"h1": {"entry_id": "h1", "decision": "approved", "note": "", "reviewer": "",
                              "ts": TS}}, "awaiting_review": 2}
    r = run_case("js/reviews.js", "fetchReviews", [], fetch={"GET /reviews": {"status": 200, "body": body}})
    assert r["value"] == body
