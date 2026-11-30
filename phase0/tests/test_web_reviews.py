"""The review controls: js/reviews.js under the node harness.

reviewControls(entry, review, {onSaved}) shows Approve / Reject for an unreviewed promoted entry,
opens an inline form that POSTs /ledger/<id>/review, and shows 'approved by <name> on <date>' with
the note in a details element for a reviewed one; both carry the sentence that a review does not
change the statistics. fetchReviews() is GET /reviews."""
from __future__ import annotations

import datetime as dt

from webui import find, find_all, js_fn, requires_node, run_case, text_of

pytestmark = requires_node

NOTE = "A review records a human decision. It does not change the statistics."
PROMOTED = {"id": "h1", "status": "promoted", "statement": "X beats Y"}
TS = 1767268800.0          # 2026-01-01T12:00:00Z


def local_date(ts: float) -> str:
    return dt.datetime.fromtimestamp(ts).date().isoformat()       # node inherits this process's TZ


def controls(entry=PROMOTED, review=None, **kw):
    return run_case("js/reviews.js", "reviewControls", [entry, review, {"onSaved": js_fn("saved")}], **kw)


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
    assert buttons(r["tree"]) == ["Change review"]
    assert f"approved by Ada on {local_date(TS)}" in r["text"]
    details = find(r["tree"], "details")
    assert text_of(find(details, "summary")) == "Note" and "Checked the assay." in text_of(details)
    # 'Change review' brings the Approve / Reject controls back
    r = controls(review=review, actions=[{"do": "click", "target": "button.change-review"}])
    assert buttons(r["tree"]) == ["Approve", "Reject"]


def test_rejected_without_a_name_or_note():
    r = controls(review={"entry_id": "h1", "decision": "rejected", "note": "", "reviewer": "", "ts": TS})
    assert f"rejected on {local_date(TS)}" in r["text"] and " by " not in r["text"]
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
    assert f"approved by Ada on {local_date(TS)}" in r["text"]
    assert buttons(r["tree"]) == ["Change review"] and find_all(r["tree"], "form") == []
    assert r["calls"]["saved"] and r["calls"]["saved"][0][0] == rec


def test_reject_form_limits_and_labels():
    r = controls(actions=[{"do": "click", "target": 'button[data-decision="rejected"]'}])
    form = find(r["tree"], "form")
    assert form["attrs"]["data-decision"] == "rejected"
    assert find(form, "textarea")["attrs"]["maxlength"] == "2000"
    assert find(form, "input", name="reviewer")["attrs"]["maxlength"] == "80"
    assert "not verified" in text_of(form)
    assert "Record rejection" in buttons(form)
    reject = find(r["tree"], "button", data_decision="rejected")
    assert reject["attrs"]["aria-expanded"] == "true"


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
    assert "approved on" in r["text"]


def test_fetch_reviews_reads_get_reviews():
    body = {"latest": {"h1": {"entry_id": "h1", "decision": "approved", "note": "", "reviewer": "",
                              "ts": TS}}, "awaiting_review": 2}
    r = run_case("js/reviews.js", "fetchReviews", [], fetch={"GET /reviews": {"status": 200, "body": body}})
    assert r["value"] == body
