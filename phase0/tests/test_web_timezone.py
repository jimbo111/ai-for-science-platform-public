"""The corpus screen reads the same in every timezone.

A publication year in the corpus is a calendar-year label with no zone, so the year the Library
screen compares those labels against must not depend on where the reader sits. These cases render
the two year-sensitive parts of the screen in zones either side of the date line and require the
same output, which also keeps the suite from passing only in CI's UTC.

Run timestamps are a separate matter and stay in local time: test_web_research.py covers those.

Every case runs a module in the node DOM harness (tests/webui.py) and skips without node."""
from __future__ import annotations

import pytest

from webui import find, requires_node, run_case, text_of

pytestmark = requires_node

# Kiritimati (+14) and Niue (-11) are the extremes of the real offset range, Auckland is +13 on
# 1 January (NZDT), and Denver (-7) is where this was first seen.
ZONES = ["UTC", "Pacific/Kiritimati", "Pacific/Auckland", "America/Denver", "Pacific/Niue"]

# The harness clock, 2026-01-01T00:00:00Z: the UTC year is 2026, and so is the local year in every
# zone at or east of UTC, so only Denver and Niue would catch a local-year read at this instant.
# An hour earlier the split runs the other way, and the eastern zones are the ones that catch it:
# their calendars say 2026 while UTC still says 2025. EVE covers that direction.
EVE = {"now": 1767222000000}                      # 2025-12-31T23:00:00Z

STATS = {"papers": 3, "with_abstract": 3, "chunks": 3, "years": [{"year": 2024, "count": 3}]}


def test_the_tz_option_really_reaches_node():
    """The control for every case below. Node resolves an unknown zone name to UTC without saying
    so, and run_case passes an unrecognised keyword through to the harness, which ignores it, so a
    typo in the option or a later rename would turn this whole file into a row of UTC runs that
    still pass. reviewDate is deliberately local, so it differs across the date line whenever the
    zone is really being applied, and this case fails the moment it is not."""
    at_midnight_utc = 1767225600            # 2026-01-01T00:00:00Z, the harness instant
    east = run_case("js/reviews.js", "reviewDate", [at_midnight_utc], tz="Pacific/Kiritimati")
    west = run_case("js/reviews.js", "reviewDate", [at_midnight_utc], tz="Pacific/Niue")
    assert (east["value"], west["value"]) == ("2026-01-01", "2025-12-31")


def test_the_future_dated_bars_are_the_same_in_every_timezone():
    # 2026 is the harness year, so only 2027 is future-dated, wherever the reader is.
    years = [{"year": 2025, "count": 3}, {"year": 2027, "count": 1}]
    seen = {}
    for tz in ZONES:
        r = run_case("js/library.js", "yearChart", [years], tz=tz)
        cols = find(r["tree"], "div", cls="years")["children"]
        seen[tz] = [("future" in c.get("attrs", {}).get("class", "").split()) for c in cols]
    assert seen == {tz: [False, False, True] for tz in ZONES}


def test_the_recent_papers_line_is_the_same_in_every_timezone():
    # recentCount counts from the year before the harness year, so 2025, and the corpus holds
    # only 2024: zero recent papers in every zone.
    seen = {}
    for tz in ZONES:
        r = run_case("js/library.js", "recentCount", [STATS], tz=tz)
        seen[tz] = r["value"]
    assert seen == {tz: {"year": 2025, "count": 0} for tz in ZONES}


@pytest.mark.parametrize("tz", ZONES)
def test_an_hour_before_the_new_year_the_eastern_zones_read_the_utc_year_too(tz):
    """The accepted trade, pinned: for the hours a reader east of UTC is already in the new year,
    the screen still reports the UTC year. 2026 is the next year at this instant, so a 2026-dated
    record is future-dated and the legend appears, even for the reader whose calendar says 2026."""
    r = run_case("js/library.js", "yearChart", [[{"year": 2025, "count": 3}, {"year": 2026, "count": 1}]],
                 tz=tz, **EVE)
    cols = find(r["tree"], "div", cls="years")["children"]
    assert [("future" in c.get("attrs", {}).get("class", "").split()) for c in cols] == [False, True]
    assert text_of(find(r["tree"], "p", cls="year-legend")) == (
        "Lighter bar: dated in the future, check the record.")


@pytest.mark.parametrize("tz", ZONES)
def test_the_corpus_summary_line_names_the_same_year_in_every_timezone(tz):
    # corpusSummary returns a list of spans, so the harness serialises it under 'value'.
    r = run_case("js/library.js", "corpusSummary", [STATS], tz=tz)
    assert "".join(text_of(span) for span in r["value"]) == (
        "3 papers3 with an abstract0 from 2025 or later3 passages indexed")
