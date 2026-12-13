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

# The harness clock is 2026-01-01T00:00:00Z, so the UTC year is 2026 everywhere below. Kiritimati
# (+14) and Niue (-11) are the extremes of the real offset range, and Denver is where this was
# first seen; in Denver the pinned instant is still 2025 local.
ZONES = ["UTC", "Pacific/Kiritimati", "Pacific/Auckland", "America/Denver", "Pacific/Niue"]

STATS = {"papers": 3, "with_abstract": 3, "chunks": 3, "years": [{"year": 2024, "count": 3}]}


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
def test_the_corpus_summary_line_names_the_same_year_in_every_timezone(tz):
    # corpusSummary returns a list of spans, so the harness serialises it under 'value'.
    r = run_case("js/library.js", "corpusSummary", [STATS], tz=tz)
    assert "".join(text_of(span) for span in r["value"]) == (
        "3 papers3 with an abstract0 from 2025 or later3 passages indexed")
