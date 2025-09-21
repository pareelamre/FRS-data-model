from __future__ import annotations

from datetime import datetime, timezone

from frs.nlp.time import normalize_time


def test_by_year_end_mapping():
    when, horizon = normalize_time("GDP will double by 2026", None)
    assert when.startswith("2026-12-31")
    assert horizon is None


def test_within_months_years():
    when, horizon = normalize_time("Production will ramp within 18 months", None)
    assert horizon == "P18M"
    when, horizon = normalize_time("We expect delivery within 2 years", None)
    assert horizon == "P2Y"

