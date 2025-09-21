from __future__ import annotations

from datetime import UTC, datetime

from frs.time.normalize import is_future_wrt_doc, normalize_time


def test_on_tuesday_future_vs_doc():
    doc_pub = datetime(2025, 6, 1, tzinfo=UTC).isoformat().replace("+00:00", "Z")
    sent = "On Tuesday, the merger will become official soon."
    when, horizon = normalize_time(sent, doc_pub)
    assert horizon is None
    assert when is not None
    fut = is_future_wrt_doc(when, horizon, doc_pub)
    assert fut is True


def test_within_years_horizon():
    when, horizon = normalize_time("Production will expand within 23 years", None)
    assert when is None
    assert horizon == "P23Y"


def test_quarter_fy():
    when, horizon = normalize_time("Guidance set for Q4 FY2026", None)
    assert horizon is None
    assert when.startswith("2026-12-31")

