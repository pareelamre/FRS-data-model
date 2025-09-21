import datetime as dt

from src.utils.date_filters import LeakageCheck, parse_iso8601_to_utc


def test_leakage_checker():
    resolve = parse_iso8601_to_utc("2025-07-01T00:00:00Z")
    chk = LeakageCheck(resolve_time=resolve, min_days_before=5)
    assert chk.safe(parse_iso8601_to_utc("2025-06-25T00:00:00Z"))
    assert not chk.safe(parse_iso8601_to_utc("2025-06-27T12:00:00Z"))

