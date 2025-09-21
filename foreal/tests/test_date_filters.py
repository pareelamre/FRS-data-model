import datetime as dt

from src.utils.date_filters import (
    parse_iso8601_to_utc,
    to_utc_iso,
    is_within_resolve_window,
    news_cutoff,
    article_is_safe,
    normalize_text,
)


def test_parse_and_format_roundtrip():
    s = "2025-03-05T12:34:56Z"
    dt1 = parse_iso8601_to_utc(s)
    assert dt1.tzinfo is not None
    out = to_utc_iso(dt1)
    assert out.endswith("Z")


def test_within_window_inclusive():
    r = parse_iso8601_to_utc("2025-02-01T00:00:00Z")
    s = parse_iso8601_to_utc("2025-01-20T00:00:00Z")
    e = parse_iso8601_to_utc("2025-09-30T23:59:59Z")
    assert is_within_resolve_window(r, s, e)


def test_news_cutoff_and_safety():
    resolve = parse_iso8601_to_utc("2025-06-10T12:00:00Z")
    cutoff = news_cutoff(resolve, days_before=5)
    before = cutoff - dt.timedelta(hours=1)
    after = cutoff + dt.timedelta(seconds=1)
    assert article_is_safe(before, resolve, min_days_before=5)
    assert not article_is_safe(after, resolve, min_days_before=5)


def test_normalize_text_basic():
    s = "  Hello, WORLD!  "
    assert normalize_text(s) == "hello world"

