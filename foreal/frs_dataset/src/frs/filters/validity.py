from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Optional, Tuple

import dateparser


def _parse_iso(s: Optional[str]) -> Optional[datetime]:
    if not s:
        return None
    try:
        dt = dateparser.parse(s)
        if dt and dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        return dt
    except Exception:
        return None


def still_future_now(when_iso: Optional[str]) -> Optional[bool]:
    """Whether the target time is still in the future vs now (UTC)."""
    wt = _parse_iso(when_iso)
    if wt is None:
        return None
    return wt > datetime.now(UTC)


def already_passed_future(when_iso: Optional[str], doc_published_iso: Optional[str]) -> Optional[bool]:
    """Flag if the normalized target time is not after the document's publish time."""
    wt = _parse_iso(when_iso)
    dp = _parse_iso(doc_published_iso)
    if wt is None or dp is None:
        return None
    return wt <= dp


def leakage_risk(publish_iso: Optional[str], resolve_iso: Optional[str], min_days_before: int = 5) -> Optional[bool]:
    """Potential info leakage if article publish date is too close to or after resolution.

    Returns True if publish_date > resolve_time - min_days_before days (or after resolution).
    Returns None if resolve time or publish date missing.
    """
    pub = _parse_iso(publish_iso)
    res = _parse_iso(resolve_iso)
    if pub is None or res is None:
        return None
    cutoff = res - timedelta(days=min_days_before)
    return pub > cutoff


def contradiction_window(when_iso: Optional[str], days: int = 0) -> Optional[Tuple[str, str]]:
    """Return an ISO window [start, end] around a target time for later aggregation.

    If days=0, returns the [date_start, date_end] for that calendar day in UTC.
    If days>0, expands +/- days around the day.
    Returns None if when_iso missing.
    """
    wt = _parse_iso(when_iso)
    if wt is None:
        return None
    start = datetime(wt.year, wt.month, wt.day, tzinfo=UTC)
    end = start + timedelta(days=1) - timedelta(seconds=1)
    if days > 0:
        start = start - timedelta(days=days)
        end = end + timedelta(days=days)
    s = start.isoformat().replace("+00:00", "Z")
    e = end.isoformat().replace("+00:00", "Z")
    return s, e

