from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta
from typing import Optional, Tuple

import dateparser


def _to_utc_iso(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _parse_doc_time(doc_published: Optional[str]) -> Optional[datetime]:
    if not doc_published:
        return None
    try:
        dt = dateparser.parse(doc_published)
        if dt and dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        return dt
    except Exception:
        return None


def _quarter_end(q: int, year: int) -> datetime:
    if q == 1:
        return datetime(year, 3, 31, tzinfo=UTC)
    if q == 2:
        return datetime(year, 6, 30, tzinfo=UTC)
    if q == 3:
        return datetime(year, 9, 30, tzinfo=UTC)
    return datetime(year, 12, 31, tzinfo=UTC)


def _season_end(season: str, year: int) -> datetime:
    season = season.lower()
    if season == "spring":
        return datetime(year, 6, 20, tzinfo=UTC)
    if season == "summer":
        return datetime(year, 9, 22, tzinfo=UTC)
    if season == "autumn" or season == "fall":
        return datetime(year, 12, 20, tzinfo=UTC)
    # winter spans year end; use end of Feb next year
    return datetime(year + 1, 2, 28, tzinfo=UTC)


def _next_weekday(base: datetime, target_weekday: int) -> datetime:
    # Monday=0 ... Sunday=6
    delta_days = (target_weekday - base.weekday() + 7) % 7
    delta_days = 7 if delta_days == 0 else delta_days
    return (base + timedelta(days=delta_days)).replace(hour=0, minute=0, second=0, microsecond=0)


def normalize_time(sentence: str, doc_published: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
    """Normalize time expressions to (when_iso, horizon_iso) if possible.

    - Handles explicit quarters (e.g., Q4 2026), seasons (next summer), weekdays (on Tuesday).
    - Handles relative durations (within 18 months/years/weeks/days) as horizon P..M/Y/W/D.
    - Falls back to dateparser with the doc publish time as reference, preferring future dates.
    """
    text = sentence.strip()
    ref = _parse_doc_time(doc_published) or datetime.now(UTC)

    # within N units → horizon
    m = re.search(r"within\s+(\d+)\s+(years?|months?|weeks?|days?)\b", text, flags=re.I)
    if m:
        n = int(m.group(1))
        unit = m.group(2).lower()
        if unit.startswith("year"):
            return None, f"P{n}Y"
        if unit.startswith("month"):
            return None, f"P{n}M"
        if unit.startswith("week"):
            return None, f"P{n}W"
        return None, f"P{n}D"

    # Q[1-4] YYYY or FY → end of that quarter
    m = re.search(r"\bq([1-4])\s*(?:fy)?\s*(20\d{2})\b", text, flags=re.I)
    if m:
        q = int(m.group(1))
        year = int(m.group(2))
        return _to_utc_iso(_quarter_end(q, year)), None

    # next <season> or <season> this/next year
    m = re.search(r"\b(next\s+)?(spring|summer|autumn|fall|winter)\b", text, flags=re.I)
    if m and ref:
        is_next = bool(m.group(1))
        season = m.group(2).lower()
        year = ref.year + 1 if is_next else ref.year
        return _to_utc_iso(_season_end(season, year)), None

    # on <weekday>
    m = re.search(r"\bon\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", text, flags=re.I)
    if m and ref:
        wd_name = m.group(1).lower()
        wd_map = {
            "monday": 0,
            "tuesday": 1,
            "wednesday": 2,
            "thursday": 3,
            "friday": 4,
            "saturday": 5,
            "sunday": 6,
        }
        target = wd_map[wd_name]
        return _to_utc_iso(_next_weekday(ref, target)), None

    # next <unit> (e.g., next year/month/week)
    m = re.search(r"\bnext\s+(year|month|week|quarter)\b", text, flags=re.I)
    if m and ref:
        unit = m.group(1).lower()
        if unit == "year":
            return _to_utc_iso(datetime(ref.year + 1, 12, 31, tzinfo=UTC)), None
        if unit == "quarter":
            # compute next quarter end
            month = ((ref.month - 1) // 3 + 1) * 3
            q = month // 3 + 1
            year = ref.year
            if q > 4:
                q = 1
                year += 1
            return _to_utc_iso(_quarter_end(q, year)), None
        if unit == "month":
            # end of next month
            year = ref.year + 1 if ref.month == 12 else ref.year
            month = 1 if ref.month == 12 else ref.month + 1
            # simple last day of month
            from calendar import monthrange

            last_day = monthrange(year, month)[1]
            return _to_utc_iso(datetime(year, month, last_day, tzinfo=UTC)), None
        if unit == "week":
            next_week = ref + timedelta(days=(7 - ref.weekday()))
            return _to_utc_iso(next_week.replace(hour=0, minute=0, second=0, microsecond=0)), None

    # by YYYY or in YYYY → end of that year
    m = re.search(r"\b(?:by|in)\s+(20\d{2})\b", text, flags=re.I)
    if m:
        y = int(m.group(1))
        return _to_utc_iso(datetime(y, 12, 31, tzinfo=UTC)), None

    # by <Month> <YYYY> → end of that month
    m = re.search(r"\bby\s+(january|february|march|april|may|june|july|august|september|october|november|december)\s+(20\d{2})\b", text, flags=re.I)
    if m:
        mon_name = m.group(1).lower()
        year = int(m.group(2))
        month_map = {"january":1,"february":2,"march":3,"april":4,"may":5,"june":6,"july":7,"august":8,"september":9,"october":10,"november":11,"december":12}
        month = month_map[mon_name]
        from calendar import monthrange
        last = monthrange(year, month)[1]
        return _to_utc_iso(datetime(year, month, last, tzinfo=UTC)), None

    # Fallback: dateparser with future preference
    try:
        dt = dateparser.parse(
            text,
            settings={
                "RELATIVE_BASE": ref,
                "PREFER_DATES_FROM": "future",
                "RETURN_AS_TIMEZONE_AWARE": True,
            },
        )
        if dt:
            return _to_utc_iso(dt), None
    except Exception:
        pass
    return None, None


def is_future_wrt_doc(when_iso: Optional[str], horizon_iso: Optional[str], doc_published: Optional[str]) -> Optional[bool]:
    ref = _parse_doc_time(doc_published)
    if horizon_iso:
        # Any explicit horizon implies future-oriented
        return True
    if when_iso and ref:
        try:
            wt = dateparser.parse(when_iso)
            if wt and wt.tzinfo is None:
                wt = wt.replace(tzinfo=UTC)
            return wt > ref
        except Exception:
            return None
    return None
