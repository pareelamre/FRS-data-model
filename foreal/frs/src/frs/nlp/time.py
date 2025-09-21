from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Optional, Tuple

import dateparser


def _end_of_year(year: int) -> datetime:
    return datetime(year, 12, 31, 0, 0, 0, tzinfo=timezone.utc)


def normalize_time(sentence: str, doc_published: Optional[datetime]) -> Tuple[Optional[str], Optional[str]]:
    # when_iso, horizon_iso
    text = sentence.strip()
    # Handle patterns like "by 2026"
    import re

    m = re.search(r"by\s+(\d{4})\b", text, flags=re.IGNORECASE)
    if m:
        year = int(m.group(1))
        return _end_of_year(year).isoformat().replace("+00:00", "Z"), None

    m = re.search(r"within\s+(\d+)\s+(months?|years?)\b", text, flags=re.IGNORECASE)
    if m:
        n = int(m.group(1))
        unit = m.group(2).lower()
        if "year" in unit:
            return None, f"P{n}Y"
        else:
            return None, f"P{n}M"

    # Fallback: dateparser parse
    ref = doc_published or datetime.now(timezone.utc)
    dt = dateparser.parse(text, settings={"RELATIVE_BASE": ref, "PREFER_DATES_FROM": "future"})
    when_iso = dt.isoformat().replace("+00:00", "Z") if dt else None
    return when_iso, None

