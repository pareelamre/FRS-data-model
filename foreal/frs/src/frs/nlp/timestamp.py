from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional


def statement_timestamp(source_published: Optional[str], page_time_extracted: Optional[str]) -> str:
    from dateutil import parser as dateparser

    if source_published:
        try:
            dt = dateparser.parse(source_published)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.isoformat().replace("+00:00", "Z")
        except Exception:
            pass
    if page_time_extracted:
        try:
            dt = dateparser.parse(page_time_extracted)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.isoformat().replace("+00:00", "Z")
        except Exception:
            pass
    # Fallback: now
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

