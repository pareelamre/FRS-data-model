from __future__ import annotations

import datetime as _dt
import re
from dataclasses import dataclass
from typing import Optional

from dateutil import parser as _parser, tz as _tz


ISO_FMT = "%Y-%m-%dT%H:%M:%S.%fZ"


def _ensure_utc(dt: _dt.datetime) -> _dt.datetime:
    if dt.tzinfo is None:
        # Assume naive timestamps are UTC
        return dt.replace(tzinfo=_tz.UTC)
    return dt.astimezone(_tz.UTC)


def to_utc_iso(dt: _dt.datetime) -> str:
    dt = _ensure_utc(dt)
    # Normalize microseconds precision to milliseconds for stability
    iso = dt.isoformat()
    if iso.endswith("+00:00"):
        iso = iso[:-6] + "Z"
    return iso


def parse_iso8601_to_utc(s: str) -> _dt.datetime:
    dt = _parser.parse(s)
    return _ensure_utc(dt)


def is_within_resolve_window(resolve_time: _dt.datetime, start: _dt.datetime, end: _dt.datetime) -> bool:
    r = _ensure_utc(resolve_time)
    s = _ensure_utc(start)
    e = _ensure_utc(end)
    return s <= r <= e


def news_cutoff(resolve_time: _dt.datetime, days_before: int = 5) -> _dt.datetime:
    r = _ensure_utc(resolve_time)
    return r - _dt.timedelta(days=days_before)


def article_is_safe(article_published: _dt.datetime, resolve_time: _dt.datetime, min_days_before: int = 5) -> bool:
    cutoff = news_cutoff(resolve_time, days_before=min_days_before)
    a = _ensure_utc(article_published)
    return a <= cutoff


def clip_time_window(start: _dt.datetime, end: _dt.datetime, min_dt: Optional[_dt.datetime] = None, max_dt: Optional[_dt.datetime] = None) -> tuple[_dt.datetime, _dt.datetime]:
    s = _ensure_utc(start)
    e = _ensure_utc(end)
    if s > e:
        raise ValueError("start must be <= end")
    if min_dt is not None:
        s = max(_ensure_utc(min_dt), s)
    if max_dt is not None:
        e = min(_ensure_utc(max_dt), e)
    if s > e:
        raise ValueError("clipped window is empty")
    return s, e


_PUNCT_RE = re.compile(r"[^\w\s]")


def normalize_text(s: str) -> str:
    s = s.lower().strip()
    s = _PUNCT_RE.sub(" ", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


@dataclass
class LeakageCheck:
    resolve_time: _dt.datetime
    min_days_before: int = 5

    def safe(self, article_time: _dt.datetime) -> bool:
        return article_is_safe(article_time, self.resolve_time, self.min_days_before)
