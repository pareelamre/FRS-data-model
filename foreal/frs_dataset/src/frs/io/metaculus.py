from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from typing import Dict, Iterable, List, Optional

import requests
from dateutil import parser as dateparser
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential


BASE = "https://www.metaculus.com/api2/questions/"
UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)


class HttpError(Exception):
    pass


@retry(
    wait=wait_exponential(multiplier=1, min=1, max=8),
    stop=stop_after_attempt(5),
    reraise=True,
    retry=retry_if_exception_type(HttpError),
)
def _get(url: str, params: Optional[Dict] = None, session: Optional[requests.Session] = None) -> Dict:
    sess = session or requests.Session()
    resp = sess.get(url, params=params, headers={"User-Agent": UA, "Accept": "application/json"}, timeout=30)
    if resp.status_code in (429, 500, 502, 503, 504):
        raise HttpError(f"Transient {resp.status_code}")
    resp.raise_for_status()
    return resp.json()


def _ensure_dir(path: str) -> None:
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)


def _parse_dt(s: str) -> datetime:
    dt = dateparser.parse(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _in_window(obj: Dict, start: datetime, end: datetime) -> bool:
    q = obj.get("question") or {}
    rt = q.get("actual_resolve_time") or obj.get("actual_resolve_time")
    if not rt:
        return False
    try:
        rtd = _parse_dt(rt)
    except Exception:
        return False
    return start <= rtd <= end


def _extract(obj: Dict) -> Optional[Dict]:
    # filter binary resolved
    q = obj.get("question") or {}
    qtype = (q.get("type") or obj.get("prediction_type") or "").lower()
    if qtype != "binary":
        return None
    # must be resolved
    if not (obj.get("resolved") or q.get("resolution") is not None or obj.get("actual_resolve_time")):
        return None
    title = obj.get("title") or q.get("title")
    if not title:
        return None
    rec = {
        "id": obj.get("id") or q.get("id"),
        "title": title,
        "description": q.get("description") or obj.get("description"),
        "resolution_criteria": q.get("resolution_criteria") or obj.get("resolution_criteria"),
        "created_time": obj.get("created_at") or obj.get("created_time"),
        "publish_time": obj.get("published_at") or obj.get("publish_time"),
        "resolve_time": q.get("actual_resolve_time") or obj.get("actual_resolve_time"),
        "categories": obj.get("categories") or [],
        "tags": obj.get("tags") or [],
    }
    # final answer
    ans = q.get("resolution")
    if isinstance(ans, bool):
        rec["answer"] = "Yes" if ans else "No"
    elif isinstance(ans, (int, float)):
        rec["answer"] = "Yes" if int(ans) == 1 else ("No" if int(ans) == 0 else None)
    elif isinstance(ans, str):
        al = ans.lower().strip()
        rec["answer"] = "Yes" if al in ("yes", "true", "1") else ("No" if al in ("no", "false", "0") else None)
    else:
        rec["answer"] = None
    return rec


def iter_resolved_questions(start: str, end: str) -> Iterable[Dict]:
    start_dt = _parse_dt(start if "T" in start else start + "T00:00:00Z")
    end_dt = _parse_dt(end if "T" in end else end + "T23:59:59Z")
    url = BASE
    params = {"limit": 100}
    session = requests.Session()
    while url:
        data = _get(url, params=params, session=session)
        for obj in data.get("results", []):
            if _in_window(obj, start_dt, end_dt):
                rec = _extract(obj)
                if rec:
                    yield rec
        url = data.get("next")
        params = None
        time.sleep(0.3)


def save_jsonl(rows: List[Dict], out_path: str) -> None:
    _ensure_dir(out_path)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

