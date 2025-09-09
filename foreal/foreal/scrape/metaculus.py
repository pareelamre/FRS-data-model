import os
import time
import requests
from datetime import datetime, timezone
from typing import List, Dict, Optional

def normalize_time(ts):
    if not ts:
        return None
    if isinstance(ts, (int, float)):
        return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()
    try:
        return datetime.fromisoformat(str(ts).replace("Z", "+00:00")).astimezone(timezone.utc).isoformat()
    except Exception:
        return str(ts)

def pick(v, *keys, default=None):
    for k in keys:
        if isinstance(v, dict) and k in v and v[k] is not None:
            return v[k]
    return default

def extract_fields(q: dict) -> dict:
    return {
        "id": q.get("id"),
        "title": q.get("title") or q.get("name") or q.get("question"),
        "page_url": q.get("page_url") or f"https://www.metaculus.com/questions/{q.get('id')}/",
        "status": q.get("status"),
        "resolution": q.get("resolution") or q.get("resolved_value"),
        "description": pick(q, "description", "details", "body", default=""),
        "resolution_criteria": pick(q, "resolution_criteria", "resolution", default=""),
        "categories": q.get("categories") or [],
        "created_time": normalize_time(q.get("created_time") or q.get("created")),
        "publish_time": normalize_time(q.get("publish_time") or q.get("published_time")),
        "open_time": normalize_time(q.get("open_time") or q.get("opening_time")),
        "close_time": normalize_time(q.get("close_time") or q.get("closing_time")),
        "resolve_time": normalize_time(q.get("resolve_time")),
        "possibilities": q.get("possibilities"),
    }

def fetch_metaculus_binary_resolved(n: int = 666, page_size: int = 100, token: Optional[str] = None) -> List[Dict]:
    API_BASE = "https://www.metaculus.com/api2/questions/"
    session = requests.Session()
    headers = {"User-Agent": "foreal-metaculus-scraper/1.0"}
    if token:
        headers["Authorization"] = f"Token {token}"
    results = []
    seen_ids = set()
    offset = 0
    sleep = 0.25 if token else 0.5
    while len(results) < n:
        params = {"limit": page_size, "offset": offset}
        resp = session.get(API_BASE, params=params, headers=headers, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        items = data.get("results") or data.get("data") or []
        if not items:
            break
        for q in items:
            if q.get("id") in seen_ids:
                continue
            if not (q.get("status") == "resolved" or q.get("resolve_time") is not None):
                continue
            poss = q.get("possibilities") or {}
            qtype = poss.get("type") or q.get("type")
            if not (qtype == "binary" or (isinstance(poss, dict) and poss.get("type") == "binary")):
                continue
            rec = extract_fields(q)
            results.append(rec)
            seen_ids.add(rec["id"])
            if len(results) >= n:
                break
        offset += page_size
        time.sleep(sleep)
        if len(items) < page_size:
            break
    return results
