from __future__ import annotations

import os
import time
from datetime import datetime
from typing import Dict, Iterator, Optional

import requests
import requests_cache
from dateutil import parser as dateparser


BASE = "https://www.metaculus.com/api2/questions/"
UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)


def _ensure_dir(path: str) -> None:
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)


def _within_window(obj: Dict, start: datetime, end: datetime) -> bool:
    # Consider created or open/active window
    created = obj.get("created_at") or obj.get("created_time")
    opened = obj.get("open_time")
    ts = None
    for cand in (created, opened):
        if cand:
            try:
                ts = dateparser.parse(cand)
                break
            except Exception:
                continue
    if not ts:
        return False
    return start <= ts <= end


def iter_questions(start: str, end: str) -> Iterator[Dict]:
    # Cache requests to be polite and resilient
    requests_cache.install_cache("metaculus_cache", backend="sqlite", expire_after=3600)
    sess = requests.Session()
    headers = {"User-Agent": UA, "Accept": "application/json"}
    url = BASE
    params = {"limit": 100}
    start_dt = dateparser.parse(start if "T" in start else start + "T00:00:00Z")
    end_dt = dateparser.parse(end if "T" in end else end + "T23:59:59Z")

    seen = 0
    while url:
        resp = sess.get(url, params=params, headers=headers, timeout=30)
        if resp.status_code in (429, 500, 502, 503, 504):
            time.sleep(1.0)
            continue
        resp.raise_for_status()
        data = resp.json()
        for obj in data.get("results", []):
            q = obj.get("question") or {}
            qtype = (q.get("type") or obj.get("prediction_type") or "").lower()
            if qtype != "binary":
                continue
            if not _within_window(obj, start_dt, end_dt):
                continue
            yield obj
            seen += 1
        url = data.get("next")
        params = None
        time.sleep(0.25)


def save_raw(obj: Dict, out_dir: str = "data/raw/metaculus") -> str:
    _ensure_dir(out_dir + "/x")
    qid = obj.get("id") or obj.get("question", {}).get("id")
    path = os.path.join(out_dir, f"{qid}.json")
    import json

    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
    return path


def fetch_question_by_id(qid: int) -> Dict:
    import requests

    headers = {"User-Agent": UA, "Accept": "application/json"}
    url = BASE + f"{qid}/"
    resp = requests.get(url, headers=headers, timeout=30)
    resp.raise_for_status()
    return resp.json()
