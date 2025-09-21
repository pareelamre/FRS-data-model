from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.parse
from datetime import datetime, timedelta, timezone
from typing import Dict, Iterable, List, Optional

import feedparser
import requests
from bs4 import BeautifulSoup
from readability import Document
from dateutil import parser as dateparser


UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)


def _ensure_dir(path: str) -> None:
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)


def _hash(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def _google_news_rss(query: str, lang: str = "en-US", country: str = "US") -> str:
    q = urllib.parse.quote_plus(query)
    return f"https://news.google.com/rss/search?q={q}&hl={lang}&gl={country}&ceid={country}:{lang.split('-')[0]}"


def _entry_time(entry) -> Optional[datetime]:
    if getattr(entry, "published_parsed", None):
        import time as _t

        return datetime.fromtimestamp(_t.mktime(entry.published_parsed), tz=timezone.utc)
    if getattr(entry, "updated_parsed", None):
        import time as _t

        return datetime.fromtimestamp(_t.mktime(entry.updated_parsed), tz=timezone.utc)
    return None


def _extract_text(html: str) -> str:
    try:
        doc = Document(html)
        soup = BeautifulSoup(doc.summary(html_partial=True), "lxml")
        paras = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
        return "\n".join([p for p in paras if p]).strip()
    except Exception:
        soup = BeautifulSoup(html, "lxml")
        paras = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
        return "\n".join([p for p in paras if p]).strip()


def gather_articles_for_question(qid: int, question: str, resolve_time_iso: str, out_dir: str = "data/raw/articles", min_days_before: int = 5, min_articles: int = 3) -> List[Dict]:
    _ensure_dir(out_dir + "/x")
    rss = _google_news_rss(question)
    feed = feedparser.parse(rss)
    try:
        resolve_dt = dateparser.parse(resolve_time_iso)
        if resolve_dt.tzinfo is None:
            resolve_dt = resolve_dt.replace(tzinfo=timezone.utc)
    except Exception:
        return []
    cutoff = resolve_dt - timedelta(days=min_days_before)

    out: List[Dict] = []
    for entry in getattr(feed, "entries", [])[:40]:
        url = getattr(entry, "link", None)
        title = getattr(entry, "title", None)
        if not url or not title:
            continue
        pt = _entry_time(entry)
        if not pt or pt > cutoff:
            continue
        # Fetch page and extract text
        try:
            resp = requests.get(url, headers={"User-Agent": UA}, timeout=30)
            resp.raise_for_status()
            text = _extract_text(resp.text)
        except Exception:
            continue
        item = {
            "question_id": qid,
            "url": url,
            "title": title,
            "publish_date": pt.isoformat().replace("+00:00", "Z"),
            "text": text,
        }
        out.append(item)
        # persist per-article
        fn = os.path.join(out_dir, f"{qid}_{_hash(url)[:12]}.json")
        with open(fn, "w", encoding="utf-8") as f:
            json.dump(item, f, ensure_ascii=False)
        if len(out) >= 8:
            break
        time.sleep(0.2)
    # ensure minimum
    return out if len(out) >= min_articles else []

