from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Dict, List, Optional

from bs4 import BeautifulSoup
from readability import Document

try:
    from newspaper import Article as NPArticle
except Exception:  # newspaper3k optional
    NPArticle = None  # type: ignore


def _ensure_dir(path: str) -> None:
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)


def _hash(url: str) -> str:
    return hashlib.sha1(url.encode("utf-8")).hexdigest()


def fetch_url(url: str) -> Dict[str, Any]:
    title = byline = published = html = text = None
    if NPArticle is not None:
        try:
            art = NPArticle(url)
            art.download()
            art.parse()
            title = art.title or None
            byline = ", ".join(art.authors) if art.authors else None
            published = art.publish_date.isoformat() if getattr(art, "publish_date", None) else None
            html = art.html
            text = art.text
        except Exception:
            pass
    if not text or not html:
        # Fallback: requests + readability
        import requests

        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        html = resp.text
        try:
            doc = Document(html)
            title = title or doc.short_title()
            cleaned = doc.summary(html_partial=True)
            soup = BeautifulSoup(cleaned, "lxml")
            text = "\n".join([p.get_text(" ", strip=True) for p in soup.find_all("p")])
        except Exception:
            soup = BeautifulSoup(html, "lxml")
            title = title or (soup.title.string if soup.title else None)
            text = "\n".join([p.get_text(" ", strip=True) for p in soup.find_all("p")])
        # Try published meta
        try:
            meta = soup.find("meta", attrs={"property": "article:published_time"}) or soup.find(
                "meta", attrs={"name": "date"}
            )
            if meta and meta.get("content"):
                published = meta.get("content")
        except Exception:
            pass
    return {
        "url": url,
        "title": title,
        "byline": byline,
        "published": published,
        "html": html,
        "text": text,
    }


def fetch_urls(urls: List[str], out_dir: str = "data/raw/pages") -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    _ensure_dir(out_dir + "/x")
    for url in urls:
        rec = fetch_url(url)
        out.append(rec)
        h = _hash(url)
        path = os.path.join(out_dir, f"{h}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(rec, f, ensure_ascii=False)
    return out
