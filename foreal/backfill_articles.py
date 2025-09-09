#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
import os
import time
from typing import Any, Dict, List, Optional

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from urllib.parse import urlparse, parse_qs, unquote

try:
    from newspaper import Article  # type: ignore
except Exception:
    Article = None


def session_with_retries(timeout: int = 20, total: int = 3, backoff: float = 0.5) -> requests.Session:
    s = requests.Session()
    retries = Retry(
        total=total,
        backoff_factor=backoff,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retries)
    s.mount("http://", adapter)
    s.mount("https://", adapter)
    s.headers.update({
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        ),
        "Accept-Language": "en-US,en;q=0.9",
    })
    # Seed a permissive Google consent cookie to bypass consent screens
    try:
        consent = os.getenv("GOOGLE_CONSENT_COOKIE")
        if consent:
            s.cookies.set("CONSENT", consent, domain=".google.com")
            s.cookies.set("CONSENT", consent, domain=".news.google.com")
            s.cookies.set("CONSENT", consent, domain="consent.google.com")
        else:
            # Fallback generic value (may not work in all regions)
            s.cookies.set("CONSENT", "YES+cb.20210328-17-p0.en+FX", domain=".google.com")
            s.cookies.set("CONSENT", "YES+cb.20210328-17-p0.en+FX", domain=".news.google.com")
            s.cookies.set("CONSENT", "YES+cb.20210328-17-p0.en+FX", domain="consent.google.com")
    except Exception:
        pass

    # Patch default timeout
    orig_request = s.request

    def _req(method, url, **kwargs):
        if "timeout" not in kwargs:
            kwargs["timeout"] = timeout
        return orig_request(method, url, **kwargs)

    s.request = _req  # type: ignore
    return s


def resolve_google_news_url(session: requests.Session, url: str) -> str:
    try:
        # Handle consent.google.com with a 'continue' parameter first
        if url.startswith("https://consent.google.com/"):
            parsed = urlparse(url)
            qs = parse_qs(parsed.query)
            cont = qs.get("continue") or qs.get("continue_url")
            if cont and len(cont) > 0:
                candidate = unquote(cont[0])
                # If the candidate is a news.google.com/article, follow it to the publisher
                url = candidate
        if "news.google.com/rss/articles" in url:
            r = session.get(url, allow_redirects=True)
            if r.history and r.url:
                return r.url
    except Exception:
        pass
    return url


def scrape(session: requests.Session, url: str) -> Dict[str, Any]:
    final_url = resolve_google_news_url(session, url)
    if Article is None:
        return {"url": final_url, "title": None, "text": None, "authors": [], "publish_date": None}
    art = Article(final_url)
    art.download()
    art.parse()
    return {
        "url": final_url,
        "title": art.title,
        "text": art.text,
        "authors": art.authors,
        "publish_date": (art.publish_date.isoformat() if art.publish_date else None),
    }


def needs_backfill(a: Dict[str, Any]) -> bool:
    return (a.get("title") in (None, "")) or (a.get("text") in (None, "")) or (a.get("publish_date") in (None, ""))


def merge_article_fields(orig: Dict[str, Any], new: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(orig)
    # Always replace Google News RSS URLs with resolved target
    if isinstance(out.get("url"), str) and out["url"].startswith("https://news.google.com/rss/articles"):
        if new.get("url"):
            out["url"] = new["url"]
    # Fill missing core fields
    for key in ("title", "text", "authors", "publish_date"):
        if not out.get(key) and new.get(key) is not None:
            out[key] = new.get(key)
    return out


def backfill_file(path: str, delay: float = 0.4, limit: Optional[int] = None, save_every: int = 20, backup: bool = True, only_consent: bool = False) -> Dict[str, int]:
    if backup:
        import shutil
        ts = time.strftime("%Y%m%d_%H%M%S")
        shutil.copy2(path, f"{os.path.splitext(path)[0]}_backup_{ts}.json")

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    s = session_with_retries()
    total_articles = 0
    to_backfill = 0
    updated = 0
    worked = 0
    failed = 0
    processed = 0

    for q in data:
        arts = q.get("news_articles", [])
        total_articles += len(arts)
        for i, a in enumerate(arts):
            if limit is not None and processed >= limit:
                break
            if only_consent:
                u = a.get("url") or ""
                if not (isinstance(u, str) and u.startswith("https://consent.google.com/")):
                    processed += 1
                    continue
            if not needs_backfill(a):
                processed += 1
                continue
            to_backfill += 1
            try:
                res = scrape(s, a.get("url"))
                merged = merge_article_fields(a, res)
                if merged != a:
                    q["news_articles"][i] = merged
                    updated += 1
                worked += 1
            except Exception:
                failed += 1
            processed += 1
            if delay:
                time.sleep(delay)
            if updated and (updated % save_every == 0):
                with open(path, "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=2, ensure_ascii=False)
    # final write
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    return {
        "questions": len(data),
        "total_articles": total_articles,
        "to_backfill": to_backfill,
        "updated": updated,
        "worked": worked,
        "failed": failed,
    }


def main():
    ap = argparse.ArgumentParser(description="Backfill empty article fields (title/text/authors/date) by scraping target pages")
    ap.add_argument("--path", type=str, default="questions_for_predicting.json")
    ap.add_argument("--delay", type=float, default=0.4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--save-every", type=int, default=20)
    ap.add_argument("--only-consent", action="store_true", help="Process only consent.google.com URLs")
    args = ap.parse_args()

    stats = backfill_file(args.path, delay=args.delay, limit=args.limit, save_every=args.save_every, backup=True, only_consent=args.only_consent)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
