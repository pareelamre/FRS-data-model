from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
import urllib.parse
from typing import Any, Dict, List, Optional

import feedparser
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from .utils.date_filters import parse_iso8601_to_utc, to_utc_iso, article_is_safe, news_cutoff, normalize_text


class FetchError(Exception):
    pass


@retry(wait=wait_exponential(multiplier=1, min=1, max=8), stop=stop_after_attempt(4), reraise=True,
       retry=retry_if_exception_type(FetchError))
def _fetch_feed(url: str) -> feedparser.FeedParserDict:
    feed = feedparser.parse(url)
    if feed.bozo and feed.bozo_exception:
        # Intermittent network parse failures are retried
        raise FetchError(str(feed.bozo_exception))
    return feed


def _build_query(q: str, tags: List[str]) -> str:
    base = normalize_text(q)
    # Keep concise query; add up to 2 tags
    tag_part = " ".join(tags[:2]) if tags else ""
    terms = (base + " " + tag_part).strip()
    # Prefer neutral terms to avoid outcomes
    return terms


def _google_news_rss(query: str, lang: str = "en-US", country: str = "US") -> str:
    q = urllib.parse.quote_plus(query)
    return f"https://news.google.com/rss/search?q={q}&hl={lang}&gl={country}&ceid={country}:{lang.split('-')[0]}"


def _entry_time(entry: Any) -> Optional[dt.datetime]:
    # Try various fields for time
    if getattr(entry, "published_parsed", None):
        return dt.datetime.fromtimestamp(time.mktime(entry.published_parsed), tz=dt.timezone.utc)
    if getattr(entry, "updated_parsed", None):
        return dt.datetime.fromtimestamp(time.mktime(entry.updated_parsed), tz=dt.timezone.utc)
    # Some feeds include 'pubDate' parsed
    return None


def _short_summary(entry: Any) -> str:
    for key in ("summary", "subtitle", "title"):
        if getattr(entry, key, None):
            txt = getattr(entry, key)
            # strip HTML-ish tags kept in some summaries
            return _strip_html(txt)[:500]
    return ""


def _strip_html(text: str) -> str:
    import re

    return re.sub(r"<[^>]+>", " ", text or "").strip()


# --- Article fetching and extraction ---
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)


@retry(wait=wait_exponential(multiplier=1, min=1, max=8), stop=stop_after_attempt(4), reraise=True,
       retry=retry_if_exception_type(FetchError))
def _http_get(url: str, timeout: int = 25) -> str:
    import requests

    try:
        resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout, allow_redirects=True)
    except Exception as e:
        raise FetchError(str(e))
    if resp.status_code in (429, 500, 502, 503, 504):
        raise FetchError(f"Transient HTTP {resp.status_code}")
    resp.raise_for_status()
    return resp.text


def _parse_datetime_candidates(text: str) -> Optional[dt.datetime]:
    from bs4 import BeautifulSoup
    from dateutil import parser as dparser

    soup = BeautifulSoup(text, "lxml")
    # Common meta tags for published time
    selectors = [
        ("meta", {"property": "article:published_time"}),
        ("meta", {"name": "article:published_time"}),
        ("meta", {"name": "pubdate"}),
        ("meta", {"itemprop": "datePublished"}),
        ("time", {"itemprop": "datePublished"}),
        ("time", {"datetime": True}),
    ]
    for tag, attrs in selectors:
        el = soup.find(tag, attrs=attrs)
        if el:
            val = el.get("content") or el.get("datetime") or el.get_text(strip=True)
            if val:
                try:
                    return dparser.parse(val)
                except Exception:
                    pass
    return None


def _extract_content(html: str, url: str) -> str:
    # Try trafilatura first
    text = ""
    try:
        import trafilatura

        text = trafilatura.extract(html, include_comments=False, include_tables=False)
        if text:
            return text.strip()
    except Exception:
        pass
    # Fallback readability-lxml
    try:
        from readability import Document
        from bs4 import BeautifulSoup

        doc = Document(html)
        summary_html = doc.summary(html_partial=True)
        soup = BeautifulSoup(summary_html, "lxml")
        paras = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
        text = "\n".join([p for p in paras if p])
        if text:
            return text.strip()
    except Exception:
        pass
    # Last resort: paragraphs from article/main/body
    try:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(html, "lxml")
        container = soup.find("article") or soup.find("main") or soup.body
        if not container:
            container = soup
        paras = [p.get_text(" ", strip=True) for p in container.find_all("p")]
        text = "\n".join([p for p in paras if p])
        return (text or "").strip()
    except Exception:
        return ""


def augment(in_path: str, out_path: str, min_days_before: int = 5, min_articles: int = 3, sleep_s: float = 0.6, limit: Optional[int] = None, offset: int = 0, append: bool = False) -> int:
    with open(in_path, "r", encoding="utf-8") as f:
        questions = [json.loads(line) for line in f if line.strip()]
    if offset:
        questions = questions[offset:]
    if limit is not None and limit > 0:
        questions = questions[:limit]

    results: List[Dict[str, Any]] = []
    for rec in questions:
        question = rec.get("question") or ""
        resolve_time_s = rec.get("resolve_time")
        if not question or not resolve_time_s:
            continue
        try:
            resolve_dt = parse_iso8601_to_utc(resolve_time_s)
        except Exception:
            continue
        tags = rec.get("tags") or rec.get("categories") or []
        query = _build_query(question, tags if isinstance(tags, list) else [])
        rss_url = _google_news_rss(query)
        feed = _fetch_feed(rss_url)

        cutoff = news_cutoff(resolve_dt, days_before=min_days_before)
        articles: List[Dict[str, Any]] = []
        for entry in getattr(feed, "entries", [])[:40]:
            url = getattr(entry, "link", None)
            title = getattr(entry, "title", None)
            if not url or not title:
                continue
            pdt = _entry_time(entry)
            if not pdt:
                # If no time, skip to be safe
                continue
            if not article_is_safe(pdt, resolve_dt, min_days_before=min_days_before):
                continue
            # Fetch and extract article content
            try:
                html = _http_get(url)
            except Exception:
                continue
            content = _extract_content(html, url)
            if not content or len(content) < 300:
                # Skip very short/empty pages
                continue
            # Try to refine publish date from page metadata; still enforce leakage
            page_dt = _parse_datetime_candidates(html) or pdt
            if not article_is_safe(page_dt, resolve_dt, min_days_before=min_days_before):
                continue
            articles.append({
                "url": url,
                "title": title,
                "publish_date": to_utc_iso(page_dt),
                "snippet": _short_summary(entry),
                "content": content,
            })
            if len(articles) >= 8:
                break

        if len(articles) < min_articles:
            # Skip this question to avoid leakage or weak evidence
            continue

        rec_out = dict(rec)
        rec_out["articles"] = articles
        results.append(rec_out)
        time.sleep(sleep_s)

    # Write JSONL
    _ensure_parent_dirs(out_path)
    mode = "a" if append else "w"
    with open(out_path, mode, encoding="utf-8") as f:
        for rec in results:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"Augmented {len(results)} questions with news -> {out_path}")
    return 0


def _ensure_parent_dirs(path: str) -> None:
    import os

    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Augment questions with Google News RSS articles")
    p.add_argument("--in", dest="inp", required=True, help="Input JSONL of questions")
    p.add_argument("--out", required=True, help="Output JSONL with articles")
    p.add_argument("--min-days-before", type=int, default=5)
    p.add_argument("--min-articles", type=int, default=3)
    p.add_argument("--limit", type=int, help="Process only the first N questions")
    p.add_argument("--offset", type=int, default=0, help="Start from this index in the input file")
    p.add_argument("--append", action="store_true", help="Append to the output file instead of overwriting")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    return augment(args.inp, args.out, min_days_before=args.min_days_before, min_articles=args.min_articles, limit=args.limit, offset=args.offset, append=args.append)


if __name__ == "__main__":
    sys.exit(main())
