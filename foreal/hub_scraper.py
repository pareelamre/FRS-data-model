#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
from urllib.parse import urljoin, urlparse
import urllib.robotparser as robotparser
import xml.etree.ElementTree as ET

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import feedparser

try:
    from newspaper import Article  # type: ignore
except Exception:
    Article = None


DESKTOP_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)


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
        "User-Agent": DESKTOP_UA,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    })
    # default timeout
    orig = s.request

    def req(method, url, **kwargs):
        if "timeout" not in kwargs:
            kwargs["timeout"] = timeout
        return orig(method, url, **kwargs)

    s.request = req  # type: ignore
    return s


def allowed_by_robots(url: str, ua: str = DESKTOP_UA) -> bool:
    try:
        p = urlparse(url)
        robots_url = f"{p.scheme}://{p.netloc}/robots.txt"
        rp = robotparser.RobotFileParser()
        rp.set_url(robots_url)
        rp.read()
        return rp.can_fetch(ua, url)
    except Exception:
        return True


def discover_rss_links(html: str, base: str) -> List[str]:
    links = re.findall(r'<link[^>]+type=["\']application/rss\+xml["\'][^>]*>', html, flags=re.I)
    hrefs: List[str] = []
    for link in links:
        m = re.search(r'href=["\']([^"\']+)["\']', link, re.I)
        if m:
            hrefs.append(urljoin(base, m.group(1)))
    return list(dict.fromkeys(hrefs))


def parse_rss_feed(url: str, max_items: int) -> List[Dict[str, Any]]:
    parsed = feedparser.parse(url)
    items: List[Dict[str, Any]] = []
    for e in parsed.entries:
        link = getattr(e, "link", None)
        title = getattr(e, "title", None)
        if not link:
            continue
        items.append({
            "url": link,
            "title": title,
            "summary": getattr(e, "summary", None),
            "publishedAt": getattr(e, "published", None),
        })
        if len(items) >= max_items:
            break
    return items


def discover_sitemaps(base_url: str, session: requests.Session) -> List[str]:
    sitemaps: List[str] = []
    try:
        # robots.txt may declare sitemaps
        p = urlparse(base_url)
        robots_url = f"{p.scheme}://{p.netloc}/robots.txt"
        r = session.get(robots_url)
        if r.ok:
            for line in r.text.splitlines():
                line = line.strip()
                if line.lower().startswith("sitemap:"):
                    sm = line.split(":", 1)[1].strip()
                    sitemaps.append(sm)
    except Exception:
        pass
    # also try common location
    try:
        p = urlparse(base_url)
        common = f"{p.scheme}://{p.netloc}/sitemap.xml"
        if common not in sitemaps:
            resp = session.get(common)
            if resp.ok and resp.text.strip().startswith("<?xml"):
                sitemaps.append(common)
    except Exception:
        pass
    # dedupe
    return list(dict.fromkeys(sitemaps))


def parse_sitemap_urls(url: str, session: requests.Session, max_items: int) -> List[str]:
    try:
        resp = session.get(url)
        resp.raise_for_status()
        root = ET.fromstring(resp.content)
        ns = {
            'sm': 'http://www.sitemaps.org/schemas/sitemap/0.9'
        }
        urls: List[str] = []
        # sitemapindex
        for loc in root.findall('.//{http://www.sitemaps.org/schemas/sitemap/0.9}sitemap/{http://www.sitemaps.org/schemas/sitemap/0.9}loc'):
            if len(urls) >= max_items:
                break
            child = loc.text.strip()
            urls.extend(parse_sitemap_urls(child, session, max_items - len(urls)))
            if len(urls) >= max_items:
                break
        if urls:
            return urls[:max_items]
        # urlset
        for loc in root.findall('.//{http://www.sitemaps.org/schemas/sitemap/0.9}url/{http://www.sitemaps.org/schemas/sitemap/0.9}loc'):
            if len(urls) >= max_items:
                break
            if loc.text:
                urls.append(loc.text.strip())
        return urls[:max_items]
    except Exception:
        return []


def scrape_article(url: str) -> Dict[str, Any]:
    if Article is None:
        return {"url": url, "title": None, "text": None, "authors": [], "publish_date": None}
    art = Article(url)
    art.download()
    art.parse()
    return {
        "url": url,
        "title": art.title,
        "text": art.text,
        "authors": art.authors,
        "publish_date": art.publish_date.isoformat() if art.publish_date else None,
    }


def crawl_index(session: requests.Session, base_url: str, max_items: int, delay: float) -> List[str]:
    resp = session.get(base_url)
    resp.raise_for_status()
    html = resp.text
    # naive link extraction
    hrefs = re.findall(r'href=["\']([^"\']+)["\']', html, flags=re.I)
    # keep same-domain absolute/relative links
    base_netloc = urlparse(base_url).netloc
    urls: List[str] = []
    for h in hrefs:
        u = urljoin(base_url, h)
        if urlparse(u).netloc != base_netloc:
            continue
        if not allowed_by_robots(u):
            continue
        urls.append(u)
        if len(urls) >= max_items:
            break
    time.sleep(delay)
    return list(dict.fromkeys(urls))


def scrape_site(site: str, out: str, max_items: int, delay: float) -> Dict[str, Any]:
    s = session_with_retries()
    items: List[Dict[str, Any]] = []
    base = ""
    rss_candidates: List[str] = []
    if site == "sigma":
        base = "http://www.sigmascan.org/"
    elif site == "future-timeline":
        base = "http://seikatsusoken.jp/futuretimeline/"
    else:
        raise SystemExit("Unknown site. Use --site sigma or --site future-timeline")

    try:
        r = s.get(base)
        r.raise_for_status()
        rss_candidates = discover_rss_links(r.text, base)
    except Exception:
        rss_candidates = []

    # Try RSS first
    for rss in rss_candidates:
        try:
            feed_items = parse_rss_feed(rss, max_items)
            items.extend(feed_items)
            break
        except Exception:
            continue

    # If no RSS items, try sitemaps
    if not items:
        sitemaps = discover_sitemaps(base, s)
        for sm in sitemaps:
            urls = parse_sitemap_urls(sm, s, max_items)
            if urls:
                for u in urls:
                    try:
                        if not allowed_by_robots(u):
                            continue
                        meta = scrape_article(u)
                        items.append({
                            "url": meta["url"],
                            "title": meta["title"],
                            "text": meta["text"],
                            "authors": meta["authors"],
                            "publish_date": meta["publish_date"],
                            "source_domain": urlparse(u).netloc,
                            "source_type": "forecasting_hub",
                        })
                        if len(items) >= max_items:
                            break
                        time.sleep(delay)
                    except Exception:
                        continue
            if items:
                break
    # If still nothing, crawl index links directly
    if not items:
        link_urls = crawl_index(s, base, max_items=max_items, delay=delay)
        for u in link_urls:
            try:
                if not allowed_by_robots(u):
                    continue
                meta = scrape_article(u)
                items.append({
                    "url": meta["url"],
                    "title": meta["title"],
                    "text": meta["text"],
                    "authors": meta["authors"],
                    "publish_date": meta["publish_date"],
                    "source_domain": urlparse(u).netloc,
                    "source_type": "forecasting_hub",
                })
                if len(items) >= max_items:
                    break
                time.sleep(delay)
            except Exception:
                continue

    # If RSS items found, hydrate with article text
    hydrated: List[Dict[str, Any]] = []
    for it in items[:max_items]:
        url = it.get("url")
        if not url:
            continue
        if not allowed_by_robots(url):
            continue
        try:
            meta = scrape_article(url)
            it.update({
                "url": meta["url"],
                "title": it.get("title") or meta["title"],
                "text": meta["text"],
                "authors": meta["authors"],
                "publish_date": it.get("publishedAt") or meta["publish_date"],
                "source_domain": urlparse(meta["url"]).netloc,
                "source_type": "forecasting_hub",
            })
            hydrated.append(it)
        except Exception:
            continue
        time.sleep(delay)

    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(hydrated or items, f, indent=2, ensure_ascii=False)
    return {"site": site, "count": len(hydrated or items), "out": out}


def main():
    p = argparse.ArgumentParser(description="Scrape forecasting hubs (Sigma Scan, Future Timeline, Gov UK Horizon, Metaculus Top-50) into JSON items")
    p.add_argument("--site", choices=["sigma", "future-timeline", "gov-uk-horizon", "metaculus-top50", "future-timeline-cat6"], required=True)
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--max-items", type=int, default=100)
    p.add_argument("--delay", type=float, default=0.5)
    args = p.parse_args()

    # Map extended site aliases to base seeds
    if args.site == "gov-uk-horizon":
        # Use the group page as the index to discover links
        base_seed = "https://www.gov.uk/government/groups/horizon-scanning-programme-team"
    elif args.site == "metaculus-top50":
        base_seed = "https://www.metaculus.com/questions/?topic=top-50&for_main_feed=false"
    elif args.site == "future-timeline-cat6":
        base_seed = "https://seikatsusoken.jp/futuretimeline/search_category.php?category=6"
    else:
        base_seed = None

    if base_seed is not None:
        # Temporary override: treat as site-specific base
        def scrape_with_seed(seed_url: str) -> Dict[str, Any]:
            s = session_with_retries()
            items: List[Dict[str, Any]] = []
            try:
                r = s.get(seed_url)
                r.raise_for_status()
            except Exception:
                return {"site": args.site, "count": 0, "out": args.out}
            # Try to find RSS
            rss_candidates = discover_rss_links(r.text, seed_url)
            if rss_candidates:
                for rss in rss_candidates:
                    try:
                        feed_items = parse_rss_feed(rss, args.max_items)
                        items.extend(feed_items)
                        break
                    except Exception:
                        continue
            # Fall back to link extraction on the page
            if not items:
                hrefs = re.findall(r'href=["\']([^"\']+)["\']', r.text, flags=re.I)
                base_netloc = urlparse(seed_url).netloc
                urls: List[str] = []
                for h in hrefs:
                    u = urljoin(seed_url, h)
                    if urlparse(u).netloc != base_netloc:
                        continue
                    if not allowed_by_robots(u):
                        continue
                    urls.append(u)
                    if len(urls) >= args.max_items:
                        break
                urls = list(dict.fromkeys(urls))
                for u in urls:
                    try:
                        if not allowed_by_robots(u):
                            continue
                        meta = scrape_article(u)
                        items.append({
                            "url": meta["url"],
                            "title": meta["title"],
                            "text": meta["text"],
                            "authors": meta["authors"],
                            "publish_date": meta["publish_date"],
                            "source_domain": urlparse(u).netloc,
                            "source_type": "forecasting_hub",
                        })
                        if len(items) >= args.max_items:
                            break
                        time.sleep(args.delay)
                    except Exception:
                        continue
            os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(items, f, indent=2, ensure_ascii=False)
            return {"site": args.site, "count": len(items), "out": args.out}

        stats = scrape_with_seed(base_seed)
    else:
        stats = scrape_site(args.site, args.out, args.max_items, args.delay)
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
