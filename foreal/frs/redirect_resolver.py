    #!/usr/bin/env python3
"""
Redirect Resolver — Headless Only (v3, fixes chrome-error://chromewebdata/)
--------------------------------------------------------------------------
- Playwright headless only (no HTTP client)
- Creates CSV first and appends rows incrementally
- Pre-warms & auto-accepts Google consent
- Two-phase navigation to avoid chrome-error://chromewebdata/ results:
  Phase A: light page (block heavy resources)
  Phase B (on failure): fresh page, no blocking, longer waits, ignore HTTPS errors
- Treats non-http(s) final schemes (e.g., chrome-error://) as failures and retries

Usage:
  pip install playwright
  playwright install
  python redirect_resolver_headless_v3.py input.json -o redirects.csv \
    --concurrency 4 --max-nav-wait 25 --network-idle-ms 1200 --retries 2

CSV columns: original_url, final_url, http_status_code, status, elapsed_s, notes
"""
from __future__ import annotations
import argparse
import asyncio
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

from playwright.async_api import async_playwright, Page, BrowserContext, TimeoutError as PWTimeout

# ----------------------- JSON URL Extraction ----------------------- #

def extract_urls_from_json(data: Any) -> List[str]:
    urls: List[str] = []
    def _walk(obj: Any):
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k.lower() == "url" and isinstance(v, str):
                    urls.append(v.strip())
                _walk(v)
        elif isinstance(obj, list):
            for item in obj:
                _walk(item)
    _walk(data)
    # de-dup preserve order
    seen=set(); out=[]
    for u in urls:
        if u and u not in seen:
            seen.add(u); out.append(u)
    return out

# ----------------------- Consent Helpers ----------------------- #

CONSENT_SELECTORS: List[str] = [
    'button:has-text("Accept All")',
    'button:has-text("Accept all")',
    'button:has-text("I agree")',
    'button:has-text("I Accept")',
    'button[aria-label*="Accept"]',
    'button:has-text("Agree")',
    'button:has-text("Allow all")',
    'button:has-text("Alle akzeptieren")',
    'button:has-text("Zustimmen")',
    'button:has-text("Einverstanden")',
    'button:has-text("Akzeptieren")',
    'text=Accept & continue',
    'text=Accept and continue',
    '#L2AGLb',
    '#introAgreeButton',
    'form[action*="consent"] button[type="submit"]',
]

async def try_accept_consent(page: Page, max_clicks: int = 3) -> int:
    clicks = 0
    for sel in CONSENT_SELECTORS:
        if clicks >= max_clicks:
            break
        try:
            el = await page.query_selector(sel)
            if el and await el.is_visible():
                await el.click(timeout=1500)
                clicks += 1
        except Exception:
            pass
    return clicks

# ----------------------- Strategies ----------------------- #

DEFAULT_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)

ERROR_SCHEMES = {"chrome-error", "about", "data"}

async def prewarm_google_consent(context: BrowserContext, timeout_ms: int) -> None:
    page = await context.new_page()
    try:
        await page.goto(
            "https://consent.google.com?hl=en&origin=https://news.google.com&continue=https://news.google.com/",
            wait_until="domcontentloaded",
            timeout=timeout_ms,
        )
        await try_accept_consent(page, max_clicks=3)
        try:
            await page.wait_for_load_state("networkidle", timeout=timeout_ms)
        except Exception:
            pass
    finally:
        await page.close()

async def wait_until_not_consent(page: Page, timeout_ms: int) -> None:
    await page.wait_for_function(
        "() => !location.hostname.includes('consent.google') && !location.hostname.includes('consent.youtube')",
        timeout=timeout_ms,
    )

def is_bad_final(url: str) -> bool:
    try:
        p = urlparse(url)
        return (p.scheme in ERROR_SCHEMES) or (not p.scheme.startswith("http"))
    except Exception:
        return True

async def phase_nav(page: Page, url: str, max_wait_ms: int, idle_ms: int, light: bool, expect_google: bool) -> Tuple[str, Optional[int]]:
    if light:
        # Block heavy resources to reduce stalls
        await page.route("**/*", lambda route: asyncio.create_task(
            route.abort() if route.request.resource_type in {"image","media","font","stylesheet"} else route.continue_()
        ))
    status_code: Optional[int] = None
    resp = await page.goto(url, wait_until="domcontentloaded", timeout=max_wait_ms)
    if resp:
        try:
            status_code = resp.status
        except Exception:
            status_code = None
    await try_accept_consent(page, max_clicks=3)

    if expect_google:
        try:
            await wait_until_not_consent(page, timeout_ms=max_wait_ms)
        except Exception:
            pass
    try:
        await page.wait_for_load_state("networkidle", timeout=max_wait_ms)
    except Exception:
        pass
    await page.wait_for_timeout(idle_ms)
    return page.url, status_code

async def browser_final_url(
    context: BrowserContext,
    url: str,
    max_wait_ms: int,
    idle_ms: int,
    retries: int,
) -> Tuple[str, Optional[int], str]:
    notes: List[str] = []
    attempt = 0
    last_status: Optional[int] = None

    # Decide if it's a Google News style URL
    host = urlparse(url).netloc
    expect_google = ("news.google." in host) or ("google.com" in host and "/rss/" in url)

    while attempt <= retries:
        # Phase A: light page
        page = await context.new_page()
        try:
            final_url, last_status = await phase_nav(page, url, max_wait_ms, idle_ms, light=True, expect_google=expect_google)
            if not is_bad_final(final_url) and "consent." not in final_url:
                return final_url, last_status, "; ".join(notes)
            notes.append(f"phaseA_bad_final:{final_url}")
        except PWTimeout:
            notes.append(f"phaseA_timeout:{max_wait_ms}ms")
        finally:
            await page.close()

        # Phase B: heavy page, ignore HTTPS errors, longer waits
        page = await context.new_page(ignore_https_errors=True)
        try:
            long_wait = int(max_wait_ms * 1.5)
            long_idle = int(idle_ms * 1.5)
            final_url, last_status = await phase_nav(page, url, long_wait, long_idle, light=False, expect_google=expect_google)
            if not is_bad_final(final_url) and "consent." not in final_url:
                return final_url, last_status, "; ".join(notes)
            notes.append(f"phaseB_bad_final:{final_url}")
        except PWTimeout:
            notes.append(f"phaseB_timeout:{int(max_wait_ms*1.5)}ms")
        finally:
            await page.close()

        # Prepare next attempt
        attempt += 1
        max_wait_ms = int(max_wait_ms * 1.3)
        idle_ms = int(idle_ms * 1.3)

    # If we exhausted retries, surface whatever we last saw (even if bad)
    return final_url if 'final_url' in locals() else url, last_status, "; ".join(notes)

# ----------------------- Worker ----------------------- #

async def resolve_one(
    semaphore: asyncio.Semaphore,
    context: BrowserContext,
    url: str,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    start = time.perf_counter()
    async with semaphore:
        try:
            final_url, status_code, notes = await browser_final_url(
                context,
                url,
                max_wait_ms=int(args.max_nav_wait * 1000),
                idle_ms=int(args.network_idle_ms),
                retries=args.retries,
            )
            elapsed = time.perf_counter() - start
            status = "OK"
            if is_bad_final(final_url) or "consent." in final_url:
                status = "ERROR"
            return {
                "original_url": url,
                "final_url": final_url,
                "http_status_code": status_code if status_code is not None else "",
                "status": status,
                "elapsed_s": f"{elapsed:.2f}",
                "notes": notes,
            }
        except Exception as e:
            elapsed = time.perf_counter() - start
            return {
                "original_url": url,
                "final_url": "",
                "http_status_code": "",
                "status": "ERROR",
                "elapsed_s": f"{elapsed:.2f}",
                "notes": f"browser_error: {e.__class__.__name__}: {e}",
            }

# ----------------------- CSV + Orchestration ----------------------- #

FIELDNAMES = [
    "original_url",
    "final_url",
    "http_status_code",
    "status",
    "elapsed_s",
    "notes",
]

async def run(args: argparse.Namespace) -> None:
    # Load JSON(s)
    all_urls: List[str] = []
    for path in args.inputs:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            all_urls.extend(extract_urls_from_json(data))

    # Deduplicate
    seen=set(); uniq=[]
    for u in all_urls:
        if u not in seen:
            seen.add(u); uniq.append(u)

    if not uniq:
        print("No URLs found under 'url' fields.")
        return

    print(f"Found {len(uniq)} unique URL(s). Starting resolution with concurrency={args.concurrency}...")

    # Create CSV first
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader(); f.flush()

        semaphore = asyncio.Semaphore(args.concurrency)

        async with async_playwright() as p:
            browser = await p.chromium.launch(
                headless=True,
                args=[
                    "--disable-blink-features=AutomationControlled",
                    "--disable-features=IsolateOrigins,site-per-process,BlockInsecurePrivateNetworkRequests",
                    "--no-sandbox",
                ],
            )
            context = await browser.new_context(
                user_agent=DEFAULT_UA,
                viewport={"width": 1366, "height": 768},
                java_script_enabled=True,
                locale="en-GB",
                timezone_id="Europe/Berlin",
            )
            await context.add_init_script("""
                Object.defineProperty(navigator, 'webdriver', {get: () => undefined});
            """)

            # Pre-accept Google consent once
            try:
                await prewarm_google_consent(context, timeout_ms=int(args.max_nav_wait * 1000))
            except Exception:
                pass

            try:
                tasks = [resolve_one(semaphore, context, url, args) for url in uniq]
                for coro in asyncio.as_completed(tasks):
                    res = await coro
                    writer.writerow(res); f.flush()
                    print(f"[ {res['status']:<5} ] {res['original_url']} -> {res['final_url'] or '—'} ({res['elapsed_s']}s)")
            finally:
                await context.close(); await browser.close()

    print(f"\nWrote results incrementally to {Path(args.output).resolve()}.")

# ----------------------- CLI ----------------------- #

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Resolve final URLs from JSON 'url' fields using a headless browser (incremental CSV, v3).")
    parser.add_argument("inputs", nargs="+", type=Path, help="Input JSON file(s)")
    parser.add_argument("-o", "--output", type=Path, default=Path("redirects.csv"), help="Output CSV path")
    parser.add_argument("--concurrency", type=int, default=4, help="Concurrent browser navigations")
    parser.add_argument("--max-nav-wait", type=float, default=25.0, help="Max browser navigation wait (s)")
    parser.add_argument("--network-idle-ms", dest="network_idle_ms", type=int, default=1200, help="Extra wait after networkidle (ms)")
    parser.add_argument("--retries", type=int, default=2, help="Retries per URL on timeout/bad final")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    try:
        asyncio.run(run(args))
    except KeyboardInterrupt:
        print("Interrupted by user.")
        return 130
    except Exception as e:
        print(f"Fatal error: {e}")
        return 1
    return 0

if __name__ == "__main__":
    sys.exit(main())
