#!/usr/bin/env python3
"""
FRS Integrated Resolver & Extractor - Complete Pipeline
Combines Playwright URL resolution with Selenium content extraction and consent handling

This script integrates:
1. Playwright-based redirect resolver for Google News URLs
2. Selenium-based content extraction with advanced consent handling
3. Batch processing with progress saving and checkpoint recovery

Usage:
    python frs_integrated_resolver_extractor.py --batch 1 --start-fresh
    python frs_integrated_resolver_extractor.py --batch 1 --resume
"""

import json
import time
import logging
import random
import re
import asyncio
import csv
import argparse
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse, unquote

# Playwright imports
from playwright.async_api import async_playwright, Page, BrowserContext, TimeoutError as PWTimeout

# Selenium imports
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import TimeoutException, WebDriverException, NoSuchElementException, ElementClickInterceptedException, StaleElementReferenceException
from webdriver_manager.chrome import ChromeDriverManager
import requests

# Configure logging with UTF-8 encoding
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('frs_integrated_processing.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ====================== URL RESOLUTION PHASE ======================

# Consent handling for Playwright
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

DEFAULT_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)

ERROR_SCHEMES = {"chrome-error", "about", "data"}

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

async def resolve_single_url(context: BrowserContext, url: str, max_wait_ms: int = 25000, idle_ms: int = 1200, retries: int = 2) -> Tuple[str, Optional[int], str]:
    """Resolve a single URL using Playwright with retry logic"""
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

    # If we exhausted retries, return the original URL as fallback
    return url, last_status, "; ".join(notes) + "; fallback_to_original"

# ====================== CONTENT EXTRACTION PHASE ======================

# Enhanced consent handling constants for Selenium
CONSENT_ACCEPT = [
    r"\baccept all\b", r"\bi agree\b", r"\bagree & (?:proceed|continue)\b",
    r"\bok(?:ay)?\b", r"\bgot it\b", r"\bauf alle.*zulassen\b", r"\balles akzeptieren\b"
]
CONSENT_MANAGE = [r"\bmanage\b", r"\boptions\b", r"\bsettings\b", r"\bcustomi[sz]e\b",
                  r"\bmore options\b", r"\bprefs?\b", r"\bchoices?\b"]
CONSENT_SAVE   = [r"\bsave\b", r"\bconfirm\b", r"\bsubmit\b", r"\baccept(?: & close)?\b",
                  r"\bsave & exit\b", r"\ballow all\b"]
CONSENT_REJECT = [r"\breject all\b", r"\bdecline all\b", r"\brefuse all\b", r"\bnecessary only\b", 
                  r"\bessential only\b", r"\bdeny\b", r"\breject\b", r"\bdecline\b"]

class IntegratedProcessor:
    def __init__(self):
        self.processed_count = 0
        self.success_count = 0
        self.skipped_count = 0
        self.error_count = 0
        
    def setup_selenium_driver(self):
        """Set up Selenium Chrome driver with optimized settings"""
        chrome_options = Options()
        chrome_options.add_argument("--headless")
        chrome_options.add_argument("--no-sandbox")
        chrome_options.add_argument("--disable-dev-shm-usage")
        chrome_options.add_argument("--disable-gpu")
        chrome_options.add_argument("--window-size=1920,1080")
        chrome_options.add_argument("--disable-blink-features=AutomationControlled")
        chrome_options.add_experimental_option("excludeSwitches", ["enable-automation"])
        chrome_options.add_experimental_option('useAutomationExtension', False)
        
        service = Service(ChromeDriverManager().install())
        driver = webdriver.Chrome(service=service, options=chrome_options)
        driver.execute_script("Object.defineProperty(navigator, 'webdriver', {get: () => undefined})")
        
        return driver

    def detect_consent_page(self, driver, url):
        """Detect if we're on a consent/cookie page with 29 indicators"""
        consent_indicators = [
            # English variations
            'accept cookies', 'cookie policy', 'privacy policy', 'cookie preferences',
            'manage cookies', 'cookie settings', 'privacy settings', 'cookie notice',
            'accept all cookies', 'necessary cookies', 'cookie consent', 'privacy notice',
            'data protection', 'gdpr', 'cookie banner', 'privacy banner',
            'accept all', 'reject all', 'cookies and tracking', 'tracking preferences',
            
            # German variations (common in European sites)
            'cookies akzeptieren', 'datenschutz', 'alle akzeptieren', 'cookie-einstellungen',
            'privatsphäre', 'datenverwendung', 'zustimmen', 'ablehnen',
            
            # URL patterns
            'consent.', 'gdpr', 'privacy', 'cookie'
        ]
        
        try:
            page_text = driver.page_source.lower()
            current_url = driver.current_url.lower()
            page_title = driver.title.lower()
            
            # Check for indicators in page content, URL, and title
            total_matches = 0
            for indicator in consent_indicators:
                if (indicator in page_text or 
                    indicator in current_url or 
                    indicator in page_title):
                    total_matches += 1
            
            # If we have 2+ matches, likely a consent page
            is_consent = total_matches >= 2
            
            logger.info(f"Consent detection for {url}: {total_matches} matches, is_consent: {is_consent}")
            return is_consent
            
        except Exception as e:
            logger.error(f"Error detecting consent page for {url}: {e}")
            return False

    def find_clickable_elements(self, driver, patterns, timeout=3):
        """Find clickable elements matching patterns with advanced selectors"""
        elements = []
        
        # Advanced selector patterns
        selectors = [
            "button", "a", "div[role='button']", "span[role='button']",
            "[onclick]", ".btn", ".button", "[data-testid*='button']",
            "[aria-label*='accept']", "[aria-label*='agree']", "[aria-label*='consent']",
            "[data-cy*='accept']", "[data-qa*='accept']"
        ]
        
        for selector in selectors:
            try:
                found_elements = driver.find_elements(By.CSS_SELECTOR, selector)
                for element in found_elements:
                    try:
                        if element.is_displayed() and element.is_enabled():
                            text = (element.text or element.get_attribute('value') or 
                                  element.get_attribute('aria-label') or '').lower()
                            
                            for pattern in patterns:
                                if re.search(pattern, text, re.IGNORECASE):
                                    elements.append((element, text, pattern))
                                    break
                    except Exception:
                        continue
            except Exception:
                continue
                
        return elements

    def handle_consent_advanced(self, driver, url, max_layers=5):
        """Advanced consent handling with 5-layer nested support"""
        manual_check_urls = []
        
        for layer in range(max_layers):
            logger.info(f"Processing consent layer {layer + 1}/{max_layers} for {url}")
            
            if not self.detect_consent_page(driver, url):
                logger.info(f"No consent page detected at layer {layer + 1}")
                break
                
            # Priority 1: Try "Reject all" first (most privacy-friendly)
            reject_elements = self.find_clickable_elements(driver, CONSENT_REJECT)
            if reject_elements:
                element, text, pattern = reject_elements[0]
                logger.info(f"Clicking REJECT element: '{text}' (pattern: {pattern})")
                try:
                    driver.execute_script("arguments[0].click();", element)
                    time.sleep(2)
                    continue
                except Exception as e:
                    logger.warning(f"Failed to click reject element: {e}")
            
            # Priority 2: Try "Accept all" if reject not available
            accept_elements = self.find_clickable_elements(driver, CONSENT_ACCEPT)
            if accept_elements:
                element, text, pattern = accept_elements[0]
                logger.info(f"Clicking ACCEPT element: '{text}' (pattern: {pattern})")
                try:
                    driver.execute_script("arguments[0].click();", element)
                    time.sleep(2)
                    continue
                except Exception as e:
                    logger.warning(f"Failed to click accept element: {e}")
            
            # Priority 3: Try manage/settings then save
            manage_elements = self.find_clickable_elements(driver, CONSENT_MANAGE)
            if manage_elements:
                element, text, pattern = manage_elements[0]
                logger.info(f"Clicking MANAGE element: '{text}' (pattern: {pattern})")
                try:
                    driver.execute_script("arguments[0].click();", element)
                    time.sleep(2)
                    
                    # After clicking manage, look for save/confirm
                    save_elements = self.find_clickable_elements(driver, CONSENT_SAVE)
                    if save_elements:
                        save_element, save_text, save_pattern = save_elements[0]
                        logger.info(f"Clicking SAVE element: '{save_text}' (pattern: {save_pattern})")
                        driver.execute_script("arguments[0].click();", save_element)
                        time.sleep(2)
                    continue
                except Exception as e:
                    logger.warning(f"Failed to click manage element: {e}")
            
            # If no patterns worked, we might be stuck
            logger.warning(f"No consent patterns found at layer {layer + 1}, may need manual check")
            manual_check_urls.append(driver.current_url)
            break
        
        # Final check after all layers
        final_is_consent = self.detect_consent_page(driver, url)
        if final_is_consent:
            logger.warning(f"Still on consent page after {max_layers} layers, adding to manual check")
            manual_check_urls.append(driver.current_url)
        
        return not final_is_consent, manual_check_urls

    def extract_content_selenium(self, url, timeout=30):
        """Extract content using Selenium with advanced consent handling"""
        driver = None
        try:
            driver = self.setup_selenium_driver()
            driver.set_page_load_timeout(timeout)
            
            logger.info(f"Loading page: {url}")
            driver.get(url)
            time.sleep(3)
            
            # Handle consent with advanced 5-layer support
            consent_handled, manual_urls = self.handle_consent_advanced(driver, url)
            
            if not consent_handled:
                logger.warning(f"Consent handling failed for {url}, proceeding anyway")
            
            # Extract content
            content = ""
            try:
                # Try multiple content extraction strategies
                content_selectors = [
                    "article", "[role='main']", "main", ".article-content",
                    ".post-content", ".content", ".entry-content", "#content",
                    "p", ".text", ".article-body"
                ]
                
                for selector in content_selectors:
                    elements = driver.find_elements(By.CSS_SELECTOR, selector)
                    if elements:
                        texts = []
                        for elem in elements[:10]:  # Limit to avoid too much content
                            try:
                                text = elem.text.strip()
                                if len(text) > 50:  # Only meaningful content
                                    texts.append(text)
                            except Exception:
                                continue
                        if texts:
                            content = "\n\n".join(texts)
                            break
                
                if not content:
                    # Fallback to body text
                    body = driver.find_element(By.TAG_NAME, "body")
                    content = body.text[:10000]  # Limit content size
                
            except Exception as e:
                logger.error(f"Content extraction failed for {url}: {e}")
                content = f"Content extraction error: {e}"
            
            # Get final URL and title
            final_url = driver.current_url
            title = driver.title
            
            return {
                "success": True,
                "final_url": final_url,
                "title": title,
                "content": content,
                "word_count": len(content.split()),
                "character_count": len(content),
                "manual_check_urls": manual_urls,
                "extraction_method": "selenium_enhanced"
            }
            
        except Exception as e:
            logger.error(f"Selenium extraction failed for {url}: {e}")
            return {
                "success": False,
                "error": str(e),
                "extraction_method": "selenium_enhanced"
            }
        finally:
            if driver:
                driver.quit()

    async def process_batch(self, batch_data, batch_num, start_fresh=False):
        """Process a batch with integrated URL resolution and content extraction"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = f"frs_data/processed/frs_INTEGRATED_batch_{batch_num}_{timestamp}.json"
        progress_file = f"frs_integrated_progress_{timestamp}.json"
        
        # Load progress if resuming
        processed_ids = set()
        if not start_fresh and Path(progress_file).exists():
            with open(progress_file, 'r', encoding='utf-8') as f:
                progress_data = json.load(f)
                processed_ids = set(progress_data.get('processed_ids', []))
                logger.info(f"Resuming from progress file, {len(processed_ids)} already processed")
        
        results = []
        
        # Set up Playwright context for URL resolution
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
            
            # Pre-warm Google consent
            try:
                await prewarm_google_consent(context, timeout_ms=25000)
                logger.info("Google consent pre-warmed successfully")
            except Exception as e:
                logger.warning(f"Failed to pre-warm Google consent: {e}")
            
            try:
                for entry in batch_data:
                    entry_id = entry.get('id')
                    if entry_id in processed_ids:
                        logger.info(f"Skipping already processed entry: {entry_id}")
                        self.skipped_count += 1
                        continue
                    
                    logger.info(f"Processing entry {entry_id} ({self.processed_count + 1}/{len(batch_data)})")
                    
                    # Process evidence URLs
                    evidence_results = []
                    for evidence in entry.get('evidence', []):
                        original_url = evidence.get('url', '')
                        if not original_url:
                            continue
                        
                        try:
                            # Phase 1: Resolve URL using Playwright
                            logger.info(f"Resolving URL: {original_url}")
                            resolved_url, status_code, resolution_notes = await resolve_single_url(
                                context, original_url
                            )
                            logger.info(f"Resolved to: {resolved_url}")
                            
                            # Phase 2: Extract content using Selenium
                            logger.info(f"Extracting content from: {resolved_url}")
                            extraction_result = self.extract_content_selenium(resolved_url)
                            
                            # Combine results
                            evidence_result = evidence.copy()
                            evidence_result.update({
                                'original_url': original_url,
                                'resolved_url': resolved_url,
                                'resolution_status_code': status_code,
                                'resolution_notes': resolution_notes,
                                **extraction_result
                            })
                            
                            evidence_results.append(evidence_result)
                            
                            if extraction_result.get('success'):
                                self.success_count += 1
                                logger.info(f"Successfully extracted {extraction_result.get('character_count', 0)} characters")
                            else:
                                self.error_count += 1
                                logger.error(f"Content extraction failed: {extraction_result.get('error', 'Unknown error')}")
                        
                        except Exception as e:
                            self.error_count += 1
                            logger.error(f"Failed to process evidence URL {original_url}: {e}")
                            evidence_result = evidence.copy()
                            evidence_result.update({
                                'original_url': original_url,
                                'error': str(e),
                                'success': False
                            })
                            evidence_results.append(evidence_result)
                    
                    # Update entry with processed evidence
                    result_entry = entry.copy()
                    result_entry['evidence'] = evidence_results
                    result_entry['processing_timestamp'] = datetime.now().isoformat()
                    results.append(result_entry)
                    
                    # Update progress
                    processed_ids.add(entry_id)
                    self.processed_count += 1
                    
                    # Save progress every 5 entries
                    if self.processed_count % 5 == 0:
                        progress_data = {
                            'processed_ids': list(processed_ids),
                            'timestamp': datetime.now().isoformat(),
                            'stats': {
                                'processed': self.processed_count,
                                'success': self.success_count,
                                'errors': self.error_count,
                                'skipped': self.skipped_count
                            }
                        }
                        with open(progress_file, 'w', encoding='utf-8') as f:
                            json.dump(progress_data, f, indent=2, ensure_ascii=False)
                        
                        # Save intermediate results
                        with open(output_file, 'w', encoding='utf-8') as f:
                            json.dump(results, f, indent=2, ensure_ascii=False)
                        
                        logger.info(f"Progress saved: {self.processed_count} processed, {self.success_count} successful")
            
            finally:
                await context.close()
                await browser.close()
        
        # Save final results
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Batch {batch_num} processing complete!")
        logger.info(f"Total processed: {self.processed_count}")
        logger.info(f"Successful extractions: {self.success_count}")
        logger.info(f"Errors: {self.error_count}")
        logger.info(f"Skipped: {self.skipped_count}")
        logger.info(f"Results saved to: {output_file}")
        
        return output_file

def main():
    parser = argparse.ArgumentParser(description="Integrated FRS URL Resolution and Content Extraction")
    parser.add_argument('--batch', type=int, required=True, help='Batch number to process')
    parser.add_argument('--start-fresh', action='store_true', help='Start fresh (ignore existing progress)')
    parser.add_argument('--resume', action='store_true', help='Resume from existing progress')
    
    args = parser.parse_args()
    
    # Load batch data
    batch_file = f"frs_data/processed/frs_ENHANCED_OXYLABS_batch_{args.batch}_20250923_112801.json"
    if not Path(batch_file).exists():
        logger.error(f"Batch file not found: {batch_file}")
        return
    
    with open(batch_file, 'r', encoding='utf-8') as f:
        batch_data = json.load(f)
    
    logger.info(f"Loaded batch {args.batch} with {len(batch_data)} entries")
    
    # Process batch
    processor = IntegratedProcessor()
    
    async def run_processing():
        return await processor.process_batch(
            batch_data, 
            args.batch, 
            start_fresh=args.start_fresh
        )
    
    output_file = asyncio.run(run_processing())
    logger.info(f"Processing complete! Output saved to: {output_file}")

if __name__ == "__main__":
    main()