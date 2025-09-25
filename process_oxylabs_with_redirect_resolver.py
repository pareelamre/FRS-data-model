#!/usr/bin/env python3
"""
OXYLABS Batch Processor with Redirect Resolver Integration
========================================================

This script processes OXYLABS batch files 2-81 using:
1. The provided redirect resolver for URL resolution
2. The same extractor logic used for frs_INTEGRATED_batch_1

Features:
- URL extraction from OXYLABS batch files
- Playwright-based URL resolution (headless)
- Selenium-based content extraction with advanced consent handling
- Progress tracking and checkpoint recovery
- Incremental saving and comprehensive logging
"""

import asyncio
import json
import logging
import os
import sys
import time
import csv
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import traceback
from urllib.parse import urlparse

# Import redirect resolver components
from playwright.async_api import async_playwright, Page, BrowserContext, TimeoutError as PWTimeout

# Import Selenium components for content extraction
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import TimeoutException, WebDriverException
from webdriver_manager.chrome import ChromeDriverManager
import requests
from bs4 import BeautifulSoup

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('oxylabs_redirect_processing.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ======================= REDIRECT RESOLVER COMPONENTS ======================= #

DEFAULT_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)

ERROR_SCHEMES = {"chrome-error", "about", "data"}

CONSENT_SELECTORS = [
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

def extract_urls_from_json(data: Any) -> List[str]:
    """Extract URLs from OXYLABS JSON data structure"""
    urls = []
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
    
    # Deduplicate while preserving order
    seen = set()
    result = []
    for u in urls:
        if u and u not in seen:
            seen.add(u)
            result.append(u)
    return result

async def try_accept_consent(page: Page, max_clicks: int = 3) -> int:
    """Try to accept consent forms"""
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
    """Pre-warm Google consent to avoid repeated consent pages"""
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
    """Wait until we're no longer on a consent page"""
    await page.wait_for_function(
        "() => !location.hostname.includes('consent.google') && !location.hostname.includes('consent.youtube')",
        timeout=timeout_ms,
    )

def is_bad_final(url: str) -> bool:
    """Check if final URL is bad (error schemes, non-http)"""
    try:
        p = urlparse(url)
        return (p.scheme in ERROR_SCHEMES) or (not p.scheme.startswith("http"))
    except Exception:
        return True

async def phase_nav(page: Page, url: str, max_wait_ms: int, idle_ms: int, light: bool, expect_google: bool) -> Tuple[str, Optional[int]]:
    """Navigate to URL with optional resource blocking"""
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
    """Resolve a single URL using the redirect resolver logic"""
    notes = []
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

        # Phase B: heavy page, longer waits
        page = await context.new_page()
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

    # If we exhausted retries, return what we last saw
    return final_url if 'final_url' in locals() else url, last_status, "; ".join(notes)

# ======================= CONTENT EXTRACTION COMPONENTS ======================= #

class ContentExtractor:
    """Enhanced content extractor with advanced consent handling"""
    
    def __init__(self):
        self.driver = None
        self.consent_indicators = [
            'accept cookies', 'cookie policy', 'privacy policy', 'cookie preferences',
            'manage cookies', 'cookie settings', 'privacy settings', 'cookie notice',
            'accept all cookies', 'necessary cookies', 'cookie consent', 'privacy notice',
            'data protection', 'gdpr', 'cookie banner', 'privacy banner',
            'accept all', 'reject all', 'cookies and tracking', 'tracking preferences',
            'cookies akzeptieren', 'datenschutz', 'alle akzeptieren', 'cookie-einstellungen',
            'privatsphäre', 'datenverwendung', 'zustimmen', 'ablehnen',
            'consent.', 'gdpr', 'privacy', 'cookie'
        ]
        
        self.reject_selectors = [
            'button:contains("Reject all")', 'button:contains("Reject All")',
            'button:contains("Decline")', 'button:contains("No thanks")',
            'button:contains("Essential only")', 'button:contains("Necessary only")',
            'button[aria-label*="reject"]', 'button[aria-label*="decline"]',
            '[data-testid*="reject"]', '[data-testid*="decline"]',
            'button:contains("Alle ablehnen")', 'button:contains("Ablehnen")'
        ]
        
        self.accept_selectors = [
            'button:contains("Accept")', 'button:contains("Agree")',
            'button:contains("Allow")', 'button:contains("Continue")',
            'button:contains("OK")', 'button:contains("I understand")',
            'button[aria-label*="accept"]', 'button[aria-label*="agree"]',
            '[data-testid*="accept"]', '[data-testid*="agree"]',
            'button:contains("Akzeptieren")', 'button:contains("Zustimmen")'
        ]

    def setup_driver(self):
        """Setup Selenium Chrome driver"""
        if self.driver:
            return self.driver
            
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
        self.driver = webdriver.Chrome(service=service, options=chrome_options)
        self.driver.execute_script("Object.defineProperty(navigator, 'webdriver', {get: () => undefined})")
        
        return self.driver

    def detect_consent_page(self, url: str) -> bool:
        """Detect if we're on a consent/cookie page"""
        try:
            page_text = self.driver.page_source.lower()
            current_url = self.driver.current_url.lower()
            page_title = self.driver.title.lower()
            
            # Check for indicators in page content, URL, and title
            for indicator in self.consent_indicators:
                if (indicator in page_text or 
                    indicator in current_url or 
                    indicator in page_title):
                    return True
            return False
        except Exception:
            return False

    def handle_consent_layers(self, max_attempts: int = 5) -> Dict[str, Any]:
        """Handle up to 5 layers of consent forms"""
        consent_info = {
            'detected_consent': False,
            'layers_handled': 0,
            'methods_used': [],
            'final_url': '',
            'notes': []
        }
        
        for layer in range(max_attempts):
            try:
                if not self.detect_consent_page(self.driver.current_url):
                    break
                
                consent_info['detected_consent'] = True
                handled = False
                
                # Method 1: Try reject buttons first (prefer minimal cookies)
                for selector in self.reject_selectors:
                    try:
                        elements = self.driver.find_elements(By.CSS_SELECTOR, selector.replace(':contains(', '[*=').replace(')', ']'))
                        for element in elements:
                            if element.is_displayed() and element.is_enabled():
                                if any(text in element.text.lower() for text in ['reject', 'decline', 'essential', 'necessary', 'ablehnen']):
                                    element.click()
                                    consent_info['methods_used'].append(f"Layer{layer+1}_reject:{selector}")
                                    handled = True
                                    time.sleep(2)
                                    break
                        if handled:
                            break
                    except Exception:
                        continue
                
                # Method 2: Try accept buttons if reject didn't work
                if not handled:
                    for selector in self.accept_selectors:
                        try:
                            elements = self.driver.find_elements(By.CSS_SELECTOR, selector.replace(':contains(', '[*=').replace(')', ']'))
                            for element in elements:
                                if element.is_displayed() and element.is_enabled():
                                    element.click()
                                    consent_info['methods_used'].append(f"Layer{layer+1}_accept:{selector}")
                                    handled = True
                                    time.sleep(2)
                                    break
                            if handled:
                                break
                        except Exception:
                            continue
                
                # Method 3: Try common button texts
                if not handled:
                    common_texts = ['Accept', 'Agree', 'Continue', 'OK', 'Allow', 'I understand', 'Reject all', 'Essential only']
                    for text in common_texts:
                        try:
                            elements = self.driver.find_elements(By.XPATH, f"//button[contains(text(), '{text}')]")
                            for element in elements:
                                if element.is_displayed() and element.is_enabled():
                                    element.click()
                                    consent_info['methods_used'].append(f"Layer{layer+1}_text:{text}")
                                    handled = True
                                    time.sleep(2)
                                    break
                            if handled:
                                break
                        except Exception:
                            continue
                
                # Method 4: Try shadow DOM and iframe handling
                if not handled:
                    try:
                        # Check for shadow roots
                        shadow_hosts = self.driver.find_elements(By.CSS_SELECTOR, "*")
                        for host in shadow_hosts[:10]:  # Limit to first 10 to avoid performance issues
                            try:
                                shadow_root = self.driver.execute_script("return arguments[0].shadowRoot", host)
                                if shadow_root:
                                    shadow_buttons = self.driver.execute_script("""
                                        var root = arguments[0];
                                        var buttons = root.querySelectorAll('button');
                                        return Array.from(buttons).map(b => ({text: b.textContent, element: b}));
                                    """, shadow_root)
                                    for button_info in shadow_buttons:
                                        if any(text in button_info['text'].lower() for text in ['accept', 'agree', 'continue', 'ok']):
                                            self.driver.execute_script("arguments[0].click()", button_info['element'])
                                            consent_info['methods_used'].append(f"Layer{layer+1}_shadow")
                                            handled = True
                                            time.sleep(2)
                                            break
                                if handled:
                                    break
                            except Exception:
                                continue
                    except Exception:
                        pass
                
                # Method 5: Try iframe handling
                if not handled:
                    try:
                        iframes = self.driver.find_elements(By.TAG_NAME, "iframe")
                        for iframe in iframes[:5]:  # Limit to first 5 iframes
                            try:
                                self.driver.switch_to.frame(iframe)
                                iframe_buttons = self.driver.find_elements(By.TAG_NAME, "button")
                                for button in iframe_buttons:
                                    if button.is_displayed() and any(text in button.text.lower() for text in ['accept', 'agree', 'continue']):
                                        button.click()
                                        consent_info['methods_used'].append(f"Layer{layer+1}_iframe")
                                        handled = True
                                        time.sleep(2)
                                        break
                                self.driver.switch_to.default_content()
                                if handled:
                                    break
                            except Exception:
                                self.driver.switch_to.default_content()
                                continue
                    except Exception:
                        pass
                
                if handled:
                    consent_info['layers_handled'] += 1
                    # Wait for page to potentially redirect or update
                    time.sleep(3)
                else:
                    # No consent handling method worked, break the loop
                    consent_info['notes'].append(f"Layer{layer+1}_no_method_worked")
                    break
                    
            except Exception as e:
                consent_info['notes'].append(f"Layer{layer+1}_error:{str(e)}")
                break
        
        consent_info['final_url'] = self.driver.current_url
        return consent_info

    def extract_content(self, url: str, resolved_url: str) -> Dict[str, Any]:
        """Extract content from resolved URL"""
        start_time = time.time()
        result = {
            'original_url': url,
            'resolved_url': resolved_url,
            'final_url': '',
            'title': '',
            'content': '',
            'word_count': 0,
            'character_count': 0,
            'extraction_method': 'selenium_advanced',
            'success': False,
            'consent_handling': {},
            'processing_time': 0,
            'error': None
        }
        
        try:
            # Setup driver if not already done
            self.setup_driver()
            
            # Navigate to resolved URL
            self.driver.get(resolved_url)
            time.sleep(3)  # Initial wait
            
            # Handle consent layers
            consent_info = self.handle_consent_layers()
            result['consent_handling'] = consent_info
            result['final_url'] = self.driver.current_url
            
            # Extract title
            try:
                result['title'] = self.driver.title
            except Exception:
                result['title'] = ''
            
            # Extract main content using multiple strategies
            content_strategies = [
                # Strategy 1: Common article selectors
                "article, .article, #article, .post, .content, .entry, .story",
                # Strategy 2: Main content areas
                "main, #main, .main, .main-content, #content, .page-content",
                # Strategy 3: Specific news site patterns
                ".article-body, .story-body, .post-content, .entry-content, .news-article",
                # Strategy 4: Generic content containers
                ".container, .wrapper, #wrapper, .content-wrapper"
            ]
            
            extracted_content = ""
            for strategy in content_strategies:
                try:
                    elements = self.driver.find_elements(By.CSS_SELECTOR, strategy)
                    for element in elements:
                        if element.is_displayed():
                            text = element.text.strip()
                            if len(text) > len(extracted_content):
                                extracted_content = text
                except Exception:
                    continue
                    
                if len(extracted_content) > 500:  # Found substantial content
                    break
            
            # Fallback: extract from body if no substantial content found
            if len(extracted_content) < 200:
                try:
                    body_element = self.driver.find_element(By.TAG_NAME, "body")
                    extracted_content = body_element.text.strip()
                except Exception:
                    extracted_content = ""
            
            # Clean and process content
            if extracted_content:
                # Remove excessive whitespace
                lines = [line.strip() for line in extracted_content.split('\n') if line.strip()]
                extracted_content = '\n'.join(lines)
                
                result['content'] = extracted_content
                result['word_count'] = len(extracted_content.split())
                result['character_count'] = len(extracted_content)
                result['success'] = True
            
        except Exception as e:
            result['error'] = str(e)
            logger.error(f"Error extracting content from {resolved_url}: {e}")
        
        finally:
            result['processing_time'] = time.time() - start_time
        
        return result

    def cleanup(self):
        """Clean up driver resources"""
        if self.driver:
            try:
                self.driver.quit()
            except Exception:
                pass
            self.driver = None

# ======================= MAIN PROCESSOR CLASS ======================= #

class OXYLABSProcessor:
    """Main processor combining redirect resolution and content extraction"""
    
    def __init__(self, start_batch: int = 2, end_batch: int = 81):
        self.start_batch = start_batch
        self.end_batch = end_batch
        self.base_path = Path("foreal/frs/data/processed")
        self.output_base = Path("foreal/frs/data/processed/integrated_redirect")
        self.output_base.mkdir(exist_ok=True)
        
        # Progress tracking
        self.progress_file = "oxylabs_redirect_progress.json"
        self.load_progress()
        
        # Statistics
        self.stats = {
            'batches_processed': 0,
            'total_urls': 0,
            'resolved_urls': 0,
            'successful_extractions': 0,
            'failed_extractions': 0,
            'start_time': None,
            'end_time': None
        }

    def load_progress(self):
        """Load processing progress"""
        self.progress = {'completed_batches': [], 'current_batch': None, 'last_updated': None}
        if os.path.exists(self.progress_file):
            try:
                with open(self.progress_file, 'r', encoding='utf-8') as f:
                    self.progress = json.load(f)
                logger.info(f"Loaded progress: {len(self.progress['completed_batches'])} batches completed")
            except Exception as e:
                logger.warning(f"Could not load progress file: {e}")

    def save_progress(self):
        """Save current progress"""
        self.progress['last_updated'] = datetime.now().isoformat()
        try:
            with open(self.progress_file, 'w', encoding='utf-8') as f:
                json.dump(self.progress, f, indent=2)
        except Exception as e:
            logger.error(f"Could not save progress: {e}")

    def get_batch_files(self) -> List[Path]:
        """Get list of OXYLABS batch files to process"""
        batch_files = []
        for batch_num in range(self.start_batch, self.end_batch + 1):
            if batch_num in self.progress['completed_batches']:
                logger.info(f"Skipping batch {batch_num} (already completed)")
                continue
                
            pattern = f"frs_OXYLABS_batch_{batch_num}_*.json"
            matching_files = list(self.base_path.glob(pattern))
            
            if matching_files:
                batch_files.append(matching_files[0])
                logger.info(f"Found batch {batch_num}: {matching_files[0].name}")
            else:
                logger.warning(f"No file found for batch {batch_num}")
        
        return batch_files

    async def process_single_batch(self, batch_file: Path) -> Dict[str, Any]:
        """Process a single OXYLABS batch file"""
        batch_num = self.extract_batch_number(batch_file)
        logger.info(f"Processing batch {batch_num}: {batch_file.name}")
        
        try:
            # Load batch data
            with open(batch_file, 'r', encoding='utf-8') as f:
                batch_data = json.load(f)
            
            # Extract URLs
            all_urls = extract_urls_from_json(batch_data)
            logger.info(f"Batch {batch_num}: Found {len(all_urls)} URLs to process")
            
            if not all_urls:
                return {'batch_num': batch_num, 'success': True, 'urls_processed': 0, 'successful': 0, 'failed': 0}
            
            # Setup Playwright for URL resolution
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
                
                # Resolve URLs
                resolved_urls = []
                for i, url in enumerate(all_urls):
                    try:
                        final_url, status_code, notes = await resolve_single_url(context, url)
                        resolved_urls.append({
                            'original_url': url,
                            'resolved_url': final_url,
                            'status_code': status_code,
                            'notes': notes,
                            'success': not is_bad_final(final_url)
                        })
                        logger.info(f"Resolved {i+1}/{len(all_urls)}: {url} -> {final_url}")
                    except Exception as e:
                        resolved_urls.append({
                            'original_url': url,
                            'resolved_url': url,
                            'status_code': None,
                            'notes': f"resolution_error: {e}",
                            'success': False
                        })
                        logger.error(f"Error resolving {url}: {e}")
                
                await browser.close()
            
            # Extract content using Selenium
            extractor = ContentExtractor()
            final_results = []
            
            try:
                for i, url_info in enumerate(resolved_urls):
                    if url_info['success']:
                        try:
                            content_result = extractor.extract_content(
                                url_info['original_url'], 
                                url_info['resolved_url']
                            )
                            content_result['resolution_info'] = url_info
                            final_results.append(content_result)
                            
                            logger.info(f"Extracted {i+1}/{len(resolved_urls)}: "
                                      f"{'SUCCESS' if content_result['success'] else 'FAILED'} - "
                                      f"{content_result['word_count']} words")
                        except Exception as e:
                            logger.error(f"Error extracting content for {url_info['original_url']}: {e}")
                            final_results.append({
                                'original_url': url_info['original_url'],
                                'resolved_url': url_info['resolved_url'],
                                'success': False,
                                'error': str(e),
                                'resolution_info': url_info
                            })
                    else:
                        final_results.append({
                            'original_url': url_info['original_url'],
                            'resolved_url': url_info['resolved_url'],
                            'success': False,
                            'error': 'URL resolution failed',
                            'resolution_info': url_info
                        })
            
            finally:
                extractor.cleanup()
            
            # Save results
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_filename = f"frs_INTEGRATED_REDIRECT_batch_{batch_num}_{timestamp}.json"
            output_path = self.output_base / output_filename
            
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(final_results, f, indent=2, ensure_ascii=False)
            
            # Calculate statistics
            successful = sum(1 for r in final_results if r.get('success', False))
            failed = len(final_results) - successful
            
            # Update progress
            self.progress['completed_batches'].append(batch_num)
            self.save_progress()
            
            logger.info(f"Batch {batch_num} completed: {successful}/{len(final_results)} successful extractions")
            
            return {
                'batch_num': batch_num,
                'success': True,
                'urls_processed': len(all_urls),
                'successful': successful,
                'failed': failed,
                'output_file': str(output_path),
                'success_rate': (successful / len(final_results)) * 100 if final_results else 0
            }
            
        except Exception as e:
            logger.error(f"Error processing batch {batch_num}: {e}")
            logger.error(traceback.format_exc())
            return {'batch_num': batch_num, 'success': False, 'error': str(e)}

    def extract_batch_number(self, batch_file: Path) -> int:
        """Extract batch number from filename"""
        try:
            parts = batch_file.stem.split('_')
            for i, part in enumerate(parts):
                if part == 'batch' and i + 1 < len(parts):
                    return int(parts[i + 1])
        except:
            pass
        return 0

    async def process_all_batches(self):
        """Process all OXYLABS batch files"""
        logger.info(f"Starting OXYLABS processing with redirect resolver: batches {self.start_batch}-{self.end_batch}")
        
        batch_files = self.get_batch_files()
        if not batch_files:
            logger.warning("No batch files to process")
            return
        
        logger.info(f"Found {len(batch_files)} batch files to process")
        
        self.stats['start_time'] = datetime.now().isoformat()
        
        batch_results = []
        for i, batch_file in enumerate(batch_files, 1):
            logger.info(f"Processing batch {i}/{len(batch_files)}")
            
            try:
                result = await self.process_single_batch(batch_file)
                batch_results.append(result)
                
                if result['success']:
                    self.stats['batches_processed'] += 1
                    self.stats['total_urls'] += result.get('urls_processed', 0)
                    self.stats['successful_extractions'] += result.get('successful', 0)
                    self.stats['failed_extractions'] += result.get('failed', 0)
                
                # Brief pause between batches
                await asyncio.sleep(2)
                
            except Exception as e:
                logger.error(f"Failed to process batch {batch_file}: {e}")
                batch_results.append({
                    'batch_file': str(batch_file),
                    'success': False,
                    'error': str(e)
                })
        
        self.stats['end_time'] = datetime.now().isoformat()
        
        # Save final summary
        await self.save_final_summary(batch_results)
        self.print_final_statistics(batch_results)

    async def save_final_summary(self, batch_results: List[Dict[str, Any]]):
        """Save final processing summary"""
        summary = {
            'processing_completed': datetime.now().isoformat(),
            'statistics': self.stats,
            'batch_results': batch_results,
            'total_batches_requested': self.end_batch - self.start_batch + 1,
            'total_batches_processed': len([r for r in batch_results if r.get('success')]),
            'overall_success_rate': (
                sum(r.get('successful', 0) for r in batch_results if r.get('success')) /
                max(1, sum(r.get('urls_processed', 0) for r in batch_results if r.get('success')))
            ) * 100
        }
        
        summary_file = self.output_base / f"oxylabs_redirect_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        try:
            with open(summary_file, 'w', encoding='utf-8') as f:
                json.dump(summary, f, indent=2)
            logger.info(f"Final summary saved to: {summary_file}")
        except Exception as e:
            logger.error(f"Could not save final summary: {e}")

    def print_final_statistics(self, batch_results: List[Dict[str, Any]]):
        """Print comprehensive final statistics"""
        successful_batches = [r for r in batch_results if r.get('success')]
        failed_batches = [r for r in batch_results if not r.get('success')]
        
        total_urls = sum(r.get('urls_processed', 0) for r in successful_batches)
        total_successful = sum(r.get('successful', 0) for r in successful_batches)
        total_failed = sum(r.get('failed', 0) for r in successful_batches)
        
        overall_success_rate = (total_successful / max(1, total_urls)) * 100
        
        print("\n" + "="*80)
        print("OXYLABS PROCESSING WITH REDIRECT RESOLVER COMPLETED")
        print("="*80)
        print(f"Batches requested: {self.start_batch}-{self.end_batch} ({self.end_batch - self.start_batch + 1} total)")
        print(f"Batches processed successfully: {len(successful_batches)}")
        print(f"Batches failed: {len(failed_batches)}")
        print(f"Total URLs processed: {total_urls:,}")
        print(f"Successful extractions: {total_successful:,}")
        print(f"Failed extractions: {total_failed:,}")
        print(f"Overall success rate: {overall_success_rate:.1f}%")
        
        if self.stats['start_time'] and self.stats['end_time']:
            start_time = datetime.fromisoformat(self.stats['start_time'])
            end_time = datetime.fromisoformat(self.stats['end_time'])
            duration = end_time - start_time
            print(f"Total processing time: {duration}")
        
        print(f"Output directory: {self.output_base}")
        print("="*80)

async def main():
    """Main entry point"""
    print("OXYLABS Processor with Redirect Resolver Integration")
    print("Processing batches 51-81 using redirect resolver + content extraction")
    print("-" * 80)
    
    processor = OXYLABSProcessor(start_batch=51, end_batch=81)
    
    try:
        await processor.process_all_batches()
    except KeyboardInterrupt:
        logger.info("Processing interrupted by user")
        print("\nProcessing interrupted. Progress has been saved.")
    except Exception as e:
        logger.error(f"Fatal error during processing: {e}")
        logger.error(traceback.format_exc())
        print(f"\nFatal error: {e}")
    finally:
        print(f"\nProcessing completed. Check output directory: {processor.output_base}")

if __name__ == "__main__":
    # Install required packages if needed
    try:
        import playwright
        import selenium
    except ImportError:
        print("Installing required packages...")
        os.system("pip install playwright selenium webdriver-manager beautifulsoup4 requests")
        os.system("playwright install")
    
    asyncio.run(main())