#!/usr/bin/env python3
"""
Enhanced script to fetch webpage content and update summary fields in frs_resolved_readable.json
Uses Google News URL resolution and browser automation for better success rates
"""

import json
import requests
from bs4 import BeautifulSoup
import time
import re
from urllib.parse import urlparse
from html import unescape
import logging
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import TimeoutException, WebDriverException

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36")

def resolve_google_news(url: str, timeout: int = 10) -> str | None:
    """Resolve Google News redirect URLs to actual publisher URLs"""
    # Only handle Google News redirectors
    o = urlparse(url)
    if "news.google.com" not in o.netloc or "/articles/" not in o.path:
        return url  # not a GNews URL; return as-is

    # Ensure non-RSS endpoint + locale params (helps redirects)
    u = url.replace("/rss/articles/", "/articles/")
    if "ceid=" not in u:
        u += ("&" if "?" in u else "?") + "hl=en-US&gl=US&ceid=US:en"

    try:
        r = requests.get(u, headers={"User-Agent": UA, "Accept-Language": "en-US,en;q=0.9"},
                         allow_redirects=True, timeout=timeout)
    except Exception:
        return None

    # If we're already at the publisher, done.
    if "news.google.com" not in r.url:
        return r.url

    # Fallback: meta refresh or plain anchor with publisher link
    text = r.text or ""
    # meta refresh: <meta http-equiv="refresh" content="0;url=...">
    m = re.search(r'<meta[^>]+http-equiv=["\']refresh["\'][^>]+content=["\'][^"\']*url=([^"\']+)', text, flags=re.I)
    if m:
        return unescape(m.group(1).strip())

    # anchor fallback: any non-GNews http(s) link on page
    for href in re.findall(r'href=["\'](https?://[^"\']+)["\']', text, flags=re.I):
        if "news.google.com" not in href:
            return unescape(href.strip())

    return None

def setup_driver():
    """Setup Chrome WebDriver with appropriate options"""
    chrome_options = Options()
    chrome_options.add_argument("--headless")  # Run in background
    chrome_options.add_argument("--no-sandbox")
    chrome_options.add_argument("--disable-dev-shm-usage")
    chrome_options.add_argument("--disable-gpu")
    chrome_options.add_argument("--window-size=1920,1080")
    chrome_options.add_argument(f"--user-agent={UA}")
    chrome_options.add_argument("--disable-blink-features=AutomationControlled")
    chrome_options.add_experimental_option("excludeSwitches", ["enable-automation"])
    chrome_options.add_experimental_option('useAutomationExtension', False)
    
    try:
        driver = webdriver.Chrome(options=chrome_options)
        driver.execute_script("Object.defineProperty(navigator, 'webdriver', {get: () => undefined})")
        return driver
    except Exception as e:
        logger.error(f"Failed to setup Chrome driver: {e}")
        return None

def clean_text(text):
    """Clean and normalize text content"""
    if not text:
        return ""
    
    # Remove extra whitespace and normalize
    text = re.sub(r'\s+', ' ', text.strip())
    # Remove common boilerplate text
    text = re.sub(r'Non-personalized content.*?previous Google searches\.?', '', text, flags=re.IGNORECASE | re.DOTALL)
    # Remove cookie notices and other common noise
    text = re.sub(r'This website uses cookies.*?Accept', '', text, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r'Subscribe to.*?newsletter', '', text, flags=re.IGNORECASE)
    return text[:800]  # Limit to 800 characters

def fetch_with_requests(url, timeout=10):
    """Try to fetch content using requests library"""
    try:
        headers = {
            'User-Agent': UA,
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.5',
            'Accept-Encoding': 'gzip, deflate',
            'Connection': 'keep-alive',
        }
        
        response = requests.get(url, headers=headers, timeout=timeout)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.content, 'html.parser')
        
        # Remove script and style elements
        for script in soup(["script", "style", "nav", "footer", "header", "aside"]):
            script.decompose()
        
        # Try to find main content
        content = ""
        
        # Look for common content containers
        main_selectors = [
            'main',
            'article',
            '[role="main"]',
            '.content',
            '.main-content',
            '.article-content',
            '.post-content',
            '#content',
            '.entry-content',
            '.story-body',
            '.article-body'
        ]
        
        for selector in main_selectors:
            main_content = soup.select_one(selector)
            if main_content:
                content = main_content.get_text()
                break
        
        # Fallback to body if no main content found
        if not content:
            body = soup.find('body')
            if body:
                content = body.get_text()
        
        return clean_text(content)
        
    except Exception as e:
        logger.warning(f"Requests method failed for {url}: {str(e)}")
        return None

def fetch_with_browser(driver, url, timeout=15):
    """Try to fetch content using browser automation"""
    try:
        driver.get(url)
        
        # Wait for page to load
        WebDriverWait(driver, timeout).until(
            EC.presence_of_element_located((By.TAG_NAME, "body"))
        )
        
        # Try to click accept cookies if present
        try:
            cookie_selectors = [
                "[id*='cookie'] button",
                "[class*='cookie'] button",
                "button[aria-label*='Accept']",
                "button[aria-label*='accept']",
                ".cookie-accept",
                "#cookie-accept"
            ]
            
            for selector in cookie_selectors:
                try:
                    accept_btn = driver.find_element(By.CSS_SELECTOR, selector)
                    if accept_btn.is_displayed():
                        accept_btn.click()
                        time.sleep(1)
                        break
                except:
                    continue
        except:
            pass
        
        # Extract content
        try:
            # Try main content areas first
            main_selectors = [
                'main',
                'article',
                '[role="main"]',
                '.content',
                '.main-content',
                '.article-content',
                '.post-content',
                '#content',
                '.entry-content',
                '.story-body',
                '.article-body'
            ]
            
            content = ""
            for selector in main_selectors:
                try:
                    element = driver.find_element(By.CSS_SELECTOR, selector)
                    content = element.text
                    if content and len(content) > 100:
                        break
                except:
                    continue
            
            # Fallback to body
            if not content:
                body = driver.find_element(By.TAG_NAME, "body")
                content = body.text
            
            return clean_text(content)
            
        except Exception as e:
            logger.warning(f"Error extracting content from {url}: {str(e)}")
            return None
            
    except TimeoutException:
        logger.warning(f"Timeout loading {url}")
        return None
    except WebDriverException as e:
        logger.warning(f"WebDriver error for {url}: {str(e)}")
        return None
    except Exception as e:
        logger.warning(f"Unexpected error fetching {url}: {str(e)}")
        return None

def fetch_webpage_content(url, driver=None, timeout=10):
    """
    Fetch and extract main content from a webpage
    Uses both requests and browser methods for best success rate
    """
    logger.info(f"Fetching content from: {url}")
    
    # First resolve Google News URLs
    resolved_url = resolve_google_news(url, timeout)
    if not resolved_url:
        logger.warning(f"Could not resolve Google News URL: {url}")
        return None
    
    if resolved_url != url:
        logger.info(f"Resolved to: {resolved_url}")
        url = resolved_url
    
    # Try requests method first (faster)
    content = fetch_with_requests(url, timeout)
    if content and len(content) > 100:
        logger.info(f"Successfully fetched with requests: {len(content)} chars")
        return content
    
    # Fallback to browser if requests failed or returned insufficient content
    if driver:
        logger.info("Trying browser method...")
        content = fetch_with_browser(driver, url, timeout)
        if content and len(content) > 100:
            logger.info(f"Successfully fetched with browser: {len(content)} chars")
            return content
    
    logger.warning(f"Could not fetch sufficient content from: {url}")
    return None

def should_update_summary(summary):
    """Check if summary should be updated (is generic or empty)"""
    if not summary:
        return True
    
    generic_patterns = [
        "Non-personalized content is influenced",
        "activity in your active Search session",
        "personalized ads are influenced by the content"
    ]
    
    return any(pattern in summary for pattern in generic_patterns)

def update_summaries(file_path, max_items=None, delay=2):
    """
    Update summaries in the JSON file by fetching actual content
    """
    # Load the data
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    logger.info(f"Loaded {len(data)} items from {file_path}")
    
    # Setup browser driver
    driver = setup_driver()
    if not driver:
        logger.warning("Browser driver not available, using requests only")
    
    updated_count = 0
    processed_items = 0
    
    try:
        for i, item in enumerate(data):
            if max_items and processed_items >= max_items:
                break
                
            updated_this_item = False
            
            # Process evidence URLs
            if 'evidence' in item:
                for j, evidence in enumerate(item['evidence']):
                    if 'url' in evidence and 'summary' in evidence:
                        
                        # Check if summary needs updating
                        if should_update_summary(evidence['summary']):
                            logger.info(f"Processing item {i+1}, evidence {j+1}")
                            
                            # Fetch new content
                            new_summary = fetch_webpage_content(evidence['url'], driver)
                            
                            if new_summary:
                                evidence['summary'] = new_summary
                                updated_count += 1
                                updated_this_item = True
                                logger.info(f"Updated summary: {new_summary[:100]}...")
                            else:
                                logger.warning(f"Could not fetch content for: {evidence['url']}")
                            
                            # Add delay to be respectful to servers
                            time.sleep(delay)
            
            if updated_this_item:
                processed_items += 1
                
                # Save progress every 10 items
                if processed_items % 10 == 0:
                    with open(file_path, 'w', encoding='utf-8') as f:
                        json.dump(data, f, indent=2, ensure_ascii=False)
                    logger.info(f"Progress saved: {processed_items} items processed")
    
    finally:
        # Clean up driver
        if driver:
            driver.quit()
    
    # Save final data
    backup_file = file_path.replace('.json', '_backup.json')
    with open(backup_file, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    logger.info(f"Backup saved to: {backup_file}")
    
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    
    logger.info(f"Updated {updated_count} summaries in {processed_items} items")
    return updated_count

if __name__ == "__main__":
    file_path = r"c:\Users\paree\Documents\Thesis\foreal\frs\data\processed\frs_resolved_readable.json"
    
    # Start with just a few items to test
    updated_count = update_summaries(file_path, max_items=3, delay=3)
    print(f"Successfully updated {updated_count} summaries")