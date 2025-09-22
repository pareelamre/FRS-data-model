#!/usr/bin/env python3
"""
Enhanced content extractor that handles Google cookie consent dialogs
"""

import json
import time
import requests
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.chrome.options import Options
from selenium.common.exceptions import TimeoutException, NoSuchElementException
from bs4 import BeautifulSoup
import trafilatura
from urllib.parse import urlparse, unquote
import re
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class CookieAwareExtractor:
    def __init__(self, headless=True):
        self.headless = headless
        self.driver = None
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.5',
            'Accept-Encoding': 'gzip, deflate, br',
            'Connection': 'keep-alive',
        })
    
    def init_browser(self):
        """Initialize browser with cookie handling"""
        if self.driver:
            return
        
        chrome_options = Options()
        if self.headless:
            chrome_options.add_argument('--headless')
        chrome_options.add_argument('--no-sandbox')
        chrome_options.add_argument('--disable-dev-shm-usage')
        chrome_options.add_argument('--disable-gpu')
        chrome_options.add_argument('--window-size=1920,1080')
        chrome_options.add_argument('--user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36')
        
        # Disable cookies and tracking
        chrome_options.add_argument('--disable-cookies')
        chrome_options.add_argument('--disable-extensions')
        chrome_options.add_argument('--disable-plugins')
        chrome_options.add_argument('--disable-web-security')
        chrome_options.add_argument('--allow-running-insecure-content')
        
        try:
            self.driver = webdriver.Chrome(options=chrome_options)
            logger.info("Browser initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize browser: {e}")
            raise
    
    def handle_cookie_consent(self):
        """Handle various cookie consent dialogs"""
        try:
            # Wait a bit for any dialogs to appear
            time.sleep(2)
            
            # Common cookie rejection button selectors
            reject_selectors = [
                # Google-specific
                "button[data-testid='reject-all']",
                "button[aria-label*='Reject']",
                "button[id*='reject']",
                "button[class*='reject']",
                "button:contains('Reject all')",
                "button:contains('Reject')",
                
                # Generic cookie consent
                "#rejectAllButton",
                ".reject-all",
                ".cookie-reject",
                "[data-role='reject']",
                "button[data-consent='reject']",
                
                # Text-based matching
                "//button[contains(text(), 'Reject')]",
                "//button[contains(text(), 'Decline')]",
                "//button[contains(text(), 'No')]",
                "//a[contains(text(), 'Reject')]",
                
                # GDPR-specific
                ".gdpr-reject",
                "#gdprReject",
                ".consent-reject"
            ]
            
            for selector in reject_selectors:
                try:
                    if selector.startswith('//'):
                        # XPath selector
                        element = WebDriverWait(self.driver, 2).until(
                            EC.element_to_be_clickable((By.XPATH, selector))
                        )
                    else:
                        # CSS selector
                        element = WebDriverWait(self.driver, 2).until(
                            EC.element_to_be_clickable((By.CSS_SELECTOR, selector))
                        )
                    
                    element.click()
                    logger.info(f"✓ Clicked reject button with selector: {selector}")
                    time.sleep(1)
                    return True
                    
                except (TimeoutException, NoSuchElementException):
                    continue
            
            # If no reject button found, try to close any overlay
            overlay_selectors = [
                ".overlay",
                ".modal",
                ".popup",
                ".cookie-banner",
                ".consent-banner"
            ]
            
            for selector in overlay_selectors:
                try:
                    close_button = self.driver.find_element(By.CSS_SELECTOR, f"{selector} .close, {selector} [aria-label='Close']")
                    close_button.click()
                    logger.info(f"✓ Closed overlay with selector: {selector}")
                    return True
                except NoSuchElementException:
                    continue
            
            logger.info("No cookie consent dialog found or handled")
            return False
            
        except Exception as e:
            logger.warning(f"Error handling cookie consent: {e}")
            return False
    
    def resolve_google_news_url_with_browser(self, url):
        """Resolve Google News URL using browser with cookie handling"""
        try:
            if 'news.google.com' not in url:
                return url
            
            self.init_browser()
            logger.info(f"Resolving Google News URL with browser: {url[:60]}...")
            
            # Navigate to URL
            self.driver.get(url)
            
            # Handle cookie consent
            self.handle_cookie_consent()
            
            # Wait for potential redirects
            time.sleep(3)
            
            # Get final URL
            final_url = self.driver.current_url
            
            # Check if we're still on Google News
            if 'news.google.com' not in final_url:
                logger.info(f"✓ Resolved to: {final_url}")
                return final_url
            
            # Try to find article links on the page
            try:
                # Look for article links
                article_links = self.driver.find_elements(By.CSS_SELECTOR, "a[href*='http']:not([href*='google.com'])")
                
                for link in article_links[:5]:  # Check first 5 links
                    href = link.get_attribute('href')
                    if href and not any(skip in href for skip in ['google.com', 'youtube.com', 'facebook.com']):
                        logger.info(f"✓ Found article link: {href}")
                        return href
                
            except Exception as e:
                logger.warning(f"Error finding article links: {e}")
            
            logger.warning(f"Could not resolve Google News URL")
            return url
            
        except Exception as e:
            logger.warning(f"Failed to resolve Google News URL with browser: {e}")
            return url
    
    def extract_content_with_browser(self, url):
        """Extract content using browser with cookie handling"""
        try:
            self.init_browser()
            logger.info(f"Extracting content with browser: {url[:60]}...")
            
            # Navigate to URL
            self.driver.get(url)
            
            # Handle cookie consent
            self.handle_cookie_consent()
            
            # Wait for content to load
            time.sleep(3)
            
            # Get page source
            page_source = self.driver.page_source
            soup = BeautifulSoup(page_source, 'html.parser')
            
            # Extract title
            title_element = soup.find('title')
            title = title_element.get_text(strip=True) if title_element else None
            
            # Remove unwanted elements
            for element in soup(['script', 'style', 'nav', 'footer', 'aside', 'header']):
                element.decompose()
            
            # Extract content using multiple strategies
            content = None
            
            # Strategy 1: Article tag
            article = soup.find('article')
            if article:
                content = article.get_text(separator=' ', strip=True)
                logger.info("✓ Found content in <article> tag")
            
            # Strategy 2: Main content areas
            if not content or len(content) < 100:
                selectors = [
                    'main', '.article-content', '.story-content', '.post-content',
                    '.entry-content', '.content', '.article-body', '[role="main"]',
                    '.story-body', '.article-text', '.post-body'
                ]
                
                for selector in selectors:
                    elements = soup.select(selector)
                    for element in elements:
                        text = element.get_text(separator=' ', strip=True)
                        if len(text) > 100:
                            content = text
                            logger.info(f"✓ Found content in {selector}")
                            break
                    if content and len(content) > 100:
                        break
            
            # Strategy 3: Paragraphs
            if not content or len(content) < 100:
                paragraphs = soup.find_all('p')
                meaningful_p = []
                for p in paragraphs:
                    text = p.get_text(strip=True)
                    if len(text) > 30 and not any(skip in text.lower() for skip in ['cookie', 'privacy', 'subscribe', 'sign up']):
                        meaningful_p.append(text)
                
                if meaningful_p:
                    content = ' '.join(meaningful_p[:15])
                    logger.info(f"✓ Found content in {len(meaningful_p)} paragraphs")
            
            if content and len(content) > 100:
                return {
                    'title': title,
                    'content': content,
                    'method': 'browser_with_cookies',
                    'word_count': len(content.split()),
                    'final_url': self.driver.current_url
                }, None
            else:
                return None, f"Insufficient content extracted (got {len(content) if content else 0} chars)"
                
        except Exception as e:
            return None, f"Browser extraction error: {str(e)}"
    
    def extract_content_comprehensive(self, url, max_length=1000):
        """Comprehensive extraction with cookie handling"""
        logger.info(f"Processing: {url}")
        
        # Step 1: Try to resolve Google News URLs with browser
        resolved_url = self.resolve_google_news_url_with_browser(url)
        if resolved_url != url:
            logger.info(f"URL resolved from Google News")
        
        # Step 2: Try browser-based extraction for difficult sites
        if 'google.com' in resolved_url or 'nytimes.com' in resolved_url or 'wsj.com' in resolved_url:
            result, error = self.extract_content_with_browser(resolved_url)
            if result and result.get('content'):
                content = result['content']
                
                # Clean and truncate content
                content = re.sub(r'\s+', ' ', content)
                content = content.strip()
                
                if len(content) > max_length:
                    content = content[:max_length] + "..."
                    result['content'] = content
                    result['truncated'] = True
                
                logger.info(f"✓ Success with browser method: {result['word_count']} words")
                return result, None
        
        # Step 3: Fallback to trafilatura
        try:
            logger.info(f"Trying trafilatura fallback...")
            downloaded = trafilatura.fetch_url(resolved_url)
            if downloaded:
                content = trafilatura.extract(downloaded, include_comments=False, include_tables=False)
                metadata = trafilatura.extract_metadata(downloaded)
                
                if content and len(content) > 100:
                    title = metadata.title if metadata else None
                    
                    if len(content) > max_length:
                        content = content[:max_length] + "..."
                    
                    return {
                        'title': title,
                        'content': content,
                        'method': 'trafilatura_fallback',
                        'word_count': len(content.split()),
                        'final_url': resolved_url
                    }, None
        except Exception as e:
            logger.warning(f"Trafilatura fallback failed: {e}")
        
        return None, "All extraction methods failed"
    
    def close_browser(self):
        """Close browser"""
        if self.driver:
            try:
                self.driver.quit()
                logger.info("Browser closed")
            except Exception as e:
                logger.warning(f"Error closing browser: {e}")
            finally:
                self.driver = None

def test_cookie_aware_extraction():
    """Test the cookie-aware extraction"""
    
    test_urls = [
        "https://news.google.com/rss/articles/CBMigwFBVV85cUxQa2RBOFNlZlZRUFU1ODBLM0hlemxvMFNMOWloalAxN09sLWN",
        "https://www.nytimes.com/live/2025/04/04/business/trump-tariffs-stocks-economy",
    ]
    
    extractor = CookieAwareExtractor(headless=False)  # Visible browser for testing
    
    try:
        print("Testing Cookie-Aware Content Extraction")
        print("=" * 50)
        
        for i, url in enumerate(test_urls, 1):
            print(f"\n[{i}] Testing: {url}")
            print("-" * 40)
            
            result, error = extractor.extract_content_comprehensive(url, max_length=400)
            
            if result:
                print(f"✓ SUCCESS!")
                print(f"Method: {result['method']}")
                print(f"Title: {result.get('title', 'N/A')[:80]}")
                print(f"Content length: {len(result['content'])} chars")
                print(f"Word count: {result.get('word_count', 'N/A')}")
                print(f"Content preview: {result['content'][:150]}...")
            else:
                print(f"✗ FAILED: {error}")
            
            time.sleep(3)
    
    finally:
        extractor.close_browser()

def main():
    """Main function"""
    print("Cookie-Aware Content Extraction")
    print("=" * 40)
    
    choice = input("Test extraction with visible browser? (y/n): ").lower().strip()
    if choice == 'y':
        test_cookie_aware_extraction()

if __name__ == "__main__":
    main()