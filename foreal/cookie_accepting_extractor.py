#!/usr/bin/env python3
"""
Simple cookie-accepting extractor for Google News URLs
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

class CookieAcceptingExtractor:
    def __init__(self, headless=True):
        self.headless = headless
        self.driver = None
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.5',
        })
    
    def init_browser(self):
        """Initialize browser"""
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
        
        try:
            self.driver = webdriver.Chrome(options=chrome_options)
            logger.info("Browser initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize browser: {e}")
            raise
    
    def accept_cookies(self):
        """Accept cookies on the page"""
        try:
            # Wait a bit for any dialogs to appear
            time.sleep(2)
            
            # Common cookie acceptance button selectors and text
            accept_patterns = [
                # Text-based matching (most reliable)
                ("xpath", "//button[contains(text(), 'Accept')]"),
                ("xpath", "//button[contains(text(), 'I agree')]"),
                ("xpath", "//button[contains(text(), 'Allow')]"),
                ("xpath", "//button[contains(text(), 'OK')]"),
                ("xpath", "//a[contains(text(), 'Accept')]"),
                ("xpath", "//div[contains(text(), 'Accept')]/parent::button"),
                
                # ID and class selectors
                ("css", "#accept"),
                ("css", "#acceptAll"),
                ("css", "#accept-cookies"),
                ("css", ".accept"),
                ("css", ".accept-all"),
                ("css", ".cookie-accept"),
                ("css", "[data-testid='accept']"),
                ("css", "[data-consent='accept']"),
                
                # Google-specific
                ("css", "button[aria-label*='Accept']"),
                ("css", "button[jsname]"),  # Google often uses jsname
                
                # Generic buttons (last resort)
                ("xpath", "//button[1]"),  # First button
                ("css", "button"),  # Any button
            ]
            
            for selector_type, selector in accept_patterns:
                try:
                    if selector_type == "xpath":
                        elements = self.driver.find_elements(By.XPATH, selector)
                    else:
                        elements = self.driver.find_elements(By.CSS_SELECTOR, selector)
                    
                    for element in elements:
                        try:
                            # Check if element is clickable and visible
                            if element.is_displayed() and element.is_enabled():
                                element.click()
                                logger.info(f"✓ Clicked accept button: {selector}")
                                time.sleep(1)
                                return True
                        except Exception:
                            continue
                            
                except Exception:
                    continue
            
            logger.info("No cookie consent dialog found")
            return False
            
        except Exception as e:
            logger.warning(f"Error accepting cookies: {e}")
            return False
    
    def resolve_google_news_url_with_browser(self, url):
        """Resolve Google News URL using browser"""
        try:
            if 'news.google.com' not in url:
                return url
            
            self.init_browser()
            logger.info(f"Resolving Google News URL: {url[:60]}...")
            
            # Navigate to URL
            self.driver.get(url)
            
            # Accept cookies
            self.accept_cookies()
            
            # Wait for potential redirects
            time.sleep(3)
            
            # Get final URL
            final_url = self.driver.current_url
            
            # Check if we're redirected to an actual article
            if 'news.google.com' not in final_url and len(final_url) > 50:
                logger.info(f"✓ Resolved to: {final_url}")
                return final_url
            
            # Try to find and click on article links
            try:
                # Look for article links that aren't Google domains
                article_selectors = [
                    "a[href*='http']:not([href*='google.com'])",
                    "a[data-n-href]",  # Google News specific
                    "article a",
                    ".article a",
                    "[role='link']"
                ]
                
                for selector in article_selectors:
                    links = self.driver.find_elements(By.CSS_SELECTOR, selector)
                    for link in links[:3]:  # Check first 3 links
                        href = link.get_attribute('href') or link.get_attribute('data-n-href')
                        if href and not any(skip in href for skip in ['google.com', 'youtube.com', 'facebook.com', 'javascript:']):
                            logger.info(f"✓ Found article link: {href}")
                            return href
                
            except Exception as e:
                logger.warning(f"Error finding article links: {e}")
            
            logger.warning(f"Could not resolve Google News URL")
            return url
            
        except Exception as e:
            logger.warning(f"Failed to resolve Google News URL: {e}")
            return url
    
    def extract_content_with_browser(self, url):
        """Extract content using browser"""
        try:
            self.init_browser()
            logger.info(f"Extracting content: {url[:60]}...")
            
            # Navigate to URL
            self.driver.get(url)
            
            # Accept cookies
            self.accept_cookies()
            
            # Wait for content to load
            time.sleep(3)
            
            # Get page source
            page_source = self.driver.page_source
            soup = BeautifulSoup(page_source, 'html.parser')
            
            # Extract title
            title_element = soup.find('title')
            title = title_element.get_text(strip=True) if title_element else None
            
            # Remove unwanted elements
            for element in soup(['script', 'style', 'nav', 'footer', 'aside', 'header', 'form']):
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
                    '.story-body', '.article-text', '.post-body', '.text-content'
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
                    if len(text) > 30 and not any(skip in text.lower() for skip in 
                        ['cookie', 'privacy', 'subscribe', 'sign up', 'newsletter', 'advertisement']):
                        meaningful_p.append(text)
                
                if meaningful_p:
                    content = ' '.join(meaningful_p[:15])
                    logger.info(f"✓ Found content in {len(meaningful_p)} paragraphs")
            
            if content and len(content) > 100:
                # Clean up content
                content = re.sub(r'\s+', ' ', content)
                content = content.strip()
                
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
        """Comprehensive extraction with cookie acceptance"""
        logger.info(f"Processing: {url}")
        
        # Step 1: Try to resolve Google News URLs
        resolved_url = self.resolve_google_news_url_with_browser(url)
        if resolved_url != url:
            logger.info(f"URL resolved from Google News")
        
        # Step 2: Extract content using browser
        result, error = self.extract_content_with_browser(resolved_url)
        if result and result.get('content'):
            content = result['content']
            
            # Only truncate if max_length is specified
            if max_length and len(content) > max_length:
                content = content[:max_length] + "..."
                result['content'] = content
                result['truncated'] = True
            else:
                result['truncated'] = False
            
            logger.info(f"✓ Success with browser: {result['word_count']} words")
            return result, None
        
        # Step 3: Fallback to simple requests if browser fails
        try:
            logger.info(f"Trying requests fallback...")
            response = self.session.get(resolved_url, timeout=15)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            title = soup.find('title').get_text(strip=True) if soup.find('title') else None
            
            # Simple content extraction
            for element in soup(['script', 'style', 'nav', 'footer', 'aside']):
                element.decompose()
            
            paragraphs = soup.find_all('p')
            content_parts = []
            for p in paragraphs:
                text = p.get_text(strip=True)
                if len(text) > 30:
                    content_parts.append(text)
            
            if content_parts:
                content = ' '.join(content_parts)  # Get all content, not just first 10 paragraphs
                if len(content) > 100:
                    # Only truncate if max_length is specified
                    if max_length and len(content) > max_length:
                        content = content[:max_length] + "..."
                    
                    return {
                        'title': title,
                        'content': content,
                        'method': 'requests_fallback',
                        'word_count': len(content.split()),
                        'final_url': resolved_url
                    }, None
        except Exception as e:
            logger.warning(f"Requests fallback failed: {e}")
        
        return None, f"All extraction methods failed. Browser error: {error}"
    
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

def test_cookie_accepting_extraction():
    """Test the cookie-accepting extraction"""
    
    test_urls = [
        "https://news.google.com/rss/articles/CBMigwFBVV85cUxQa2RBOFNlZlZRUFU1ODBLM0hlemxvMFNMOWloalAxN09sLWN",
        "https://www.nytimes.com/live/2025/04/04/business/trump-tariffs-stocks-economy",
    ]
    
    extractor = CookieAcceptingExtractor(headless=False)  # Visible for testing
    
    try:
        print("Testing Cookie-Accepting Content Extraction")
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
            
            time.sleep(2)
    
    finally:
        extractor.close_browser()

def process_urls_with_cookie_acceptance(input_file, max_entries=10):
    """Process URLs using cookie-accepting extractor"""
    
    extractor = CookieAcceptingExtractor(headless=True)  # Headless for batch processing
    
    try:
        # Load data
        with open(input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        print(f"Loaded {len(data)} entries")
        
        # Find entries to update
        entries_to_update = []
        for entry_idx, entry in enumerate(data):
            evidence = entry.get('evidence', [])
            for evidence_idx, item in enumerate(evidence):
                url = item.get('url', '')
                summary = item.get('summary', '')
                
                # Check if needs updating
                needs_update = (
                    url and  # Has URL
                    (not summary or  # No summary
                     "Non-personalized content" in summary or  # Google placeholder
                     "influenced by things like the content" in summary or  # Google text
                     len(summary) < 100)  # Short summary
                )
                
                if needs_update:
                    entries_to_update.append({
                        'entry_idx': entry_idx,
                        'evidence_idx': evidence_idx,
                        'url': url,
                        'current_summary': summary
                    })
        
        print(f"Found {len(entries_to_update)} entries to update")
        print(f"Processing first {max_entries} entries...")
        
        # Process entries
        updated_count = 0
        failed_count = 0
        
        for i, item in enumerate(entries_to_update[:max_entries]):
            print(f"\n[{i+1}/{max_entries}] Entry {item['entry_idx']}, Evidence {item['evidence_idx']}")
            print(f"URL: {item['url'][:80]}...")
            
            result, error = extractor.extract_content_comprehensive(item['url'], max_length=800)
            
            if result and result.get('content'):
                # Update the data
                data[item['entry_idx']]['evidence'][item['evidence_idx']]['summary'] = result['content']
                
                # Update URL if it was resolved
                if result.get('final_url') != item['url']:
                    data[item['entry_idx']]['evidence'][item['evidence_idx']]['url'] = result['final_url']
                
                # Add extraction metadata
                data[item['entry_idx']]['evidence'][item['evidence_idx']]['extraction_method'] = result['method']
                data[item['entry_idx']]['evidence'][item['evidence_idx']]['word_count'] = result.get('word_count')
                data[item['entry_idx']]['evidence'][item['evidence_idx']]['extracted_at'] = time.strftime("%Y-%m-%d %H:%M:%S")
                
                updated_count += 1
                print(f"✓ SUCCESS: {result['method']} - {result.get('word_count', 0)} words")
                print(f"Summary: {result['content'][:100]}...")
            else:
                failed_count += 1
                print(f"✗ FAILED: {error}")
            
            time.sleep(2)  # Rate limiting
        
        # Save results
        if updated_count > 0:
            # Create output filename
            input_path = Path(input_file)
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            output_file = input_path.parent / f"frs_resolved_cookie_accepted_{timestamp}.json"
            
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            
            print(f"\n" + "="*60)
            print(f"COOKIE-ACCEPTING EXTRACTION RESULTS:")
            print(f"Processed: {updated_count + failed_count}")
            print(f"Successfully updated: {updated_count}")
            print(f"Failed: {failed_count}")
            print(f"Success rate: {updated_count/(updated_count + failed_count)*100:.1f}%")
            print(f"Updated file saved to: {output_file}")
            
            return str(output_file)
        else:
            print("\nNo entries were successfully updated")
            return None
    
    finally:
        extractor.close_browser()

def main():
    """Main function"""
    print("Cookie-Accepting Content Extraction")
    print("=" * 40)
    
    choice = input("Test extraction first? (y/n): ").lower().strip()
    if choice == 'y':
        test_cookie_accepting_extraction()
        print("\nTest complete!")
    
    choice = input("\nProcess actual data? (y/n): ").lower().strip()
    if choice == 'y':
        input_file = "frs/data/processed/frs_resolved_readable.json"
        if Path(input_file).exists():
            max_entries = int(input("Max entries to process (10): ") or "10")
            result = process_urls_with_cookie_acceptance(input_file, max_entries=max_entries)
            if result:
                print(f"\n✓ Processing complete! Results saved to: {result}")
        else:
            print(f"Could not find {input_file}")

if __name__ == "__main__":
    main()