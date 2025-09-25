#!/usr/bin/env python3
"""
FRS Oxylabs Google News Content Extractor
==========================================

This script uses the Oxylabs Google News scraper approach to extract complete article 
content from Google News URLs in the FRS dataset. It processes entries in batches,
only including successfully extracted entries in each batch file.

Features:
- Uses Oxylabs-style HTTP requests with proper headers and cookies
- Comprehensive content extraction from Google News URLs
- Smart batch management (only successful extractions in batch files)
- Progress tracking and error handling
- Saves results in the same format as your existing batch files
"""

import json
import logging
import time
import re
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional
import sys
import io
from urllib.parse import urlparse, unquote

# HTTP and parsing imports
try:
    import httpx
    import requests
    from bs4 import BeautifulSoup
    from selenium import webdriver
    from selenium.webdriver.chrome.service import Service
    from selenium.webdriver.chrome.options import Options
    from selenium.webdriver.common.by import By
    from selenium.webdriver.support.ui import WebDriverWait
    from selenium.webdriver.support import expected_conditions as EC
    from selenium.common.exceptions import TimeoutException, NoSuchElementException, WebDriverException
    from webdriver_manager.chrome import ChromeDriverManager
except ImportError as e:
    print(f"Missing required dependencies: {e}")
    print("Please install: pip install httpx requests beautifulsoup4 selenium webdriver-manager")
    sys.exit(1)

# Enhanced logging setup for Windows Unicode support
class UnicodeStreamHandler(logging.StreamHandler):
    def __init__(self, stream=None):
        if stream is None:
            stream = sys.stdout
        if hasattr(stream, 'buffer'):
            stream = io.TextIOWrapper(stream.buffer, encoding='utf-8', errors='replace')
        super().__init__(stream)

class FRSOxylabsGoogleNewsExtractor:
    def __init__(self, input_file: str, output_dir: str, entries_per_batch: int = 7):
        self.input_file = input_file
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.entries_per_batch = entries_per_batch
        
        # Setup logging
        self.setup_logging()
        
        # HTTP session setup (Oxylabs style)
        self.session = requests.Session()
        self.setup_http_session()
        
        # Browser setup for cookie handling
        self.driver = None
        self.setup_browser()
        
        # Processing state
        self.current_batch = 1
        self.total_processed = 0
        
        # Content extraction selectors
        self.content_selectors = [
            'article',
            '.article-content',
            '.story-content', 
            '.post-content',
            '.entry-content',
            '.content',
            '.article-body',
            '.story-body',
            'main',
            '.main-content',
            '[role="main"]',
            '.page-content',
            '.text-content',
            '.news-content'
        ]

    def setup_logging(self):
        """Setup logging with Unicode support for Windows"""
        # Clear any existing handlers
        for handler in logging.root.handlers[:]:
            logging.root.removeHandler(handler)
        
        # Setup console handler with Unicode support
        console_handler = UnicodeStreamHandler()
        console_handler.setLevel(logging.INFO)
        
        # Setup file handler
        log_file = self.output_dir / f"frs_oxylabs_extraction_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(logging.DEBUG)
        
        # Create formatter
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        console_handler.setFormatter(formatter)
        file_handler.setFormatter(formatter)
        
        # Setup logger
        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(logging.DEBUG)
        self.logger.addHandler(console_handler)
        self.logger.addHandler(file_handler)

    def setup_http_session(self):
        """Setup HTTP session with Oxylabs-style headers"""
        # Oxylabs-inspired headers for better success rate
        self.headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,image/apng,*/*;q=0.8,application/signed-exchange;v=b3;q=0.7",
            "Accept-Language": "en-US,en;q=0.9",
            "Accept-Encoding": "gzip, deflate, br",
            "Cache-Control": "no-cache",
            "Pragma": "no-cache",
            "Sec-Ch-Ua": '"Not_A Brand";v="8", "Chromium";v="120", "Google Chrome";v="120"',
            "Sec-Ch-Ua-Mobile": "?0",
            "Sec-Ch-Ua-Platform": '"Windows"',
            "Sec-Fetch-Dest": "document",
            "Sec-Fetch-Mode": "navigate",
            "Sec-Fetch-Site": "none",
            "Sec-Fetch-User": "?1",
            "Upgrade-Insecure-Requests": "1",
            "Connection": "keep-alive",
        }
        
        # Configure session
        self.session.headers.update(self.headers)
        
        # Set timeout and retry configuration
        self.session.timeout = 30
        
        self.logger.info("HTTP session configured with Oxylabs-style headers")

    def setup_browser(self):
        """Setup Chrome browser for cookie handling (as fallback)"""
        try:
            chrome_options = Options()
            chrome_options.add_argument('--no-sandbox')
            chrome_options.add_argument('--disable-dev-shm-usage')
            chrome_options.add_argument('--disable-blink-features=AutomationControlled')
            chrome_options.add_experimental_option("excludeSwitches", ["enable-automation"])
            chrome_options.add_experimental_option('useAutomationExtension', False)
            chrome_options.add_argument('--user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36')
            chrome_options.add_argument('--lang=en-US')
            chrome_options.add_argument('--window-size=1920,1080')
            
            service = Service(ChromeDriverManager().install())
            self.driver = webdriver.Chrome(service=service, options=chrome_options)
            self.driver.execute_script("Object.defineProperty(navigator, 'webdriver', {get: () => undefined})")
            self.driver.set_page_load_timeout(30)
            self.driver.implicitly_wait(10)
            
            self.logger.info("Chrome WebDriver initialized successfully as fallback")
            
        except Exception as e:
            self.logger.warning(f"Browser setup failed (will use HTTP only): {e}")
            self.driver = None

    def resolve_google_news_url(self, google_news_url: str) -> str:
        """
        Resolve Google News URL to the actual article URL
        """
        try:
            # If already a direct URL, return as-is
            if not 'news.google.com' in google_news_url:
                return google_news_url
            
            self.logger.debug(f"Resolving Google News URL: {google_news_url}")
            
            # Try HTTP request first (Oxylabs approach)
            try:
                response = self.session.get(google_news_url, allow_redirects=True, timeout=30)
                if response.status_code == 200:
                    final_url = response.url
                    if final_url != google_news_url and 'news.google.com' not in final_url:
                        self.logger.debug(f"Resolved to: {final_url}")
                        return final_url
            except Exception as e:
                self.logger.debug(f"HTTP resolution failed: {e}")
            
            # Fallback to browser if available
            if self.driver:
                try:
                    self.driver.get(google_news_url)
                    time.sleep(3)
                    
                    # Handle consent if needed
                    self.handle_consent_page()
                    
                    final_url = self.driver.current_url
                    if final_url != google_news_url and 'news.google.com' not in final_url:
                        self.logger.debug(f"Browser resolved to: {final_url}")
                        return final_url
                except Exception as e:
                    self.logger.debug(f"Browser resolution failed: {e}")
            
            # Return original if resolution fails
            return google_news_url
            
        except Exception as e:
            self.logger.error(f"URL resolution error: {e}")
            return google_news_url

    def handle_consent_page(self):
        """Handle Google consent pages using browser"""
        if not self.driver:
            return
        
        try:
            current_url = self.driver.current_url.lower()
            page_source = self.driver.page_source.lower()
            
            # Check for consent indicators
            consent_indicators = ['consent.google.com', 'consent', 'cookie', 'accept']
            if any(indicator in current_url or indicator in page_source for indicator in consent_indicators):
                
                self.logger.info("Detected consent page, attempting to accept")
                
                # Try various consent acceptance methods
                consent_selectors = [
                    "button[aria-label*='Accept']",
                    "button[aria-label*='Accept all']",
                    ".accept-all",
                    "[data-testid='accept-all']",
                    "button:contains('Accept')",
                    "button:contains('Accept all')",
                ]
                
                for selector in consent_selectors:
                    try:
                        if 'contains' in selector:
                            # JavaScript approach for text-based selectors
                            text = selector.split("'")[1]
                            script = f"""
                            var buttons = document.querySelectorAll('button');
                            for (var i = 0; i < buttons.length; i++) {{
                                if (buttons[i].textContent.toLowerCase().includes('{text.lower()}')) {{
                                    buttons[i].click();
                                    return true;
                                }}
                            }}
                            return false;
                            """
                            result = self.driver.execute_script(script)
                            if result:
                                self.logger.info(f"Consent accepted via text: {text}")
                                time.sleep(3)
                                return
                        else:
                            element = WebDriverWait(self.driver, 3).until(
                                EC.element_to_be_clickable((By.CSS_SELECTOR, selector))
                            )
                            element.click()
                            self.logger.info(f"Consent accepted via selector: {selector}")
                            time.sleep(3)
                            return
                    except:
                        continue
                        
        except Exception as e:
            self.logger.debug(f"Consent handling error: {e}")

    def extract_content_with_oxylabs_approach(self, url: str) -> Dict[str, Any]:
        """
        Extract content using Oxylabs-style HTTP requests
        """
        try:
            self.logger.info(f"Extracting content (Oxylabs approach): {url}")
            
            # Resolve Google News URL first
            resolved_url = self.resolve_google_news_url(url)
            
            # Extract content via HTTP
            response = self.session.get(resolved_url, timeout=30)
            
            if response.status_code == 200:
                content = self.parse_content_from_html(response.text)
                
                if content and len(content.strip()) > 100:
                    word_count = len(content.split())
                    char_count = len(content)
                    
                    self.logger.info(f"[SUCCESS] Extracted {word_count} words via Oxylabs approach")
                    
                    return {
                        'content': content,
                        'word_count': word_count,
                        'character_count': char_count,
                        'extraction_method': 'oxylabs_http',
                        'success': True,
                        'final_url': resolved_url,
                        'status_code': response.status_code
                    }
            
            # If HTTP fails, try browser fallback
            return self.extract_content_with_browser_fallback(url)
            
        except Exception as e:
            self.logger.warning(f"Oxylabs approach failed for {url}: {e}")
            return self.extract_content_with_browser_fallback(url)

    def extract_content_with_browser_fallback(self, url: str) -> Dict[str, Any]:
        """
        Fallback content extraction using browser
        """
        if not self.driver:
            return {
                'content': '',
                'word_count': 0,
                'character_count': 0,
                'extraction_method': 'failed_no_browser',
                'success': False,
                'error': 'Browser not available'
            }
        
        try:
            self.logger.info(f"Browser fallback extraction: {url}")
            
            self.driver.get(url)
            self.handle_consent_page()
            time.sleep(3)
            
            content = self.parse_content_from_html(self.driver.page_source)
            
            if content and len(content.strip()) > 100:
                word_count = len(content.split())
                char_count = len(content)
                
                self.logger.info(f"[SUCCESS] Extracted {word_count} words via browser fallback")
                
                return {
                    'content': content,
                    'word_count': word_count,
                    'character_count': char_count,
                    'extraction_method': 'browser_fallback',
                    'success': True,
                    'final_url': self.driver.current_url
                }
            
        except Exception as e:
            self.logger.error(f"Browser fallback failed for {url}: {e}")
        
        return {
            'content': '',
            'word_count': 0,
            'character_count': 0,
            'extraction_method': 'failed_all_methods',
            'success': False,
            'error': 'All extraction methods failed'
        }

    def parse_content_from_html(self, html: str) -> str:
        """
        Parse article content from HTML using multiple strategies
        """
        try:
            soup = BeautifulSoup(html, 'html.parser')
            
            # Remove unwanted elements
            for element in soup(['script', 'style', 'nav', 'header', 'footer', 'aside']):
                element.decompose()
            
            # Strategy 1: Try specific content selectors
            for selector in self.content_selectors:
                elements = soup.select(selector)
                if elements:
                    content = ' '.join([elem.get_text(strip=True, separator=' ') for elem in elements])
                    if len(content) > 200:
                        return content
            
            # Strategy 2: Look for content-rich paragraphs
            paragraphs = soup.find_all(['p', 'div'], 
                class_=lambda x: x and any(word in str(x).lower() 
                                         for word in ['content', 'article', 'story', 'text', 'body']))
            if paragraphs:
                content = ' '.join([p.get_text(strip=True, separator=' ') for p in paragraphs])
                if len(content) > 200:
                    return content
            
            # Strategy 3: All paragraphs
            all_paragraphs = soup.find_all('p')
            if all_paragraphs:
                content = ' '.join([p.get_text(strip=True, separator=' ') for p in all_paragraphs])
                if len(content) > 100:
                    return content
            
            # Strategy 4: Main content areas
            main_content = (soup.find('main') or 
                          soup.find('article') or 
                          soup.find(id='content') or
                          soup.find(class_='content'))
            if main_content:
                content = main_content.get_text(strip=True, separator=' ')
                if len(content) > 100:
                    return content
            
            return ""
            
        except Exception as e:
            self.logger.error(f"HTML parsing error: {e}")
            return ""

    def process_entry(self, entry: Dict[str, Any]) -> tuple[Dict[str, Any], bool]:
        """
        Process a single FRS entry and extract content from all evidence URLs
        """
        processed_entry = entry.copy()
        total_extractions = 0
        successful_extractions = 0
        
        if 'evidence' in entry and isinstance(entry['evidence'], list):
            for i, evidence in enumerate(entry['evidence']):
                if 'url' in evidence:
                    self.logger.info(f"Processing evidence {i+1}/{len(entry['evidence'])}: {evidence['url']}")
                    
                    # Extract content using Oxylabs approach
                    result = self.extract_content_with_oxylabs_approach(evidence['url'])
                    total_extractions += 1
                    
                    # Update evidence with extracted content
                    evidence['full_content'] = result['content']
                    evidence['word_count'] = result['word_count']
                    evidence['character_count'] = result['character_count']
                    evidence['extraction_method'] = result['extraction_method']
                    evidence['extraction_success'] = result['success']
                    
                    if result['success']:
                        successful_extractions += 1
                    
                    if 'final_url' in result:
                        evidence['final_url'] = result['final_url']
                    if 'error' in result:
                        evidence['extraction_error'] = result['error']
                    if 'status_code' in result:
                        evidence['status_code'] = result['status_code']
                    
                    # Small delay between requests
                    time.sleep(1)
        
        # Consider entry successful if at least 50% of evidence URLs were extracted
        success_threshold = max(1, total_extractions // 2) if total_extractions > 0 else 0
        entry_success = successful_extractions >= success_threshold and successful_extractions > 0
        
        self.logger.info(f"Entry {entry.get('id', 'unknown')}: {successful_extractions}/{total_extractions} extractions successful")
        
        return processed_entry, entry_success

    def save_batch(self, batch_entries: List[Dict[str, Any]], batch_num: int) -> str:
        """Save batch entries to file"""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        batch_filename = f"frs_OXYLABS_batch_{batch_num}_{timestamp}.json"
        batch_filepath = self.output_dir / batch_filename
        
        try:
            with open(batch_filepath, 'w', encoding='utf-8') as f:
                json.dump(batch_entries, f, indent=2, ensure_ascii=False)
            
            self.logger.info(f"✓ Batch {batch_num} saved with {len(batch_entries)} entries: {batch_filename}")
            return str(batch_filepath)
            
        except Exception as e:
            self.logger.error(f"Failed to save batch {batch_num}: {e}")
            return ""

    def save_progress(self, remaining_entries: List[Dict[str, Any]]):
        """Save progress with remaining entries"""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        progress_filename = f"frs_oxylabs_progress_{timestamp}.json"
        progress_filepath = self.output_dir / progress_filename
        
        progress_data = {
            'timestamp': timestamp,
            'total_processed': self.total_processed,
            'current_batch': self.current_batch,
            'remaining_entries': remaining_entries,
            'stats': {
                'entries_processed': self.total_processed,
                'batches_completed': self.current_batch - 1,
                'entries_remaining': len(remaining_entries)
            }
        }
        
        try:
            with open(progress_filepath, 'w', encoding='utf-8') as f:
                json.dump(progress_data, f, indent=2, ensure_ascii=False)
            
            self.logger.info(f"Progress saved: {progress_filename}")
            return str(progress_filepath)
            
        except Exception as e:
            self.logger.error(f"Failed to save progress: {e}")
            return ""

    def run_oxylabs_batch_processing(self):
        """
        Run the Oxylabs-style batch processing workflow
        """
        try:
            # Load data
            self.logger.info(f"Loading data from: {self.input_file}")
            with open(self.input_file, 'r', encoding='utf-8') as f:
                all_entries = json.load(f)
            
            self.logger.info(f"Loaded {len(all_entries)} entries from FRS dataset")
            
            remaining_entries = all_entries.copy()
            
            while remaining_entries:
                self.logger.info(f"\n=== BATCH {self.current_batch} (Oxylabs Method) ===")
                self.logger.info(f"Processing up to {self.entries_per_batch} entries from {len(remaining_entries)} remaining")
                
                current_batch_entries = []
                entries_to_process = remaining_entries[:self.entries_per_batch]
                new_remaining = remaining_entries[self.entries_per_batch:]
                
                # Process each entry in the current batch
                for idx, entry in enumerate(entries_to_process):
                    try:
                        self.logger.info(f"\nBatch {self.current_batch}, Entry {idx+1}/{len(entries_to_process)}: {entry.get('id', 'unknown')}")
                        
                        processed_entry, success = self.process_entry(entry)
                        
                        if success:
                            current_batch_entries.append(processed_entry)
                            self.total_processed += 1
                            self.logger.info(f"✓ Entry added to batch {self.current_batch}")
                        else:
                            new_remaining.append(entry)
                            self.logger.warning(f"✗ Entry failed, will retry in next batch")
                        
                    except KeyboardInterrupt:
                        self.logger.info("Processing interrupted by user")
                        self.save_progress(remaining_entries[idx:] + new_remaining)
                        return
                    except Exception as e:
                        self.logger.error(f"Error processing entry {idx+1}: {e}")
                        new_remaining.append(entry)
                
                # Save batch if we have successful entries
                if current_batch_entries:
                    batch_file = self.save_batch(current_batch_entries, self.current_batch)
                    if batch_file:
                        self.logger.info(f"✓ Completed batch {self.current_batch} with {len(current_batch_entries)} entries")
                else:
                    self.logger.warning(f"No successful extractions in batch {self.current_batch}")
                
                # Update remaining entries
                remaining_entries = new_remaining
                self.current_batch += 1
                
                # Progress update
                self.logger.info(f"Progress: {self.total_processed} processed, {len(remaining_entries)} remaining")
                
                # Save progress periodically
                if self.current_batch % 5 == 0:
                    self.save_progress(remaining_entries)
            
            self.logger.info(f"\n🎉 OXYLABS PROCESSING COMPLETED!")
            self.logger.info(f"Total entries processed: {self.total_processed}")
            self.logger.info(f"Total batches created: {self.current_batch - 1}")
            
        except Exception as e:
            self.logger.error(f"Fatal error in Oxylabs processing: {e}")
            raise
        finally:
            self.close()

    def close(self):
        """Clean up resources"""
        if self.session:
            self.session.close()
            
        if self.driver:
            try:
                self.driver.quit()
                self.logger.info("Browser closed successfully")
            except Exception as e:
                self.logger.error(f"Error closing browser: {e}")

def main():
    """Main execution function"""
    
    # Configuration
    input_file = "foreal/frs/data/processed/frs_resolved_readable.json"
    output_dir = "foreal/frs/data/processed"
    entries_per_batch = 7
    
    # Create extractor
    extractor = FRSOxylabsGoogleNewsExtractor(input_file, output_dir, entries_per_batch)
    
    try:
        # Run Oxylabs-style batch processing
        extractor.run_oxylabs_batch_processing()
        
    except KeyboardInterrupt:
        extractor.logger.info("Processing interrupted by user")
    except Exception as e:
        extractor.logger.error(f"Processing failed: {e}")
    finally:
        extractor.close()

if __name__ == "__main__":
    main()