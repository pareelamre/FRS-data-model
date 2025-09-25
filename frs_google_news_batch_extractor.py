#!/usr/bin/env python3
"""
FRS Google News Batch Extractor with Smart Batch Management
==========================================================

This script processes the FRS dataset in batches, extracting complete article content
from Google News URLs with comprehensive cookie acceptance. Only successfully extracted
entries are included in each batch file, with unprocessed entries moved to subsequent batches.

Features:
- Processes entries sequentially with smart batch management
- Enhanced Google consent page detection and acceptance
- Only includes successfully extracted entries in batch files
- Moves failed extractions to next batch for retry
- Comprehensive error handling and progress tracking
- Saves progress after each successful batch completion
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

# Enhanced logging setup for Windows Unicode support
class UnicodeStreamHandler(logging.StreamHandler):
    def __init__(self, stream=None):
        if stream is None:
            stream = sys.stdout
        if hasattr(stream, 'buffer'):
            stream = io.TextIOWrapper(stream.buffer, encoding='utf-8', errors='replace')
        super().__init__(stream)

# Selenium and web scraping imports
try:
    from selenium import webdriver
    from selenium.webdriver.chrome.service import Service
    from selenium.webdriver.chrome.options import Options
    from selenium.webdriver.common.by import By
    from selenium.webdriver.support.ui import WebDriverWait
    from selenium.webdriver.support import expected_conditions as EC
    from selenium.common.exceptions import TimeoutException, NoSuchElementException, WebDriverException
    from webdriver_manager.chrome import ChromeDriverManager
    from bs4 import BeautifulSoup
except ImportError as e:
    print(f"Missing required dependencies: {e}")
    print("Please install: pip install selenium webdriver-manager beautifulsoup4")
    sys.exit(1)

class FRSGoogleNewsBatchExtractor:
    def __init__(self, input_file: str, output_dir: str, entries_per_batch: int = 7):
        self.input_file = input_file
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.entries_per_batch = entries_per_batch
        
        # Setup logging
        self.setup_logging()
        
        # Browser setup
        self.driver = None
        self.setup_browser()
        
        # Processing state
        self.processed_entries = []
        self.failed_entries = []
        self.current_batch = 1
        self.total_processed = 0
        
        # Cookie and consent selectors (comprehensive list)
        self.consent_selectors = [
            # Google consent pages
            "button[aria-label*='Accept']",
            "button[aria-label*='Accept all']",
            "button[aria-label*='Accepter']",
            "button[aria-label*='Aceptar']",
            "button:contains('Accept all')",
            "button:contains('Accept All')",
            "button:contains('ACCEPT ALL')",
            "[data-testid='accept-all']",
            "[data-testid='accept-button']",
            
            # Generic cookie consent
            "button:contains('Accept')",
            "button:contains('Allow')",
            "button:contains('Allow all')",
            "button:contains('I Accept')",
            "button:contains('I Agree')",
            "button:contains('Agree')",
            "button:contains('OK')",
            "button:contains('Continue')",
            "button:contains('Got it')",
            
            # CSS class-based selectors
            ".accept-cookies",
            ".accept-all",
            ".cookie-accept",
            ".consent-accept",
            ".gdpr-accept",
            ".privacy-accept",
            
            # ID-based selectors
            "#accept-cookies",
            "#accept-all",
            "#cookie-accept",
            "#consent-accept",
            "#gdpr-accept"
        ]
        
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
            '.page-content'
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
        log_file = self.output_dir / f"frs_google_news_extraction_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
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

    def setup_browser(self):
        """Setup Chrome browser with optimal settings for content extraction"""
        try:
            chrome_options = Options()
            
            # Essential options for content extraction
            chrome_options.add_argument('--no-sandbox')
            chrome_options.add_argument('--disable-dev-shm-usage')
            chrome_options.add_argument('--disable-blink-features=AutomationControlled')
            chrome_options.add_experimental_option("excludeSwitches", ["enable-automation"])
            chrome_options.add_experimental_option('useAutomationExtension', False)
            
            # User agent to avoid bot detection
            chrome_options.add_argument('--user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36')
            
            # Language and locale settings
            chrome_options.add_argument('--lang=en-US')
            chrome_options.add_argument('--accept-lang=en-US,en')
            
            # Window size for proper rendering
            chrome_options.add_argument('--window-size=1920,1080')
            
            # Setup Chrome service
            service = Service(ChromeDriverManager().install())
            
            # Create driver
            self.driver = webdriver.Chrome(service=service, options=chrome_options)
            
            # Remove automation detection
            self.driver.execute_script("Object.defineProperty(navigator, 'webdriver', {get: () => undefined})")
            
            # Set timeouts
            self.driver.set_page_load_timeout(30)
            self.driver.implicitly_wait(10)
            
            self.logger.info("Chrome WebDriver initialized successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to setup browser: {e}")
            raise

    def accept_cookies_comprehensive(self, max_attempts: int = 3) -> bool:
        """
        Comprehensive cookie and consent acceptance with multiple strategies
        """
        for attempt in range(max_attempts):
            try:
                self.logger.info(f"Cookie acceptance attempt {attempt + 1}/{max_attempts}")
                
                # Wait a moment for page to load
                time.sleep(2)
                
                # Check if we're on a consent page
                current_url = self.driver.current_url
                page_source = self.driver.page_source.lower()
                
                consent_keywords = [
                    'consent.google.com',
                    'consent',
                    'cookie',
                    'privacy',
                    'gdpr',
                    'accept',
                    'agree',
                    'terms of service',
                    'data protection'
                ]
                
                is_consent_page = any(keyword in current_url.lower() or keyword in page_source for keyword in consent_keywords)
                
                if is_consent_page:
                    self.logger.info("Detected consent/cookie page, attempting to accept")
                
                # Try each consent selector
                for selector in self.consent_selectors:
                    try:
                        if selector.startswith('button:contains'):
                            # Handle text-based selectors with JavaScript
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
                                self.logger.info(f"Successfully clicked consent button with text: {text}")
                                time.sleep(3)  # Wait for redirect
                                return True
                        else:
                            # Standard CSS selector
                            element = WebDriverWait(self.driver, 3).until(
                                EC.element_to_be_clickable((By.CSS_SELECTOR, selector))
                            )
                            element.click()
                            self.logger.info(f"Successfully clicked consent element: {selector}")
                            time.sleep(3)  # Wait for redirect
                            return True
                            
                    except (TimeoutException, NoSuchElementException):
                        continue
                    except Exception as e:
                        self.logger.debug(f"Error with selector {selector}: {e}")
                        continue
                
                # Try iframe consent handling
                try:
                    iframes = self.driver.find_elements(By.TAG_NAME, "iframe")
                    for iframe in iframes:
                        try:
                            self.driver.switch_to.frame(iframe)
                            for selector in self.consent_selectors[:5]:  # Try main selectors in iframe
                                try:
                                    element = self.driver.find_element(By.CSS_SELECTOR, selector)
                                    element.click()
                                    self.logger.info(f"Successfully clicked consent in iframe: {selector}")
                                    self.driver.switch_to.default_content()
                                    time.sleep(3)
                                    return True
                                except:
                                    continue
                            self.driver.switch_to.default_content()
                        except:
                            self.driver.switch_to.default_content()
                            continue
                except Exception as e:
                    self.logger.debug(f"Iframe consent handling error: {e}")
                
                # If no specific consent found but might need scrolling/waiting
                if is_consent_page:
                    time.sleep(2)
                    # Try scrolling to reveal consent buttons
                    self.driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
                    time.sleep(1)
                    self.driver.execute_script("window.scrollTo(0, 0);")
                    time.sleep(1)
                
            except Exception as e:
                self.logger.warning(f"Cookie acceptance attempt {attempt + 1} failed: {e}")
                time.sleep(2)
        
        self.logger.warning("Could not find or click consent acceptance button")
        return False

    def extract_content_from_url(self, url: str, max_retries: int = 3) -> Dict[str, Any]:
        """
        Extract full content from URL with comprehensive consent handling
        """
        for attempt in range(max_retries):
            try:
                self.logger.info(f"Extracting content from: {url}")
                self.logger.info(f"Selenium attempt {attempt + 1} for URL: {url}")
                
                # Navigate to URL
                self.driver.get(url)
                
                # Always attempt cookie acceptance on every page
                self.accept_cookies_comprehensive()
                
                # Wait for content to load
                time.sleep(3)
                
                # Check if we got redirected and need to accept cookies again
                if 'consent.google.com' in self.driver.current_url:
                    self.logger.info("Redirected to consent page, accepting again")
                    self.accept_cookies_comprehensive()
                    time.sleep(3)
                
                # Extract content using multiple strategies
                content = self.extract_article_content()
                
                if content and len(content.strip()) > 100:  # Minimum content threshold
                    word_count = len(content.split())
                    char_count = len(content)
                    
                    self.logger.info(f"[SUCCESS] Extracted {word_count} words from {url}")
                    
                    return {
                        'content': content,
                        'word_count': word_count,
                        'character_count': char_count,
                        'extraction_method': 'google_news_with_consent',
                        'success': True,
                        'final_url': self.driver.current_url
                    }
                else:
                    self.logger.warning(f"Insufficient content extracted from {url}")
                    
            except Exception as e:
                self.logger.error(f"Attempt {attempt + 1} failed for {url}: {e}")
                time.sleep(2)
        
        return {
            'content': '',
            'word_count': 0,
            'character_count': 0,
            'extraction_method': 'failed_after_retries',
            'success': False,
            'error': 'Failed to extract content after all retries'
        }

    def extract_article_content(self) -> str:
        """
        Extract article content using multiple strategies
        """
        try:
            soup = BeautifulSoup(self.driver.page_source, 'html.parser')
            
            # Strategy 1: Try specific content selectors
            for selector in self.content_selectors:
                elements = soup.select(selector)
                if elements:
                    content = ' '.join([elem.get_text(strip=True) for elem in elements])
                    if len(content) > 200:  # Reasonable content threshold
                        return content
            
            # Strategy 2: Extract from paragraphs
            paragraphs = soup.find_all(['p', 'div'], class_=lambda x: x and any(word in str(x).lower() for word in ['content', 'article', 'story', 'text']))
            if paragraphs:
                content = ' '.join([p.get_text(strip=True) for p in paragraphs])
                if len(content) > 200:
                    return content
            
            # Strategy 3: All paragraphs (fallback)
            all_paragraphs = soup.find_all('p')
            if all_paragraphs:
                content = ' '.join([p.get_text(strip=True) for p in all_paragraphs])
                if len(content) > 100:
                    return content
            
            # Strategy 4: Main content area
            main_content = soup.find('main') or soup.find('article') or soup.find(id='content')
            if main_content:
                return main_content.get_text(strip=True)
            
            # Strategy 5: Body text (last resort)
            body = soup.find('body')
            if body:
                # Remove script and style elements
                for script in body(["script", "style", "nav", "header", "footer"]):
                    script.decompose()
                return body.get_text(strip=True)
            
            return ""
            
        except Exception as e:
            self.logger.error(f"Content extraction error: {e}")
            return ""

    def process_entry(self, entry: Dict[str, Any]) -> tuple[Dict[str, Any], bool]:
        """
        Process a single FRS entry and extract content from all evidence URLs
        Returns (processed_entry, success_flag)
        """
        processed_entry = entry.copy()
        total_extractions = 0
        successful_extractions = 0
        
        # Extract content from evidence URLs
        if 'evidence' in entry and isinstance(entry['evidence'], list):
            for i, evidence in enumerate(entry['evidence']):
                if 'url' in evidence:
                    self.logger.info(f"Processing evidence {i+1}/{len(entry['evidence'])}: {evidence['url']}")
                    
                    # Extract content
                    result = self.extract_content_from_url(evidence['url'])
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
                    
                    # Small delay between requests
                    time.sleep(1)
        
        # Consider entry successful if at least 50% of evidence URLs were extracted
        success_threshold = max(1, total_extractions // 2) if total_extractions > 0 else 0
        entry_success = successful_extractions >= success_threshold and successful_extractions > 0
        
        self.logger.info(f"Entry {entry.get('id', 'unknown')}: {successful_extractions}/{total_extractions} extractions successful")
        
        return processed_entry, entry_success

    def save_batch(self, batch_entries: List[Dict[str, Any]], batch_num: int) -> str:
        """
        Save batch entries to file
        """
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        batch_filename = f"frs_GOOGLE_NEWS_batch_{batch_num}_{timestamp}.json"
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
        """
        Save progress with remaining entries
        """
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        progress_filename = f"frs_google_news_progress_{timestamp}.json"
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

    def run_smart_batch_processing(self):
        """
        Run the smart batch processing workflow where only successfully extracted 
        entries are included in batch files
        """
        try:
            # Load data
            self.logger.info(f"Loading data from: {self.input_file}")
            with open(self.input_file, 'r', encoding='utf-8') as f:
                all_entries = json.load(f)
            
            self.logger.info(f"Loaded {len(all_entries)} entries from FRS dataset")
            
            remaining_entries = all_entries.copy()
            
            while remaining_entries:
                self.logger.info(f"\n=== BATCH {self.current_batch} ===")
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
                            # Add to current batch if successful
                            current_batch_entries.append(processed_entry)
                            self.total_processed += 1
                            self.logger.info(f"✓ Entry added to batch {self.current_batch}")
                        else:
                            # Add back to remaining entries for next batch if failed
                            new_remaining.append(entry)
                            self.logger.warning(f"✗ Entry failed, will retry in next batch")
                        
                    except KeyboardInterrupt:
                        self.logger.info("Processing interrupted by user")
                        # Save progress and exit
                        self.save_progress(remaining_entries[idx:] + new_remaining)
                        return
                    except Exception as e:
                        self.logger.error(f"Error processing entry {idx+1}: {e}")
                        # Add failed entry back to remaining for retry
                        new_remaining.append(entry)
                
                # Save batch if we have successful entries
                if current_batch_entries:
                    batch_file = self.save_batch(current_batch_entries, self.current_batch)
                    if batch_file:
                        self.logger.info(f"✓ Completed batch {self.current_batch} with {len(current_batch_entries)} entries")
                    else:
                        self.logger.error(f"✗ Failed to save batch {self.current_batch}")
                else:
                    self.logger.warning(f"No successful extractions in batch {self.current_batch}")
                
                # Update remaining entries
                remaining_entries = new_remaining
                self.current_batch += 1
                
                # Progress update
                self.logger.info(f"Progress: {self.total_processed} processed, {len(remaining_entries)} remaining")
                
                # Save progress periodically
                if self.current_batch % 5 == 0:  # Save progress every 5 batches
                    self.save_progress(remaining_entries)
            
            self.logger.info(f"\n🎉 ALL PROCESSING COMPLETED!")
            self.logger.info(f"Total entries processed: {self.total_processed}")
            self.logger.info(f"Total batches created: {self.current_batch - 1}")
            
        except Exception as e:
            self.logger.error(f"Fatal error in batch processing: {e}")
            raise
        finally:
            self.close()

    def close(self):
        """Clean up resources"""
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
    entries_per_batch = 7  # Target entries per batch (actual may vary based on success rate)
    
    # Create extractor
    extractor = FRSGoogleNewsBatchExtractor(input_file, output_dir, entries_per_batch)
    
    try:
        # Run smart batch processing
        extractor.run_smart_batch_processing()
        
    except KeyboardInterrupt:
        extractor.logger.info("Processing interrupted by user")
    except Exception as e:
        extractor.logger.error(f"Processing failed: {e}")
    finally:
        extractor.close()

if __name__ == "__main__":
    main()