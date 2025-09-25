#!/usr/bin/env python3
"""
FRS Batch Content Extractor with Enhanced Cookie/Consent Handling
==============================================================

This script processes the FRS dataset in 81 batches, extracting complete article content
from evidence URLs with comprehensive cookie acceptance and consent handling.

Features:
- Processes ~7 entries per batch (562 entries / 81 batches)
- Enhanced Google consent page detection and acceptance
- Multiple cookie/consent acceptance strategies
- Full article content extraction (not just summaries)
- Robust error handling and retry mechanisms
- Progress tracking and batch file generation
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

class FRSBatchContentExtractor:
    def __init__(self, input_file: str, output_dir: str):
        self.input_file = input_file
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup logging
        self.setup_logging()
        
        # Browser setup
        self.driver = None
        self.setup_browser()
        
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
        log_file = self.output_dir / f"frs_batch_extraction_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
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
                        'extraction_method': 'browser_with_comprehensive_consent',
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

    def process_entry(self, entry: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process a single FRS entry and extract content from all evidence URLs
        """
        processed_entry = entry.copy()
        
        # Extract content from evidence URLs
        if 'evidence' in entry and isinstance(entry['evidence'], list):
            for i, evidence in enumerate(entry['evidence']):
                if 'url' in evidence:
                    self.logger.info(f"Processing evidence {i+1}/{len(entry['evidence'])}: {evidence['url']}")
                    
                    # Extract content
                    result = self.extract_content_from_url(evidence['url'])
                    
                    # Update evidence with extracted content
                    evidence['full_content'] = result['content']
                    evidence['word_count'] = result['word_count']
                    evidence['character_count'] = result['character_count']
                    evidence['extraction_method'] = result['extraction_method']
                    evidence['extraction_success'] = result['success']
                    
                    if 'final_url' in result:
                        evidence['final_url'] = result['final_url']
                    if 'error' in result:
                        evidence['extraction_error'] = result['error']
                    
                    # Small delay between requests
                    time.sleep(1)
        
        return processed_entry

    def calculate_batches(self, total_entries: int, num_batches: int = 81) -> List[tuple]:
        """
        Calculate batch ranges for processing
        """
        entries_per_batch = total_entries // num_batches
        remainder = total_entries % num_batches
        
        batches = []
        start_idx = 0
        
        for i in range(num_batches):
            # Distribute remainder across first few batches
            batch_size = entries_per_batch + (1 if i < remainder else 0)
            end_idx = start_idx + batch_size
            
            if start_idx < total_entries:
                batches.append((start_idx, min(end_idx, total_entries)))
                start_idx = end_idx
        
        return batches

    def process_batch(self, batch_num: int, start_idx: int, end_idx: int, data: List[Dict]) -> str:
        """
        Process a single batch and save results
        """
        self.logger.info(f"Processing batch {batch_num}: entries {start_idx} to {end_idx-1}")
        
        batch_data = []
        batch_entries = data[start_idx:end_idx]
        
        for idx, entry in enumerate(batch_entries):
            try:
                self.logger.info(f"Batch {batch_num}, Entry {idx+1}/{len(batch_entries)}: {entry.get('id', 'unknown')}")
                processed_entry = self.process_entry(entry)
                batch_data.append(processed_entry)
                
            except Exception as e:
                self.logger.error(f"Error processing entry {idx+1} in batch {batch_num}: {e}")
                # Add original entry even if processing failed
                batch_data.append(entry)
        
        # Save batch file
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        batch_filename = f"frs_FULL_CONTENT_batch_{batch_num}_{timestamp}.json"
        batch_filepath = self.output_dir / batch_filename
        
        try:
            with open(batch_filepath, 'w', encoding='utf-8') as f:
                json.dump(batch_data, f, indent=2, ensure_ascii=False)
            
            self.logger.info(f"Batch {batch_num} saved to: {batch_filename}")
            return str(batch_filepath)
            
        except Exception as e:
            self.logger.error(f"Failed to save batch {batch_num}: {e}")
            return ""

    def run_batch_processing(self, start_batch: int = 1, end_batch: int = 81):
        """
        Run the complete batch processing workflow
        """
        try:
            # Load data
            self.logger.info(f"Loading data from: {self.input_file}")
            with open(self.input_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            self.logger.info(f"Loaded {len(data)} entries from FRS dataset")
            
            # Calculate batches
            batches = self.calculate_batches(len(data), 81)
            self.logger.info(f"Processing {len(batches)} batches ({start_batch} to {end_batch})")
            
            # Process each batch in the specified range
            for i, (start_idx, end_idx) in enumerate(batches[start_batch-1:end_batch]):
                batch_num = start_batch + i
                
                try:
                    batch_file = self.process_batch(batch_num, start_idx, end_idx, data)
                    if batch_file:
                        self.logger.info(f"✓ Completed batch {batch_num}")
                    else:
                        self.logger.error(f"✗ Failed to save batch {batch_num}")
                        
                except KeyboardInterrupt:
                    self.logger.info("Processing interrupted by user")
                    break
                except Exception as e:
                    self.logger.error(f"Error processing batch {batch_num}: {e}")
                    continue
            
            self.logger.info("Batch processing completed")
            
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
    
    # Create extractor
    extractor = FRSBatchContentExtractor(input_file, output_dir)
    
    try:
        # Default: process all 81 batches
        # You can modify these parameters to process specific batch ranges
        extractor.run_batch_processing(start_batch=1, end_batch=81)
        
    except KeyboardInterrupt:
        extractor.logger.info("Processing interrupted by user")
    except Exception as e:
        extractor.logger.error(f"Processing failed: {e}")
    finally:
        extractor.close()

if __name__ == "__main__":
    main()