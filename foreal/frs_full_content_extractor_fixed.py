#!/usr/bin/env python3
"""
Fixed FRS Full Content Extractor
Extracts full content from evidence URLs in the FRS dataset
"""

import json
import time
import random
import logging
import sys
import os
from datetime import datetime
from urllib.parse import urlparse, parse_qs
import requests
from bs4 import BeautifulSoup
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import TimeoutException, NoSuchElementException
from webdriver_manager.chrome import ChromeDriverManager
from urllib3.util.retry import Retry
from requests.adapters import HTTPAdapter

class UnicodeStreamHandler(logging.StreamHandler):
    """Custom stream handler that handles Unicode encoding issues on Windows"""
    def emit(self, record):
        try:
            msg = self.format(record)
            stream = self.stream
            # Encode the message to handle Unicode characters on Windows
            if hasattr(stream, 'buffer'):
                # For stdout/stderr, write to buffer directly
                msg_bytes = (msg + self.terminator).encode('utf-8', errors='replace')
                stream.buffer.write(msg_bytes)
                stream.buffer.flush()
            else:
                # Fallback for other streams
                msg_safe = msg.encode('ascii', errors='replace').decode('ascii')
                stream.write(msg_safe + self.terminator)
                stream.flush()
        except Exception:
            self.handleError(record)

def setup_logging():
    """Setup logging with Unicode support"""
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    
    # Remove any existing handlers
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
    
    # Create custom handler
    handler = UnicodeStreamHandler(sys.stdout)
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    
    return logger

class FRSFullContentExtractor:
    def __init__(self, source_file='foreal/frs/data/processed/frs_resolved_readable.json'):
        self.logger = setup_logging()
        self.source_file = source_file
        self.output_file = f'frs_with_full_content_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
        self.progress_file = f'frs_progress_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
        self.batch_size = 25
        self.driver = None
        
        # Enhanced request session with retries
        self.session = requests.Session()
        retry_strategy = Retry(
            total=3,
            backoff_factor=1,
            status_forcelist=[429, 500, 502, 503, 504],
        )
        adapter = HTTPAdapter(max_retries=retry_strategy)
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)
        
        # Add headers to appear more like a regular browser
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.5',
            'Accept-Encoding': 'gzip, deflate',
            'Connection': 'keep-alive',
            'Upgrade-Insecure-Requests': '1',
        })

    def setup_browser(self):
        """Setup Chrome browser with optimized options"""
        try:
            chrome_options = Options()
            chrome_options.add_argument('--headless')
            chrome_options.add_argument('--no-sandbox')
            chrome_options.add_argument('--disable-dev-shm-usage')
            chrome_options.add_argument('--disable-gpu')
            chrome_options.add_argument('--window-size=1920,1080')
            chrome_options.add_argument('--disable-blink-features=AutomationControlled')
            chrome_options.add_experimental_option("excludeSwitches", ["enable-automation"])
            chrome_options.add_experimental_option('useAutomationExtension', False)
            chrome_options.add_argument('--disable-web-security')
            chrome_options.add_argument('--disable-extensions')
            chrome_options.add_argument('--disable-plugins')
            chrome_options.add_argument('--disable-images')
            chrome_options.add_argument('--disable-javascript')
            chrome_options.add_argument('--user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36')
            
            # Disable logging
            chrome_options.add_argument('--log-level=3')
            chrome_options.add_argument('--silent')
            chrome_options.add_experimental_option('excludeSwitches', ['enable-logging'])
            chrome_options.add_experimental_option('useAutomationExtension', False)

            service = Service(ChromeDriverManager().install())
            service.log_path = os.devnull  # Suppress chromedriver logs
            
            self.driver = webdriver.Chrome(service=service, options=chrome_options)
            self.driver.execute_script("Object.defineProperty(navigator, 'webdriver', {get: () => undefined})")
            
            self.logger.info("Browser setup completed successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to setup browser: {e}")
            return False

    def load_progress(self):
        """Load progress from the most recent progress file"""
        try:
            progress_files = [f for f in os.listdir('.') if f.startswith('frs_progress_') and f.endswith('.json')]
            if not progress_files:
                return 0, []
            
            latest_progress_file = max(progress_files, key=lambda x: os.path.getctime(x))
            
            with open(latest_progress_file, 'r', encoding='utf-8') as f:
                progress_data = json.load(f)
                
            self.progress_file = latest_progress_file
            processed_count = progress_data.get('processed_count', 0)
            processed_entries = progress_data.get('processed_entries', [])
            
            self.logger.info(f"Loaded progress: {processed_count} entries processed from {latest_progress_file}")
            return processed_count, processed_entries
            
        except Exception as e:
            self.logger.warning(f"Could not load progress: {e}")
            return 0, []

    def save_progress(self, processed_count, processed_entries):
        """Save current progress"""
        try:
            progress_data = {
                'processed_count': processed_count,
                'processed_entries': processed_entries,
                'last_update': datetime.now().isoformat(),
                'total_entries': len(self.source_data)
            }
            
            with open(self.progress_file, 'w', encoding='utf-8') as f:
                json.dump(progress_data, f, indent=2, ensure_ascii=False)
                
            self.logger.info(f"Progress saved: {processed_count}/{len(self.source_data)} entries")
            
        except Exception as e:
            self.logger.error(f"Failed to save progress: {e}")

    def extract_content_selenium(self, url):
        """Extract content using Selenium"""
        try:
            self.driver.get(url)
            time.sleep(random.uniform(2, 4))
            
            # Handle cookie consent
            try:
                cookie_buttons = self.driver.find_elements(By.XPATH, "//button[contains(translate(text(),'ABCDEFGHIJKLMNOPQRSTUVWXYZ','abcdefghijklmnopqrstuvwxyz'),'accept') or contains(translate(text(),'ABCDEFGHIJKLMNOPQRSTUVWXYZ','abcdefghijklmnopqrstuvwxyz'),'agree') or contains(translate(text(),'ABCDEFGHIJKLMNOPQRSTUVWXYZ','abcdefghijklmnopqrstuvwxyz'),'consent')]")
                if cookie_buttons:
                    cookie_buttons[0].click()
                    time.sleep(1)
            except:
                pass
            
            # Extract page content
            page_source = self.driver.page_source
            soup = BeautifulSoup(page_source, 'html.parser')
            
            # Remove unwanted elements
            for element in soup(['script', 'style', 'nav', 'footer', 'header', 'aside']):
                element.decompose()
            
            # Find main content
            content_selectors = [
                'article', '[role="main"]', 'main', '.content', '.article-body',
                '.post-content', '.entry-content', '.story-body', '.article-content'
            ]
            
            content_text = ""
            for selector in content_selectors:
                elements = soup.select(selector)
                if elements:
                    content_text = elements[0].get_text(strip=True, separator=' ')
                    break
            
            if not content_text:
                content_text = soup.get_text(strip=True, separator=' ')
            
            # Clean up the text
            lines = content_text.split('\n')
            lines = [line.strip() for line in lines if line.strip()]
            content_text = ' '.join(lines)
            
            return content_text
            
        except Exception as e:
            self.logger.error(f"Selenium extraction failed for {url}: {e}")
            return None

    def extract_content_requests(self, url):
        """Extract content using requests and BeautifulSoup"""
        try:
            response = self.session.get(url, timeout=30)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Remove unwanted elements
            for element in soup(['script', 'style', 'nav', 'footer', 'header', 'aside']):
                element.decompose()
            
            # Find main content
            content_selectors = [
                'article', '[role="main"]', 'main', '.content', '.article-body',
                '.post-content', '.entry-content', '.story-body', '.article-content'
            ]
            
            content_text = ""
            for selector in content_selectors:
                elements = soup.select(selector)
                if elements:
                    content_text = elements[0].get_text(strip=True, separator=' ')
                    break
            
            if not content_text:
                content_text = soup.get_text(strip=True, separator=' ')
            
            # Clean up the text
            lines = content_text.split('\n')
            lines = [line.strip() for line in lines if line.strip()]
            content_text = ' '.join(lines)
            
            return content_text
            
        except Exception as e:
            self.logger.error(f"Requests extraction failed for {url}: {e}")
            return None

    def resolve_google_news_url(self, google_url):
        """Resolve Google News URL to actual article URL"""
        try:
            parsed = urlparse(google_url)
            if 'news.google.com' in parsed.netloc and '/rss/articles/' in parsed.path:
                # Try to get the URL parameter
                if parsed.query:
                    params = parse_qs(parsed.query)
                    if 'url' in params:
                        return params['url'][0]
                
                # If no URL param, try to follow the redirect
                response = self.session.head(google_url, allow_redirects=True, timeout=10)
                return response.url
            
            return google_url
            
        except Exception as e:
            self.logger.warning(f"Could not resolve Google News URL {google_url}: {e}")
            return google_url

    def process_evidence_url(self, url):
        """Process a single evidence URL and extract full content"""
        try:
            # Resolve Google News URLs
            resolved_url = self.resolve_google_news_url(url)
            
            # Try requests method first (faster)
            content = self.extract_content_requests(resolved_url)
            
            # If requests fails, try Selenium
            if not content and self.driver:
                content = self.extract_content_selenium(resolved_url)
            
            if content:
                word_count = len(content.split())
                char_count = len(content)
                
                content_data = {
                    'full_content': content,
                    'word_count': word_count,
                    'character_count': char_count,
                    'extraction_method': 'selenium' if not self.extract_content_requests(resolved_url) else 'requests',
                    'resolved_url': resolved_url,
                    'extraction_timestamp': datetime.now().isoformat()
                }
                
                # Use safe logging without Unicode checkmarks
                self.logger.info(f"[SUCCESS] Extracted {word_count} words from {url}")
                return content_data
            else:
                self.logger.warning(f"[FAILED] Could not extract content from {url}")
                return None
                
        except Exception as e:
            self.logger.error(f"Error processing {url}: {e}")
            return None

    def process_entry(self, entry):
        """Process a single FRS entry and extract content from all evidence URLs"""
        try:
            processed_entry = entry.copy()
            
            if 'evidence' not in entry or not entry['evidence']:
                self.logger.warning("Entry has no evidence URLs")
                return processed_entry
            
            evidence_count = len(entry['evidence'])
            self.logger.info(f"Processing entry with {evidence_count} evidence URLs")
            
            for i, evidence in enumerate(entry['evidence'], 1):
                if 'url' not in evidence:
                    continue
                    
                url = evidence['url']
                self.logger.info(f"  Evidence {i}/{evidence_count}: {url[:100]}...")
                
                content_data = self.process_evidence_url(url)
                
                if content_data:
                    # Replace the summary field with full content
                    evidence['summary'] = content_data['full_content']
                    evidence['original_summary'] = evidence.get('summary', '')
                    evidence['word_count'] = content_data['word_count']
                    evidence['character_count'] = content_data['character_count']
                    evidence['extraction_method'] = content_data['extraction_method']
                    evidence['resolved_url'] = content_data['resolved_url']
                    evidence['extraction_timestamp'] = content_data['extraction_timestamp']
                else:
                    self.logger.warning(f"  Failed to extract content for evidence {i}")
                
                # Random delay between requests
                time.sleep(random.uniform(2, 4))
            
            return processed_entry
            
        except Exception as e:
            self.logger.error(f"Error processing entry: {e}")
            return entry

    def run_extraction(self):
        """Main extraction process"""
        try:
            # Load source data
            with open(self.source_file, 'r', encoding='utf-8') as f:
                self.source_data = json.load(f)
            
            self.logger.info(f"Loaded {len(self.source_data)} entries from source file")
            
            # Load progress
            processed_count, processed_entries = self.load_progress()
            
            if processed_count == 0:
                self.logger.info("No existing progress found, starting from beginning")
                processed_entries = []
            else:
                self.logger.info(f"Resuming from entry {processed_count + 1}")
            
            remaining_entries = self.source_data[processed_count:]
            self.logger.info(f"Processing {len(remaining_entries)} entries starting from entry {processed_count + 1}")
            
            # Set up browser
            if not self.setup_browser():
                self.logger.error("Failed to setup browser, continuing with requests-only mode")
            
            total_entries = len(self.source_data)
            self.logger.info(f"Total entries in dataset: {total_entries}")
            
            for i, entry in enumerate(remaining_entries):
                current_index = processed_count + i
                self.logger.info(f"\n=== Processing Entry {current_index + 1}/{total_entries} ===")
                
                processed_entry = self.process_entry(entry)
                processed_entries.append(processed_entry)
                processed_count += 1
                
                # Save progress every batch_size entries
                if (current_index + 1) % self.batch_size == 0:
                    self.save_progress(processed_count, processed_entries)
                    self.logger.info(f"Batch completed: {current_index + 1}/{total_entries}")
                
                # Random delay between entries
                time.sleep(random.uniform(1, 3))
            
            # Final save
            self.save_progress(processed_count, processed_entries)
            
            # Save final output
            with open(self.output_file, 'w', encoding='utf-8') as f:
                json.dump(processed_entries, f, indent=2, ensure_ascii=False)
            
            self.logger.info(f"Extraction completed! Results saved to {self.output_file}")
            self.logger.info(f"Processed {processed_count} entries successfully")
            
            return True
            
        except Exception as e:
            self.logger.error(f"Extraction failed: {e}")
            return False
        finally:
            if self.driver:
                try:
                    self.driver.quit()
                except:
                    pass

def main():
    """Main function"""
    logger = setup_logging()
    logger.info("Starting FRS full content extraction...")
    
    try:
        extractor = FRSFullContentExtractor()
        success = extractor.run_extraction()
        
        if success:
            logger.info("Extraction completed successfully!")
            return 0
        else:
            logger.error("Extraction failed!")
            return 1
            
    except KeyboardInterrupt:
        logger.info("Extraction interrupted by user")
        return 1
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        return 1

if __name__ == "__main__":
    exit(main())