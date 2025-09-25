#!/usr/bin/env python3
"""
FRS Oxylabs Content Extractor with Google Consent Detection
============================================================

Enhanced version that detects Google consent page content and re-attempts extraction
when consent page text is found instead of actual article content.

Features:
- Advanced Google consent page detection
- Automatic retry mechanism when consent content is detected
- Multiple extraction strategies with fallback methods
- Red-flagging and logging of problematic URLs
- Smart content validation and filtering
"""

import json
import logging
import time
import re
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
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

class FRSEnhancedOxylabsExtractor:
    def __init__(self, input_file: str, output_dir: str, entries_per_batch: int = 7):
        self.input_file = input_file
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.entries_per_batch = entries_per_batch
        
        # Setup logging
        self.setup_logging()
        
        # HTTP session setup
        self.session = requests.Session()
        self.setup_http_session()
        
        # Browser setup
        self.driver = None
        self.setup_browser()
        
        # Processing state
        self.current_batch = 1
        self.total_processed = 0
        self.consent_page_detections = 0
        self.successful_retries = 0
        
        # Google consent page detection patterns
        self.consent_indicators = [
            "EN English United States Deutsch English Español",
            "Before you continue to Google",
            "We use cookies and data to",
            "Accept all",
            "Reject all", 
            "More options",
            "Privacy Terms Privacy Policy",
            "Terms of Service",
            "g.co/privacytools",
            "consent.google.com",
            "Deliver and maintain Google services",
            "Track outages and protect against spam",
            "Measure audience engagement and site statistics",
            "Show personalized content, depending on your settings",
            "Non-personalized content is influenced by things like",
            "You can also visit g.co/privacytools at any time"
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
            '.page-content',
            '.text-content',
            '.news-content',
            '.post-body',
            '.article-text',
            '.story-text'
        ]

    def setup_logging(self):
        """Setup logging with Unicode support"""
        # Clear any existing handlers
        for handler in logging.root.handlers[:]:
            logging.root.removeHandler(handler)
        
        # Setup console handler with Unicode support
        console_handler = UnicodeStreamHandler()
        console_handler.setLevel(logging.INFO)
        
        # Setup file handler
        log_file = self.output_dir / f"frs_enhanced_oxylabs_extraction_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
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
        """Setup HTTP session with enhanced headers"""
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
        
        self.session.headers.update(self.headers)
        self.session.timeout = 30
        
        self.logger.info("Enhanced HTTP session configured")

    def setup_browser(self):
        """Setup Chrome browser for enhanced extraction"""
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
            
            # Additional options to bypass consent issues
            chrome_options.add_argument('--disable-features=VizDisplayCompositor')
            chrome_options.add_argument('--disable-extensions')
            chrome_options.add_argument('--disable-plugins')
            
            service = Service(ChromeDriverManager().install())
            self.driver = webdriver.Chrome(service=service, options=chrome_options)
            self.driver.execute_script("Object.defineProperty(navigator, 'webdriver', {get: () => undefined})")
            self.driver.set_page_load_timeout(30)
            self.driver.implicitly_wait(10)
            
            self.logger.info("Enhanced Chrome WebDriver initialized")
            
        except Exception as e:
            self.logger.warning(f"Browser setup failed (HTTP-only mode): {e}")
            self.driver = None

    def is_consent_page_content(self, content: str) -> bool:
        """
        Detect if the extracted content is from a Google consent page
        """
        if not content or len(content.strip()) < 50:
            return False
        
        content_lower = content.lower()
        
        # Check for multiple consent indicators
        consent_matches = 0
        for indicator in self.consent_indicators:
            if indicator.lower() in content_lower:
                consent_matches += 1
        
        # If we find 3 or more consent indicators, it's likely a consent page
        if consent_matches >= 3:
            self.logger.warning(f"🚨 CONSENT PAGE DETECTED: Found {consent_matches} consent indicators")
            return True
        
        # Additional checks for specific patterns
        if ("EN English United States" in content and 
            "Accept all" in content and 
            "Reject all" in content):
            self.logger.warning("🚨 CONSENT PAGE DETECTED: Found classic consent pattern")
            return True
        
        # Check for excessive language list (common in consent pages)
        if content.count("English") > 5 and content.count("Español") > 3:
            self.logger.warning("🚨 CONSENT PAGE DETECTED: Found excessive language list")
            return True
            
        return False

    def resolve_google_news_url(self, google_news_url: str, attempt: int = 1) -> str:
        """
        Enhanced Google News URL resolution with retry logic
        """
        try:
            if not 'news.google.com' in google_news_url:
                return google_news_url
            
            self.logger.debug(f"Resolving Google News URL (attempt {attempt}): {google_news_url}")
            
            # Try HTTP resolution with enhanced headers
            try:
                # Add random delay to avoid rate limiting
                time.sleep(0.5 + (attempt * 0.3))
                
                response = self.session.get(google_news_url, allow_redirects=True, timeout=30)
                if response.status_code == 200:
                    final_url = response.url
                    if final_url != google_news_url and 'news.google.com' not in final_url:
                        self.logger.debug(f"HTTP resolved to: {final_url}")
                        return final_url
            except Exception as e:
                self.logger.debug(f"HTTP resolution failed (attempt {attempt}): {e}")
            
            # Fallback to browser with enhanced consent handling
            if self.driver and attempt <= 2:
                try:
                    self.driver.get(google_news_url)
                    time.sleep(2 + attempt)  # Increasing wait time with attempts
                    
                    # Enhanced consent handling
                    self.handle_consent_page_enhanced()
                    
                    final_url = self.driver.current_url
                    if final_url != google_news_url and 'news.google.com' not in final_url:
                        self.logger.debug(f"Browser resolved to: {final_url}")
                        return final_url
                except Exception as e:
                    self.logger.debug(f"Browser resolution failed (attempt {attempt}): {e}")
            
            return google_news_url
            
        except Exception as e:
            self.logger.error(f"URL resolution error (attempt {attempt}): {e}")
            return google_news_url

    def handle_consent_page_enhanced(self):
        """Enhanced Google consent page handling with multiple strategies"""
        if not self.driver:
            return
        
        try:
            current_url = self.driver.current_url.lower()
            page_source = self.driver.page_source.lower()
            
            # Check for consent indicators
            consent_indicators = ['consent.google.com', 'consent', 'cookie', 'accept', 'privacy']
            if any(indicator in current_url or indicator in page_source for indicator in consent_indicators):
                
                self.logger.info("🔍 Detected consent page, attempting enhanced acceptance")
                
                # Strategy 1: Direct button clicks
                consent_selectors = [
                    "button[aria-label*='Accept all']",
                    "button[aria-label*='Accept']",
                    ".accept-all",
                    "[data-testid='accept-all']",
                    "button:contains('Accept all')",
                    "button:contains('I agree')",
                    "[role='button']:contains('Accept')",
                    "#L2AGLb",  # Known Google consent button ID
                    ".RveJvd",  # Known Google consent button class
                ]
                
                for selector in consent_selectors:
                    try:
                        if 'contains' in selector:
                            # JavaScript approach for text-based selectors
                            text = selector.split("'")[1]
                            script = f"""
                            var buttons = Array.from(document.querySelectorAll('button, [role="button"], div[onclick], span[onclick]'));
                            for (var i = 0; i < buttons.length; i++) {{
                                var text_content = buttons[i].textContent.toLowerCase();
                                if (text_content.includes('{text.lower()}') || 
                                    text_content.includes('accept all') || 
                                    text_content.includes('i agree') ||
                                    text_content.includes('continue')) {{
                                    buttons[i].click();
                                    return true;
                                }}
                            }}
                            return false;
                            """
                            result = self.driver.execute_script(script)
                            if result:
                                self.logger.info(f"✅ Consent accepted via JavaScript: {text}")
                                time.sleep(3)
                                return
                        else:
                            element = WebDriverWait(self.driver, 3).until(
                                EC.element_to_be_clickable((By.CSS_SELECTOR, selector))
                            )
                            element.click()
                            self.logger.info(f"✅ Consent accepted via selector: {selector}")
                            time.sleep(3)
                            return
                    except:
                        continue
                
                # Strategy 2: Find and click any prominent button
                try:
                    script = """
                    var buttons = Array.from(document.querySelectorAll('button, [role="button"]'));
                    var bestButton = null;
                    var bestScore = 0;
                    
                    for (var i = 0; i < buttons.length; i++) {
                        var text = buttons[i].textContent.toLowerCase();
                        var score = 0;
                        
                        if (text.includes('accept')) score += 3;
                        if (text.includes('agree')) score += 3;
                        if (text.includes('continue')) score += 2;
                        if (text.includes('ok')) score += 1;
                        
                        if (score > bestScore) {
                            bestScore = score;
                            bestButton = buttons[i];
                        }
                    }
                    
                    if (bestButton && bestScore > 0) {
                        bestButton.click();
                        return true;
                    }
                    return false;
                    """
                    result = self.driver.execute_script(script)
                    if result:
                        self.logger.info("✅ Consent accepted via smart button detection")
                        time.sleep(3)
                        return
                except:
                    pass
                        
        except Exception as e:
            self.logger.debug(f"Enhanced consent handling error: {e}")

    def extract_content_with_retry(self, url: str, max_attempts: int = 3) -> Dict[str, Any]:
        """
        Extract content with automatic retry when consent page is detected
        """
        for attempt in range(1, max_attempts + 1):
            self.logger.info(f"🔄 Content extraction attempt {attempt}/{max_attempts}: {url}")
            
            try:
                # Resolve URL for this attempt
                resolved_url = self.resolve_google_news_url(url, attempt)
                
                # Try HTTP extraction first
                result = self.extract_via_http(resolved_url, attempt)
                
                # Check if we got consent page content
                if result['success'] and self.is_consent_page_content(result['content']):
                    self.consent_page_detections += 1
                    self.logger.warning(f"🚨 ATTEMPT {attempt}: Consent page detected, retrying...")
                    
                    if attempt < max_attempts:
                        # Try browser fallback for next attempt
                        time.sleep(2 * attempt)  # Increasing delay
                        continue
                    else:
                        # Mark as consent page failure
                        result.update({
                            'consent_page_detected': True,
                            'extraction_method': 'failed_consent_page',
                            'success': False,
                            'error': 'Google consent page content detected after all attempts'
                        })
                        return result
                
                # If we got good content, return it
                if result['success'] and len(result['content'].strip()) > 100:
                    self.logger.info(f"✅ ATTEMPT {attempt}: Successfully extracted {result['word_count']} words")
                    if attempt > 1:
                        self.successful_retries += 1
                    return result
                
                # If HTTP failed, try browser
                if not result['success'] and self.driver:
                    result = self.extract_via_browser(resolved_url, attempt)
                    
                    if result['success'] and self.is_consent_page_content(result['content']):
                        self.consent_page_detections += 1
                        self.logger.warning(f"🚨 ATTEMPT {attempt}: Browser also got consent page, retrying...")
                        if attempt < max_attempts:
                            time.sleep(3 * attempt)
                            continue
                    
                    if result['success'] and len(result['content'].strip()) > 100:
                        self.logger.info(f"✅ ATTEMPT {attempt}: Browser extracted {result['word_count']} words")
                        if attempt > 1:
                            self.successful_retries += 1
                        return result
                
                # If this attempt failed, wait before next attempt
                if attempt < max_attempts:
                    wait_time = 3 * attempt
                    self.logger.info(f"⏳ Waiting {wait_time}s before attempt {attempt + 1}")
                    time.sleep(wait_time)
                    
            except Exception as e:
                self.logger.error(f"❌ ATTEMPT {attempt}: Extraction error: {e}")
                if attempt < max_attempts:
                    time.sleep(2 * attempt)
                    continue
        
        # All attempts failed
        return {
            'content': '',
            'word_count': 0,
            'character_count': 0,
            'extraction_method': 'failed_all_attempts',
            'success': False,
            'error': f'All {max_attempts} extraction attempts failed',
            'attempts_made': max_attempts
        }

    def extract_via_http(self, url: str, attempt: int) -> Dict[str, Any]:
        """Extract content via HTTP requests"""
        try:
            response = self.session.get(url, timeout=30)
            
            if response.status_code == 200:
                content = self.parse_content_from_html(response.text)
                
                if content and len(content.strip()) > 50:
                    word_count = len(content.split())
                    char_count = len(content)
                    
                    return {
                        'content': content,
                        'word_count': word_count,
                        'character_count': char_count,
                        'extraction_method': f'http_attempt_{attempt}',
                        'success': True,
                        'final_url': url,
                        'status_code': response.status_code
                    }
            
        except Exception as e:
            self.logger.debug(f"HTTP extraction failed (attempt {attempt}): {e}")
        
        return {
            'content': '',
            'word_count': 0,
            'character_count': 0,
            'extraction_method': f'failed_http_attempt_{attempt}',
            'success': False,
            'error': 'HTTP extraction failed'
        }

    def extract_via_browser(self, url: str, attempt: int) -> Dict[str, Any]:
        """Extract content via browser"""
        if not self.driver:
            return {
                'content': '',
                'word_count': 0,
                'character_count': 0,
                'extraction_method': f'failed_no_browser_attempt_{attempt}',
                'success': False,
                'error': 'Browser not available'
            }
        
        try:
            self.driver.get(url)
            self.handle_consent_page_enhanced()
            time.sleep(3)
            
            content = self.parse_content_from_html(self.driver.page_source)
            
            if content and len(content.strip()) > 50:
                word_count = len(content.split())
                char_count = len(content)
                
                return {
                    'content': content,
                    'word_count': word_count,
                    'character_count': char_count,
                    'extraction_method': f'browser_attempt_{attempt}',
                    'success': True,
                    'final_url': self.driver.current_url
                }
            
        except Exception as e:
            self.logger.debug(f"Browser extraction failed (attempt {attempt}): {e}")
        
        return {
            'content': '',
            'word_count': 0,
            'character_count': 0,
            'extraction_method': f'failed_browser_attempt_{attempt}',
            'success': False,
            'error': 'Browser extraction failed'
        }

    def parse_content_from_html(self, html: str) -> str:
        """Enhanced HTML content parsing"""
        try:
            soup = BeautifulSoup(html, 'html.parser')
            
            # Remove unwanted elements
            for element in soup(['script', 'style', 'nav', 'header', 'footer', 'aside', 'noscript']):
                element.decompose()
            
            # Strategy 1: Try specific content selectors
            for selector in self.content_selectors:
                elements = soup.select(selector)
                if elements:
                    content = ' '.join([elem.get_text(strip=True, separator=' ') for elem in elements])
                    if len(content) > 200 and not self.is_consent_page_content(content):
                        return content
            
            # Strategy 2: Look for content-rich paragraphs
            paragraphs = soup.find_all(['p', 'div'], 
                class_=lambda x: x and any(word in str(x).lower() 
                                         for word in ['content', 'article', 'story', 'text', 'body']))
            if paragraphs:
                content = ' '.join([p.get_text(strip=True, separator=' ') for p in paragraphs])
                if len(content) > 200 and not self.is_consent_page_content(content):
                    return content
            
            # Strategy 3: All paragraphs (filtered)
            all_paragraphs = soup.find_all('p')
            if all_paragraphs:
                content = ' '.join([p.get_text(strip=True, separator=' ') for p in all_paragraphs])
                if len(content) > 100 and not self.is_consent_page_content(content):
                    return content
            
            # Strategy 4: Main content areas
            main_content = (soup.find('main') or 
                          soup.find('article') or 
                          soup.find(id='content') or
                          soup.find(class_='content'))
            if main_content:
                content = main_content.get_text(strip=True, separator=' ')
                if len(content) > 100 and not self.is_consent_page_content(content):
                    return content
            
            return ""
            
        except Exception as e:
            self.logger.error(f"HTML parsing error: {e}")
            return ""

    def process_entry(self, entry: Dict[str, Any]) -> tuple[Dict[str, Any], bool]:
        """Process a single FRS entry with enhanced extraction"""
        processed_entry = entry.copy()
        total_extractions = 0
        successful_extractions = 0
        consent_page_failures = 0
        
        if 'evidence' in entry and isinstance(entry['evidence'], list):
            for i, evidence in enumerate(entry['evidence']):
                if 'url' in evidence:
                    self.logger.info(f"📄 Processing evidence {i+1}/{len(entry['evidence'])}: {evidence['url']}")
                    
                    # Extract content with retry logic
                    result = self.extract_content_with_retry(evidence['url'])
                    total_extractions += 1
                    
                    # Update evidence with extracted content
                    evidence['full_content'] = result['content']
                    evidence['word_count'] = result['word_count']
                    evidence['character_count'] = result['character_count']
                    evidence['extraction_method'] = result['extraction_method']
                    evidence['extraction_success'] = result['success']
                    
                    if result['success']:
                        successful_extractions += 1
                    
                    # Mark consent page failures
                    if result.get('consent_page_detected'):
                        evidence['consent_page_detected'] = True
                        consent_page_failures += 1
                    
                    # Add additional metadata
                    if 'final_url' in result:
                        evidence['final_url'] = result['final_url']
                    if 'error' in result:
                        evidence['extraction_error'] = result['error']
                    if 'status_code' in result:
                        evidence['status_code'] = result['status_code']
                    if 'attempts_made' in result:
                        evidence['attempts_made'] = result['attempts_made']
                    
                    # Small delay between requests
                    time.sleep(1)
        
        # Enhanced success criteria
        success_threshold = max(1, total_extractions // 2) if total_extractions > 0 else 0
        entry_success = successful_extractions >= success_threshold and successful_extractions > 0
        
        # Log detailed results
        if consent_page_failures > 0:
            self.logger.warning(f"📊 Entry {entry.get('id', 'unknown')}: {successful_extractions}/{total_extractions} successful, {consent_page_failures} consent page failures")
        else:
            self.logger.info(f"📊 Entry {entry.get('id', 'unknown')}: {successful_extractions}/{total_extractions} extractions successful")
        
        return processed_entry, entry_success

    def save_batch(self, batch_entries: List[Dict[str, Any]], batch_num: int) -> str:
        """Save batch entries to file"""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        batch_filename = f"frs_ENHANCED_OXYLABS_batch_{batch_num}_{timestamp}.json"
        batch_filepath = self.output_dir / batch_filename
        
        try:
            with open(batch_filepath, 'w', encoding='utf-8') as f:
                json.dump(batch_entries, f, indent=2, ensure_ascii=False)
            
            self.logger.info(f"💾 Batch {batch_num} saved with {len(batch_entries)} entries: {batch_filename}")
            return str(batch_filepath)
            
        except Exception as e:
            self.logger.error(f"Failed to save batch {batch_num}: {e}")
            return ""

    def save_progress(self, remaining_entries: List[Dict[str, Any]]):
        """Save progress with enhanced statistics"""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        progress_filename = f"frs_enhanced_oxylabs_progress_{timestamp}.json"
        progress_filepath = self.output_dir / progress_filename
        
        progress_data = {
            'timestamp': timestamp,
            'total_processed': self.total_processed,
            'current_batch': self.current_batch,
            'remaining_entries': remaining_entries,
            'stats': {
                'entries_processed': self.total_processed,
                'batches_completed': self.current_batch - 1,
                'entries_remaining': len(remaining_entries),
                'consent_page_detections': self.consent_page_detections,
                'successful_retries': self.successful_retries
            }
        }
        
        try:
            with open(progress_filepath, 'w', encoding='utf-8') as f:
                json.dump(progress_data, f, indent=2, ensure_ascii=False)
            
            self.logger.info(f"📈 Progress saved: {progress_filename}")
            return str(progress_filepath)
            
        except Exception as e:
            self.logger.error(f"Failed to save progress: {e}")
            return ""

    def run_enhanced_batch_processing(self):
        """Run the enhanced batch processing workflow"""
        try:
            # Load data
            self.logger.info(f"📂 Loading data from: {self.input_file}")
            with open(self.input_file, 'r', encoding='utf-8') as f:
                all_entries = json.load(f)
            
            self.logger.info(f"📊 Loaded {len(all_entries)} entries from FRS dataset")
            
            remaining_entries = all_entries.copy()
            
            while remaining_entries:
                self.logger.info(f"\n{'='*60}")
                self.logger.info(f"🔄 BATCH {self.current_batch} (Enhanced Oxylabs Method)")
                self.logger.info(f"📝 Processing up to {self.entries_per_batch} entries from {len(remaining_entries)} remaining")
                self.logger.info(f"📊 Stats: {self.consent_page_detections} consent detections, {self.successful_retries} retries successful")
                self.logger.info(f"{'='*60}")
                
                current_batch_entries = []
                entries_to_process = remaining_entries[:self.entries_per_batch]
                new_remaining = remaining_entries[self.entries_per_batch:]
                
                # Process each entry in the current batch
                for idx, entry in enumerate(entries_to_process):
                    try:
                        self.logger.info(f"\n🎯 Batch {self.current_batch}, Entry {idx+1}/{len(entries_to_process)}: {entry.get('id', 'unknown')}")
                        
                        processed_entry, success = self.process_entry(entry)
                        
                        if success:
                            current_batch_entries.append(processed_entry)
                            self.total_processed += 1
                            self.logger.info(f"✅ Entry added to batch {self.current_batch}")
                        else:
                            new_remaining.append(entry)
                            self.logger.warning(f"❌ Entry failed, will retry in next batch")
                        
                    except KeyboardInterrupt:
                        self.logger.info("⏹️ Processing interrupted by user")
                        self.save_progress(remaining_entries[idx:] + new_remaining)
                        return
                    except Exception as e:
                        self.logger.error(f"💥 Error processing entry {idx+1}: {e}")
                        new_remaining.append(entry)
                
                # Save batch if we have successful entries
                if current_batch_entries:
                    batch_file = self.save_batch(current_batch_entries, self.current_batch)
                    if batch_file:
                        self.logger.info(f"✅ Completed batch {self.current_batch} with {len(current_batch_entries)} entries")
                else:
                    self.logger.warning(f"⚠️ No successful extractions in batch {self.current_batch}")
                
                # Update remaining entries
                remaining_entries = new_remaining
                self.current_batch += 1
                
                # Progress update
                self.logger.info(f"📈 Progress: {self.total_processed} processed, {len(remaining_entries)} remaining")
                
                # Save progress periodically
                if self.current_batch % 5 == 0:
                    self.save_progress(remaining_entries)
            
            self.logger.info(f"\n{'='*60}")
            self.logger.info(f"🎉 ENHANCED OXYLABS PROCESSING COMPLETED!")
            self.logger.info(f"📊 Total entries processed: {self.total_processed}")
            self.logger.info(f"📁 Total batches created: {self.current_batch - 1}")
            self.logger.info(f"🚨 Consent page detections: {self.consent_page_detections}")
            self.logger.info(f"🔄 Successful retries: {self.successful_retries}")
            self.logger.info(f"{'='*60}")
            
        except Exception as e:
            self.logger.error(f"💥 Fatal error in enhanced processing: {e}")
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
                self.logger.info("🔒 Browser closed successfully")
            except Exception as e:
                self.logger.error(f"Error closing browser: {e}")

def main():
    """Main execution function"""
    
    # Configuration
    input_file = "foreal/frs/data/processed/frs_resolved_readable.json"
    output_dir = "foreal/frs/data/processed"
    entries_per_batch = 7
    
    # Create enhanced extractor
    extractor = FRSEnhancedOxylabsExtractor(input_file, output_dir, entries_per_batch)
    
    try:
        # Run enhanced batch processing
        extractor.run_enhanced_batch_processing()
        
    except KeyboardInterrupt:
        extractor.logger.info("⏹️ Processing interrupted by user")
    except Exception as e:
        extractor.logger.error(f"💥 Processing failed: {e}")
    finally:
        extractor.close()

if __name__ == "__main__":
    main()