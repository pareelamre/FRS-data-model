#!/usr/bin/env python3
"""
Enhanced FRS Recovery Extractor - Restart from checkpoint
Picks up exactly where the enhanced extractor left off
"""

import json
import time
import logging
import random
from datetime import datetime
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import TimeoutException, WebDriverException
from webdriver_manager.chrome import ChromeDriverManager
import requests
from urllib.parse import urlparse, unquote

# Configure logging with UTF-8 encoding
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('frs_enhanced_recovery_extractor.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class EnhancedFRSRecoveryExtractor:
    def __init__(self):
        self.driver = None
        self.session = requests.Session()
        self.processed_count = 0
        self.batch_size = 7
        self.progress_file = None
        
        # Enhanced consent page detection indicators
        self.consent_indicators = [
            'Accept all cookies',
            'Accept all',
            'I agree',
            'Reject all',
            'Cookie preferences',
            'Privacy settings',
            'Manage cookies',
            'GDPR',
            'data protection',
            'cookie policy',
            'EN English United States',
            'privacy notice',
            'Terms of Service',
            'Continue to Google',
            'Sign in to continue'
        ]
    
    def setup_browser(self):
        """Enhanced browser setup with better configuration"""
        try:
            chrome_options = Options()
            
            # Enhanced Chrome options for better stability
            chrome_options.add_argument('--headless')
            chrome_options.add_argument('--no-sandbox')
            chrome_options.add_argument('--disable-dev-shm-usage')
            chrome_options.add_argument('--disable-gpu')
            chrome_options.add_argument('--window-size=1920,1080')
            chrome_options.add_argument('--disable-blink-features=AutomationControlled')
            chrome_options.add_experimental_option("excludeSwitches", ["enable-automation"])
            chrome_options.add_experimental_option('useAutomationExtension', False)
            
            # Better user agent to avoid detection
            chrome_options.add_argument('--user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36')
            
            # Additional options for stability
            chrome_options.add_argument('--disable-extensions')
            chrome_options.add_argument('--disable-plugins')
            chrome_options.add_argument('--disable-images')
            chrome_options.add_argument('--disable-javascript')  # Disable JS to avoid complex consent mechanisms
            chrome_options.add_argument('--no-first-run')
            chrome_options.add_argument('--disable-default-apps')
            
            service = Service(ChromeDriverManager().install())
            self.driver = webdriver.Chrome(service=service, options=chrome_options)
            
            # Set timeouts
            self.driver.set_page_load_timeout(15)
            self.driver.implicitly_wait(5)
            
            logger.info("✅ Enhanced browser setup completed successfully")
            return True
            
        except Exception as e:
            logger.error(f"❌ Failed to setup browser: {e}")
            return False
    
    def detect_consent_page(self, page_source):
        """Enhanced consent page detection with multiple indicators"""
        if not page_source:
            return False
            
        page_text = page_source.lower()
        detected_indicators = []
        
        for indicator in self.consent_indicators:
            if indicator.lower() in page_text:
                detected_indicators.append(indicator)
        
        is_consent = len(detected_indicators) >= 3  # Require at least 3 indicators
        
        if is_consent:
            logger.warning(f"🚨 CONSENT PAGE DETECTED: Found {len(detected_indicators)} consent indicators: {detected_indicators[:5]}")
        
        return is_consent
    
    def extract_content_selenium(self, url, attempt=1, max_attempts=3):
        """Enhanced Selenium extraction with consent detection and retry logic"""
        logger.info(f"🌐 Extracting content from: {url} (Attempt {attempt}/{max_attempts})")
        
        if not self.driver:
            if not self.setup_browser():
                return None, "Browser setup failed"
        
        try:
            # Navigate to URL with timeout
            self.driver.get(url)
            
            # Wait for page to load
            time.sleep(random.uniform(2, 4))
            
            # Get page source
            page_source = self.driver.page_source
            
            # Check for consent page
            if self.detect_consent_page(page_source):
                if attempt < max_attempts:
                    logger.warning(f"⚠️ Consent page detected, retrying attempt {attempt + 1}")
                    time.sleep(random.uniform(3, 6))  # Longer delay between retries
                    return self.extract_content_selenium(url, attempt + 1, max_attempts)
                else:
                    logger.error(f"❌ All {max_attempts} attempts failed due to consent pages")
                    return None, f"All {max_attempts} extraction attempts failed"
            
            # Try to find main content areas
            content_selectors = [
                'article',
                'main',
                '.content',
                '.article-body',
                '.story-body',
                '.post-content',
                '[role="main"]',
                '.main-content'
            ]
            
            content_text = ""
            for selector in content_selectors:
                try:
                    elements = self.driver.find_elements(By.CSS_SELECTOR, selector)
                    if elements:
                        content_text = elements[0].text.strip()
                        if len(content_text) > 100:  # Reasonable content length
                            break
                except:
                    continue
            
            # Fallback to body text if no specific content found
            if not content_text or len(content_text) < 100:
                try:
                    body_element = self.driver.find_element(By.TAG_NAME, 'body')
                    content_text = body_element.text.strip()
                except:
                    content_text = ""
            
            # Final check for consent page content
            if self.detect_consent_page(content_text):
                if attempt < max_attempts:
                    logger.warning(f"⚠️ Consent content in extracted text, retrying attempt {attempt + 1}")
                    time.sleep(random.uniform(3, 6))
                    return self.extract_content_selenium(url, attempt + 1, max_attempts)
                else:
                    logger.error(f"❌ All {max_attempts} attempts failed due to consent content")
                    return None, f"All {max_attempts} extraction attempts failed"
            
            if content_text and len(content_text) > 50:
                logger.info(f"✅ Successfully extracted content ({len(content_text)} chars)")
                return content_text, "success"
            else:
                logger.warning(f"⚠️ Extracted content too short ({len(content_text)} chars)")
                return None, "Content too short"
                
        except TimeoutException:
            logger.warning(f"⏱️ Timeout loading page: {url}")
            if attempt < max_attempts:
                return self.extract_content_selenium(url, attempt + 1, max_attempts)
            return None, "Timeout"
            
        except WebDriverException as e:
            logger.error(f"❌ WebDriver error: {e}")
            if "chrome not reachable" in str(e).lower():
                self.cleanup_browser()
                if attempt < max_attempts:
                    return self.extract_content_selenium(url, attempt + 1, max_attempts)
            return None, f"WebDriver error: {e}"
            
        except Exception as e:
            logger.error(f"❌ Unexpected error extracting from {url}: {e}")
            if attempt < max_attempts:
                return self.extract_content_selenium(url, attempt + 1, max_attempts)
            return None, f"Unexpected error: {e}"
    
    def cleanup_browser(self):
        """Clean browser shutdown"""
        if self.driver:
            try:
                self.driver.quit()
                logger.info("🔧 Browser closed successfully")
            except:
                pass
            finally:
                self.driver = None
    
    def load_progress(self, progress_file):
        """Load progress from checkpoint file"""
        try:
            with open(progress_file, 'r', encoding='utf-8') as f:
                progress_data = json.load(f)
            
            remaining_entries = progress_data.get('remaining_entries', [])
            self.processed_count = progress_data.get('total_processed', 0)
            current_batch = progress_data.get('current_batch', 1)
            
            logger.info(f"📂 Loaded progress: {len(remaining_entries)} entries remaining, {self.processed_count} already processed")
            logger.info(f"🔄 Resuming from batch {current_batch}")
            
            return remaining_entries, current_batch
            
        except Exception as e:
            logger.error(f"❌ Failed to load progress file: {e}")
            return [], 1
    
    def save_progress(self, remaining_entries, current_batch):
        """Save current progress"""
        if not self.progress_file:
            return
            
        try:
            progress_data = {
                "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
                "total_processed": self.processed_count,
                "current_batch": current_batch,
                "remaining_entries": remaining_entries
            }
            
            with open(self.progress_file, 'w', encoding='utf-8') as f:
                json.dump(progress_data, f, indent=2, ensure_ascii=False)
            
            logger.info(f"💾 Progress saved: {len(remaining_entries)} entries remaining")
            
        except Exception as e:
            logger.error(f"❌ Failed to save progress: {e}")
    
    def save_batch(self, batch_data, batch_number):
        """Save batch data to file"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"frs_ENHANCED_RECOVERY_batch_{batch_number}_{timestamp}.json"
        filepath = f"foreal/frs/data/processed/{filename}"
        
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(batch_data, f, indent=2, ensure_ascii=False)
            
            logger.info(f"💾 Batch {batch_number} saved to {filename}")
            return True
            
        except Exception as e:
            logger.error(f"❌ Failed to save batch {batch_number}: {e}")
            return False
    
    def process_evidence_urls(self, entry):
        """Process all evidence URLs for an entry"""
        if 'evidence' not in entry or not entry['evidence']:
            logger.warning(f"⚠️ No evidence URLs found for entry {entry.get('id', 'unknown')}")
            return entry
        
        logger.info(f"🔍 Processing {len(entry['evidence'])} evidence URLs for entry {entry.get('id', 'unknown')}")
        
        for i, evidence in enumerate(entry['evidence']):
            url = evidence.get('url', '')
            if not url:
                continue
            
            logger.info(f"📄 Processing evidence {i+1}/{len(entry['evidence'])}: {url}")
            
            # Extract content
            content, method = self.extract_content_selenium(url)
            
            # Update evidence with extraction results
            if content:
                evidence['full_content'] = content
                evidence['word_count'] = len(content.split())
                evidence['character_count'] = len(content)
                evidence['extraction_method'] = method
                evidence['extraction_success'] = True
                evidence['extraction_error'] = None
                evidence['attempts_made'] = 1  # Will be updated by retry logic
                logger.info(f"✅ Successfully extracted {len(content)} characters")
            else:
                evidence['full_content'] = ""
                evidence['word_count'] = 0
                evidence['character_count'] = 0
                evidence['extraction_method'] = method or "failed_all_attempts"
                evidence['extraction_success'] = False
                evidence['extraction_error'] = method or "Unknown error"
                evidence['attempts_made'] = 3  # Failed all attempts
                logger.warning(f"❌ Failed to extract content: {method}")
            
            # Small delay between URL extractions
            time.sleep(random.uniform(1, 2))
        
        return entry
    
    def run_recovery(self, progress_file):
        """Main recovery processing function"""
        self.progress_file = progress_file
        
        logger.info("🚀 Starting Enhanced FRS Recovery Extractor")
        logger.info(f"📂 Loading progress from: {progress_file}")
        
        # Load progress
        remaining_entries, current_batch = self.load_progress(progress_file)
        
        if not remaining_entries:
            logger.info("✅ No remaining entries to process. Recovery complete!")
            return
        
        logger.info(f"🎯 Processing {len(remaining_entries)} remaining entries")
        
        # Setup browser
        if not self.setup_browser():
            logger.error("❌ Failed to setup browser, aborting")
            return
        
        try:
            batch_data = []
            batch_count = 0
            
            while remaining_entries:
                # Take next batch
                current_batch_entries = remaining_entries[:self.batch_size]
                remaining_entries = remaining_entries[self.batch_size:]
                
                logger.info(f"🔄 Processing Batch {current_batch}, {len(current_batch_entries)} entries")
                
                for i, entry in enumerate(current_batch_entries):
                    logger.info(f"📋 Processing Entry {i+1}/{len(current_batch_entries)}: {entry.get('id', 'unknown')}")
                    
                    # Process this entry
                    processed_entry = self.process_evidence_urls(entry)
                    batch_data.append(processed_entry)
                    
                    self.processed_count += 1
                    batch_count += 1
                    
                    # Save progress after each entry
                    self.save_progress(remaining_entries, current_batch)
                    
                    logger.info(f"✅ Entry {i+1} completed. Total processed: {self.processed_count}")
                
                # Save batch if we have any data
                if batch_data:
                    if self.save_batch(batch_data, current_batch):
                        logger.info(f"✅ Batch {current_batch} completed and saved")
                    else:
                        logger.error(f"❌ Failed to save batch {current_batch}")
                    
                    batch_data = []  # Reset for next batch
                
                current_batch += 1
                
                # Break if no more entries
                if not remaining_entries:
                    break
                
                # Delay between batches
                logger.info(f"⏳ Batch {current_batch-1} completed. Pausing before next batch...")
                time.sleep(random.uniform(5, 10))
            
            logger.info("🎉 Enhanced recovery extraction completed successfully!")
            logger.info(f"📊 Total entries processed: {self.processed_count}")
            
        except KeyboardInterrupt:
            logger.info("⏹️ Recovery extraction interrupted by user")
            self.save_progress(remaining_entries, current_batch)
            
        except Exception as e:
            logger.error(f"❌ Unexpected error during recovery processing: {e}")
            self.save_progress(remaining_entries, current_batch)
            
        finally:
            self.cleanup_browser()
            logger.info("🔧 Cleanup completed")

def main():
    """Main function"""
    progress_file = "foreal/frs/data/processed/frs_enhanced_oxylabs_progress_20250923_124029.json"
    
    extractor = EnhancedFRSRecoveryExtractor()
    extractor.run_recovery(progress_file)

if __name__ == "__main__":
    main()