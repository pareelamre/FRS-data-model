#!/usr/bin/env python3
"""
FRS Consent Bypass Extractor - Automatically handles consent pages
Detects consent pages and clicks 'Reject all' before extracting content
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
from selenium.common.exceptions import TimeoutException, WebDriverException, NoSuchElementException
from webdriver_manager.chrome import ChromeDriverManager
import requests
from urllib.parse import urlparse, unquote

# Configure logging with UTF-8 encoding
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('frs_consent_bypass_extractor.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class ConsentBypassExtractor:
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
            'Sign in to continue',
            'Cookie consent',
            'Privacy policy',
            'Cookies and privacy',
            'Cookie banner',
            'Data processing',
            'Legitimate interest',
            'Privacy preferences',
            'Cookie settings',
            'Accept cookies',
            'Decline cookies',
            'Cookie notice',
            'Privacy compliance',
            'CCPA',
            'California Consumer Privacy Act'
        ]
        
        # Enhanced button selectors for consent rejection
        self.reject_button_selectors = [
            # Generic reject buttons
            "button[contains(text(), 'Reject all')]",
            "button[contains(text(), 'Reject All')]",
            "button[contains(text(), 'REJECT ALL')]",
            "a[contains(text(), 'Reject all')]",
            "[data-testid*='reject']",
            "[data-cy*='reject']",
            "[id*='reject']",
            "[class*='reject']",
            # Google-specific
            "button[aria-label*='Reject']",
            "div[role='button'][aria-label*='Reject']",
            "button[data-ved][jsname]:contains('Reject')",
            # Common patterns
            "button:contains('No')",
            "button:contains('Decline')",
            "button:contains('Disagree')",
            ".consent-reject",
            ".cookie-reject",
            "#reject-cookies",
            "#decline-cookies",
            # Additional GDPR/Privacy specific
            "button:contains('Reject')",
            "a:contains('Reject')",
            "[role='button']:contains('Reject')",
            "button:contains('Decline all')",
            "button:contains('Necessary only')",
            "button:contains('Essential only')",
            "[class*='decline']",
            "[id*='decline']",
            # GDPR banner specific
            ".gdpr-reject",
            ".privacy-reject",
            "#privacy-decline",
            "[data-action*='reject']",
            "[data-choice='reject']"
        ]
    
    def setup_browser(self):
        """Enhanced browser setup with consent handling capabilities"""
        try:
            chrome_options = Options()
            
            # Enhanced Chrome options
            chrome_options.add_argument('--headless')
            chrome_options.add_argument('--no-sandbox')
            chrome_options.add_argument('--disable-dev-shm-usage')
            chrome_options.add_argument('--disable-gpu')
            chrome_options.add_argument('--window-size=1920,1080')
            chrome_options.add_argument('--disable-blink-features=AutomationControlled')
            chrome_options.add_experimental_option("excludeSwitches", ["enable-automation"])
            chrome_options.add_experimental_option('useAutomationExtension', False)
            
            # Better user agent
            chrome_options.add_argument('--user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36')
            
            # Enable JavaScript for consent interaction
            chrome_options.add_argument('--disable-extensions')
            chrome_options.add_argument('--disable-plugins')
            chrome_options.add_argument('--disable-images')
            chrome_options.add_argument('--no-first-run')
            chrome_options.add_argument('--disable-default-apps')
            
            service = Service(ChromeDriverManager().install())
            self.driver = webdriver.Chrome(service=service, options=chrome_options)
            
            # Set timeouts
            self.driver.set_page_load_timeout(20)
            self.driver.implicitly_wait(3)
            
            logger.info("✅ Consent bypass browser setup completed successfully")
            return True
            
        except Exception as e:
            logger.error(f"❌ Failed to setup browser: {e}")
            return False
    
    def detect_consent_page(self, page_source):
        """Enhanced consent page detection with specific handling for GDPR indicators"""
        if not page_source:
            return False
            
        page_text = page_source.lower()
        detected_indicators = []
        
        # Check for all consent indicators
        for indicator in self.consent_indicators:
            if indicator.lower() in page_text:
                detected_indicators.append(indicator)
        
        # Lower threshold for GDPR-specific pages
        gdpr_indicators = ['gdpr', 'cookie policy', 'privacy notice', 'terms of service']
        gdpr_count = sum(1 for indicator in gdpr_indicators if indicator.lower() in page_text)
        
        # Consider it a consent page if:
        # 1. At least 2 GDPR indicators present, OR
        # 2. At least 3 general consent indicators
        is_consent = gdpr_count >= 2 or len(detected_indicators) >= 3
        
        if is_consent:
            logger.warning(f"🚨 CONSENT PAGE DETECTED: Found {len(detected_indicators)} indicators (GDPR: {gdpr_count}): {detected_indicators[:7]}")
        
        return is_consent
    
    def handle_consent_page(self):
        """Enhanced consent page handling with multiple strategies"""
        logger.info("🎯 Attempting to handle consent page...")
        
        try:
            # Wait for page to fully load
            time.sleep(3)
            
            # Strategy 1: Try direct CSS selectors
            for selector in self.reject_button_selectors:
                try:
                    # Skip jQuery-style selectors for now
                    if ":contains" in selector:
                        continue
                    
                    element = self.driver.find_element(By.CSS_SELECTOR, selector)
                    if element and element.is_displayed() and element.is_enabled():
                        logger.info(f"🎯 Strategy 1 - Clicking reject button: {selector}")
                        self.driver.execute_script("arguments[0].click();", element)
                        time.sleep(3)
                        return True
                        
                except (NoSuchElementException, Exception):
                    continue
            
            # Strategy 2: Search for buttons with reject-related text
            try:
                all_buttons = self.driver.find_elements(By.TAG_NAME, "button")
                reject_keywords = [
                    'reject all', 'reject', 'decline all', 'decline', 
                    'no thanks', 'disagree', 'necessary only', 
                    'essential only', 'no', 'deny'
                ]
                
                for button in all_buttons:
                    if not button.is_displayed() or not button.is_enabled():
                        continue
                        
                    button_text = button.text.lower().strip()
                    if any(keyword in button_text for keyword in reject_keywords):
                        logger.info(f"🎯 Strategy 2 - Found reject button: '{button.text}'")
                        self.driver.execute_script("arguments[0].click();", button)
                        time.sleep(3)
                        return True
                        
            except Exception as e:
                logger.debug(f"Strategy 2 error: {e}")
            
            # Strategy 3: Search for links with reject-related text
            try:
                all_links = self.driver.find_elements(By.TAG_NAME, "a")
                for link in all_links:
                    if not link.is_displayed():
                        continue
                        
                    link_text = link.text.lower().strip()
                    if any(keyword in link_text for keyword in ['reject', 'decline', 'no thanks']):
                        logger.info(f"🎯 Strategy 3 - Found reject link: '{link.text}'")
                        self.driver.execute_script("arguments[0].click();", link)
                        time.sleep(3)
                        return True
                        
            except Exception as e:
                logger.debug(f"Strategy 3 error: {e}")
            
            # Strategy 4: Look for elements with role="button" and reject text
            try:
                role_buttons = self.driver.find_elements(By.CSS_SELECTOR, "[role='button']")
                for btn in role_buttons:
                    if not btn.is_displayed():
                        continue
                        
                    btn_text = btn.text.lower().strip()
                    if any(keyword in btn_text for keyword in ['reject', 'decline']):
                        logger.info(f"🎯 Strategy 4 - Found role button: '{btn.text}'")
                        self.driver.execute_script("arguments[0].click();", btn)
                        time.sleep(3)
                        return True
                        
            except Exception as e:
                logger.debug(f"Strategy 4 error: {e}")
            
            # Strategy 5: Try common consent management platform selectors
            common_selectors = [
                "[data-testid*='decline']",
                "[data-testid*='reject']", 
                ".fc-button-reject",
                ".cmp-button_reject",
                "#onetrust-reject-all-handler",
                ".ot-sdk-row .ot-sdk-button-secondary",
                "[title*='Reject']",
                "[aria-label*='Reject']"
            ]
            
            for selector in common_selectors:
                try:
                    element = self.driver.find_element(By.CSS_SELECTOR, selector)
                    if element and element.is_displayed() and element.is_enabled():
                        logger.info(f"🎯 Strategy 5 - Common selector: {selector}")
                        self.driver.execute_script("arguments[0].click();", element)
                        time.sleep(3)
                        return True
                except:
                    continue
            
            logger.warning("⚠️ All strategies failed - Could not find reject button")
            return False
            
        except Exception as e:
            logger.error(f"❌ Error handling consent page: {e}")
            return False
    
    def extract_content_with_consent_bypass(self, url, attempt=1, max_attempts=3):
        """Extract content with automatic consent page handling"""
        logger.info(f"🌐 Extracting content from: {url} (Attempt {attempt}/{max_attempts})")
        
        if not self.driver:
            if not self.setup_browser():
                return None, "Browser setup failed"
        
        try:
            # Navigate to URL
            self.driver.get(url)
            time.sleep(random.uniform(2, 4))
            
            # Check if we're on a consent page
            page_source = self.driver.page_source
            
            if self.detect_consent_page(page_source):
                logger.info("🚨 Consent page detected, attempting to bypass...")
                
                # Try to handle consent page
                if self.handle_consent_page():
                    logger.info("✅ Successfully handled consent page, waiting for redirect...")
                    time.sleep(3)
                    
                    # Get new page source after consent handling
                    page_source = self.driver.page_source
                    
                    # Check if we're still on consent page
                    if self.detect_consent_page(page_source):
                        logger.warning("⚠️ Still on consent page after handling attempt")
                        if attempt < max_attempts:
                            return self.extract_content_with_consent_bypass(url, attempt + 1, max_attempts)
                        else:
                            return None, "Failed to bypass consent page"
                    else:
                        logger.info("🎉 Successfully bypassed consent page!")
                else:
                    logger.warning("⚠️ Failed to handle consent page")
                    if attempt < max_attempts:
                        return self.extract_content_with_consent_bypass(url, attempt + 1, max_attempts)
                    else:
                        return None, "Could not handle consent page"
            
            # Extract content from the page
            content_selectors = [
                'article',
                'main',
                '.content',
                '.article-body',
                '.story-body',
                '.post-content',
                '[role="main"]',
                '.main-content',
                '.entry-content',
                '.news-content'
            ]
            
            content_text = ""
            for selector in content_selectors:
                try:
                    elements = self.driver.find_elements(By.CSS_SELECTOR, selector)
                    if elements:
                        content_text = elements[0].text.strip()
                        if len(content_text) > 100:
                            break
                except:
                    continue
            
            # Fallback to body text
            if not content_text or len(content_text) < 100:
                try:
                    body_element = self.driver.find_element(By.TAG_NAME, 'body')
                    content_text = body_element.text.strip()
                except:
                    content_text = ""
            
            # Final check - make sure we didn't get consent page content
            if self.detect_consent_page(content_text):
                logger.warning("⚠️ Extracted content still contains consent page text")
                if attempt < max_attempts:
                    return self.extract_content_with_consent_bypass(url, attempt + 1, max_attempts)
                else:
                    return None, "Extracted consent page content"
            
            if content_text and len(content_text) > 50:
                logger.info(f"✅ Successfully extracted content ({len(content_text)} chars)")
                return content_text, "consent_bypass_success"
            else:
                logger.warning(f"⚠️ Extracted content too short ({len(content_text)} chars)")
                return None, "Content too short"
                
        except TimeoutException:
            logger.warning(f"⏱️ Timeout loading page: {url}")
            if attempt < max_attempts:
                return self.extract_content_with_consent_bypass(url, attempt + 1, max_attempts)
            return None, "Timeout"
            
        except WebDriverException as e:
            logger.error(f"❌ WebDriver error: {e}")
            if "chrome not reachable" in str(e).lower():
                self.cleanup_browser()
                if attempt < max_attempts:
                    return self.extract_content_with_consent_bypass(url, attempt + 1, max_attempts)
            return None, f"WebDriver error: {e}"
            
        except Exception as e:
            logger.error(f"❌ Unexpected error: {e}")
            if attempt < max_attempts:
                return self.extract_content_with_consent_bypass(url, attempt + 1, max_attempts)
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
        filename = f"frs_CONSENT_BYPASS_batch_{batch_number}_{timestamp}.json"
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
        """Process all evidence URLs for an entry with consent bypass"""
        if 'evidence' not in entry or not entry['evidence']:
            logger.warning(f"⚠️ No evidence URLs found for entry {entry.get('id', 'unknown')}")
            return entry
        
        logger.info(f"🔍 Processing {len(entry['evidence'])} evidence URLs for entry {entry.get('id', 'unknown')}")
        
        for i, evidence in enumerate(entry['evidence']):
            url = evidence.get('url', '')
            if not url:
                continue
            
            logger.info(f"📄 Processing evidence {i+1}/{len(entry['evidence'])}: {url}")
            
            # Extract content with consent bypass
            content, method = self.extract_content_with_consent_bypass(url)
            
            # Update evidence with extraction results
            if content:
                evidence['full_content'] = content
                evidence['word_count'] = len(content.split())
                evidence['character_count'] = len(content)
                evidence['extraction_method'] = method
                evidence['extraction_success'] = True
                evidence['extraction_error'] = None
                evidence['consent_bypassed'] = "consent_bypass" in method
                logger.info(f"✅ Successfully extracted {len(content)} characters")
            else:
                evidence['full_content'] = ""
                evidence['word_count'] = 0
                evidence['character_count'] = 0
                evidence['extraction_method'] = method or "failed_all_attempts"
                evidence['extraction_success'] = False
                evidence['extraction_error'] = method or "Unknown error"
                evidence['consent_bypassed'] = False
                logger.warning(f"❌ Failed to extract content: {method}")
            
            # Delay between extractions
            time.sleep(random.uniform(1, 3))
        
        return entry
    
    def run_from_batch_2(self):
        """Start processing from batch 2 using the checkpoint"""
        progress_file = "foreal/frs/data/processed/frs_enhanced_oxylabs_progress_20250923_124029.json"
        self.progress_file = progress_file
        
        logger.info("🚀 Starting Consent Bypass Extractor from Batch 2")
        logger.info(f"📂 Loading progress from: {progress_file}")
        
        # Load progress
        remaining_entries, current_batch = self.load_progress(progress_file)
        
        if not remaining_entries:
            logger.info("✅ No remaining entries to process!")
            return
        
        # Force start from batch 2
        current_batch = 2
        logger.info(f"🎯 Processing {len(remaining_entries)} remaining entries starting from Batch {current_batch}")
        
        # Setup browser
        if not self.setup_browser():
            logger.error("❌ Failed to setup browser, aborting")
            return
        
        try:
            batch_data = []
            
            while remaining_entries:
                # Take next batch
                current_batch_entries = remaining_entries[:self.batch_size]
                remaining_entries = remaining_entries[self.batch_size:]
                
                logger.info(f"🔄 Processing Batch {current_batch}, {len(current_batch_entries)} entries")
                
                for i, entry in enumerate(current_batch_entries):
                    logger.info(f"📋 Processing Entry {i+1}/{len(current_batch_entries)}: {entry.get('id', 'unknown')}")
                    
                    # Process this entry with consent bypass
                    processed_entry = self.process_evidence_urls(entry)
                    batch_data.append(processed_entry)
                    
                    self.processed_count += 1
                    
                    # Save progress after each entry
                    self.save_progress(remaining_entries, current_batch)
                    
                    logger.info(f"✅ Entry {i+1} completed. Total processed: {self.processed_count}")
                
                # Save batch
                if batch_data:
                    if self.save_batch(batch_data, current_batch):
                        logger.info(f"✅ Batch {current_batch} completed and saved")
                    else:
                        logger.error(f"❌ Failed to save batch {current_batch}")
                    
                    batch_data = []
                
                current_batch += 1
                
                if not remaining_entries:
                    break
                
                # Pause between batches
                logger.info(f"⏳ Batch {current_batch-1} completed. Pausing before next batch...")
                time.sleep(random.uniform(5, 10))
            
            logger.info("🎉 Consent bypass extraction completed successfully!")
            logger.info(f"📊 Total entries processed: {self.processed_count}")
            
        except KeyboardInterrupt:
            logger.info("⏹️ Extraction interrupted by user")
            self.save_progress(remaining_entries, current_batch)
            
        except Exception as e:
            logger.error(f"❌ Unexpected error: {e}")
            self.save_progress(remaining_entries, current_batch)
            
        finally:
            self.cleanup_browser()
            logger.info("🔧 Cleanup completed")

def main():
    """Main function"""
    extractor = ConsentBypassExtractor()
    extractor.run_from_batch_2()

if __name__ == "__main__":
    main()