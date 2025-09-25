#!/usr/bin/env python3
"""
FRS Enhanced Consent Handler - Improved GDPR and Privacy Notice Handling
Specifically handles ['GDPR', 'cookie policy', 'privacy notice', 'Terms of Service'] indicators
Starts fresh from Batch 2
"""

import json
import time
import logging
import random
import re
from datetime import datetime
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import TimeoutException, WebDriverException, NoSuchElementException, ElementClickInterceptedException, StaleElementReferenceException
from webdriver_manager.chrome import ChromeDriverManager
import requests
from urllib.parse import urlparse, unquote

# Configure logging with UTF-8 encoding
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('frs_enhanced_consent_handler.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Advanced consent handling constants
CLICKABLE = (ElementClickInterceptedException, StaleElementReferenceException)

CONSENT_ACCEPT = [
    r"\baccept all\b", r"\bi agree\b", r"\bagree & (?:proceed|continue)\b",
    r"\bok(?:ay)?\b", r"\bgot it\b", r"\bauf alle.*zulassen\b", r"\balles akzeptieren\b"
]
CONSENT_MANAGE = [r"\bmanage\b", r"\boptions\b", r"\bsettings\b", r"\bcustomi[sz]e\b",
                  r"\bmore options\b", r"\bprefs?\b", r"\bchoices?\b"]
CONSENT_SAVE   = [r"\bsave\b", r"\bconfirm\b", r"\bsubmit\b", r"\baccept(?: & close)?\b",
                  r"\bsave & exit\b", r"\ballow all\b"]
CONSENT_REJECT = [r"\breject all\b", r"\bdecline all\b", r"\brefuse all\b", r"\bnecessary only\b", 
                  r"\bessential only\b", r"\bdeny\b", r"\breject\b", r"\bdecline\b"]

class EnhancedConsentHandler:
    def __init__(self):
        self.driver = None
        self.session = requests.Session()
        self.processed_count = 0
        self.batch_size = 7
        self.progress_file = None
        self.manual_check_urls = []  # Track URLs requiring manual checking
        
        # Comprehensive consent indicators with focus on GDPR
        self.consent_indicators = [
            # Core GDPR indicators
            'GDPR',
            'cookie policy', 
            'privacy notice',
            'Terms of Service',
            'privacy policy',
            'data protection',
            'cookie consent',
            'cookie banner',
            'cookie preferences',
            'privacy settings',
            'privacy preferences',
            'legitimate interest',
            'data processing',
            'consent management',
            # Google-specific
            'Accept all cookies',
            'Accept all',
            'Reject all',
            'Continue to Google',
            'Sign in to continue',
            'EN English United States',
            # General consent
            'I agree',
            'Manage cookies',
            'Cookie settings',
            'Accept cookies',
            'Decline cookies',
            'Cookie notice',
            'Privacy compliance',
            'CCPA',
            'California Consumer Privacy Act'
        ]
        
        # Comprehensive reject button strategies - PRIORITIZE "REJECT ALL"
        self.reject_strategies = [
            # Priority 1: "Reject all" - most preferred
            {'type': 'priority_text', 'values': ['reject all', 'reject all cookies', 'decline all', 'refuse all']},
            # Priority 2: CSS selectors for reject all
            {'type': 'priority_css', 'values': [
                "[data-testid*='reject-all']", "[data-testid*='decline-all']",
                "[id*='reject-all']", "[class*='reject-all']", 
                "#onetrust-reject-all-handler", ".ot-sdk-button-secondary",
                "[aria-label*='Reject all']", "[title*='Reject all']"
            ]},
            # Priority 3: General reject options
            {'type': 'text', 'values': ['reject', 'decline', 'no thanks', 'disagree', 'necessary only', 'essential only', 'deny', 'refuse']},
            # Priority 4: CSS selectors
            {'type': 'css', 'values': [
                "[data-testid*='reject']", "[data-testid*='decline']",
                "[data-cy*='reject']", "[id*='reject']", "[class*='reject']",
                "[aria-label*='Reject']", "[title*='Reject']",
                ".fc-button-reject", ".cmp-button_reject", 
                ".consent-reject", ".cookie-reject", "#reject-cookies",
                ".gdpr-reject", ".privacy-reject", "#privacy-decline",
                "[data-action*='reject']", "[data-choice='reject']"
            ]},
            # Priority 5: XPath selectors for complex text matching
            {'type': 'xpath', 'values': [
                "//button[contains(translate(text(), 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz'), 'reject all')]",
                "//a[contains(translate(text(), 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz'), 'reject all')]",
                "//button[contains(translate(text(), 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz'), 'reject')]",
                "//a[contains(translate(text(), 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz'), 'reject')]",
                "//*[@role='button'][contains(translate(text(), 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz'), 'reject')]",
                "//button[contains(translate(text(), 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz'), 'decline')]",
                "//button[contains(translate(text(), 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz'), 'necessary only')]"
            ]}
        ]
    
    def setup_browser(self):
        """Enhanced browser setup optimized for consent handling"""
        try:
            chrome_options = Options()
            
            # Browser configuration for consent handling
            chrome_options.add_argument('--headless')
            chrome_options.add_argument('--no-sandbox')
            chrome_options.add_argument('--disable-dev-shm-usage')
            chrome_options.add_argument('--disable-gpu')
            chrome_options.add_argument('--enable-unsafe-swiftshader')  # Enable software WebGL for trusted content
            chrome_options.add_argument('--window-size=1920,1080')
            chrome_options.add_argument('--disable-blink-features=AutomationControlled')
            chrome_options.add_experimental_option("excludeSwitches", ["enable-automation"])
            chrome_options.add_experimental_option('useAutomationExtension', False)
            
            # Enhanced user agent
            chrome_options.add_argument('--user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36')
            
            # Performance optimizations
            chrome_options.add_argument('--disable-extensions')
            chrome_options.add_argument('--disable-plugins')
            chrome_options.add_argument('--disable-images')
            chrome_options.add_argument('--no-first-run')
            chrome_options.add_argument('--disable-default-apps')
            chrome_options.add_argument('--disable-background-timer-throttling')
            chrome_options.add_argument('--disable-backgrounding-occluded-windows')
            chrome_options.add_argument('--disable-renderer-backgrounding')
            
            service = Service(ChromeDriverManager().install())
            self.driver = webdriver.Chrome(service=service, options=chrome_options)
            
            # Enhanced timeouts for consent handling
            self.driver.set_page_load_timeout(25)
            self.driver.implicitly_wait(3)
            
            logger.info("✅ Enhanced consent handler browser setup completed")
            return True
            
        except Exception as e:
            logger.error(f"❌ Failed to setup browser: {e}")
            return False
    
    def detect_consent_page(self, page_source):
        """Enhanced GDPR-focused consent page detection"""
        if not page_source:
            return False
            
        page_text = page_source.lower()
        detected_indicators = []
        
        # Check all indicators
        for indicator in self.consent_indicators:
            if indicator.lower() in page_text:
                detected_indicators.append(indicator)
        
        # Special focus on the problematic indicators
        critical_gdpr_indicators = ['gdpr', 'cookie policy', 'privacy notice', 'terms of service']
        gdpr_count = sum(1 for indicator in critical_gdpr_indicators if indicator.lower() in page_text)
        
        # Detection logic:
        # 1. If 2+ critical GDPR indicators = consent page
        # 2. If 3+ general indicators = consent page
        # 3. Special case for Google consent patterns
        google_pattern = 'continue to google' in page_text or 'en english united states' in page_text
        
        is_consent = gdpr_count >= 2 or len(detected_indicators) >= 3 or google_pattern
        
        if is_consent:
            logger.warning(f"🚨 CONSENT PAGE DETECTED: {len(detected_indicators)} indicators (Critical GDPR: {gdpr_count}): {detected_indicators[:7]}")
        
        return is_consent
    
    def wait_ready(self, timeout=20):
        """Wait for page to be fully loaded"""
        try:
            WebDriverWait(self.driver, timeout).until(
                lambda d: d.execute_script("return document.readyState") == "complete"
            )
        except TimeoutException:
            logger.warning("⚠️ Page load timeout")
    
    def try_click(self, el):
        """Robust element clicking with retry logic"""
        try:
            el.click()
            return True
        except CLICKABLE:
            try:
                el.location_once_scrolled_into_view
                time.sleep(0.1)
                el.click()
                return True
            except CLICKABLE:
                return False
    
    def text_like(self, el, patterns):
        """Check if element text matches any of the given patterns"""
        try:
            txt = (el.get_attribute("innerText") or el.get_attribute("aria-label") or "").strip().lower()
            return any(re.search(p, txt) for p in patterns)
        except:
            return False
    
    def expand_shadow(self, el):
        """Expand shadow DOM if present"""
        try:
            shadow_root = self.driver.execute_script("return arguments[0].shadowRoot", el)
            return shadow_root
        except Exception:
            return None
    
    def find_clickable_buttons(self, root):
        """Find clickable buttons categorized by type"""
        try:
            candidates = root.find_elements(By.XPATH, ".//button|.//a|.//div|.//span|.//label|.//input[@type='button' or @type='submit']")
            accept, manage, save, reject = [], [], [], []
            
            for c in candidates:
                if not c.is_displayed():
                    continue
                    
                if self.text_like(c, CONSENT_REJECT): 
                    reject.append(c)
                elif self.text_like(c, CONSENT_ACCEPT): 
                    accept.append(c)
                elif self.text_like(c, CONSENT_MANAGE): 
                    manage.append(c)
                elif self.text_like(c, CONSENT_SAVE): 
                    save.append(c)
            
            return accept, manage, save, reject
        except:
            return [], [], [], []
    
    def handle_advanced_consent(self, timeout=15):
        """Advanced consent handling with shadow DOM and iframe support"""
        logger.info("🎯 Starting advanced consent handling...")
        end = time.time() + timeout
        handled_any = False
        seen_frames = set()

        def walk(root):
            nonlocal handled_any
            try:
                # 1) Prioritize REJECT buttons (our preference)
                accept, manage, save, reject = self.find_clickable_buttons(root)
                
                # First try reject buttons
                for el in reject:
                    if self.try_click(el):
                        logger.info(f"✅ Clicked REJECT button: '{el.text}'")
                        handled_any = True
                        return True

                # 2) If no reject, try accept
                for el in accept:
                    if self.try_click(el):
                        logger.info(f"✅ Clicked ACCEPT button: '{el.text}'")
                        handled_any = True
                        return True

                # 3) If there is a Manage/Customize step, try it
                if manage:
                    if self.try_click(manage[0]):
                        logger.info(f"✅ Clicked MANAGE button: '{manage[0].text}'")
                        time.sleep(1)
                        # After manage, try reject first, then save/accept
                        for _ in range(3):
                            a2, m2, s2, r2 = self.find_clickable_buttons(self.driver)
                            for el in (r2 + s2 + a2):  # Prioritize reject, then save, then accept
                                if self.try_click(el):
                                    logger.info(f"✅ After manage, clicked: '{el.text}'")
                                    handled_any = True
                                    return True
                            time.sleep(0.5)

                # 4) Walk shadow roots
                try:
                    hosts = root.find_elements(By.XPATH, ".//*")
                    for h in hosts:
                        sr = self.expand_shadow(h)
                        if sr:
                            if walk(sr):
                                return True
                except:
                    pass

                # 5) Walk iframes (only from top-level)
                if root == self.driver:
                    try:
                        frames = self.driver.find_elements(By.CSS_SELECTOR, "iframe, frame")
                        for idx, f in enumerate(frames):
                            frame_id = f.get_attribute('id') or f.get_attribute('name') or str(idx)
                            if frame_id in seen_frames:
                                continue
                            seen_frames.add(frame_id)
                            try:
                                self.driver.switch_to.frame(f)
                                if walk(self.driver):
                                    self.driver.switch_to.default_content()
                                    return True
                                self.driver.switch_to.default_content()
                            except Exception:
                                self.driver.switch_to.default_content()
                    except:
                        pass
                        
                return False
            except Exception as e:
                logger.debug(f"Walk error: {e}")
                return False

        while time.time() < end:
            try:
                if walk(self.driver):
                    return True
            except Exception as e:
                logger.debug(f"Advanced consent error: {e}")
            time.sleep(0.5)
            
        return handled_any
    
    def handle_consent_with_multiple_strategies(self):
        """Multi-strategy consent handling with nested page awareness"""
        logger.info("🎯 Starting robust multi-strategy consent handling...")
        
        try:
            # Wait for page to stabilize
            time.sleep(4)
            
            # Strategy 1: Priority "Reject All" buttons (highest priority)
            logger.info("🔍 Strategy 1: Searching for priority 'Reject All' buttons...")
            priority_texts = self.reject_strategies[0]['values']
            try:
                all_buttons = self.driver.find_elements(By.TAG_NAME, "button")
                all_links = self.driver.find_elements(By.TAG_NAME, "a")
                all_elements = all_buttons + all_links
                
                for element in all_elements:
                    if not (element.is_displayed() and element.is_enabled()):
                        continue
                    
                    element_text = element.text.lower().strip()
                    if any(priority_text in element_text for priority_text in priority_texts):
                        logger.info(f"🎯 Priority Strategy - Found 'Reject All': '{element.text}'")
                        self.driver.execute_script("arguments[0].click();", element)
                        time.sleep(4)
                        return True
            except Exception as e:
                logger.debug(f"Priority text strategy error: {e}")
            
            # Strategy 2: Priority CSS Selectors for Reject All
            logger.info("🔍 Strategy 2: Priority CSS selectors for 'Reject All'...")
            priority_css_selectors = self.reject_strategies[1]['values']
            for selector in priority_css_selectors:
                try:
                    element = self.driver.find_element(By.CSS_SELECTOR, selector)
                    if element and element.is_displayed() and element.is_enabled():
                        logger.info(f"🎯 Priority CSS Strategy - Found element: {selector}")
                        self.driver.execute_script("arguments[0].click();", element)
                        time.sleep(4)
                        return True
                except:
                    continue
            
            # Strategy 3: General CSS Selectors
            logger.info("🔍 Strategy 3: General CSS selectors...")
            css_selectors = self.reject_strategies[3]['values']
            for selector in css_selectors:
                try:
                    element = self.driver.find_element(By.CSS_SELECTOR, selector)
                    if element and element.is_displayed() and element.is_enabled():
                        logger.info(f"🎯 CSS Strategy - Found element: {selector}")
                        self.driver.execute_script("arguments[0].click();", element)
                        time.sleep(4)
                        return True
                except:
                    continue
            
            # Strategy 4: Text-based button search
            logger.info("🔍 Strategy 4: Text-based button search...")
            reject_texts = self.reject_strategies[2]['values']
            try:
                all_buttons = self.driver.find_elements(By.TAG_NAME, "button")
                for button in all_buttons:
                    if not (button.is_displayed() and button.is_enabled()):
                        continue
                    
                    button_text = button.text.lower().strip()
                    if any(text in button_text for text in reject_texts):
                        logger.info(f"🎯 Text Strategy - Found button: '{button.text}'")
                        self.driver.execute_script("arguments[0].click();", button)
                        time.sleep(4)
                        return True
            except Exception as e:
                logger.debug(f"Text strategy error: {e}")
            
            # Strategy 5: Link-based search
            logger.info("🔍 Strategy 5: Link-based search...")
            try:
                all_links = self.driver.find_elements(By.TAG_NAME, "a")
                for link in all_links:
                    if not link.is_displayed():
                        continue
                    
                    link_text = link.text.lower().strip()
                    if any(text in link_text for text in ['reject', 'decline', 'no thanks']):
                        logger.info(f"🎯 Link Strategy - Found link: '{link.text}'")
                        self.driver.execute_script("arguments[0].click();", link)
                        time.sleep(4)
                        return True
            except Exception as e:
                logger.debug(f"Link strategy error: {e}")
            
            # Strategy 6: XPath advanced search
            logger.info("🔍 Strategy 6: XPath advanced search...")
            xpath_selectors = self.reject_strategies[4]['values']
            for xpath in xpath_selectors:
                try:
                    element = self.driver.find_element(By.XPATH, xpath)
                    if element and element.is_displayed() and element.is_enabled():
                        logger.info(f"🎯 XPath Strategy - Found element")
                        self.driver.execute_script("arguments[0].click();", element)
                        time.sleep(4)
                        return True
                except:
                    continue
            
            # Strategy 7: Role-based elements
            logger.info("🔍 Strategy 7: Role-based elements...")
            try:
                role_elements = self.driver.find_elements(By.CSS_SELECTOR, "[role='button']")
                for element in role_elements:
                    if not element.is_displayed():
                        continue
                    
                    element_text = element.text.lower().strip()
                    if any(text in element_text for text in ['reject', 'decline', 'refuse']):
                        logger.info(f"🎯 Role Strategy - Found element: '{element.text}'")
                        self.driver.execute_script("arguments[0].click();", element)
                        time.sleep(4)
                        return True
            except Exception as e:
                logger.debug(f"Role strategy error: {e}")
            
            logger.warning("⚠️ All consent handling strategies failed")
            return False
            
        except Exception as e:
            logger.error(f"❌ Error in consent handling: {e}")
            return False
    
    def extract_content_with_enhanced_consent_handling(self, url, attempt=1, max_attempts=5):
        """Extract content with enhanced consent handling and nested page detection"""
        logger.info(f"🌐 Extracting from: {url} (Attempt {attempt}/{max_attempts})")
        
        if not self.driver:
            if not self.setup_browser():
                return None, "Browser setup failed"
        
        try:
            # Navigate to URL
            self.driver.get(url)
            time.sleep(random.uniform(3, 5))
            
            # Check for consent page - first check
            page_source = self.driver.page_source
            
            if self.detect_consent_page(page_source):
                logger.info("🚨 Consent page detected - initiating advanced handling...")
                
                # Use advanced consent handler with shadow DOM and iframe support
                if self.handle_advanced_consent(timeout=15):
                    logger.info("✅ Advanced consent handler succeeded, waiting for content...")
                    time.sleep(5)  # Longer wait for page reload
                    
                    # Get new page source
                    page_source = self.driver.page_source
                    
                    # Handle up to 1 additional layer (reduced as requested)
                    if self.detect_consent_page(page_source):
                        logger.warning("🔄 Additional consent page detected - final attempt...")
                        
                        # Final attempt with advanced handler
                        if self.handle_advanced_consent(timeout=10):
                            logger.info("✅ Final consent handling succeeded!")
                            time.sleep(3)
                            page_source = self.driver.page_source
                        else:
                            logger.warning("⚠️ Final consent handling failed")
                    
                    # Final verification - ensure we're not still on consent page
                    if self.detect_consent_page(page_source):
                        logger.warning(f"⚠️ Still on consent page after advanced handling (Attempt {attempt}/{max_attempts})")
                        # Add to manual check list for persistent consent
                        self.manual_check_urls.append(url)
                        logger.info(f"📝 Added {url} to manual check list (persistent consent)")
                        
                        if attempt < max_attempts:
                            return self.extract_content_with_enhanced_consent_handling(url, attempt + 1, max_attempts)
                        else:
                            logger.error(f"❌ MANUAL CHECK REQUIRED: Failed to bypass consent after {max_attempts} attempts - {url}")
                            return None, f"manual_check_required_after_{max_attempts}_attempts"
                    else:
                        logger.info("🎉 Successfully bypassed all consent pages with advanced handler!")
                else:
                    logger.warning(f"⚠️ Advanced consent handling failed (Attempt {attempt}/{max_attempts})")
                    # Add to manual check list
                    self.manual_check_urls.append(url)
                    logger.info(f"📝 Added {url} to manual check list (handler failed)")
                    
                    if attempt < max_attempts:
                        return self.extract_content_with_enhanced_consent_handling(url, attempt + 1, max_attempts)
                    else:
                        logger.error(f"❌ MANUAL CHECK REQUIRED: Could not handle consent page after {max_attempts} attempts - {url}")
                        return None, f"manual_check_required_handler_failure_after_{max_attempts}_attempts"
            
            # Extract content using multiple selectors
            content_selectors = [
                'article', 'main', '.content', '.article-body', '.story-body',
                '.post-content', '[role="main"]', '.main-content', '.entry-content',
                '.news-content', '.article-content', '.story-content', '.text-content',
                '.post-body', '.article-text', '.content-body', '.page-content'
            ]
            
            content_text = ""
            for selector in content_selectors:
                try:
                    elements = self.driver.find_elements(By.CSS_SELECTOR, selector)
                    if elements:
                        content_text = elements[0].text.strip()
                        if len(content_text) > 200:  # Require substantial content
                            break
                except:
                    continue
            
            # Fallback to body text
            if not content_text or len(content_text) < 200:
                try:
                    body_element = self.driver.find_element(By.TAG_NAME, 'body')
                    content_text = body_element.text.strip()
                except:
                    content_text = ""
            
            # Final verification - ensure we didn't extract consent page content
            if self.detect_consent_page(content_text):
                logger.warning(f"⚠️ Extracted content still contains consent page text (Attempt {attempt}/{max_attempts})")
                if attempt < max_attempts:
                    return self.extract_content_with_enhanced_consent_handling(url, attempt + 1, max_attempts)
                else:
                    logger.error(f"❌ DROPPING ARTICLE: Extracted content is consent page after {max_attempts} attempts - {url}")
                    return None, f"consent_content_after_{max_attempts}_attempts"
            
            if content_text and len(content_text) > 100:
                logger.info(f"✅ Successfully extracted {len(content_text)} characters")
                return content_text, "enhanced_consent_bypass_success"
            else:
                logger.warning(f"⚠️ Content too short: {len(content_text)} chars")
                if attempt < max_attempts:
                    return self.extract_content_with_enhanced_consent_handling(url, attempt + 1, max_attempts)
                else:
                    logger.error(f"❌ DROPPING ARTICLE: Content too short after {max_attempts} attempts - {url}")
                    return None, f"short_content_after_{max_attempts}_attempts"
                
        except Exception as e:
            logger.error(f"❌ Extraction error (Attempt {attempt}/{max_attempts}): {e}")
            if attempt < max_attempts:
                return self.extract_content_with_enhanced_consent_handling(url, attempt + 1, max_attempts)
            else:
                logger.error(f"❌ DROPPING ARTICLE: Extraction failed after {max_attempts} attempts - {url}")
                return None, f"extraction_error_after_{max_attempts}_attempts: {e}"
    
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
    
    def load_checkpoint_data(self):
        """Load data from checkpoint and prepare for Batch 2"""
        progress_file = "foreal/frs/data/processed/frs_enhanced_oxylabs_progress_20250923_124029.json"
        
        try:
            with open(progress_file, 'r', encoding='utf-8') as f:
                progress_data = json.load(f)
            
            remaining_entries = progress_data.get('remaining_entries', [])
            processed_count = progress_data.get('total_processed', 0)
            
            logger.info(f"📂 Loaded checkpoint: {len(remaining_entries)} entries remaining, {processed_count} processed")
            return remaining_entries, processed_count
            
        except Exception as e:
            logger.error(f"❌ Failed to load checkpoint: {e}")
            return [], 0
    
    def save_progress(self, remaining_entries, current_batch, processed_count):
        """Save current progress"""
        progress_file = f"foreal/frs/data/processed/frs_enhanced_consent_progress_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        try:
            progress_data = {
                "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
                "total_processed": processed_count,
                "current_batch": current_batch,
                "remaining_entries": remaining_entries
            }
            
            with open(progress_file, 'w', encoding='utf-8') as f:
                json.dump(progress_data, f, indent=2, ensure_ascii=False)
            
            logger.info(f"💾 Progress saved: {len(remaining_entries)} entries remaining")
            
        except Exception as e:
            logger.error(f"❌ Failed to save progress: {e}")
    
    def save_batch_results(self, batch_data, batch_number):
        """Save batch results"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"frs_ENHANCED_CONSENT_batch_{batch_number}_{timestamp}.json"
        filepath = f"foreal/frs/data/processed/{filename}"
        
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(batch_data, f, indent=2, ensure_ascii=False)
            
            logger.info(f"💾 Batch {batch_number} saved to {filename}")
            return True
            
        except Exception as e:
            logger.error(f"❌ Failed to save batch {batch_number}: {e}")
            return False
    
    def process_entry_evidence(self, entry):
        """Process all evidence URLs for an entry"""
        if 'evidence' not in entry or not entry['evidence']:
            logger.warning(f"⚠️ No evidence URLs for entry {entry.get('id', 'unknown')}")
            return entry
        
        logger.info(f"🔍 Processing {len(entry['evidence'])} evidence URLs")
        
        for i, evidence in enumerate(entry['evidence']):
            url = evidence.get('url', '')
            if not url:
                continue
            
            logger.info(f"📄 Evidence {i+1}/{len(entry['evidence'])}: {url}")
            
            # Extract content with enhanced consent handling
            content, method = self.extract_content_with_enhanced_consent_handling(url)
            
            # Update evidence record
            if content:
                evidence['full_content'] = content
                evidence['word_count'] = len(content.split())
                evidence['character_count'] = len(content)
                evidence['extraction_method'] = method
                evidence['extraction_success'] = True
                evidence['extraction_error'] = None
                evidence['consent_handling'] = "enhanced_multi_strategy"
                logger.info(f"✅ Extracted {len(content)} characters")
            else:
                evidence['full_content'] = ""
                evidence['word_count'] = 0
                evidence['character_count'] = 0
                evidence['extraction_method'] = method or "failed_all_attempts"
                evidence['extraction_success'] = False
                evidence['extraction_error'] = method or "Unknown error"
                evidence['consent_handling'] = "failed"
                logger.warning(f"❌ Failed: {method}")
            
            # Delay between extractions
            time.sleep(random.uniform(2, 4))
        
        return entry
    
    def run_enhanced_extraction_from_batch_2(self):
        """Main extraction function starting from Batch 2"""
        logger.info("🚀 Starting Enhanced Consent Handler from Batch 2")
        
        # Load checkpoint data
        remaining_entries, processed_count = self.load_checkpoint_data()
        
        if not remaining_entries:
            logger.info("✅ No remaining entries to process!")
            return
        
        # Start from batch 2
        current_batch = 2
        self.processed_count = processed_count
        
        logger.info(f"🎯 Processing {len(remaining_entries)} entries starting from Batch {current_batch}")
        
        # Setup browser
        if not self.setup_browser():
            logger.error("❌ Browser setup failed")
            return
        
        try:
            while remaining_entries:
                # Take next batch
                current_batch_entries = remaining_entries[:self.batch_size]
                remaining_entries = remaining_entries[self.batch_size:]
                
                logger.info(f"🔄 Processing Batch {current_batch}: {len(current_batch_entries)} entries")
                
                batch_results = []
                
                for i, entry in enumerate(current_batch_entries):
                    logger.info(f"📋 Entry {i+1}/{len(current_batch_entries)}: {entry.get('id', 'unknown')}")
                    
                    # Process this entry with enhanced consent handling
                    processed_entry = self.process_entry_evidence(entry)
                    batch_results.append(processed_entry)
                    
                    self.processed_count += 1
                    
                    # Save progress after each entry
                    self.save_progress(remaining_entries, current_batch, self.processed_count)
                    
                    logger.info(f"✅ Entry {i+1} completed. Total: {self.processed_count}")
                
                # Save batch results
                if batch_results:
                    if self.save_batch_results(batch_results, current_batch):
                        logger.info(f"✅ Batch {current_batch} completed successfully")
                    else:
                        logger.error(f"❌ Failed to save batch {current_batch}")
                
                current_batch += 1
                
                if not remaining_entries:
                    break
                
                # Pause between batches
                logger.info(f"⏳ Batch completed. Pausing before next batch...")
                time.sleep(random.uniform(8, 15))
            
            logger.info("🎉 Enhanced consent extraction completed!")
            logger.info(f"📊 Total entries processed: {self.processed_count}")
            
            # Report manual check URLs if any
            if self.manual_check_urls:
                logger.warning(f"📝 Manual check required for {len(self.manual_check_urls)} URLs:")
                for url in self.manual_check_urls:
                    logger.warning(f"   🔍 {url}")
                
                # Save manual check URLs to file
                manual_check_file = "manual_check_urls.json"
                try:
                    with open(manual_check_file, 'w', encoding='utf-8') as f:
                        json.dump({
                            "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
                            "total_urls": len(self.manual_check_urls),
                            "urls": self.manual_check_urls
                        }, f, indent=2)
                    logger.info(f"💾 Manual check URLs saved to: {manual_check_file}")
                except Exception as e:
                    logger.error(f"❌ Failed to save manual check URLs: {e}")
            else:
                logger.info("✅ No URLs require manual checking!")
            
        except KeyboardInterrupt:
            logger.info("⏹️ Extraction interrupted by user")
            self.save_progress(remaining_entries, current_batch, self.processed_count)
            
        except Exception as e:
            logger.error(f"❌ Unexpected error: {e}")
            self.save_progress(remaining_entries, current_batch, self.processed_count)
            
        finally:
            self.cleanup_browser()
            logger.info("🔧 Cleanup completed")

def main():
    """Main execution function"""
    extractor = EnhancedConsentHandler()
    extractor.run_enhanced_extraction_from_batch_2()

if __name__ == "__main__":
    main()