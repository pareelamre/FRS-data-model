#!/usr/bin/env python3
"""
Production-ready browser automation for bulk URL resolution
"""

import json
import time
import os
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import TimeoutException, WebDriverException
from webdriver_manager.chrome import ChromeDriverManager
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ProductionGoogleNewsResolver:
    def __init__(self, headless=True, batch_size=50):
        """Initialize with production settings"""
        self.batch_size = batch_size
        self.processed_count = 0
        self.success_count = 0
        self.failed_urls = []
        
        self.options = Options()
        if headless:
            self.options.add_argument('--headless')
        
        # Production-optimized settings
        self.options.add_argument('--no-sandbox')
        self.options.add_argument('--disable-dev-shm-usage')
        self.options.add_argument('--disable-gpu')
        self.options.add_argument('--window-size=1920,1080')
        self.options.add_argument('--user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36')
        self.options.add_argument('--disable-blink-features=AutomationControlled')
        self.options.add_experimental_option("excludeSwitches", ["enable-automation"])
        self.options.add_experimental_option('useAutomationExtension', False)
        
        # Faster loading
        prefs = {
            "profile.managed_default_content_settings.images": 2,
            "profile.managed_default_content_settings.stylesheets": 2,
            "profile.managed_default_content_settings.plugins": 2,
            "profile.managed_default_content_settings.popups": 2,
            "profile.managed_default_content_settings.geolocation": 2,
            "profile.managed_default_content_settings.notifications": 2,
            "profile.managed_default_content_settings.media_stream": 2,
        }
        self.options.add_experimental_option("prefs", prefs)
        
        self.driver = None
    
    def start_browser(self):
        """Start browser with retry logic"""
        for attempt in range(3):
            try:
                service = Service(ChromeDriverManager().install())
                self.driver = webdriver.Chrome(service=service, options=self.options)
                self.driver.set_page_load_timeout(20)
                self.driver.execute_script("Object.defineProperty(navigator, 'webdriver', {get: () => undefined})")
                logger.info("Browser started successfully")
                return True
            except Exception as e:
                logger.warning(f"Browser start attempt {attempt + 1} failed: {e}")
                if attempt == 2:
                    logger.error("Failed to start browser after 3 attempts")
                    return False
                time.sleep(5)
        return False
    
    def resolve_url_with_retry(self, google_news_url, max_retries=2):
        """Resolve URL with retry logic"""
        for attempt in range(max_retries + 1):
            try:
                if not self.driver:
                    if not self.start_browser():
                        return google_news_url
                
                self.driver.get(google_news_url)
                time.sleep(2)
                
                # Handle consent popups
                self._handle_consent_popups()
                
                time.sleep(1)
                final_url = self.driver.current_url
                
                # If still on Google News, try clicking article links
                if "news.google.com" in final_url:
                    final_url = self._try_click_article_links(final_url)
                
                return final_url
                
            except Exception as e:
                logger.warning(f"Attempt {attempt + 1} failed for URL: {e}")
                if attempt < max_retries:
                    time.sleep(3)
                    # Restart browser if needed
                    try:
                        self.driver.get("about:blank")
                    except:
                        self.close_browser()
                        self.start_browser()
                else:
                    logger.error(f"All attempts failed for URL")
                    return google_news_url
        
        return google_news_url
    
    def _handle_consent_popups(self):
        """Handle various consent popups"""
        consent_selectors = [
            "//button[contains(text(), 'I agree')]",
            "//button[contains(text(), 'Accept')]",
            "//button[contains(text(), 'Accept all')]",
            "//button[contains(text(), 'OK')]",
            "//button[contains(text(), 'Continue')]",
            "//button[@id='L2AGLb']",  # Google consent
            "//div[contains(@class, 'QS5gu sy4vM')]//button[2]",  # Google consent alternative
        ]
        
        for selector in consent_selectors:
            try:
                button = WebDriverWait(self.driver, 2).until(
                    EC.element_to_be_clickable((By.XPATH, selector))
                )
                button.click()
                logger.info(f"Clicked consent button: {selector}")
                time.sleep(1)
                return
            except TimeoutException:
                continue
    
    def _try_click_article_links(self, current_url):
        """Try to find and click article links"""
        try:
            article_selectors = [
                "article a[href*='http']",
                ".article a[href*='http']",
                "[data-article] a[href*='http']",
                "a[href*='http']:not([href*='google.com'])",
            ]
            
            for selector in article_selectors:
                try:
                    links = self.driver.find_elements(By.CSS_SELECTOR, selector)
                    for link in links[:3]:  # Try first 3 links
                        href = link.get_attribute('href')
                        if href and 'google.com' not in href:
                            link.click()
                            time.sleep(2)
                            return self.driver.current_url
                except:
                    continue
        except:
            pass
        
        return current_url
    
    def process_batch(self, input_file, output_file, start_index=0, max_urls=100):
        """Process a batch of URLs"""
        
        # Load data
        with open(input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Create progress file
        progress_file = f"progress_batch_{start_index}_{start_index + max_urls}.json"
        
        try:
            url_count = 0
            processed_in_batch = 0
            
            for entry_idx, entry in enumerate(data):
                if processed_in_batch >= max_urls:
                    break
                
                evidence = entry.get('evidence', [])
                for evidence_idx, item in enumerate(evidence):
                    url = item.get('url', '')
                    
                    if url_count < start_index:
                        url_count += 1
                        continue
                    
                    if processed_in_batch >= max_urls:
                        break
                    
                    if not url or 'news.google.com' not in url:
                        url_count += 1
                        continue
                    
                    logger.info(f"Processing URL {url_count + 1} (batch {processed_in_batch + 1}/{max_urls})")
                    
                    original_url = url
                    resolved_url = self.resolve_url_with_retry(url)
                    
                    if resolved_url != original_url and 'news.google.com' not in resolved_url:
                        data[entry_idx]['evidence'][evidence_idx]['url'] = resolved_url
                        self.success_count += 1
                        logger.info(f"✓ Resolved: {resolved_url[:100]}...")
                    else:
                        self.failed_urls.append({
                            'entry_idx': entry_idx,
                            'evidence_idx': evidence_idx,
                            'url': original_url
                        })
                        logger.warning(f"✗ Failed to resolve: {original_url[:100]}...")
                    
                    self.processed_count += 1
                    processed_in_batch += 1
                    url_count += 1
                    
                    # Save progress every 10 URLs
                    if processed_in_batch % 10 == 0:
                        self._save_progress(data, output_file, progress_file)
                    
                    time.sleep(1)  # Rate limiting
            
            # Final save
            self._save_progress(data, output_file, progress_file)
            
            # Print summary
            success_rate = (self.success_count / self.processed_count * 100) if self.processed_count > 0 else 0
            logger.info(f"Batch completed: {self.success_count}/{self.processed_count} resolved ({success_rate:.1f}%)")
            
            return True
            
        except Exception as e:
            logger.error(f"Batch processing failed: {e}")
            return False
        
        finally:
            self.close_browser()
    
    def _save_progress(self, data, output_file, progress_file):
        """Save current progress"""
        try:
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            
            progress_info = {
                'processed_count': self.processed_count,
                'success_count': self.success_count,
                'failed_urls': self.failed_urls[-10:],  # Keep last 10 failures
                'timestamp': time.time()
            }
            
            with open(progress_file, 'w', encoding='utf-8') as f:
                json.dump(progress_info, f, indent=2)
                
            logger.info(f"Progress saved: {self.success_count}/{self.processed_count}")
            
        except Exception as e:
            logger.error(f"Failed to save progress: {e}")
    
    def close_browser(self):
        """Close browser safely"""
        if self.driver:
            try:
                self.driver.quit()
            except:
                pass
            self.driver = None

def main():
    """Main processing function"""
    input_file = "frs/data/processed/frs_resolved_readable.json"
    output_file = "frs_resolved_readable_bulk_updated.json"
    
    # Process in batches of 100 URLs
    batch_size = 100
    start_index = 0  # Change this to resume from a specific point
    
    print(f"Starting bulk processing from index {start_index}")
    print(f"Batch size: {batch_size}")
    print(f"Input: {input_file}")
    print(f"Output: {output_file}")
    
    resolver = ProductionGoogleNewsResolver(headless=True, batch_size=batch_size)
    success = resolver.process_batch(input_file, output_file, start_index, batch_size)
    
    if success:
        print(f"✓ Batch processing completed successfully!")
        print(f"✓ Results saved to: {output_file}")
        print(f"✓ Next batch starts at index: {start_index + batch_size}")
    else:
        print(f"✗ Batch processing failed")

if __name__ == "__main__":
    main()