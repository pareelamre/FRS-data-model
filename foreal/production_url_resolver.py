#!/usr/bin/env python3
"""
Production URL resolver with robust batch processing and progress tracking
"""

import json
import time
import os
import sys
from datetime import datetime
from pathlib import Path
import logging

# Add selenium imports with error handling
try:
    from selenium import webdriver
    from selenium.webdriver.chrome.service import Service
    from selenium.webdriver.chrome.options import Options
    from selenium.webdriver.common.by import By
    from selenium.webdriver.support.ui import WebDriverWait
    from selenium.webdriver.support import expected_conditions as EC
    from selenium.common.exceptions import TimeoutException, WebDriverException
    from webdriver_manager.chrome import ChromeDriverManager
except ImportError as e:
    print(f"Error importing selenium: {e}")
    print("Make sure selenium and webdriver-manager are installed")
    sys.exit(1)

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('url_processing.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class ProductionURLResolver:
    def __init__(self):
        """Initialize the URL resolver with production settings"""
        self.success_count = 0
        self.failure_count = 0
        self.processed_count = 0
        self.start_time = None
        
        # Setup browser options
        self.options = Options()
        self.options.add_argument('--headless')
        self.options.add_argument('--no-sandbox')
        self.options.add_argument('--disable-dev-shm-usage')
        self.options.add_argument('--disable-gpu')
        self.options.add_argument('--window-size=1920,1080')
        self.options.add_argument('--user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36')
        
        # Optimize for speed
        prefs = {
            "profile.managed_default_content_settings.images": 2,
            "profile.managed_default_content_settings.stylesheets": 2,
            "profile.managed_default_content_settings.plugins": 2,
            "profile.managed_default_content_settings.popups": 2,
            "profile.managed_default_content_settings.geolocation": 2,
            "profile.managed_default_content_settings.notifications": 2,
        }
        self.options.add_experimental_option("prefs", prefs)
        
        self.driver = None
    
    def start_browser(self):
        """Start browser with retry logic"""
        max_attempts = 3
        for attempt in range(max_attempts):
            try:
                service = Service(ChromeDriverManager().install())
                self.driver = webdriver.Chrome(service=service, options=self.options)
                self.driver.set_page_load_timeout(20)
                logger.info("Browser started successfully")
                return True
            except Exception as e:
                logger.warning(f"Browser start attempt {attempt + 1} failed: {e}")
                if attempt < max_attempts - 1:
                    time.sleep(5)
                else:
                    logger.error("Failed to start browser after all attempts")
                    return False
        return False
    
    def resolve_single_url(self, url):
        """Resolve a single Google News URL"""
        if not self.driver:
            if not self.start_browser():
                return url
        
        try:
            # Navigate to URL
            self.driver.get(url)
            time.sleep(2)
            
            # Handle consent popups
            self._handle_consent()
            
            # Wait a bit more for redirects
            time.sleep(1)
            final_url = self.driver.current_url
            
            # If still on Google News, try clicking article links
            if "news.google.com" in final_url:
                final_url = self._try_article_links(final_url)
            
            return final_url
            
        except Exception as e:
            logger.warning(f"Error resolving URL: {e}")
            return url
    
    def _handle_consent(self):
        """Handle various consent popups"""
        consent_selectors = [
            "//button[contains(text(), 'I agree')]",
            "//button[contains(text(), 'Accept')]",
            "//button[contains(text(), 'Accept all')]",
            "//button[contains(text(), 'Continue')]",
        ]
        
        for selector in consent_selectors:
            try:
                button = WebDriverWait(self.driver, 2).until(
                    EC.element_to_be_clickable((By.XPATH, selector))
                )
                button.click()
                logger.debug(f"Clicked consent button")
                time.sleep(1)
                return
            except TimeoutException:
                continue
    
    def _try_article_links(self, current_url):
        """Try to find and click article links if still on Google News"""
        try:
            # Look for article links
            links = self.driver.find_elements(By.CSS_SELECTOR, "a[href*='http']:not([href*='google.com'])")
            for link in links[:3]:  # Try first 3 non-Google links
                try:
                    link.click()
                    time.sleep(2)
                    new_url = self.driver.current_url
                    if "google.com" not in new_url:
                        return new_url
                except:
                    continue
        except:
            pass
        
        return current_url
    
    def process_batch(self, input_file, output_file, start_index=0, batch_size=100):
        """Process a batch of URLs"""
        self.start_time = time.time()
        
        # Load data
        logger.info(f"Loading data from {input_file}")
        with open(input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Find all Google News URLs
        all_urls = []
        for entry_idx, entry in enumerate(data):
            evidence = entry.get('evidence', [])
            for evidence_idx, item in enumerate(evidence):
                url = item.get('url', '')
                if url and 'news.google.com' in url:
                    all_urls.append({
                        'entry_idx': entry_idx,
                        'evidence_idx': evidence_idx,
                        'url': url
                    })
        
        total_google_urls = len(all_urls)
        logger.info(f"Found {total_google_urls} Google News URLs")
        
        # Process the specified batch
        end_index = min(start_index + batch_size, total_google_urls)
        batch_urls = all_urls[start_index:end_index]
        
        logger.info(f"Processing batch: URLs {start_index + 1} to {end_index} of {total_google_urls}")
        
        for i, url_info in enumerate(batch_urls):
            current_num = start_index + i + 1
            logger.info(f"[{current_num}/{total_google_urls}] Processing URL...")
            
            original_url = url_info['url']
            resolved_url = self.resolve_single_url(original_url)
            
            # Update the data if resolution was successful
            if resolved_url != original_url and 'news.google.com' not in resolved_url:
                data[url_info['entry_idx']]['evidence'][url_info['evidence_idx']]['url'] = resolved_url
                self.success_count += 1
                logger.info(f"SUCCESS: {resolved_url[:100]}...")
            else:
                self.failure_count += 1
                logger.warning(f"FAILED: {original_url[:100]}...")
            
            self.processed_count += 1
            
            # Save progress every 20 URLs
            if (i + 1) % 20 == 0:
                self._save_progress(data, output_file, start_index, current_num)
            
            # Rate limiting
            time.sleep(1)
        
        # Final save
        self._save_progress(data, output_file, start_index, end_index)
        
        # Print summary
        self._print_summary(start_index, end_index, total_google_urls)
        
        return end_index < total_google_urls  # Return True if more batches remain
    
    def _save_progress(self, data, output_file, start_index, current_index):
        """Save current progress"""
        try:
            # Save updated data
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            
            # Save progress info
            progress_info = {
                'last_processed_index': current_index,
                'success_count': self.success_count,
                'failure_count': self.failure_count,
                'processed_count': self.processed_count,
                'timestamp': datetime.now().isoformat(),
                'elapsed_seconds': time.time() - self.start_time if self.start_time else 0
            }
            
            progress_file = f"progress_batch_{start_index}.json"
            with open(progress_file, 'w', encoding='utf-8') as f:
                json.dump(progress_info, f, indent=2)
            
            logger.info(f"Progress saved: {self.success_count}/{self.processed_count} successful")
            
        except Exception as e:
            logger.error(f"Failed to save progress: {e}")
    
    def _print_summary(self, start_index, end_index, total_urls):
        """Print batch summary"""
        elapsed = time.time() - self.start_time if self.start_time else 0
        success_rate = (self.success_count / self.processed_count * 100) if self.processed_count > 0 else 0
        avg_time = elapsed / self.processed_count if self.processed_count > 0 else 0
        
        logger.info("=" * 60)
        logger.info("BATCH SUMMARY")
        logger.info(f"Processed: {start_index + 1} to {end_index} of {total_urls}")
        logger.info(f"Success: {self.success_count}/{self.processed_count} ({success_rate:.1f}%)")
        logger.info(f"Failed: {self.failure_count}")
        logger.info(f"Time: {elapsed:.1f} seconds ({avg_time:.1f}s per URL)")
        
        if end_index < total_urls:
            logger.info(f"Next batch: Start from index {end_index}")
            remaining = total_urls - end_index
            estimated_time = remaining * avg_time / 3600  # hours
            logger.info(f"Estimated remaining time: {estimated_time:.1f} hours")
        else:
            logger.info("🎉 All URLs processed!")
        
        logger.info("=" * 60)
    
    def close_browser(self):
        """Close browser safely"""
        if self.driver:
            try:
                self.driver.quit()
            except:
                pass
            self.driver = None
            logger.info("Browser closed")

def main():
    """Main processing function"""
    # File paths - use absolute paths to avoid directory issues
    base_dir = Path(__file__).parent
    input_file = base_dir / "frs" / "data" / "processed" / "frs_resolved_readable.json"
    output_file = base_dir / "frs_resolved_readable_bulk_processed.json"
    
    # Batch configuration
    batch_size = 100  # Process 100 URLs at a time
    start_index = 0   # Change this to resume from a specific point
    
    logger.info("Starting URL resolution batch processing")
    logger.info(f"Input file: {input_file}")
    logger.info(f"Output file: {output_file}")
    logger.info(f"Batch size: {batch_size}")
    logger.info(f"Starting from index: {start_index}")
    
    # Initialize resolver
    resolver = ProductionURLResolver()
    
    try:
        # Process the batch
        has_more_batches = resolver.process_batch(
            input_file, output_file, start_index, batch_size
        )
        
        if has_more_batches:
            logger.info(f"Batch completed. To continue, run again with start_index={start_index + batch_size}")
        else:
            logger.info("All batches completed!")
            
    except KeyboardInterrupt:
        logger.info("Processing interrupted by user")
    except Exception as e:
        logger.error(f"Processing failed: {e}")
    finally:
        resolver.close_browser()

if __name__ == "__main__":
    main()