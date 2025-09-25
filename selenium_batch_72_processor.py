#!/usr/bin/env python3
"""
Selenium-based content extractor for batch 72 specifically.
Uses redirect resolver first, then Selenium for content extraction.
"""

import json
import logging
import time
import csv
import subprocess
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import TimeoutException, WebDriverException
from selenium.webdriver.chrome.service import Service

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class SeleniumBatch72Processor:
    def __init__(self):
        self.processed_count = 0
        self.failed_count = 0
        self.results = []
        self.driver = None

    def extract_evidence_urls_from_batch(self, file_path):
        """Extract evidence URLs from OXYLABS batch file."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            urls = []
            # Handle list format (batch 72 format)
            items = data if isinstance(data, list) else data.get('results', [])
            
            for item in items:
                if 'evidence' in item:
                    for evidence in item['evidence']:
                        if 'url' in evidence:
                            urls.append(evidence['url'])
            
            logger.info(f"Extracted {len(urls)} URLs from {file_path}")
            return urls
            
        except Exception as e:
            logger.error(f"Error extracting URLs from {file_path}: {e}")
            return []

    def run_redirect_resolver(self, input_file, output_csv):
        """Run the redirect resolver to get actual URLs."""
        try:
            logger.info(f"Running redirect resolver for {input_file}")
            
            # Run the redirect resolver
            cmd = [
                'python', 'foreal/frs/redirect_resolver.py',
                str(input_file),
                '-o', str(output_csv),
                '--concurrency', '3',
                '--max-nav-wait', '20',
                '--retries', '1'
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            
            if result.returncode == 0:
                logger.info("Redirect resolver completed successfully")
                return True
            else:
                logger.error(f"Redirect resolver failed: {result.stderr}")
                return False
                
        except Exception as e:
            logger.error(f"Error running redirect resolver: {e}")
            return False

    def load_resolved_urls(self, csv_file):
        """Load resolved URLs from CSV."""
        resolved_urls = {}
        try:
            with open(csv_file, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if row['status'] == 'OK' and row['final_url']:
                        resolved_urls[row['original_url']] = row['final_url']
                    else:
                        # Use original URL if resolution failed
                        resolved_urls[row['original_url']] = row['original_url']
            
            logger.info(f"Loaded {len(resolved_urls)} resolved URLs")
            return resolved_urls
            
        except Exception as e:
            logger.error(f"Error loading resolved URLs: {e}")
            return {}

    def setup_selenium_driver(self):
        """Setup Selenium Chrome driver."""
        try:
            chrome_options = Options()
            chrome_options.add_argument('--headless')
            chrome_options.add_argument('--no-sandbox')
            chrome_options.add_argument('--disable-dev-shm-usage')
            chrome_options.add_argument('--disable-gpu')
            chrome_options.add_argument('--disable-web-security')
            chrome_options.add_argument('--disable-features=VizDisplayCompositor')
            chrome_options.add_argument('--user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36')
            
            self.driver = webdriver.Chrome(options=chrome_options)
            self.driver.set_page_load_timeout(30)
            logger.info("Selenium Chrome driver initialized")
            return True
            
        except Exception as e:
            logger.error(f"Error setting up Selenium driver: {e}")
            return False

    def handle_consent_dialogs(self):
        """Handle common consent dialogs."""
        consent_selectors = [
            '//button[contains(text(), "Accept")]',
            '//button[contains(text(), "Accept All")]',
            '//button[contains(text(), "I Accept")]',
            '//button[contains(text(), "Agree")]',
            '//button[@id="L2AGLb"]',
            '//button[contains(@aria-label, "Accept")]',
            '//div[@id="introAgreeButton"]//button',
            '//button[contains(text(), "Allow all")]'
        ]
        
        for selector in consent_selectors:
            try:
                element = WebDriverWait(self.driver, 3).until(
                    EC.element_to_be_clickable((By.XPATH, selector))
                )
                element.click()
                time.sleep(1)
                logger.info("Clicked consent button")
                break
            except:
                continue

    def extract_content_selenium(self, url):
        """Extract content using Selenium."""
        try:
            logger.info(f"Processing: {url[:80]}...")
            
            # Navigate to URL
            self.driver.get(url)
            time.sleep(3)
            
            # Handle consent dialogs
            self.handle_consent_dialogs()
            
            # Wait for page to load
            WebDriverWait(self.driver, 10).until(
                lambda driver: driver.execute_script("return document.readyState") == "complete"
            )
            
            # Get page title
            title = self.driver.title
            final_url = self.driver.current_url
            
            # Extract content using multiple strategies
            content = self.extract_content_with_multiple_strategies()
            
            if not content or len(content.strip()) < 50:
                logger.warning(f"❌ Failed: No content extracted from {url}")
                return None
            
            # Limit content size
            if len(content) > 5000:
                content = content[:5000] + "..."
            
            result = {
                'original_url': url,
                'resolved_url': final_url,
                'title': title,
                'content': content,
                'content_length': len(content),
                'extraction_time': datetime.now().isoformat()
            }
            
            logger.info(f"✅ Success: {title[:50]}...")
            return result
            
        except Exception as e:
            logger.error(f"❌ Failed extracting from {url}: {str(e)}")
            return None

    def extract_content_with_multiple_strategies(self):
        """Try multiple content extraction strategies with Selenium."""
        strategies = [
            # Strategy 1: Article tags
            (By.TAG_NAME, 'article'),
            # Strategy 2: Main content
            (By.TAG_NAME, 'main'),
            (By.CSS_SELECTOR, '[role="main"]'),
            # Strategy 3: Common content classes
            (By.CSS_SELECTOR, '.article-content'),
            (By.CSS_SELECTOR, '.post-content'),
            (By.CSS_SELECTOR, '.entry-content'),
            (By.CSS_SELECTOR, '.content'),
            (By.CSS_SELECTOR, '.story-body'),
            # Strategy 4: Paragraph-heavy areas
            (By.CSS_SELECTOR, 'div p'),
        ]
        
        for by, selector in strategies:
            try:
                elements = self.driver.find_elements(by, selector)
                if elements:
                    content_parts = []
                    for element in elements[:10]:  # Limit to first 10
                        text = element.text.strip()
                        if text and len(text) > 20:
                            content_parts.append(text)
                    
                    if content_parts:
                        content = ' '.join(content_parts)
                        if len(content) > 100:
                            return content
            except:
                continue
        
        # Fallback: Get all text from body
        try:
            body = self.driver.find_element(By.TAG_NAME, 'body')
            body_text = body.text
            
            if body_text and len(body_text) > 100:
                return body_text[:5000]
        except:
            pass
        
        return ""

    def process_urls(self, resolved_urls):
        """Process resolved URLs using Selenium."""
        logger.info(f"Processing {len(resolved_urls)} resolved URLs")
        
        if not self.setup_selenium_driver():
            logger.error("Failed to setup Selenium driver")
            return []
        
        try:
            for i, (original_url, final_url) in enumerate(resolved_urls.items(), 1):
                logger.info(f"Processing URL {i}/{len(resolved_urls)}: {final_url[:80]}...")
                
                result = self.extract_content_selenium(final_url)
                
                if result:
                    result['original_url'] = original_url  # Keep original URL reference
                    self.results.append(result)
                    self.processed_count += 1
                    logger.info(f"✅ Success {self.processed_count}/{len(resolved_urls)}")
                else:
                    self.failed_count += 1
                    logger.warning(f"❌ Failed {self.failed_count}/{len(resolved_urls)}")
                
                # Brief pause between requests
                time.sleep(2)
                
        finally:
            if self.driver:
                self.driver.quit()
                logger.info("Selenium driver closed")
        
        return self.results

def main():
    """Main processing function for batch 72."""
    
    # File paths
    input_file = Path("foreal/frs/data/processed/frs_OXYLABS_batch_72_20250923_094119.json")
    redirects_csv = Path("batch_72_redirects.csv")
    output_dir = Path("foreal/frs/data/processed/playwright_integrated")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = output_dir / f"frs_SELENIUM_INTEGRATED_batch_72_{timestamp}.json"
    
    if not input_file.exists():
        logger.error(f"Input file not found: {input_file}")
        return
    
    # Initialize processor
    processor = SeleniumBatch72Processor()
    
    # Step 1: Extract URLs from batch file
    logger.info(f"Step 1: Extracting URLs from {input_file}")
    urls = processor.extract_evidence_urls_from_batch(input_file)
    
    if not urls:
        logger.error("No URLs found in batch file")
        return
    
    logger.info(f"Found {len(urls)} URLs")
    
    # Step 2: Run redirect resolver if CSV doesn't exist
    if not redirects_csv.exists():
        logger.info("Step 2: Running redirect resolver")
        success = processor.run_redirect_resolver(input_file, redirects_csv)
        if not success:
            logger.error("Redirect resolver failed")
            return
    else:
        logger.info("Step 2: Using existing redirects CSV")
    
    # Step 3: Load resolved URLs
    logger.info("Step 3: Loading resolved URLs")
    resolved_urls = processor.load_resolved_urls(redirects_csv)
    
    if not resolved_urls:
        logger.error("No resolved URLs found")
        return
    
    # Step 4: Process URLs with Selenium
    logger.info("Step 4: Processing URLs with Selenium")
    results = processor.process_urls(resolved_urls)
    
    # Step 5: Save results
    output_data = {
        'batch_info': {
            'batch_number': 72,
            'input_file': str(input_file),
            'processed_at': datetime.now().isoformat(),
            'total_urls': len(urls),
            'successful_extractions': len(results),
            'failed_extractions': len(urls) - len(results),
            'success_rate': len(results) / len(urls) * 100 if urls else 0,
            'method': 'selenium_with_redirect_resolver'
        },
        'results': results
    }
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    logger.info(f"✅ Batch 72 completed: {len(results)}/{len(urls)} successful ({len(results)/len(urls)*100:.1f}%)")
    logger.info(f"📁 Results saved to: {output_file}")
    
    return output_data

if __name__ == "__main__":
    main()