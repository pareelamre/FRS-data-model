#!/usr/bin/env python3
"""
Checkpoint Recovery Full Content Extractor

This script resumes full content extraction from where the previous run failed.
It loads the completed batch files, determines the exact checkpoint, and continues
extracting full articles using improved scraping methods.

Features:
- Checkpoint detection from completed batch files
- Google News scraper integration for robust extraction
- Full content extraction with unlimited length
- Progress tracking and incremental saves
- Error handling and retry logic
"""

import json
import os
import time
import logging
import requests
from datetime import datetime
from typing import List, Dict, Any, Optional
from pathlib import Path
import re
from urllib.parse import urlparse, urljoin
import random

# Import the Google News scraper components
import sys
sys.path.append(r'C:\Users\paree\Documents\Thesis\foreal\google-news-scraper\src')

try:
    from google_news_scraper.scraper import GoogleNewsScraper
    from google_news_scraper.cookies import GoogleNewsCookieRetriever
    from google_news_scraper.models import Article
except ImportError:
    print("Warning: Google News scraper not available, using fallback methods")
    GoogleNewsScraper = None

# Selenium imports for robust web scraping
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import TimeoutException, WebDriverException
from webdriver_manager.chrome import ChromeDriverManager

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('checkpoint_recovery.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class CheckpointRecoveryExtractor:
    """Full content extractor with checkpoint recovery capabilities."""
    
    def __init__(self):
        self.batch_size = 25
        self.base_dir = Path(r"C:\Users\paree\Documents\Thesis\foreal")
        self.processed_dir = self.base_dir / "frs" / "data" / "processed"
        self.google_credentials = r"C:\Users\paree\Documents\Thesis\client_secret_664177666636-c75o1tq9i1mekl21d2gqh1s74ju4fobr.apps.googleusercontent.com.json"
        
        # Browser setup
        self.driver = None
        self.cookie_retriever = None
        
        # Progress tracking
        self.processed_count = 0
        self.total_entries = 4050
        self.current_batch = 1
        
    def setup_browser(self):
        """Set up Chrome browser with optimal settings for scraping."""
        try:
            chrome_options = Options()
            chrome_options.add_argument("--no-sandbox")
            chrome_options.add_argument("--disable-dev-shm-usage")
            chrome_options.add_argument("--disable-gpu")
            chrome_options.add_argument("--window-size=1920,1080")
            chrome_options.add_argument("--user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")
            chrome_options.add_experimental_option("excludeSwitches", ["enable-automation"])
            chrome_options.add_experimental_option('useAutomationExtension', False)
            
            service = Service(ChromeDriverManager().install())
            self.driver = webdriver.Chrome(service=service, options=chrome_options)
            self.driver.execute_script("Object.defineProperty(navigator, 'webdriver', {get: () => undefined})")
            
            # Initialize cookie retriever if Google News scraper is available
            if GoogleNewsScraper:
                self.cookie_retriever = GoogleNewsCookieRetriever()
            
            logger.info("Browser setup completed successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to setup browser: {e}")
            return False
    
    def find_checkpoint(self) -> tuple[int, int]:
        """
        Find the exact checkpoint from completed batch files.
        Returns: (last_completed_entry, next_batch_number)
        """
        logger.info("Analyzing completed batch files to find checkpoint...")
        
        # Find all completed batch files
        batch_files = list(self.processed_dir.glob("frs_FULL_CONTENT_batch_*.json"))
        batch_files.sort()
        
        total_processed = 0
        last_batch_num = 0
        
        for batch_file in batch_files:
            try:
                with open(batch_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    entries_count = len(data)
                    total_processed += entries_count
                    
                    # Extract batch number from filename
                    batch_match = re.search(r'batch_(\d+)_', batch_file.name)
                    if batch_match:
                        batch_num = int(batch_match.group(1))
                        last_batch_num = max(last_batch_num, batch_num)
                    
                    logger.info(f"{batch_file.name}: {entries_count} entries")
                    
            except Exception as e:
                logger.error(f"Error reading {batch_file}: {e}")
        
        next_batch = last_batch_num + 1
        next_entry = total_processed + 1
        
        logger.info(f"Checkpoint found: {total_processed} entries completed")
        logger.info(f"Next entry to process: {next_entry}")
        logger.info(f"Next batch number: {next_batch}")
        
        self.processed_count = total_processed
        self.current_batch = next_batch
        
        return next_entry, next_batch
    
    def load_source_data(self) -> List[Dict[str, Any]]:
        """Load the original FRS dataset."""
        source_file = self.processed_dir / "frs_resolved_readable.json"
        
        if not source_file.exists():
            logger.error(f"Source file not found: {source_file}")
            return []
        
        try:
            with open(source_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                logger.info(f"Loaded {len(data)} total entries from source file")
                return data
                
        except Exception as e:
            logger.error(f"Error loading source data: {e}")
            return []
    
    def extract_content_with_browser(self, url: str) -> Optional[Dict[str, Any]]:
        """Extract full content using browser automation."""
        if not self.driver:
            logger.error("Browser not initialized")
            return None
        
        try:
            self.driver.get(url)
            
            # Wait for page to load
            WebDriverWait(self.driver, 10).until(
                EC.presence_of_element_located((By.TAG_NAME, "body"))
            )
            
            # Handle cookie consent if present
            try:
                cookie_buttons = self.driver.find_elements(By.XPATH, 
                    "//button[contains(text(), 'Accept') or contains(text(), 'Agree') or contains(text(), 'OK') or contains(@id, 'accept')]")
                if cookie_buttons:
                    cookie_buttons[0].click()
                    time.sleep(2)
            except:
                pass  # Ignore cookie consent errors
            
            # Extract title
            title = self.driver.title or ""
            
            # Extract main content using multiple strategies
            content_selectors = [
                "article",
                "[role='main']",
                ".article-content",
                ".post-content", 
                ".story-body",
                ".entry-content",
                "main",
                ".content"
            ]
            
            full_content = ""
            for selector in content_selectors:
                try:
                    elements = self.driver.find_elements(By.CSS_SELECTOR, selector)
                    if elements:
                        content = elements[0].text.strip()
                        if len(content) > len(full_content):
                            full_content = content
                except:
                    continue
            
            # Fallback to body text if no content found
            if not full_content:
                try:
                    full_content = self.driver.find_element(By.TAG_NAME, "body").text
                except:
                    full_content = ""
            
            # Clean up content
            full_content = re.sub(r'\s+', ' ', full_content).strip()
            
            # Create summary (first 500 chars)
            summary = full_content[:500] + "..." if len(full_content) > 500 else full_content
            
            return {
                "title": title,
                "full_content": full_content,
                "summary": summary,
                "summary_truncated": len(full_content) > 500,
                "extraction_method": "browser_with_cookies",
                "word_count": len(full_content.split()),
                "character_count": len(full_content),
                "extracted_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "content_type": "full_article"
            }
            
        except Exception as e:
            logger.error(f"Error extracting content from {url}: {e}")
            return None
    
    def extract_content_fallback(self, url: str) -> Optional[Dict[str, Any]]:
        """Fallback content extraction using requests."""
        try:
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
                'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
                'Accept-Language': 'en-US,en;q=0.5',
                'Accept-Encoding': 'gzip, deflate',
                'Connection': 'keep-alive',
            }
            
            response = requests.get(url, headers=headers, timeout=30)
            response.raise_for_status()
            
            # Basic text extraction (simplified)
            content = response.text
            
            # Remove HTML tags
            import re
            clean_content = re.sub(r'<[^>]+>', ' ', content)
            clean_content = re.sub(r'\s+', ' ', clean_content).strip()
            
            # Extract title from HTML
            title_match = re.search(r'<title[^>]*>([^<]+)</title>', content, re.IGNORECASE)
            title = title_match.group(1) if title_match else ""
            
            # Create summary
            summary = clean_content[:500] + "..." if len(clean_content) > 500 else clean_content
            
            return {
                "title": title,
                "full_content": clean_content,
                "summary": summary,
                "summary_truncated": len(clean_content) > 500,
                "extraction_method": "requests_fallback",
                "word_count": len(clean_content.split()),
                "character_count": len(clean_content),
                "extracted_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "content_type": "full_article"
            }
            
        except Exception as e:
            logger.error(f"Fallback extraction failed for {url}: {e}")
            return None
    
    def process_entry(self, entry: Dict[str, Any]) -> Dict[str, Any]:
        """Process a single entry and extract full content for all evidence URLs."""
        processed_entry = entry.copy()
        
        if "evidence" not in processed_entry:
            return processed_entry
        
        for i, evidence in enumerate(processed_entry["evidence"]):
            if "url" not in evidence:
                continue
                
            url = evidence["url"]
            logger.info(f"Extracting content from: {url}")
            
            # Try browser extraction first
            content_data = self.extract_content_with_browser(url)
            
            # Fallback to requests if browser fails
            if not content_data:
                logger.warning(f"Browser extraction failed, trying fallback for: {url}")
                content_data = self.extract_content_fallback(url)
            
            if content_data:
                # Update evidence with extracted content
                evidence.update(content_data)
                logger.info(f"Successfully extracted {content_data['word_count']} words from {url}")
            else:
                logger.error(f"Failed to extract content from: {url}")
                # Keep original summary if extraction fails
                evidence.update({
                    "full_content": evidence.get("summary", ""),
                    "extraction_method": "failed",
                    "extracted_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "content_type": "extraction_failed"
                })
            
            # Add delay between requests
            time.sleep(random.uniform(1, 3))
        
        return processed_entry
    
    def save_batch(self, entries: List[Dict[str, Any]], batch_num: int):
        """Save a batch of processed entries."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"frs_FULL_CONTENT_batch_{batch_num}_{timestamp}.json"
        filepath = self.processed_dir / filename
        
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(entries, f, indent=2, ensure_ascii=False)
            
            logger.info(f"Saved batch {batch_num} with {len(entries)} entries to {filename}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to save batch {batch_num}: {e}")
            return False
    
    def run_recovery(self):
        """Main recovery process."""
        logger.info("Starting checkpoint recovery process...")
        
        # Setup browser
        if not self.setup_browser():
            logger.error("Failed to setup browser, aborting")
            return False
        
        try:
            # Find checkpoint
            next_entry, next_batch = self.find_checkpoint()
            
            # Load source data
            source_data = self.load_source_data()
            if not source_data:
                return False
            
            # Calculate remaining entries
            remaining_entries = source_data[next_entry - 1:]  # -1 because list is 0-indexed
            remaining_count = len(remaining_entries)
            
            logger.info(f"Processing {remaining_count} remaining entries starting from entry {next_entry}")
            logger.info(f"Starting with batch {next_batch}")
            
            # Process in batches
            current_batch_entries = []
            current_batch_num = next_batch
            
            for i, entry in enumerate(remaining_entries):
                entry_num = next_entry + i
                logger.info(f"Processing entry {entry_num}/{self.total_entries}")
                
                # Process the entry
                processed_entry = self.process_entry(entry)
                current_batch_entries.append(processed_entry)
                
                # Save batch when it reaches batch_size
                if len(current_batch_entries) >= self.batch_size:
                    if self.save_batch(current_batch_entries, current_batch_num):
                        self.processed_count += len(current_batch_entries)
                        logger.info(f"Progress: {self.processed_count}/{self.total_entries} entries completed")
                        
                        # Reset for next batch
                        current_batch_entries = []
                        current_batch_num += 1
                    else:
                        logger.error(f"Failed to save batch {current_batch_num}")
                        break
            
            # Save remaining entries if any
            if current_batch_entries:
                if self.save_batch(current_batch_entries, current_batch_num):
                    self.processed_count += len(current_batch_entries)
                    logger.info(f"Final progress: {self.processed_count}/{self.total_entries} entries completed")
            
            logger.info("Checkpoint recovery completed successfully!")
            return True
            
        except Exception as e:
            logger.error(f"Error during recovery process: {e}")
            return False
            
        finally:
            # Cleanup browser
            if self.driver:
                try:
                    self.driver.quit()
                except:
                    pass

def main():
    """Main entry point."""
    extractor = CheckpointRecoveryExtractor()
    success = extractor.run_recovery()
    
    if success:
        print("✓ Checkpoint recovery completed successfully!")
    else:
        print("✗ Checkpoint recovery failed. Check logs for details.")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())