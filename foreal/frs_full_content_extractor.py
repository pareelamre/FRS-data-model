#!/usr/bin/env python3
"""
FRS Full Content Extractor

This script processes the original FRS dataset (562 entries) and extracts full content
from all evidence URLs, replacing the summary fields with complete article content.

Features:
- Processes frs_resolved_readable.json with 562 entries
- Extracts full content from all evidence URLs per entry
- Robust web scraping with multiple fallback methods
- Progress tracking and incremental saves every 25 entries
- Comprehensive error handling and retry logic
- Integration with Google News scraper for enhanced extraction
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

# Selenium imports for robust web scraping
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import TimeoutException, WebDriverException
from webdriver_manager.chrome import ChromeDriverManager

# BeautifulSoup for HTML parsing
from bs4 import BeautifulSoup

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('frs_full_content_extraction.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class FRSFullContentExtractor:
    """Full content extractor for FRS dataset evidence URLs."""
    
    def __init__(self):
        self.batch_size = 25  # Save progress every 25 entries
        self.base_dir = Path(r"C:\Users\paree\Documents\Thesis\foreal")
        self.processed_dir = self.base_dir / "frs" / "data" / "processed"
        self.source_file = self.processed_dir / "frs_resolved_readable.json"
        self.google_credentials = r"C:\Users\paree\Documents\Thesis\client_secret_664177666636-c75o1tq9i1mekl21d2gqh1s74ju4fobr.apps.googleusercontent.com.json"
        
        # Browser setup
        self.driver = None
        
        # Progress tracking
        self.processed_count = 0
        self.total_entries = 0
        self.current_batch = 1
        self.urls_processed = 0
        self.urls_successful = 0
        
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
            chrome_options.add_argument("--disable-blink-features=AutomationControlled")
            
            service = Service(ChromeDriverManager().install())
            self.driver = webdriver.Chrome(service=service, options=chrome_options)
            self.driver.execute_script("Object.defineProperty(navigator, 'webdriver', {get: () => undefined})")
            
            logger.info("Browser setup completed successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to setup browser: {e}")
            return False
    
    def find_existing_progress(self) -> int:
        """Find the last saved batch to resume processing."""
        batch_files = list(self.processed_dir.glob("frs_FULL_CONTENT_final_batch_*.json"))
        
        if not batch_files:
            logger.info("No existing progress found, starting from beginning")
            return 0
        
        # Find the highest batch number
        max_batch = 0
        max_entries = 0
        
        for batch_file in batch_files:
            try:
                batch_match = re.search(r'batch_(\d+)_', batch_file.name)
                if batch_match:
                    batch_num = int(batch_match.group(1))
                    
                    with open(batch_file, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                        entries_count = len(data)
                        
                    if batch_num > max_batch:
                        max_batch = batch_num
                        max_entries = batch_num * self.batch_size
                        
                    logger.info(f"Found existing batch {batch_num} with {entries_count} entries")
                    
            except Exception as e:
                logger.error(f"Error reading {batch_file}: {e}")
        
        logger.info(f"Resuming from entry {max_entries + 1}")
        self.current_batch = max_batch + 1
        return max_entries
    
    def load_source_data(self) -> List[Dict[str, Any]]:
        """Load the original FRS dataset."""
        if not self.source_file.exists():
            logger.error(f"Source file not found: {self.source_file}")
            return []
        
        try:
            with open(self.source_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                self.total_entries = len(data)
                logger.info(f"Loaded {self.total_entries} entries from source file")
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
            WebDriverWait(self.driver, 15).until(
                EC.presence_of_element_located((By.TAG_NAME, "body"))
            )
            
            # Handle cookie consent and popups
            self.handle_popups()
            
            # Extract title
            title = self.driver.title or ""
            
            # Extract main content using multiple strategies
            full_content = self.extract_main_content()
            
            # Clean up content
            full_content = re.sub(r'\s+', ' ', full_content).strip()
            
            # Create summary (first 800 chars to match original format)
            summary = full_content[:800] + "..." if len(full_content) > 800 else full_content
            
            result = {
                "title": title,
                "full_content": full_content,
                "summary": summary,
                "summary_truncated": len(full_content) > 800,
                "extraction_method": "browser_selenium",
                "word_count": len(full_content.split()),
                "character_count": len(full_content),
                "extracted_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "content_type": "full_article"
            }
            
            logger.debug(f"Extracted {result['word_count']} words from {url}")
            return result
            
        except Exception as e:
            logger.error(f"Browser extraction failed for {url}: {e}")
            return None
    
    def handle_popups(self):
        """Handle cookie consent and other popups."""
        try:
            # Wait a bit for popups to appear
            time.sleep(2)
            
            # Common cookie consent button selectors
            cookie_selectors = [
                "//button[contains(text(), 'Accept')]",
                "//button[contains(text(), 'Agree')]", 
                "//button[contains(text(), 'OK')]",
                "//button[contains(text(), 'Got it')]",
                "//button[contains(@id, 'accept')]",
                "//button[contains(@class, 'accept')]",
                "//button[contains(@class, 'consent')]",
                "//*[contains(@class, 'cookie')]//button",
                "//button[contains(text(), 'Allow all')]",
                "//button[contains(text(), 'Continue')]"
            ]
            
            for selector in cookie_selectors:
                try:
                    buttons = self.driver.find_elements(By.XPATH, selector)
                    if buttons:
                        buttons[0].click()
                        time.sleep(1)
                        break
                except:
                    continue
                    
        except Exception as e:
            logger.debug(f"Popup handling failed: {e}")
    
    def extract_main_content(self) -> str:
        """Extract main content using multiple strategies."""
        content_strategies = [
            # Strategy 1: Article tags
            ("article", "tag_name"),
            # Strategy 2: Main content areas
            ("[role='main']", "css"),
            ("main", "tag_name"),
            # Strategy 3: Common content classes
            (".article-content", "css"),
            (".post-content", "css"),
            (".story-body", "css"),
            (".entry-content", "css"),
            (".content", "css"),
            (".article-body", "css"),
            (".post-body", "css"),
            # Strategy 4: News-specific selectors
            (".story-content", "css"),
            (".article-text", "css"),
            (".news-content", "css"),
            # Strategy 5: Generic content areas
            ("#content", "css"),
            ("#main-content", "css"),
            (".main-content", "css")
        ]
        
        best_content = ""
        
        for selector, method in content_strategies:
            try:
                if method == "css":
                    elements = self.driver.find_elements(By.CSS_SELECTOR, selector)
                else:  # tag_name
                    elements = self.driver.find_elements(By.TAG_NAME, selector)
                
                if elements:
                    content = elements[0].text.strip()
                    # Choose the longest content that seems reasonable
                    if len(content) > len(best_content) and len(content) > 100:
                        best_content = content
                        
            except Exception as e:
                logger.debug(f"Content extraction strategy failed for {selector}: {e}")
                continue
        
        # Fallback to body text if no content found
        if not best_content or len(best_content) < 100:
            try:
                best_content = self.driver.find_element(By.TAG_NAME, "body").text
            except:
                best_content = ""
        
        return best_content
    
    def extract_content_with_requests(self, url: str) -> Optional[Dict[str, Any]]:
        """Fallback content extraction using requests and BeautifulSoup."""
        try:
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
                'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
                'Accept-Language': 'en-US,en;q=0.5',
                'Accept-Encoding': 'gzip, deflate',
                'Connection': 'keep-alive',
                'Upgrade-Insecure-Requests': '1'
            }
            
            response = requests.get(url, headers=headers, timeout=30)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Remove script and style elements
            for script in soup(["script", "style", "nav", "header", "footer", "aside"]):
                script.decompose()
            
            # Extract title
            title_tag = soup.find('title')
            title = title_tag.text.strip() if title_tag else ""
            
            # Extract main content using BeautifulSoup
            content_selectors = [
                'article', '[role="main"]', 'main', '.article-content', 
                '.post-content', '.story-body', '.entry-content', '.content',
                '.article-body', '.post-body', '.story-content', '.article-text'
            ]
            
            best_content = ""
            for selector in content_selectors:
                try:
                    element = soup.select_one(selector)
                    if element:
                        content = element.get_text(separator=' ', strip=True)
                        if len(content) > len(best_content):
                            best_content = content
                except:
                    continue
            
            # Fallback to body text
            if not best_content:
                best_content = soup.get_text(separator=' ', strip=True)
            
            # Clean up content
            best_content = re.sub(r'\s+', ' ', best_content).strip()
            
            # Create summary
            summary = best_content[:800] + "..." if len(best_content) > 800 else best_content
            
            result = {
                "title": title,
                "full_content": best_content,
                "summary": summary,
                "summary_truncated": len(best_content) > 800,
                "extraction_method": "requests_beautifulsoup",
                "word_count": len(best_content.split()),
                "character_count": len(best_content),
                "extracted_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "content_type": "full_article"
            }
            
            logger.debug(f"Extracted {result['word_count']} words from {url}")
            return result
            
        except Exception as e:
            logger.error(f"Requests extraction failed for {url}: {e}")
            return None
    
    def process_evidence_url(self, url: str) -> Dict[str, Any]:
        """Process a single evidence URL and extract full content."""
        self.urls_processed += 1
        
        # Try browser extraction first
        content_data = self.extract_content_with_browser(url)
        
        # Fallback to requests if browser fails
        if not content_data or content_data.get('word_count', 0) < 50:
            logger.warning(f"Browser extraction insufficient, trying requests for: {url}")
            fallback_data = self.extract_content_with_requests(url)
            if fallback_data and fallback_data.get('word_count', 0) > content_data.get('word_count', 0):
                content_data = fallback_data
        
        if content_data and content_data.get('word_count', 0) > 10:
            self.urls_successful += 1
            logger.info(f"✓ Extracted {content_data['word_count']} words from {url}")
            return content_data
        else:
            logger.error(f"✗ Failed to extract meaningful content from: {url}")
            return {
                "extraction_method": "failed",
                "extracted_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "content_type": "extraction_failed",
                "error": "Insufficient content extracted"
            }
    
    def process_entry(self, entry: Dict[str, Any]) -> Dict[str, Any]:
        """Process a single entry and extract full content for all evidence URLs."""
        processed_entry = entry.copy()
        
        if "evidence" not in processed_entry:
            return processed_entry
        
        logger.info(f"Processing entry with {len(processed_entry['evidence'])} evidence URLs")
        
        for i, evidence in enumerate(processed_entry["evidence"]):
            if "url" not in evidence:
                continue
                
            url = evidence["url"]
            logger.info(f"  Evidence {i+1}/{len(processed_entry['evidence'])}: {url}")
            
            # Extract content and update evidence
            content_data = self.process_evidence_url(url)
            evidence.update(content_data)
            
            # Add delay between requests
            time.sleep(random.uniform(2, 4))
        
        return processed_entry
    
    def save_batch(self, entries: List[Dict[str, Any]], batch_num: int):
        """Save a batch of processed entries."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"frs_FULL_CONTENT_final_batch_{batch_num}_{timestamp}.json"
        filepath = self.processed_dir / filename
        
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(entries, f, indent=2, ensure_ascii=False)
            
            logger.info(f"✓ Saved batch {batch_num} with {len(entries)} entries to {filename}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to save batch {batch_num}: {e}")
            return False
    
    def save_final_dataset(self, all_entries: List[Dict[str, Any]]):
        """Save the complete processed dataset."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"frs_FULL_CONTENT_complete_{timestamp}.json"
        filepath = self.processed_dir / filename
        
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(all_entries, f, indent=2, ensure_ascii=False)
            
            logger.info(f"✓ Saved complete dataset with {len(all_entries)} entries to {filename}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to save complete dataset: {e}")
            return False
    
    def run_extraction(self):
        """Main extraction process."""
        logger.info("Starting FRS full content extraction...")
        
        # Setup browser
        if not self.setup_browser():
            logger.error("Failed to setup browser, aborting")
            return False
        
        try:
            # Load source data
            source_data = self.load_source_data()
            if not source_data:
                return False
            
            # Find existing progress
            start_index = self.find_existing_progress()
            remaining_entries = source_data[start_index:]
            
            logger.info(f"Processing {len(remaining_entries)} entries starting from entry {start_index + 1}")
            logger.info(f"Total entries in dataset: {self.total_entries}")
            
            # Process in batches
            current_batch_entries = []
            all_processed_entries = source_data[:start_index]  # Include already processed entries
            
            for i, entry in enumerate(remaining_entries):
                entry_num = start_index + i + 1
                logger.info(f"\n=== Processing Entry {entry_num}/{self.total_entries} ===")
                
                # Process the entry
                processed_entry = self.process_entry(entry)
                current_batch_entries.append(processed_entry)
                all_processed_entries.append(processed_entry)
                
                # Save batch when it reaches batch_size
                if len(current_batch_entries) >= self.batch_size:
                    if self.save_batch(current_batch_entries, self.current_batch):
                        self.processed_count += len(current_batch_entries)
                        
                        # Print progress statistics
                        success_rate = (self.urls_successful / max(self.urls_processed, 1)) * 100
                        logger.info(f"\n--- Batch {self.current_batch} Complete ---")
                        logger.info(f"Entries processed: {self.processed_count + start_index}/{self.total_entries}")
                        logger.info(f"URLs processed: {self.urls_processed}")
                        logger.info(f"URLs successful: {self.urls_successful} ({success_rate:.1f}%)")
                        
                        # Reset for next batch
                        current_batch_entries = []
                        self.current_batch += 1
                    else:
                        logger.error(f"Failed to save batch {self.current_batch}")
                        break
            
            # Save remaining entries if any
            if current_batch_entries:
                if self.save_batch(current_batch_entries, self.current_batch):
                    self.processed_count += len(current_batch_entries)
                    all_processed_entries.extend(current_batch_entries)
            
            # Save complete dataset
            if all_processed_entries:
                self.save_final_dataset(all_processed_entries)
            
            # Final statistics
            final_success_rate = (self.urls_successful / max(self.urls_processed, 1)) * 100
            logger.info(f"\n=== EXTRACTION COMPLETE ===")
            logger.info(f"Total entries processed: {len(all_processed_entries)}")
            logger.info(f"Total URLs processed: {self.urls_processed}")
            logger.info(f"Total URLs successful: {self.urls_successful} ({final_success_rate:.1f}%)")
            
            return True
            
        except Exception as e:
            logger.error(f"Error during extraction process: {e}")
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
    extractor = FRSFullContentExtractor()
    success = extractor.run_extraction()
    
    if success:
        print("✓ FRS full content extraction completed successfully!")
    else:
        print("✗ FRS full content extraction failed. Check logs for details.")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())