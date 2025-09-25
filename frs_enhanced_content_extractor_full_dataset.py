#!/usr/bin/env python3
"""
Enhanced FRS Content Extractor - Full Dataset Production Version
Extracts full article content from FRS dataset evidence URLs by properly handling
Google News redirects and consent pages. Processes all 562 entries.
"""

import json
import requests
import time
import logging
import sys
from datetime import datetime
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import TimeoutException, WebDriverException
from bs4 import BeautifulSoup
import os

class UnicodeStreamHandler(logging.StreamHandler):
    """Custom stream handler to properly handle Unicode characters on Windows."""
    def emit(self, record):
        try:
            msg = self.format(record)
            stream = self.stream
            # Replace problematic Unicode characters with safe alternatives
            safe_msg = msg.replace('✓', '[SUCCESS]').replace('✗', '[ERROR]').replace('→', '->')
            stream.write(safe_msg + self.terminator)
            self.flush()
        except Exception:
            self.handleError(record)

# Set up Unicode-safe logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
handler = UnicodeStreamHandler(sys.stdout)
formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
handler.setFormatter(formatter)
logger.addHandler(handler)

class EnhancedContentExtractor:
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
        })
        self.driver = None
        
    def setup_selenium(self):
        """Set up Selenium WebDriver with enhanced options for consent handling."""
        try:
            chrome_options = Options()
            chrome_options.add_argument('--headless')
            chrome_options.add_argument('--no-sandbox')
            chrome_options.add_argument('--disable-dev-shm-usage')
            chrome_options.add_argument('--disable-gpu')
            chrome_options.add_argument('--window-size=1920,1080')
            chrome_options.add_argument('--user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36')
            # Additional options for better content access
            chrome_options.add_argument('--disable-blink-features=AutomationControlled')
            chrome_options.add_experimental_option("excludeSwitches", ["enable-automation"])
            chrome_options.add_experimental_option('useAutomationExtension', False)
            
            self.driver = webdriver.Chrome(options=chrome_options)
            self.driver.execute_script("Object.defineProperty(navigator, 'webdriver', {get: () => undefined})")
            logger.info("Selenium WebDriver initialized successfully")
            return True
        except Exception as e:
            logger.error(f"Failed to initialize Selenium: {e}")
            return False
    
    def handle_google_consent(self):
        """Handle Google consent page by accepting cookies."""
        try:
            # Wait for consent page to load
            time.sleep(2)
            
            # Look for various consent acceptance buttons
            consent_selectors = [
                "button[aria-label='Accept all']",
                "button:contains('Accept all')",
                "button[data-ved*='accept']",
                "#L2AGLb",  # Common Google consent button ID
                "button.VfPpkd-LgbsSe",  # Google Material Design button
                "[jsname='b3VHJd']",  # Google consent accept button
                "button[aria-label='Alle akzeptieren']",  # German version
                "button[aria-label='Accepter tout']",  # French version
            ]
            
            for selector in consent_selectors:
                try:
                    if ":contains(" in selector:
                        # Handle text-based selection
                        buttons = self.driver.find_elements(By.XPATH, f"//button[contains(text(), 'Accept all') or contains(text(), 'Alle akzeptieren') or contains(text(), 'Accepter tout')]")
                        if buttons:
                            buttons[0].click()
                            logger.info("Clicked consent button using text match")
                            time.sleep(3)
                            return True
                    else:
                        element = WebDriverWait(self.driver, 5).until(
                            EC.element_to_be_clickable((By.CSS_SELECTOR, selector))
                        )
                        element.click()
                        logger.info(f"Clicked consent button using selector: {selector}")
                        time.sleep(3)
                        return True
                except (TimeoutException, Exception):
                    continue
            
            # Alternative: Look for any button with "accept" in class or text
            try:
                accept_buttons = self.driver.find_elements(By.XPATH, "//button[contains(@class, 'accept') or contains(text(), 'Accept') or contains(text(), 'accept')]")
                if accept_buttons:
                    accept_buttons[0].click()
                    logger.info("Clicked generic accept button")
                    time.sleep(3)
                    return True
            except Exception:
                pass
            
            logger.warning("Could not find consent acceptance button")
            return False
            
        except Exception as e:
            logger.error(f"Error handling Google consent: {e}")
            return False
    
    def extract_with_selenium(self, url, max_retries=3):
        """Extract content using Selenium with consent handling."""
        if not self.driver:
            if not self.setup_selenium():
                return None, None, "selenium_init_failed"
        
        for attempt in range(max_retries):
            try:
                logger.info(f"Selenium attempt {attempt + 1} for URL: {url}")
                self.driver.get(url)
                
                # Check if we're on a consent page
                time.sleep(3)
                current_url = self.driver.current_url
                
                if "consent.google.com" in current_url or "cookies" in self.driver.page_source.lower()[:1000]:
                    logger.info("Detected consent page, attempting to accept cookies")
                    if self.handle_google_consent():
                        # Wait for redirect to actual content
                        WebDriverWait(self.driver, 10).until(
                            lambda driver: "consent.google.com" not in driver.current_url
                        )
                        time.sleep(2)
                        logger.info(f"Redirected to: {self.driver.current_url}")
                    else:
                        logger.warning("Failed to handle consent page")
                
                # Extract content after consent handling
                soup = BeautifulSoup(self.driver.page_source, 'html.parser')
                
                # Remove unwanted elements
                for element in soup(["script", "style", "nav", "footer", "header", "aside", "iframe"]):
                    element.decompose()
                
                # Extract main content
                content_selectors = [
                    'article', 'main', '.article-content', '.post-content', 
                    '.entry-content', '.content', '#content', '.story-body',
                    '.article-body', '.post-body', '[role="main"]', '.main-content'
                ]
                
                content_text = ""
                for selector in content_selectors:
                    elements = soup.select(selector)
                    if elements:
                        content_text = ' '.join([elem.get_text(strip=True) for elem in elements])
                        break
                
                # Fallback: extract from body
                if not content_text or len(content_text) < 200:
                    content_text = soup.get_text(strip=True)
                
                # Clean and filter content
                lines = [line.strip() for line in content_text.split('\n') if line.strip()]
                content_text = ' '.join(lines)
                
                # Filter out cookie/consent text patterns
                consent_patterns = [
                    "Before you continue to Google",
                    "We use cookies and data to",
                    "Accept all",
                    "Reject all", 
                    "Privacy Terms",
                    "Privacy Policy",
                    "Terms of Service",
                    "Non-personalized content is influenced",
                    "Personalized content and ads can also include"
                ]
                
                # If content is mostly consent text, try alternative extraction
                consent_ratio = sum(1 for pattern in consent_patterns if pattern in content_text) / len(consent_patterns)
                if consent_ratio > 0.3 or len(content_text) < 500:
                    logger.warning(f"Content appears to be mostly consent text (ratio: {consent_ratio:.2f})")
                    # Try to find actual article content in deeper elements
                    for tag in ['p', 'div']:
                        paragraphs = soup.find_all(tag)
                        article_paragraphs = []
                        for p in paragraphs:
                            text = p.get_text(strip=True)
                            if (len(text) > 50 and 
                                not any(pattern in text for pattern in consent_patterns[:5]) and
                                not text.isdigit()):
                                article_paragraphs.append(text)
                        
                        if len(article_paragraphs) >= 3:
                            content_text = ' '.join(article_paragraphs)
                            break
                
                word_count = len(content_text.split())
                final_url = self.driver.current_url
                
                if word_count > 100:  # Minimum threshold for valid content
                    logger.info(f"[SUCCESS] Extracted {word_count} words from {final_url}")
                    return content_text, final_url, "selenium"
                else:
                    logger.warning(f"Extracted content too short ({word_count} words), retrying...")
                    
            except Exception as e:
                logger.error(f"Selenium attempt {attempt + 1} failed: {e}")
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)  # Exponential backoff
        
        return None, None, "selenium_failed"
    
    def extract_with_requests(self, url):
        """Fallback: Extract content using requests."""
        try:
            response = self.session.get(url, timeout=30, allow_redirects=True)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.text, 'html.parser')
            
            # Remove unwanted elements
            for element in soup(["script", "style", "nav", "footer", "header", "aside"]):
                element.decompose()
            
            content_text = soup.get_text(strip=True)
            lines = [line.strip() for line in content_text.split('\n') if line.strip()]
            content_text = ' '.join(lines)
            
            word_count = len(content_text.split())
            
            if word_count > 100:
                logger.info(f"[SUCCESS] Extracted {word_count} words using requests")
                return content_text, response.url, "requests"
            else:
                logger.warning(f"Requests extraction yielded only {word_count} words")
                return None, None, "requests_insufficient"
                
        except Exception as e:
            logger.error(f"Requests extraction failed: {e}")
            return None, None, "requests_failed"
    
    def extract_content(self, url):
        """Main extraction method with multiple strategies."""
        logger.info(f"Extracting content from: {url}")
        
        # Strategy 1: Try Selenium first for Google News URLs
        if "news.google.com" in url:
            content, final_url, method = self.extract_with_selenium(url)
            if content and len(content.split()) > 200:  # Higher threshold for Google News
                return {
                    'summary': content,
                    'word_count': len(content.split()),
                    'character_count': len(content),
                    'extraction_method': method,
                    'resolved_url': final_url,
                    'extraction_timestamp': datetime.now().isoformat()
                }
        
        # Strategy 2: Try requests as fallback
        content, final_url, method = self.extract_with_requests(url)
        if content:
            return {
                'summary': content,
                'word_count': len(content.split()),
                'character_count': len(content),
                'extraction_method': method,
                'resolved_url': final_url,
                'extraction_timestamp': datetime.now().isoformat()
            }
        
        # Strategy 3: Last attempt with Selenium if not already tried
        if "news.google.com" not in url:
            content, final_url, method = self.extract_with_selenium(url)
            if content:
                return {
                    'summary': content,
                    'word_count': len(content.split()),
                    'character_count': len(content),
                    'extraction_method': method,
                    'resolved_url': final_url,
                    'extraction_timestamp': datetime.now().isoformat()
                }
        
        logger.error(f"All extraction methods failed for: {url}")
        return {
            'summary': None,
            'word_count': 0,
            'character_count': 0,
            'extraction_method': 'failed',
            'resolved_url': url,
            'extraction_timestamp': datetime.now().isoformat()
        }
    
    def close(self):
        """Clean up resources."""
        if self.driver:
            try:
                self.driver.quit()
                logger.info("Selenium WebDriver closed")
            except Exception as e:
                logger.error(f"Error closing WebDriver: {e}")

def main():
    # Load the FRS dataset
    input_file = r"c:\Users\paree\Documents\Thesis\foreal\frs\data\processed\frs_resolved_readable.json"
    
    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        logger.info(f"Loaded {len(data)} entries from FRS dataset")
    except Exception as e:
        logger.error(f"Failed to load dataset: {e}")
        return
    
    # Initialize extractor
    extractor = EnhancedContentExtractor()
    
    # Progress tracking
    progress_file = f"frs_enhanced_full_progress_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    processed_count = 0
    batch_size = 25  # Save progress every 25 entries
    
    logger.info(f"Starting full dataset processing: {len(data)} entries")
    logger.info(f"Progress will be saved every {batch_size} entries to: {progress_file}")
    
    try:
        for i, entry in enumerate(data):
            logger.info(f"\n--- Processing entry {i+1}/{len(data)} ---")
            
            if 'evidence' not in entry or not entry['evidence']:
                logger.warning(f"Entry {i+1} has no evidence, skipping")
                continue
            
            # Process each evidence URL
            evidence_processed = 0
            for j, evidence in enumerate(entry['evidence']):
                if 'url' not in evidence:
                    continue
                
                url = evidence['url']
                logger.info(f"Processing evidence {j+1}/{len(entry['evidence'])}: {url}")
                
                # Extract content
                result = extractor.extract_content(url)
                
                # Update evidence with extracted content
                evidence.update(result)
                evidence['original_summary'] = evidence.get('summary_llm', evidence.get('summary', ''))
                
                # Log result
                if result['word_count'] > 0:
                    logger.info(f"[SUCCESS] Extracted {result['word_count']} words from {url}")
                    evidence_processed += 1
                else:
                    logger.error(f"[ERROR] Failed to extract content from {url}")
                
                # Small delay between requests
                time.sleep(1)
            
            processed_count += 1
            logger.info(f"Completed entry {i+1}: processed {evidence_processed}/{len(entry['evidence'])} evidence URLs")
            
            # Save progress every batch_size entries
            if processed_count % batch_size == 0:
                try:
                    with open(progress_file, 'w', encoding='utf-8') as f:
                        json.dump(data[:i+1], f, indent=2, ensure_ascii=False)
                    logger.info(f"Progress saved: {processed_count} entries completed")
                except Exception as e:
                    logger.error(f"Failed to save progress: {e}")
            
            # Continue processing all entries
    
    except KeyboardInterrupt:
        logger.info("Processing interrupted by user")
    except Exception as e:
        logger.error(f"Unexpected error during processing: {e}")
    finally:
        # Final save
        try:
            final_output_file = f"frs_enhanced_full_complete_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            with open(final_output_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            logger.info(f"Final complete dataset saved to: {final_output_file}")
        except Exception as e:
            logger.error(f"Failed to save final dataset: {e}")
        
        # Clean up
        extractor.close()
        logger.info(f"Processing completed. Processed {processed_count} entries total.")

if __name__ == "__main__":
    main()