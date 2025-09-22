#!/usr/bin/env python3
"""
Selenium-based browser automation to handle Google News redirects
"""

import json
import time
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

class GoogleNewsResolver:
    def __init__(self, headless=True):
        """Initialize the browser with appropriate settings"""
        self.options = Options()
        
        if headless:
            self.options.add_argument('--headless')
        
        # Common options to avoid detection
        self.options.add_argument('--no-sandbox')
        self.options.add_argument('--disable-dev-shm-usage')
        self.options.add_argument('--disable-gpu')
        self.options.add_argument('--window-size=1920,1080')
        self.options.add_argument('--user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36')
        
        # Disable images and CSS for faster loading
        prefs = {
            "profile.managed_default_content_settings.images": 2,
            "profile.managed_default_content_settings.stylesheets": 2
        }
        self.options.add_experimental_option("prefs", prefs)
        
        self.driver = None
    
    def start_browser(self):
        """Start the browser session"""
        try:
            service = Service(ChromeDriverManager().install())
            self.driver = webdriver.Chrome(service=service, options=self.options)
            self.driver.set_page_load_timeout(30)
            logger.info("Browser started successfully")
            return True
        except Exception as e:
            logger.error(f"Failed to start browser: {e}")
            return False
    
    def resolve_url(self, google_news_url):
        """Resolve a Google News URL to the actual article URL"""
        if not self.driver:
            if not self.start_browser():
                return google_news_url
        
        try:
            logger.info(f"Resolving: {google_news_url[:100]}...")
            
            # Navigate to the URL
            self.driver.get(google_news_url)
            
            # Wait a bit for redirects
            time.sleep(3)
            
            # Check if we need to handle consent
            try:
                # Look for common consent button texts
                consent_buttons = [
                    "I agree", "Accept", "Accept all", "OK", "Continue",
                    "Agree", "Accept cookies", "I accept"
                ]
                
                for button_text in consent_buttons:
                    try:
                        button = WebDriverWait(self.driver, 2).until(
                            EC.element_to_be_clickable((By.XPATH, f"//button[contains(text(), '{button_text}')]"))
                        )
                        button.click()
                        logger.info(f"Clicked consent button: {button_text}")
                        time.sleep(2)
                        break
                    except TimeoutException:
                        continue
            except:
                pass
            
            # Wait for final redirect
            time.sleep(2)
            
            final_url = self.driver.current_url
            
            # If we're still on Google News, try clicking the first article link
            if "news.google.com" in final_url:
                try:
                    # Look for article links
                    article_links = self.driver.find_elements(By.CSS_SELECTOR, "article a, .article a, [data-article] a")
                    if article_links:
                        article_links[0].click()
                        time.sleep(3)
                        final_url = self.driver.current_url
                except:
                    pass
            
            logger.info(f"✓ Resolved to: {final_url}")
            return final_url
            
        except Exception as e:
            logger.error(f"Error resolving URL: {e}")
            return google_news_url
    
    def close_browser(self):
        """Close the browser session"""
        if self.driver:
            self.driver.quit()
            self.driver = None
            logger.info("Browser closed")

def process_urls_with_browser(input_file, output_file, max_urls=10):
    """Process URLs using browser automation"""
    
    resolver = GoogleNewsResolver(headless=False)  # Set to False to see what's happening
    
    try:
        # Load data
        with open(input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        processed_count = 0
        
        for entry in data:
            if processed_count >= max_urls:
                break
                
            evidence = entry.get('evidence', [])
            if not evidence:
                continue
            
            for i, item in enumerate(evidence):
                url = item.get('url', '')
                if not url or 'news.google.com' not in url:
                    continue
                
                print(f"\nProcessing URL {processed_count + 1}/{max_urls}")
                print(f"Original: {url[:100]}...")
                
                resolved_url = resolver.resolve_url(url)
                
                if resolved_url != url:
                    evidence[i]['url'] = resolved_url
                    print(f"✓ Updated to: {resolved_url[:100]}...")
                else:
                    print("✗ No change")
                
                processed_count += 1
                
                if processed_count >= max_urls:
                    break
            
            if processed_count >= max_urls:
                break
        
        # Save results
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        print(f"\n✓ Processed {processed_count} URLs")
        print(f"✓ Results saved to: {output_file}")
        
    finally:
        resolver.close_browser()

if __name__ == "__main__":
    # Test with a small subset first
    process_urls_with_browser(
        "frs/data/processed/frs_resolved_readable.json",
        "frs_resolved_readable_updated.json",
        max_urls=5  # Start with just 5 URLs
    )