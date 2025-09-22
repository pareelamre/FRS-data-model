#!/usr/bin/env python3
"""
Quick test of URL resolution with a larger batch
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

def quick_test_batch(batch_size=20):
    """Quick test with a batch of URLs"""
    
    # Browser setup
    options = Options()
    options.add_argument('--headless')
    options.add_argument('--no-sandbox')
    options.add_argument('--disable-dev-shm-usage')
    options.add_argument('--disable-gpu')
    options.add_argument('--user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36')
    
    # Faster loading
    prefs = {
        "profile.managed_default_content_settings.images": 2,
        "profile.managed_default_content_settings.stylesheets": 2,
    }
    options.add_experimental_option("prefs", prefs)
    
    try:
        service = Service(ChromeDriverManager().install())
        driver = webdriver.Chrome(service=service, options=options)
        driver.set_page_load_timeout(15)
        
        # Load data
        with open('frs/data/processed/frs_resolved_readable.json', 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        print(f"Testing {batch_size} URLs...")
        print("=" * 50)
        
        processed = 0
        successful = 0
        failed = 0
        
        for entry_idx, entry in enumerate(data):
            if processed >= batch_size:
                break
                
            evidence = entry.get('evidence', [])
            for evidence_idx, item in enumerate(evidence):
                if processed >= batch_size:
                    break
                    
                url = item.get('url', '')
                if not url or 'news.google.com' not in url:
                    continue
                
                print(f"\n[{processed + 1}/{batch_size}] Processing...")
                print(f"Original: {url[:80]}...")
                
                try:
                    driver.get(url)
                    time.sleep(2)
                    
                    # Simple consent handling
                    try:
                        consent_buttons = driver.find_elements(By.XPATH, "//button[contains(text(), 'Accept') or contains(text(), 'I agree')]")
                        if consent_buttons:
                            consent_buttons[0].click()
                            time.sleep(1)
                    except:
                        pass
                    
                    final_url = driver.current_url
                    
                    if 'news.google.com' not in final_url:
                        successful += 1
                        print(f"✓ SUCCESS: {final_url[:80]}...")
                    else:
                        failed += 1
                        print(f"✗ FAILED: Still on Google News")
                        
                except Exception as e:
                    failed += 1
                    print(f"✗ ERROR: {str(e)[:60]}...")
                
                processed += 1
                time.sleep(1)  # Rate limiting
        
        success_rate = (successful / processed * 100) if processed > 0 else 0
        
        print(f"\n" + "=" * 50)
        print(f"BATCH TEST RESULTS:")
        print(f"Total processed: {processed}")
        print(f"Successful: {successful}")
        print(f"Failed: {failed}")
        print(f"Success rate: {success_rate:.1f}%")
        
        if success_rate >= 70:
            print(f"\n🎉 Excellent! Ready for bulk processing.")
            return True
        elif success_rate >= 50:
            print(f"\n👍 Good success rate. Can proceed with bulk processing.")
            return True
        else:
            print(f"\n⚠️ Lower success rate. May need manual intervention.")
            return False
            
    except Exception as e:
        print(f"Test failed: {e}")
        return False
    
    finally:
        if 'driver' in locals():
            driver.quit()

if __name__ == "__main__":
    quick_test_batch(20)  # Test 20 URLs