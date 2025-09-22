#!/usr/bin/env python3
"""
Manual-assisted browser resolver - shows browser so user can click through redirects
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

class ManualAssistedResolver:
    def __init__(self):
        """Initialize with visible browser for manual assistance"""
        self.options = Options()
        # Do NOT use headless mode - we want to see the browser
        # self.options.add_argument('--headless')  # COMMENTED OUT
        
        # Keep essential options
        self.options.add_argument('--no-sandbox')
        self.options.add_argument('--disable-dev-shm-usage')
        self.options.add_argument('--window-size=1200,800')
        self.options.add_argument('--user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36')
        
        self.driver = None
        self.processed_count = 0
        self.success_count = 0
        self.failed_count = 0
    
    def start_browser(self):
        """Start visible browser"""
        try:
            service = Service(ChromeDriverManager().install())
            self.driver = webdriver.Chrome(service=service, options=self.options)
            self.driver.set_page_load_timeout(30)
            logger.info("Browser started successfully (visible mode)")
            return True
        except Exception as e:
            logger.error(f"Failed to start browser: {e}")
            return False
    
    def process_urls_manually(self, input_file, max_urls=10):
        """Process URLs with manual assistance"""
        
        if not self.start_browser():
            return
        
        try:
            # Load data
            with open(input_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # Find Google News URLs
            google_urls = []
            for entry_idx, entry in enumerate(data):
                evidence = entry.get('evidence', [])
                for evidence_idx, item in enumerate(evidence):
                    url = item.get('url', '')
                    if url and 'news.google.com' in url:
                        google_urls.append({
                            'entry_idx': entry_idx,
                            'evidence_idx': evidence_idx,
                            'url': url
                        })
            
            print(f"\nFound {len(google_urls)} Google News URLs")
            print(f"Processing first {max_urls} URLs with manual assistance")
            print("=" * 80)
            
            results = []
            
            for i in range(min(max_urls, len(google_urls))):
                url_info = google_urls[i]
                original_url = url_info['url']
                
                print(f"\n[{i+1}/{max_urls}] Processing URL...")
                print(f"Original: {original_url}")
                print("-" * 80)
                
                # Navigate to the URL
                try:
                    self.driver.get(original_url)
                    print("✓ Navigated to Google News URL")
                    
                    # Wait for user to manually navigate
                    print("\nINSTRUCTIONS:")
                    print("1. Look at the browser window that just opened")
                    print("2. Click through any consent/privacy dialogs")
                    print("3. Click on the article link to get to the final URL")
                    print("4. Wait for the page to fully load")
                    print("5. Press ENTER when you reach the final article page")
                    
                    input("Press ENTER when you've reached the final article URL...")
                    
                    # Get the final URL
                    final_url = self.driver.current_url
                    print(f"Final URL: {final_url}")
                    
                    # Check if resolution was successful
                    if 'news.google.com' not in final_url and final_url != original_url:
                        self.success_count += 1
                        print("✓ SUCCESS: URL resolved to actual article!")
                        
                        # Update the data
                        data[url_info['entry_idx']]['evidence'][url_info['evidence_idx']]['url'] = final_url
                        
                        results.append({
                            'index': i + 1,
                            'original': original_url,
                            'resolved': final_url,
                            'status': 'success'
                        })
                    else:
                        self.failed_count += 1
                        print("✗ FAILED: Still on Google News or unchanged")
                        
                        results.append({
                            'index': i + 1,
                            'original': original_url,
                            'resolved': final_url,
                            'status': 'failed'
                        })
                    
                    self.processed_count += 1
                    
                    # Ask if user wants to continue
                    if i < max_urls - 1:
                        continue_choice = input(f"\nContinue to next URL? (y/n): ").lower().strip()
                        if continue_choice != 'y':
                            break
                
                except Exception as e:
                    print(f"Error processing URL: {e}")
                    self.failed_count += 1
                    results.append({
                        'index': i + 1,
                        'original': original_url,
                        'resolved': original_url,
                        'status': 'error',
                        'error': str(e)
                    })
                    self.processed_count += 1
            
            # Save results
            output_file = f"manual_resolution_results_{max_urls}.json"
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump({
                    'summary': {
                        'processed': self.processed_count,
                        'successful': self.success_count,
                        'failed': self.failed_count,
                        'success_rate': f"{(self.success_count/self.processed_count*100):.1f}%" if self.processed_count > 0 else "0%"
                    },
                    'results': results
                }, f, indent=2, ensure_ascii=False)
            
            # Save updated data if any successes
            if self.success_count > 0:
                updated_data_file = f"frs_resolved_manual_updated_{max_urls}.json"
                with open(updated_data_file, 'w', encoding='utf-8') as f:
                    json.dump(data, f, indent=2, ensure_ascii=False)
                print(f"✓ Updated data saved to: {updated_data_file}")
            
            # Print summary
            print("\n" + "=" * 80)
            print("MANUAL RESOLUTION SUMMARY")
            print(f"Total processed: {self.processed_count}")
            print(f"Successful: {self.success_count}")
            print(f"Failed: {self.failed_count}")
            print(f"Success rate: {(self.success_count/self.processed_count*100):.1f}%" if self.processed_count > 0 else "0%")
            print(f"Results saved to: {output_file}")
            print("=" * 80)
            
        except KeyboardInterrupt:
            print("\nProcess interrupted by user")
        except Exception as e:
            print(f"Error: {e}")
        finally:
            self.close_browser()
    
    def close_browser(self):
        """Close browser"""
        if self.driver:
            try:
                self.driver.quit()
            except:
                pass
            self.driver = None
            print("Browser closed")

def main():
    """Main function"""
    from pathlib import Path
    base_dir = Path(__file__).parent
    input_file = base_dir / "frs" / "data" / "processed" / "frs_resolved_readable.json"
    max_urls = 10  # Process 10 URLs
    
    print("Manual-Assisted URL Resolution")
    print("=" * 40)
    print(f"Input file: {input_file}")
    print(f"URLs to process: {max_urls}")
    print("\nThis will open a browser window for you to manually navigate through redirects.")
    
    resolver = ManualAssistedResolver()
    resolver.process_urls_manually(input_file, max_urls)

if __name__ == "__main__":
    main()