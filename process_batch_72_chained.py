#!/usr/bin/env python3
"""
Chain redirect resolver and Playwright content extraction for batch 72
"""

import asyncio
import json
import logging
import subprocess
import sys
from datetime import datetime
from pathlib import Path
import csv
from urllib.parse import urlparse
from playwright.async_api import async_playwright

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class BatchProcessor:
    def __init__(self):
        self.processed_count = 0
        self.failed_count = 0
        self.results = []
        self.redirect_results = {}

    def extract_evidence_urls_from_batch(self, file_path):
        """Extract evidence URLs from batch 72."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            urls = []
            # Handle list format
            for item in data:
                if 'evidence' in item:
                    for evidence in item['evidence']:
                        if 'url' in evidence:
                            urls.append(evidence['url'])
            
            logger.info(f"Extracted {len(urls)} URLs from {file_path}")
            return urls
            
        except Exception as e:
            logger.error(f"Error extracting URLs from {file_path}: {e}")
            return []

    async def resolve_urls_with_redirect_resolver(self, urls, batch_file_path):
        """Use redirect resolver to resolve Google News URLs."""
        logger.info(f"Starting URL resolution for {len(urls)} URLs")
        
        # Create temporary input file
        temp_input = Path("temp_batch_72_urls.json") 
        temp_output = Path("temp_batch_72_redirects.csv")
        
        try:
            # Create JSON structure for redirect resolver
            url_data = []
            for i, url in enumerate(urls):
                url_data.append({"id": i, "url": url})
            
            with open(temp_input, 'w', encoding='utf-8') as f:
                json.dump(url_data, f, indent=2)
            
            # Run redirect resolver
            cmd = [
                sys.executable, 
                "foreal/frs/redirect_resolver.py",
                str(temp_input),
                "-o", str(temp_output),
                "--concurrency", "3",
                "--max-nav-wait", "20",
                "--retries", "1"
            ]
            
            logger.info("Running redirect resolver...")
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=900)  # 15 min timeout
            
            if result.returncode != 0:
                logger.error(f"Redirect resolver failed: {result.stderr}")
                return {}
            
            # Parse results
            redirect_map = {}
            if temp_output.exists():
                with open(temp_output, 'r', encoding='utf-8') as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        original_url = row['original_url']
                        final_url = row['final_url'] if row['status'] == 'OK' else original_url
                        redirect_map[original_url] = final_url
            
            logger.info(f"Resolved {len(redirect_map)} URLs")
            return redirect_map
            
        except subprocess.TimeoutExpired:
            logger.error("Redirect resolver timed out")
            return {}
        except Exception as e:
            logger.error(f"Error running redirect resolver: {e}")
            return {}
        finally:
            # Clean up temp files
            for temp_file in [temp_input, temp_output]:
                try:
                    if temp_file.exists():
                        temp_file.unlink()
                except:
                    pass

    async def extract_content_with_playwright(self, url_map):
        """Extract content using Playwright from resolved URLs."""
        logger.info(f"Starting content extraction for {len(url_map)} URLs")
        
        async with async_playwright() as p:
            browser = await p.chromium.launch(
                headless=True,
                args=[
                    '--no-sandbox',
                    '--disable-setuid-sandbox',
                    '--disable-dev-shm-usage',
                    '--disable-web-security',
                    '--disable-features=VizDisplayCompositor'
                ]
            )
            
            try:
                context = await browser.new_context(
                    user_agent='Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
                    viewport={'width': 1920, 'height': 1080}
                )
                
                page = await context.new_page()
                
                for i, (original_url, final_url) in enumerate(url_map.items(), 1):
                    logger.info(f"Processing URL {i}/{len(url_map)}: {final_url[:80]}...")
                    
                    result = await self.extract_content_from_url(page, original_url, final_url)
                    
                    if result:
                        self.results.append(result)
                        self.processed_count += 1
                        logger.info(f"✅ Success {self.processed_count}/{len(url_map)}: {result['title'][:50]}...")
                    else:
                        self.failed_count += 1
                        logger.warning(f"❌ Failed {self.failed_count}/{len(url_map)}: No content extracted")
                    
                    # Brief pause
                    await asyncio.sleep(1)
                
            finally:
                await browser.close()
        
        return self.results

    async def extract_content_from_url(self, page, original_url, final_url):
        """Extract content from a single URL."""
        try:
            # Navigate to the URL
            response = await page.goto(
                final_url, 
                wait_until='domcontentloaded',
                timeout=30000
            )
            
            if not response or response.status >= 400:
                logger.warning(f"Bad response for {final_url}: {response.status if response else 'No response'}")
                return None

            # Wait for content to load
            await page.wait_for_timeout(2000)

            # Handle consent dialogs
            try:
                consent_selectors = [
                    'button[data-testid="accept-all"]',
                    'button:text("Accept")',
                    'button:text("Accept All")',
                    'button:text("I Accept")',
                    'button:text("Agree")',
                    '[id*="accept"]',
                    '[class*="accept"]',
                    'button[aria-label*="Accept"]'
                ]
                
                for selector in consent_selectors:
                    try:
                        element = await page.wait_for_selector(selector, timeout=3000)
                        if element:
                            await element.click()
                            await page.wait_for_timeout(2000)
                            break
                    except:
                        continue
            except:
                pass

            # Get page title
            title = await page.title()
            
            # Extract content
            content = await self.extract_content_with_multiple_strategies(page)
            
            if not content or len(content.strip()) < 50:
                return None
            
            # Limit content size
            if len(content) > 5000:
                content = content[:5000] + "..."
            
            return {
                'original_url': original_url,
                'resolved_url': final_url,
                'title': title,
                'content': content,
                'content_length': len(content),
                'extraction_time': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Error extracting from {final_url}: {e}")
            return None

    async def extract_content_with_multiple_strategies(self, page):
        """Try multiple content extraction strategies."""
        strategies = [
            # Article-specific selectors
            'article',
            '[role="main"] article',
            '.article-content',
            '.post-content',
            '.entry-content',
            
            # Main content areas
            'main',
            '[role="main"]',
            '.main-content',
            '.content',
            
            # Paragraph-heavy areas
            'div p',
            '.story p',
            '.article p',
        ]
        
        for strategy in strategies:
            try:
                elements = await page.query_selector_all(strategy)
                if elements:
                    content_parts = []
                    for element in elements[:10]:  # Limit to first 10 elements
                        text = await element.inner_text()
                        if text and len(text.strip()) > 20:
                            content_parts.append(text.strip())
                    
                    if content_parts:
                        content = ' '.join(content_parts)
                        if len(content) > 100:  # Minimum content threshold
                            return content
            except:
                continue
        
        # Fallback: Get filtered body text
        try:
            body_text = await page.evaluate('''() => {
                const body = document.body;
                if (!body) return '';
                
                // Remove unwanted elements
                const scripts = body.querySelectorAll('script, style, nav, header, footer');
                scripts.forEach(el => el.remove());
                
                return body.innerText;
            }''')
            
            if body_text and len(body_text) > 100:
                return body_text[:5000]
        except:
            pass
        
        return ""

async def main():
    """Main processing function."""
    
    # File paths
    input_file = Path("foreal/frs/data/processed/frs_OXYLABS_batch_72_20250923_094119.json")
    output_dir = Path("foreal/frs/data/processed/playwright_integrated")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = output_dir / f"frs_PLAYWRIGHT_INTEGRATED_batch_72_{timestamp}.json"
    
    if not input_file.exists():
        logger.error(f"Input file not found: {input_file}")
        return
    
    # Initialize processor
    processor = BatchProcessor()
    
    # Step 1: Extract URLs from batch 72
    logger.info(f"Step 1: Processing batch 72: {input_file}")
    urls = processor.extract_evidence_urls_from_batch(input_file)
    
    if not urls:
        logger.error("No URLs found in batch file")
        return
    
    logger.info(f"Found {len(urls)} URLs from batch 72")
    
    # Step 2: Resolve URLs using redirect resolver
    logger.info("Step 2: Resolving URLs with redirect resolver")
    url_map = await processor.resolve_urls_with_redirect_resolver(urls, input_file)
    
    if not url_map:
        logger.error("Failed to resolve URLs, using original URLs")
        url_map = {url: url for url in urls}  # Fallback to original URLs
    
    # Step 3: Extract content with Playwright
    logger.info("Step 3: Extracting content with Playwright")
    results = await processor.extract_content_with_playwright(url_map)
    
    # Prepare output
    output_data = {
        'batch_info': {
            'batch_number': 72,
            'input_file': str(input_file),
            'processed_at': datetime.now().isoformat(),
            'total_urls': len(urls),
            'resolved_urls': len(url_map),
            'successful_extractions': len(results),
            'failed_extractions': len(urls) - len(results),
            'success_rate': len(results) / len(urls) * 100 if urls else 0
        },
        'results': results
    }
    
    # Save results
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    logger.info(f"✅ Batch 72 completed: {len(results)}/{len(urls)} successful ({len(results)/len(urls)*100:.1f}%)")
    logger.info(f"📁 Results saved to: {output_file}")
    
    return output_data

if __name__ == "__main__":
    asyncio.run(main())