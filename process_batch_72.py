#!/usr/bin/env python3
"""
Process the missing batch 72 using the same Playwright-based solution.
"""

import asyncio
import json
import logging
from datetime import datetime
from pathlib import Path
import re
from urllib.parse import urlparse, parse_qs
from playwright.async_api import async_playwright

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class PlaywrightProcessor:
    def __init__(self):
        self.processed_count = 0
        self.failed_count = 0
        self.results = []

    def extract_evidence_urls_from_batch(self, file_path):
        """Extract evidence URLs from OXYLABS batch file."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            urls = []
            # Handle both list format and dict with 'results' key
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

    def decode_google_news_url(self, encoded_url):
        """Decode Google News URL to get the original URL."""
        try:
            parsed = urlparse(encoded_url)
            if 'news.google.com' in parsed.netloc and '/rss/articles/' in parsed.path:
                # Extract the article ID from the path
                article_id = parsed.path.split('/rss/articles/')[-1].split('?')[0]
                return f"https://news.google.com/rss/articles/{article_id}"
            return encoded_url
        except Exception:
            return encoded_url

    async def resolve_url_and_extract_content(self, session_page, url):
        """Resolve Google News URL and extract content."""
        try:
            logger.info(f"Processing: {url[:100]}...")
            
            # Navigate to the URL
            response = await session_page.goto(
                url, 
                wait_until='domcontentloaded',
                timeout=30000
            )
            
            if not response or response.status >= 400:
                logger.warning(f"Bad response for {url}: {response.status if response else 'No response'}")
                return None

            # Wait a bit for dynamic content
            await session_page.wait_for_timeout(2000)

            # Handle consent dialogs
            try:
                # Common consent button selectors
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
                        element = await session_page.wait_for_selector(selector, timeout=3000)
                        if element:
                            await element.click()
                            await session_page.wait_for_timeout(2000)
                            break
                    except:
                        continue
            except:
                pass

            # Get the final URL after redirects
            final_url = session_page.url
            
            # Get page title
            title = await session_page.title()
            
            # Try multiple content extraction strategies
            content = await self.extract_content_with_multiple_strategies(session_page)
            
            if not content or len(content.strip()) < 50:
                logger.warning(f"❌ Failed: No content extracted")
                return None
            
            # Limit content to reasonable size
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
            logger.error(f"❌ Failed: {str(e)}")
            return None

    async def extract_content_with_multiple_strategies(self, page):
        """Try multiple content extraction strategies."""
        strategies = [
            # Strategy 1: Article-specific selectors
            'article',
            '[role="main"] article',
            '.article-content',
            '.post-content',
            '.entry-content',
            
            # Strategy 2: Main content areas
            'main',
            '[role="main"]',
            '.main-content',
            '.content',
            
            # Strategy 3: Paragraph-heavy areas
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
        
        # Fallback: Get all text from body, filtered
        try:
            body_text = await page.evaluate('''() => {
                const body = document.body;
                if (!body) return '';
                
                // Remove script and style elements
                const scripts = body.querySelectorAll('script, style, nav, header, footer');
                scripts.forEach(el => el.remove());
                
                return body.innerText;
            }''')
            
            if body_text and len(body_text) > 100:
                return body_text[:5000]
        except:
            pass
        
        return ""

    async def process_urls(self, urls):
        """Process URLs using Playwright."""
        logger.info(f"Starting processing of {len(urls)} URLs")
        
        async with async_playwright() as p:
            # Launch browser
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
                # Create context
                context = await browser.new_context(
                    user_agent='Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
                    viewport={'width': 1920, 'height': 1080}
                )
                
                # Create page
                page = await context.new_page()
                
                # Process each URL
                for i, url in enumerate(urls, 1):
                    logger.info(f"Processing URL {i}/{len(urls)}: {url[:80]}...")
                    
                    result = await self.resolve_url_and_extract_content(page, url)
                    
                    if result:
                        self.results.append(result)
                        self.processed_count += 1
                        logger.info(f"✅ Success {self.processed_count}/{len(urls)}: {result['title'][:50]}...")
                    else:
                        self.failed_count += 1
                        logger.warning(f"❌ Failed {self.failed_count}/{len(urls)}: No content extracted")
                    
                    # Brief pause between requests
                    await asyncio.sleep(1)
                
            finally:
                await browser.close()
        
        return self.results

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
    processor = PlaywrightProcessor()
    
    # Extract URLs
    logger.info(f"Processing batch 72: {input_file}")
    urls = processor.extract_evidence_urls_from_batch(input_file)
    
    if not urls:
        logger.error("No URLs found in batch file")
        return
    
    logger.info(f"Processing {len(urls)} URLs from batch 72")
    
    # Process URLs
    results = await processor.process_urls(urls)
    
    # Prepare output
    output_data = {
        'batch_info': {
            'batch_number': 72,
            'input_file': str(input_file),
            'processed_at': datetime.now().isoformat(),
            'total_urls': len(urls),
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