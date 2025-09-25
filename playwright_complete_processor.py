#!/usr/bin/env python3
"""
Complete OXYLABS Processor using Playwright for both URL resolution and content extraction
Processes each batch completely before moving to the next one
"""

import asyncio
import json
import logging
import os
import time
import traceback
from pathlib import Path
from datetime import datetime
from urllib.parse import urlparse, urljoin
from playwright.async_api import async_playwright, TimeoutError as PWTimeout

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('playwright_complete_processing.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class PlaywrightProcessor:
    """Complete processor using Playwright for both URL resolution and content extraction"""
    
    def __init__(self, start_batch: int = 50, end_batch: int = 81):
        self.start_batch = start_batch
        self.end_batch = end_batch
        self.base_path = Path("foreal/frs/data/processed")
        self.output_base = Path("foreal/frs/data/processed/playwright_integrated")
        self.output_base.mkdir(exist_ok=True)
        
        # Statistics
        self.stats = {
            'batches_processed': 0,
            'total_urls': 0,
            'successful_extractions': 0,
            'failed_extractions': 0,
            'start_time': None,
            'end_time': None
        }

    async def resolve_url_and_extract_content(self, browser, url: str) -> dict:
        """Resolve URL and extract content using Playwright"""
        start_time = time.time()
        result = {
            'original_url': url,
            'resolved_url': url,
            'final_url': url,
            'title': '',
            'content': '',
            'word_count': 0,
            'character_count': 0,
            'extraction_method': 'playwright',
            'success': False,
            'error': None,
            'processing_time': 0,
            'consent_handling': {
                'detected_consent': False,
                'methods_used': [],
                'final_url': url
            }
        }
        
        context = None
        page = None
        
        try:
            # Create new context for each URL to avoid interference
            context = await browser.new_context(
                viewport={'width': 1920, 'height': 1080},
                user_agent='Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
            )
            
            page = await context.new_page()
            
            # Navigate to URL with timeout
            logger.info(f"Processing: {url}")
            response = await page.goto(url, wait_until='domcontentloaded', timeout=30000)
            
            if response:
                result['resolved_url'] = response.url
                result['final_url'] = page.url
            
            # Handle consent if needed
            await self.handle_consent(page, result)
            
            # Wait a bit for dynamic content
            await asyncio.sleep(2)
            
            # Extract title
            try:
                title_element = await page.query_selector('title')
                if title_element:
                    result['title'] = (await title_element.inner_text()).strip()
                
                # Try other title selectors if needed
                if not result['title']:
                    h1_element = await page.query_selector('h1')
                    if h1_element:
                        result['title'] = (await h1_element.inner_text()).strip()
            except Exception as e:
                logger.debug(f"Title extraction failed: {e}")
            
            # Extract main content
            content = await self.extract_main_content(page)
            if content:
                result['content'] = content.strip()
                result['word_count'] = len(content.split())
                result['character_count'] = len(content)
                result['success'] = True
            else:
                result['error'] = "No content extracted"
            
            # Update final URL after all navigation
            result['final_url'] = page.url
            
        except PWTimeout:
            result['error'] = "Page load timeout"
            logger.warning(f"Timeout for {url}")
        except Exception as e:
            result['error'] = str(e)
            logger.error(f"Error processing {url}: {e}")
        finally:
            if page:
                await page.close()
            if context:
                await context.close()
            
            result['processing_time'] = round(time.time() - start_time, 2)
        
        return result

    async def handle_consent(self, page, result):
        """Handle consent dialogs and cookie banners"""
        try:
            # Wait briefly for consent dialogs to appear
            await asyncio.sleep(1)
            
            # Common consent button selectors
            consent_selectors = [
                'button[id*="accept"]',
                'button[class*="accept"]',
                'button:has-text("Accept")',
                'button:has-text("Agree")',
                'button:has-text("Allow")',
                'button:has-text("Continue")',
                '[data-testid*="accept"]',
                '[data-cy*="accept"]',
                '.cookie-accept',
                '.consent-accept',
                '#cookie-accept',
                '#consent-accept'
            ]
            
            for selector in consent_selectors:
                try:
                    button = await page.query_selector(selector)
                    if button and await button.is_visible():
                        await button.click()
                        result['consent_handling']['detected_consent'] = True
                        result['consent_handling']['methods_used'].append(f"clicked_{selector}")
                        await asyncio.sleep(1)
                        break
                except Exception:
                    continue
                    
        except Exception as e:
            logger.debug(f"Consent handling failed: {e}")

    async def extract_main_content(self, page) -> str:
        """Extract main content from the page"""
        content_parts = []
        
        # Strategy 1: Try article or main content selectors
        content_selectors = [
            'article',
            'main',
            '[role="main"]',
            '.content',
            '.post-content',
            '.article-content',
            '.entry-content',
            '.story-content',
            '.text-content'
        ]
        
        for selector in content_selectors:
            try:
                element = await page.query_selector(selector)
                if element:
                    text = await element.inner_text()
                    if text and len(text.strip()) > 100:
                        return text.strip()
            except Exception:
                continue
        
        # Strategy 2: Extract from paragraphs
        try:
            paragraphs = await page.query_selector_all('p')
            paragraph_texts = []
            
            for p in paragraphs:
                try:
                    text = await p.inner_text()
                    if text and len(text.strip()) > 20:
                        paragraph_texts.append(text.strip())
                except Exception:
                    continue
            
            if paragraph_texts:
                combined_text = '\n\n'.join(paragraph_texts)
                if len(combined_text) > 100:
                    return combined_text
                    
        except Exception as e:
            logger.debug(f"Paragraph extraction failed: {e}")
        
        # Strategy 3: Extract from body (filtered)
        try:
            body = await page.query_selector('body')
            if body:
                # Remove script, style, nav, header, footer elements
                await page.evaluate("""
                    const elementsToRemove = document.querySelectorAll('script, style, nav, header, footer, .navigation, .menu, .sidebar');
                    elementsToRemove.forEach(el => el.remove());
                """)
                
                text = await body.inner_text()
                if text and len(text.strip()) > 100:
                    return text.strip()[:5000]  # Limit length
                    
        except Exception as e:
            logger.debug(f"Body extraction failed: {e}")
        
        return ""

    def get_batch_files(self) -> list:
        """Get list of OXYLABS batch files to process"""
        batch_files = []
        for batch_num in range(self.start_batch, self.end_batch + 1):
            batch_pattern = f"frs_OXYLABS_batch_{batch_num}_*.json"
            matching_files = list(self.base_path.glob(batch_pattern))
            
            if matching_files:
                batch_files.append((batch_num, matching_files[0]))
                logger.info(f"Found batch {batch_num}: {matching_files[0].name}")
            else:
                logger.warning(f"No file found for batch {batch_num}")
        
        return batch_files

    def extract_urls_from_batch(self, batch_file: Path) -> list:
        """Extract all evidence URLs from OXYLABS batch file"""
        try:
            with open(batch_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            urls = []
            for entry in data:
                if 'evidence' in entry and isinstance(entry['evidence'], list):
                    for evidence in entry['evidence']:
                        if 'url' in evidence:
                            urls.append(evidence['url'])
            
            logger.info(f"Extracted {len(urls)} URLs from {batch_file.name}")
            return urls
            
        except Exception as e:
            logger.error(f"Failed to extract URLs from {batch_file}: {e}")
            return []

    async def process_single_batch(self, batch_num: int, batch_file: Path) -> dict:
        """Process a single batch file completely"""
        logger.info(f"Starting batch {batch_num}: {batch_file.name}")
        
        # Check if already processed
        output_pattern = f"frs_PLAYWRIGHT_INTEGRATED_batch_{batch_num}_*.json"
        existing_files = list(self.output_base.glob(output_pattern))
        if existing_files:
            logger.info(f"Batch {batch_num} already processed, skipping")
            return {'batch_num': batch_num, 'success': True, 'skipped': True}
        
        # Extract URLs from batch
        urls = self.extract_urls_from_batch(batch_file)
        if not urls:
            logger.error(f"No URLs found in batch {batch_num}")
            return {'batch_num': batch_num, 'success': False, 'error': 'No URLs found'}
        
        results = []
        successful = 0
        failed = 0
        
        async with async_playwright() as p:
            # Launch browser
            browser = await p.chromium.launch(
                headless=True,
                args=['--no-sandbox', '--disable-dev-shm-usage']
            )
            
            try:
                logger.info(f"Processing {len(urls)} URLs from batch {batch_num}")
                
                for i, url in enumerate(urls, 1):
                    logger.info(f"Processing URL {i}/{len(urls)}: {url}")
                    
                    result = await self.resolve_url_and_extract_content(browser, url)
                    results.append(result)
                    
                    if result['success']:
                        successful += 1
                        logger.info(f"✅ Success {i}/{len(urls)}: {result['title'][:50]}...")
                    else:
                        failed += 1
                        logger.warning(f"❌ Failed {i}/{len(urls)}: {result['error']}")
                    
                    # Brief delay between requests
                    await asyncio.sleep(1)
                
                # Save results for this batch
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                output_file = self.output_base / f"frs_PLAYWRIGHT_INTEGRATED_batch_{batch_num}_{timestamp}.json"
                
                with open(output_file, 'w', encoding='utf-8') as f:
                    json.dump(results, f, indent=2, ensure_ascii=False)
                
                logger.info(f"✅ Batch {batch_num} completed: {successful}/{len(urls)} successful ({successful/len(urls)*100:.1f}%)")
                logger.info(f"📁 Results saved to: {output_file}")
                
                return {
                    'batch_num': batch_num,
                    'success': True,
                    'urls_processed': len(urls),
                    'successful': successful,
                    'failed': failed,
                    'output_file': str(output_file)
                }
                
            finally:
                await browser.close()

    async def process_all_batches(self):
        """Process all OXYLABS batch files"""
        logger.info(f"Starting OXYLABS processing with Playwright: batches {self.start_batch}-{self.end_batch}")
        
        batch_files = self.get_batch_files()
        if not batch_files:
            logger.warning("No batch files to process")
            return
        
        logger.info(f"Found {len(batch_files)} batch files to process")
        self.stats['start_time'] = datetime.now().isoformat()
        
        batch_results = []
        for i, (batch_num, batch_file) in enumerate(batch_files, 1):
            logger.info(f"Processing batch {i}/{len(batch_files)}: Batch {batch_num}")
            
            try:
                result = await self.process_single_batch(batch_num, batch_file)
                batch_results.append(result)
                
                if result['success'] and not result.get('skipped'):
                    self.stats['batches_processed'] += 1
                    self.stats['total_urls'] += result.get('urls_processed', 0)
                    self.stats['successful_extractions'] += result.get('successful', 0)
                    self.stats['failed_extractions'] += result.get('failed', 0)
                
                # Brief pause between batches
                await asyncio.sleep(3)
                
            except Exception as e:
                logger.error(f"Failed to process batch {batch_num}: {e}")
                logger.error(traceback.format_exc())
                batch_results.append({
                    'batch_num': batch_num,
                    'success': False,
                    'error': str(e)
                })
        
        self.stats['end_time'] = datetime.now().isoformat()
        await self.save_final_summary(batch_results)
        self.print_final_statistics(batch_results)

    async def save_final_summary(self, batch_results: list):
        """Save final processing summary"""
        summary = {
            'processing_completed': datetime.now().isoformat(),
            'statistics': self.stats,
            'batch_results': batch_results,
            'total_batches_requested': self.end_batch - self.start_batch + 1,
            'total_batches_processed': len([r for r in batch_results if r.get('success')])
        }
        
        summary_file = self.output_base / f"playwright_processing_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        
        logger.info(f"📋 Final summary saved to: {summary_file}")

    def print_final_statistics(self, batch_results: list):
        """Print final processing statistics"""
        successful_batches = len([r for r in batch_results if r.get('success')])
        
        print("\n" + "=" * 80)
        print("🎯 FINAL PROCESSING STATISTICS")
        print("=" * 80)
        print(f"📊 Batches processed: {successful_batches}/{len(batch_results)}")
        print(f"🔗 Total URLs processed: {self.stats['total_urls']}")
        print(f"✅ Successful extractions: {self.stats['successful_extractions']}")
        print(f"❌ Failed extractions: {self.stats['failed_extractions']}")
        
        if self.stats['total_urls'] > 0:
            success_rate = (self.stats['successful_extractions'] / self.stats['total_urls']) * 100
            print(f"📈 Success rate: {success_rate:.1f}%")
        
        print(f"📁 Output directory: {self.output_base}")
        print("=" * 80)

async def main():
    """Main entry point"""
    print("🚀 Playwright Complete OXYLABS Processor")
    print("Processing batches with URL resolution + content extraction")
    print("-" * 80)
    
    # Start from batch 50 (as requested)
    processor = PlaywrightProcessor(start_batch=50, end_batch=81)
    
    try:
        await processor.process_all_batches()
    except KeyboardInterrupt:
        logger.info("Processing interrupted by user")
        print("\n⏸️  Processing interrupted. Progress has been saved.")
    except Exception as e:
        logger.error(f"Fatal error during processing: {e}")
        logger.error(traceback.format_exc())
        print(f"\n💥 Fatal error: {e}")
    finally:
        print(f"\n🏁 Processing completed. Check output directory: {processor.output_base}")

if __name__ == "__main__":
    # Install required packages if needed
    try:
        import playwright
    except ImportError:
        print("Installing Playwright...")
        os.system("pip install playwright")
        os.system("playwright install")
    
    asyncio.run(main())