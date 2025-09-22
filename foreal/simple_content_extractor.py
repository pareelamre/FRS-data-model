#!/usr/bin/env python3
"""
Simple content extraction without OAuth requirements
Uses only basic libraries: requests, BeautifulSoup, trafilatura
"""

import json
import time
import requests
from bs4 import BeautifulSoup
import trafilatura
from urllib.parse import urlparse, unquote
import re
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class SimpleContentExtractor:
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.5',
            'Accept-Encoding': 'gzip, deflate, br',
            'Connection': 'keep-alive',
        })
    
    def resolve_google_news_url(self, url):
        """
        Resolve Google News URL by following redirects (no OAuth needed)
        """
        try:
            if 'news.google.com' not in url:
                return url
            
            logger.info(f"Resolving Google News URL: {url[:60]}...")
            
            # Follow redirects to get the final URL
            response = self.session.get(url, allow_redirects=True, timeout=15)
            final_url = response.url
            
            # Check if we got redirected away from Google News
            if 'news.google.com' not in final_url:
                logger.info(f"✓ Resolved to: {final_url}")
                return final_url
            
            # If still on Google News, try to extract URL from the page
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Look for article links
            for link in soup.find_all('a', href=True):
                href = link['href']
                if href.startswith('http') and 'news.google.com' not in href:
                    logger.info(f"✓ Found article link: {href}")
                    return href
            
            logger.warning(f"Could not resolve Google News URL")
            return url
            
        except Exception as e:
            logger.warning(f"Failed to resolve Google News URL: {e}")
            return url
    
    def extract_content_trafilatura(self, url):
        """
        Extract content using Trafilatura (no OAuth needed)
        """
        try:
            logger.info(f"Extracting with Trafilatura from: {url[:60]}...")
            
            # Download the page
            downloaded = trafilatura.fetch_url(url)
            if not downloaded:
                return None, "Failed to download page"
            
            # Extract content and metadata
            content = trafilatura.extract(downloaded, 
                                        include_comments=False,
                                        include_tables=False,
                                        no_fallback=False)
            
            metadata = trafilatura.extract_metadata(downloaded)
            
            title = None
            if metadata:
                title = metadata.title or metadata.sitename
            
            if content and len(content) > 50:
                return {
                    'title': title,
                    'content': content,
                    'method': 'trafilatura',
                    'word_count': len(content.split())
                }, None
            else:
                return None, "No content extracted by trafilatura"
                
        except Exception as e:
            return None, f"Trafilatura error: {str(e)}"
    
    def extract_content_requests_bs(self, url):
        """
        Basic extraction using requests + BeautifulSoup (no OAuth needed)
        """
        try:
            logger.info(f"Extracting with Requests/BS4 from: {url[:60]}...")
            
            response = self.session.get(url, timeout=15)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Extract title
            title_tag = soup.find('title')
            title = title_tag.get_text(strip=True) if title_tag else None
            
            # Remove script and style elements
            for script in soup(["script", "style", "nav", "footer", "aside"]):
                script.decompose()
            
            # Extract content using multiple strategies
            content = None
            
            # Strategy 1: Article tag
            article = soup.find('article')
            if article:
                content = article.get_text(separator=' ', strip=True)
                logger.info("✓ Found content in <article> tag")
            
            # Strategy 2: Main content areas
            if not content or len(content) < 100:
                selectors = [
                    'main', '.article-content', '.story-content', '.post-content',
                    '.entry-content', '.content', '.article-body', '[role="main"]'
                ]
                
                for selector in selectors:
                    elements = soup.select(selector)
                    for element in elements:
                        text = element.get_text(separator=' ', strip=True)
                        if len(text) > 100:
                            content = text
                            logger.info(f"✓ Found content in {selector}")
                            break
                    if content and len(content) > 100:
                        break
            
            # Strategy 3: Meaningful paragraphs
            if not content or len(content) < 100:
                paragraphs = soup.find_all('p')
                meaningful_p = []
                for p in paragraphs:
                    text = p.get_text(strip=True)
                    if len(text) > 30 and not any(skip in text.lower() for skip in ['cookie', 'privacy', 'subscribe']):
                        meaningful_p.append(text)
                
                if meaningful_p:
                    content = ' '.join(meaningful_p[:15])  # First 15 paragraphs
                    logger.info(f"✓ Found content in {len(meaningful_p)} paragraphs")
            
            if content and len(content) > 100:
                return {
                    'title': title,
                    'content': content,
                    'method': 'requests_bs4',
                    'word_count': len(content.split())
                }, None
            else:
                return None, f"Insufficient content extracted (got {len(content) if content else 0} chars)"
                
        except Exception as e:
            return None, f"Requests/BS4 error: {str(e)}"
    
    def extract_content_comprehensive(self, url, max_length=1000):
        """
        Comprehensive content extraction using multiple methods (no OAuth)
        """
        logger.info(f"Processing: {url}")
        
        # Step 1: Resolve Google News URLs
        resolved_url = self.resolve_google_news_url(url)
        if resolved_url != url:
            logger.info(f"URL resolved from Google News")
        
        # Step 2: Try extraction methods in order of preference
        methods = [
            ('trafilatura', self.extract_content_trafilatura),
            ('requests_bs4', self.extract_content_requests_bs)
        ]
        
        for method_name, method_func in methods:
            try:
                result, error = method_func(resolved_url)
                if result and result.get('content'):
                    # Clean and truncate content
                    content = result['content']
                    
                    # Basic content cleaning
                    content = re.sub(r'\s+', ' ', content)  # Normalize whitespace
                    content = content.strip()
                    
                    if len(content) > max_length:
                        content = content[:max_length] + "..."
                        result['content'] = content
                        result['truncated'] = True
                    
                    result['final_url'] = resolved_url
                    logger.info(f"✓ Success with {method_name}: {result['word_count']} words")
                    return result, None
                else:
                    logger.warning(f"✗ {method_name} failed: {error}")
            except Exception as e:
                logger.warning(f"✗ {method_name} exception: {e}")
        
        return None, "All extraction methods failed"

def test_simple_extraction():
    """Test the simple extraction methods (no OAuth required)"""
    
    test_urls = [
        "https://www.nytimes.com/live/2025/04/04/business/trump-tariffs-stocks-economy",
        "https://www.reuters.com/",
        "https://news.google.com/rss/articles/CBMigwFBVV95cUxQa2RBOFNlZlZRUFU1ODBLM0hlemxvMFNMOWloalAxN09sLWN",
    ]
    
    extractor = SimpleContentExtractor()
    
    print("Testing Simple Content Extraction (No OAuth Required)")
    print("=" * 65)
    
    for i, url in enumerate(test_urls, 1):
        print(f"\n[{i}] Testing: {url}")
        print("-" * 50)
        
        result, error = extractor.extract_content_comprehensive(url, max_length=400)
        
        if result:
            print(f"✓ SUCCESS!")
            print(f"Method: {result['method']}")
            print(f"Title: {result.get('title', 'N/A')[:80]}")
            print(f"Content length: {len(result['content'])} chars")
            print(f"Word count: {result.get('word_count', 'N/A')}")
            print(f"Content preview: {result['content'][:150]}...")
        else:
            print(f"✗ FAILED: {error}")
        
        time.sleep(2)  # Rate limiting

def update_json_simple_extraction(input_file, max_entries=5):
    """Update JSON file using simple extraction (no OAuth)"""
    
    print(f"Processing file: {input_file}")
    
    try:
        # Load data
        with open(input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        print(f"Loaded {len(data)} entries")
        
        # Find entries to update
        entries_to_update = []
        for entry_idx, entry in enumerate(data):
            evidence = entry.get('evidence', [])
            for evidence_idx, item in enumerate(evidence):
                url = item.get('url', '')
                summary = item.get('summary', '')
                
                # Check if needs updating
                needs_update = (
                    url and  # Has URL
                    (not summary or  # No summary
                     "Non-personalized content" in summary or  # Google placeholder
                     len(summary) < 100)  # Short summary
                )
                
                if needs_update:
                    entries_to_update.append({
                        'entry_idx': entry_idx,
                        'evidence_idx': evidence_idx,
                        'url': url,
                        'current_summary': summary
                    })
        
        print(f"Found {len(entries_to_update)} entries to update")
        print(f"Processing first {max_entries} entries...")
        
        # Process entries
        extractor = SimpleContentExtractor()
        updated_count = 0
        failed_count = 0
        
        for i, item in enumerate(entries_to_update[:max_entries]):
            print(f"\n[{i+1}/{max_entries}] Processing entry {item['entry_idx']}, evidence {item['evidence_idx']}")
            print(f"URL: {item['url'][:80]}...")
            
            result, error = extractor.extract_content_comprehensive(item['url'], max_length=800)
            
            if result and result.get('content'):
                # Update the data
                data[item['entry_idx']]['evidence'][item['evidence_idx']]['summary'] = result['content']
                
                # Update URL if it was resolved
                if result.get('final_url') != item['url']:
                    data[item['entry_idx']]['evidence'][item['evidence_idx']]['url'] = result['final_url']
                
                # Add extraction metadata
                data[item['entry_idx']]['evidence'][item['evidence_idx']]['extraction_method'] = result['method']
                data[item['entry_idx']]['evidence'][item['evidence_idx']]['word_count'] = result.get('word_count')
                data[item['entry_idx']]['evidence'][item['evidence_idx']]['extracted_at'] = time.strftime("%Y-%m-%d %H:%M:%S")
                
                updated_count += 1
                print(f"✓ SUCCESS: {result['method']} - {result.get('word_count', 0)} words")
                print(f"Summary: {result['content'][:100]}...")
            else:
                failed_count += 1
                print(f"✗ FAILED: {error}")
            
            time.sleep(2)  # Rate limiting to be respectful
        
        # Save results
        if updated_count > 0:
            # Create output filename
            input_path = Path(input_file)
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            output_file = input_path.parent / f"frs_resolved_simple_extraction_{timestamp}.json"
            
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            
            print(f"\n" + "=" * 60)
            print(f"SIMPLE EXTRACTION RESULTS:")
            print(f"Processed: {updated_count + failed_count}")
            print(f"Successfully updated: {updated_count}")
            print(f"Failed: {failed_count}")
            print(f"Success rate: {updated_count/(updated_count + failed_count)*100:.1f}%")
            print(f"Updated file saved to: {output_file}")
            
            return str(output_file)
        else:
            print("\nNo entries were successfully updated")
            return None
            
    except Exception as e:
        print(f"Error processing file: {e}")
        return None

def main():
    """Main function - no OAuth required"""
    print("Simple Content Extraction (No OAuth Required)")
    print("=" * 55)
    print("Using: trafilatura, requests, BeautifulSoup")
    print()
    
    # Test the methods first
    choice = input("Test methods first? (y/n): ").lower().strip()
    if choice == 'y':
        test_simple_extraction()
        print("\nTest complete!")
    
    # Process actual data
    choice = input("\nProcess actual JSON data? (y/n): ").lower().strip()
    if choice == 'y':
        # Try to find the file
        possible_paths = [
            "frs_resolved_readable.json",
            "frs/data/processed/frs_resolved_readable.json",
            Path(__file__).parent / "frs_resolved_readable.json",
            Path(__file__).parent / "frs" / "data" / "processed" / "frs_resolved_readable.json"
        ]
        
        input_file = None
        for path in possible_paths:
            if Path(path).exists():
                input_file = str(path)
                break
        
        if input_file:
            print(f"Found file: {input_file}")
            result = update_json_simple_extraction(input_file, max_entries=5)
            if result:
                print(f"\n✓ Processing complete! Output saved to: {result}")
        else:
            print("Could not find frs_resolved_readable.json file")
            print("Please make sure the file is in the current directory or provide the full path")

if __name__ == "__main__":
    main()