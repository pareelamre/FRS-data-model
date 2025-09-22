#!/usr/bin/env python3
"""
Advanced content extraction using recommended tools:
- feedparser for RSS
- trafilatura for content extraction
- newspaper3k as fallback
- requests for HTTP handling
"""

import json
import time
import requests
import feedparser
import trafilatura
from newspaper import Article
from urllib.parse import urlparse, parse_qs
import re
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AdvancedContentExtractor:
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
        Resolve Google News URL using RSS approach
        """
        try:
            if 'news.google.com' not in url:
                return url
            
            # Try to get the RSS version
            if '/rss/articles/' in url:
                # Already RSS format, try to parse
                feed = feedparser.parse(url)
                if feed.entries:
                    # Get the first entry's link
                    entry = feed.entries[0]
                    if hasattr(entry, 'link'):
                        logger.info(f"Resolved via RSS: {entry.link}")
                        return entry.link
            
            # Try direct access and follow redirects
            response = self.session.get(url, allow_redirects=True, timeout=15)
            final_url = response.url
            
            if 'news.google.com' not in final_url:
                logger.info(f"Resolved via redirects: {final_url}")
                return final_url
            
            return url  # Return original if couldn't resolve
            
        except Exception as e:
            logger.warning(f"Failed to resolve Google News URL: {e}")
            return url
    
    def extract_content_trafilatura(self, url):
        """
        Extract content using Trafilatura (recommended for news articles)
        """
        try:
            # Download the page
            downloaded = trafilatura.fetch_url(url)
            if not downloaded:
                return None, "Failed to download page"
            
            # Extract content
            content = trafilatura.extract(downloaded, 
                                        include_comments=False,
                                        include_tables=False,
                                        no_fallback=False)
            
            # Extract metadata
            metadata = trafilatura.extract_metadata(downloaded)
            
            title = None
            if metadata:
                title = metadata.title or metadata.sitename
            
            if content:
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
    
    def extract_content_newspaper(self, url):
        """
        Extract content using Newspaper3k as fallback
        """
        try:
            article = Article(url)
            article.download()
            article.parse()
            
            if article.text:
                return {
                    'title': article.title,
                    'content': article.text,
                    'method': 'newspaper3k',
                    'word_count': len(article.text.split()),
                    'authors': article.authors,
                    'publish_date': str(article.publish_date) if article.publish_date else None
                }, None
            else:
                return None, "No content extracted by newspaper3k"
                
        except Exception as e:
            return None, f"Newspaper3k error: {str(e)}"
    
    def extract_content_requests_bs(self, url):
        """
        Basic extraction using requests + BeautifulSoup as final fallback
        """
        try:
            from bs4 import BeautifulSoup
            
            response = self.session.get(url, timeout=15)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Extract title
            title_tag = soup.find('title')
            title = title_tag.get_text(strip=True) if title_tag else None
            
            # Extract content using multiple strategies
            content = None
            
            # Strategy 1: Article tag
            article = soup.find('article')
            if article:
                content = article.get_text(separator=' ', strip=True)
            
            # Strategy 2: Main content areas
            if not content:
                for selector in ['main', '.article-content', '.story-content']:
                    element = soup.select_one(selector)
                    if element:
                        content = element.get_text(separator=' ', strip=True)
                        break
            
            # Strategy 3: Paragraphs
            if not content:
                paragraphs = soup.find_all('p')
                meaningful_p = [p.get_text(strip=True) for p in paragraphs if len(p.get_text(strip=True)) > 30]
                if meaningful_p:
                    content = ' '.join(meaningful_p[:10])  # First 10 paragraphs
            
            if content and len(content) > 100:
                return {
                    'title': title,
                    'content': content,
                    'method': 'requests_bs4',
                    'word_count': len(content.split())
                }, None
            else:
                return None, "Insufficient content extracted"
                
        except Exception as e:
            return None, f"Requests/BS4 error: {str(e)}"
    
    def extract_content_comprehensive(self, url, max_length=1000):
        """
        Comprehensive content extraction using multiple methods
        """
        logger.info(f"Extracting content from: {url}")
        
        # Step 1: Resolve Google News URLs
        resolved_url = self.resolve_google_news_url(url)
        if resolved_url != url:
            logger.info(f"URL resolved from {url} to {resolved_url}")
        
        # Step 2: Try extraction methods in order of preference
        methods = [
            ('trafilatura', self.extract_content_trafilatura),
            ('newspaper3k', self.extract_content_newspaper),
            ('requests_bs4', self.extract_content_requests_bs)
        ]
        
        for method_name, method_func in methods:
            try:
                result, error = method_func(resolved_url)
                if result and result.get('content'):
                    # Truncate if too long
                    content = result['content']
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

def test_extraction_methods():
    """Test the extraction methods with sample URLs"""
    
    test_urls = [
        "https://www.nytimes.com/live/2025/04/04/business/trump-tariffs-stocks-economy",
        "https://www.bbc.com/news",  # Generic BBC
        "https://news.google.com/rss/articles/CBMigwFBVV95cUxQa2RBOFNlZlZRUFU1ODBLM0hlemxvMFNMOWloalAxN09sLWN",  # Google News
    ]
    
    extractor = AdvancedContentExtractor()
    
    print("Testing Advanced Content Extraction Methods")
    print("=" * 60)
    
    for i, url in enumerate(test_urls, 1):
        print(f"\n[{i}] Testing: {url}")
        print("-" * 40)
        
        result, error = extractor.extract_content_comprehensive(url, max_length=500)
        
        if result:
            print(f"✓ SUCCESS!")
            print(f"Method: {result['method']}")
            print(f"Title: {result.get('title', 'N/A')}")
            print(f"Content length: {len(result['content'])} chars")
            print(f"Word count: {result.get('word_count', 'N/A')}")
            print(f"Final URL: {result.get('final_url', 'N/A')}")
            print(f"Content preview: {result['content'][:200]}...")
        else:
            print(f"✗ FAILED: {error}")
        
        time.sleep(1)  # Rate limiting

def update_json_with_advanced_extraction(input_file, max_entries=10):
    """Update JSON file using advanced extraction methods"""
    
    extractor = AdvancedContentExtractor()
    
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
    
    # Process entries
    updated_count = 0
    failed_count = 0
    
    for i, item in enumerate(entries_to_update[:max_entries]):
        print(f"\n[{i+1}/{min(max_entries, len(entries_to_update))}] Processing...")
        
        result, error = extractor.extract_content_comprehensive(item['url'])
        
        if result and result.get('content'):
            # Update the data
            data[item['entry_idx']]['evidence'][item['evidence_idx']]['summary'] = result['content']
            
            # Update URL if it was resolved
            if result.get('final_url') != item['url']:
                data[item['entry_idx']]['evidence'][item['evidence_idx']]['url'] = result['final_url']
            
            # Add extraction metadata
            data[item['entry_idx']]['evidence'][item['evidence_idx']]['extraction_method'] = result['method']
            data[item['entry_idx']]['evidence'][item['evidence_idx']]['word_count'] = result.get('word_count')
            
            updated_count += 1
            print(f"✓ SUCCESS: {result['method']} - {result.get('word_count', 0)} words")
        else:
            failed_count += 1
            print(f"✗ FAILED: {error}")
        
        time.sleep(2)  # Rate limiting
    
    # Save results
    if updated_count > 0:
        output_file = input_file.parent / f"frs_resolved_advanced_extraction_{max_entries}.json"
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        print(f"\n" + "=" * 60)
        print(f"ADVANCED EXTRACTION RESULTS:")
        print(f"Processed: {updated_count + failed_count}")
        print(f"Successfully updated: {updated_count}")
        print(f"Failed: {failed_count}")
        print(f"Success rate: {updated_count/(updated_count + failed_count)*100:.1f}%")
        print(f"Updated file saved to: {output_file}")
    else:
        print("\nNo entries were successfully updated")

def main():
    """Main function"""
    print("Advanced Content Extraction using Recommended Tools")
    print("=" * 60)
    print("Using: trafilatura, newspaper3k, feedparser, requests")
    print()
    
    # Test the methods first
    choice = input("Test methods first? (y/n): ").lower().strip()
    if choice == 'y':
        test_extraction_methods()
        print("\nTest complete!")
    
    # Process actual data
    choice = input("\nProcess actual JSON data? (y/n): ").lower().strip()
    if choice == 'y':
        base_dir = Path(__file__).parent
        input_file = base_dir / "frs" / "data" / "processed" / "frs_resolved_readable.json"
        update_json_with_advanced_extraction(input_file, max_entries=10)

if __name__ == "__main__":
    main()