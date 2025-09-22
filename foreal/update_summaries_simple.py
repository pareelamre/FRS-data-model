#!/usr/bin/env python3
"""
Simple script to fetch webpage content and update summary fields in frs_resolved_readable.json
Uses Google News URL resolution and requests for better success rates
"""

import json
import requests
from bs4 import BeautifulSoup
import time
import re
from urllib.parse import urlparse
from html import unescape
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36")

def resolve_google_news(url: str, timeout: int = 10) -> str | None:
    """Resolve Google News redirect URLs to actual publisher URLs"""
    # Only handle Google News redirectors
    o = urlparse(url)
    if "news.google.com" not in o.netloc or "/articles/" not in o.path:
        return url  # not a GNews URL; return as-is

    # Ensure non-RSS endpoint + locale params (helps redirects)
    u = url.replace("/rss/articles/", "/articles/")
    if "ceid=" not in u:
        u += ("&" if "?" in u else "?") + "hl=en-US&gl=US&ceid=US:en"

    try:
        r = requests.get(u, headers={"User-Agent": UA, "Accept-Language": "en-US,en;q=0.9"},
                         allow_redirects=True, timeout=timeout)
    except Exception:
        return None

    # If we're already at the publisher, done.
    if "news.google.com" not in r.url:
        return r.url

    # Fallback: meta refresh or plain anchor with publisher link
    text = r.text or ""
    # meta refresh: <meta http-equiv="refresh" content="0;url=...">
    m = re.search(r'<meta[^>]+http-equiv=["\']refresh["\'][^>]+content=["\'][^"\']*url=([^"\']+)', text, flags=re.I)
    if m:
        return unescape(m.group(1).strip())

    # anchor fallback: any non-GNews http(s) link on page
    for href in re.findall(r'href=["\'](https?://[^"\']+)["\']', text, flags=re.I):
        if "news.google.com" not in href:
            return unescape(href.strip())

    return None

def clean_text(text):
    """Clean and normalize text content"""
    if not text:
        return ""
    
    # Remove extra whitespace and normalize
    text = re.sub(r'\s+', ' ', text.strip())
    # Remove common boilerplate text
    text = re.sub(r'Non-personalized content.*?previous Google searches\.?', '', text, flags=re.IGNORECASE | re.DOTALL)
    # Remove cookie notices and other common noise
    text = re.sub(r'This website uses cookies.*?Accept', '', text, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r'Subscribe to.*?newsletter', '', text, flags=re.IGNORECASE)
    text = re.sub(r'Sign up for.*?updates', '', text, flags=re.IGNORECASE)
    return text[:800]  # Limit to 800 characters

def fetch_webpage_content(url, timeout=15):
    """
    Fetch and extract main content from a webpage using requests
    """
    logger.info(f"Fetching content from: {url}")
    
    # First resolve Google News URLs
    resolved_url = resolve_google_news(url, timeout)
    if not resolved_url:
        logger.warning(f"Could not resolve Google News URL: {url}")
        return None
    
    if resolved_url != url:
        logger.info(f"Resolved to: {resolved_url}")
        url = resolved_url
    
    try:
        headers = {
            'User-Agent': UA,
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.5',
            'Accept-Encoding': 'gzip, deflate, br',
            'Connection': 'keep-alive',
            'Upgrade-Insecure-Requests': '1',
            'Sec-Fetch-Dest': 'document',
            'Sec-Fetch-Mode': 'navigate',
            'Sec-Fetch-Site': 'none',
            'Cache-Control': 'max-age=0'
        }
        
        # Add referer for better success rate
        if 'google.com' not in url:
            headers['Referer'] = 'https://www.google.com/'
        
        response = requests.get(url, headers=headers, timeout=timeout, allow_redirects=True)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.content, 'html.parser')
        
        # Remove script and style elements and other noise
        for element in soup(["script", "style", "nav", "footer", "header", "aside", "iframe", "noscript"]):
            element.decompose()
        
        # Remove ads and tracking
        for element in soup.find_all(class_=re.compile(r"ad|advertisement|tracking|cookie|popup", re.I)):
            element.decompose()
        
        # Try to find main content using multiple strategies
        content = ""
        
        # Strategy 1: Look for article content
        article_selectors = [
            'article',
            '[role="article"]',
            '.article',
            '.post',
            '.story',
            '.content-body',
            '.entry-content',
            '.post-content',
            '.article-content',
            '.story-body',
            '.article-body'
        ]
        
        for selector in article_selectors:
            elements = soup.select(selector)
            for element in elements:
                text = element.get_text()
                if text and len(text) > len(content):
                    content = text
        
        # Strategy 2: Look for main content areas
        if not content or len(content) < 200:
            main_selectors = [
                'main',
                '[role="main"]',
                '#main',
                '.main',
                '#content',
                '.content',
                '.main-content'
            ]
            
            for selector in main_selectors:
                elements = soup.select(selector)
                for element in elements:
                    text = element.get_text()
                    if text and len(text) > len(content):
                        content = text
        
        # Strategy 3: Look for paragraphs in likely containers
        if not content or len(content) < 200:
            containers = soup.find_all(['div', 'section'], class_=re.compile(r"content|article|story|post", re.I))
            for container in containers:
                paragraphs = container.find_all('p')
                if len(paragraphs) >= 3:  # Likely article content
                    text = ' '.join([p.get_text() for p in paragraphs])
                    if text and len(text) > len(content):
                        content = text
        
        # Strategy 4: Fallback to all paragraphs
        if not content or len(content) < 100:
            paragraphs = soup.find_all('p')
            content = ' '.join([p.get_text() for p in paragraphs[:10]])  # First 10 paragraphs
        
        # Clean and return content
        cleaned_content = clean_text(content)
        if len(cleaned_content) > 50:
            logger.info(f"Successfully extracted {len(cleaned_content)} characters")
            return cleaned_content
        else:
            logger.warning(f"Insufficient content extracted: {len(cleaned_content)} characters")
            return None
        
    except requests.exceptions.Timeout:
        logger.warning(f"Timeout fetching: {url}")
        return None
    except requests.exceptions.RequestException as e:
        logger.warning(f"Request error for {url}: {str(e)}")
        return None
    except Exception as e:
        logger.warning(f"Unexpected error fetching {url}: {str(e)}")
        return None

def should_update_summary(summary):
    """Check if summary should be updated (is generic or empty)"""
    if not summary:
        return True
    
    generic_patterns = [
        "Non-personalized content is influenced",
        "activity in your active Search session",
        "personalized ads are influenced by the content"
    ]
    
    return any(pattern in summary for pattern in generic_patterns)

def update_summaries(file_path, max_items=None, delay=3):
    """
    Update summaries in the JSON file by fetching actual content
    """
    # Load the data
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    logger.info(f"Loaded {len(data)} items from {file_path}")
    
    updated_count = 0
    processed_items = 0
    
    for i, item in enumerate(data):
        if max_items and processed_items >= max_items:
            break
            
        updated_this_item = False
        item_updates = 0
        
        # Process evidence URLs
        if 'evidence' in item:
            for j, evidence in enumerate(item['evidence']):
                if 'url' in evidence and 'summary' in evidence:
                    
                    # Check if summary needs updating
                    if should_update_summary(evidence['summary']):
                        logger.info(f"Processing item {i+1}/{len(data)}, evidence {j+1}/{len(item['evidence'])}")
                        
                        # Fetch new content
                        new_summary = fetch_webpage_content(evidence['url'])
                        
                        if new_summary:
                            evidence['summary'] = new_summary
                            updated_count += 1
                            item_updates += 1
                            updated_this_item = True
                            logger.info(f"✓ Updated summary ({len(new_summary)} chars): {new_summary[:80]}...")
                        else:
                            logger.warning(f"✗ Could not fetch content for: {evidence['url']}")
                        
                        # Add delay to be respectful to servers
                        time.sleep(delay)
        
        if updated_this_item:
            processed_items += 1
            logger.info(f"Item {i+1} completed: {item_updates} summaries updated")
            
            # Save progress every 5 items
            if processed_items % 5 == 0:
                temp_file = file_path.replace('.json', '_temp.json')
                with open(temp_file, 'w', encoding='utf-8') as f:
                    json.dump(data, f, indent=2, ensure_ascii=False)
                logger.info(f"Progress saved: {processed_items} items processed, {updated_count} summaries updated")
    
    # Save final data
    backup_file = file_path.replace('.json', '_backup.json')
    with open(backup_file, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    logger.info(f"Backup saved to: {backup_file}")
    
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    
    logger.info(f"✓ COMPLETED: Updated {updated_count} summaries in {processed_items} items")
    return updated_count

if __name__ == "__main__":
    file_path = r"c:\Users\paree\Documents\Thesis\foreal\frs\data\processed\frs_resolved_readable.json"
    
    print("Starting summary update process...")
    print("This will:")
    print("1. Resolve Google News URLs to actual publisher URLs")
    print("2. Fetch webpage content")
    print("3. Extract and clean main text content")
    print("4. Update summary fields with real content")
    print()
    
    # Start with a small batch for testing
    updated_count = update_summaries(file_path, max_items=5, delay=3)
    print(f"\n✓ Successfully updated {updated_count} summaries")
    print("Check the log output above to see which URLs were processed.")