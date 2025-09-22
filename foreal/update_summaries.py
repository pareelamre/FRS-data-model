#!/usr/bin/env python3
"""
Script to fetch webpage content and update summary fields in frs_resolved_readable.json
"""

import json
import requests
from bs4 import BeautifulSoup
import time
import re
from urllib.parse import urlparse
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def clean_text(text):
    """Clean and normalize text content"""
    if not text:
        return ""
    
    # Remove extra whitespace and normalize
    text = re.sub(r'\s+', ' ', text.strip())
    # Remove common boilerplate text
    text = re.sub(r'Non-personalized content.*?previous Google searches\.?', '', text, flags=re.IGNORECASE | re.DOTALL)
    return text[:500]  # Limit to 500 characters

def fetch_webpage_content(url, timeout=10):
    """
    Fetch and extract main content from a webpage
    """
    try:
        # Skip if it's a Google News redirect
        if 'news.google.com' in url and '/rss/articles/' in url:
            logger.warning(f"Skipping Google News redirect: {url}")
            return None
            
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
        
        response = requests.get(url, headers=headers, timeout=timeout)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.content, 'html.parser')
        
        # Remove script and style elements
        for script in soup(["script", "style", "nav", "footer", "header"]):
            script.decompose()
        
        # Try to find main content
        content = ""
        
        # Look for common content containers
        main_selectors = [
            'main',
            'article',
            '[role="main"]',
            '.content',
            '.main-content',
            '.article-content',
            '.post-content',
            '#content',
            '.entry-content'
        ]
        
        for selector in main_selectors:
            main_content = soup.select_one(selector)
            if main_content:
                content = main_content.get_text()
                break
        
        # Fallback to body if no main content found
        if not content:
            body = soup.find('body')
            if body:
                content = body.get_text()
        
        # Clean and return content
        cleaned_content = clean_text(content)
        return cleaned_content if len(cleaned_content) > 50 else None
        
    except requests.exceptions.Timeout:
        logger.warning(f"Timeout fetching: {url}")
        return None
    except requests.exceptions.RequestException as e:
        logger.warning(f"Error fetching {url}: {str(e)}")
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

def update_summaries(file_path, max_items=None, delay=1):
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
        
        # Process evidence URLs
        if 'evidence' in item:
            for j, evidence in enumerate(item['evidence']):
                if 'url' in evidence and 'summary' in evidence:
                    
                    # Check if summary needs updating
                    if should_update_summary(evidence['summary']):
                        logger.info(f"Processing item {i+1}, evidence {j+1}: {evidence['url']}")
                        
                        # Fetch new content
                        new_summary = fetch_webpage_content(evidence['url'])
                        
                        if new_summary:
                            evidence['summary'] = new_summary
                            updated_count += 1
                            updated_this_item = True
                            logger.info(f"Updated summary: {new_summary[:100]}...")
                        else:
                            logger.warning(f"Could not fetch content for: {evidence['url']}")
                        
                        # Add delay to be respectful to servers
                        time.sleep(delay)
        
        if updated_this_item:
            processed_items += 1
    
    # Save updated data
    backup_file = file_path.replace('.json', '_backup.json')
    with open(backup_file, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    logger.info(f"Backup saved to: {backup_file}")
    
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    
    logger.info(f"Updated {updated_count} summaries in {processed_items} items")
    return updated_count

if __name__ == "__main__":
    file_path = r"c:\Users\paree\Documents\Thesis\foreal\frs\data\processed\frs_resolved_readable.json"
    
    # Start with just a few items to test
    updated_count = update_summaries(file_path, max_items=5, delay=2)
    print(f"Successfully updated {updated_count} summaries")