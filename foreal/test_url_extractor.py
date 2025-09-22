#!/usr/bin/env python3
"""
Simple content extractor for a specific URL
"""

import requests
from bs4 import BeautifulSoup
import json
from pathlib import Path

def extract_content_from_url(url, max_length=500):
    """Extract content from a specific URL"""
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.5',
            'Accept-Encoding': 'gzip, deflate, br',
            'Connection': 'keep-alive',
            'Upgrade-Insecure-Requests': '1',
        }
        
        print(f"Fetching content from: {url}")
        response = requests.get(url, headers=headers, timeout=15)
        response.raise_for_status()
        
        print(f"✓ Successfully fetched page (status: {response.status_code})")
        
        soup = BeautifulSoup(response.content, 'html.parser')
        
        # Extract title
        title = soup.find('title')
        title_text = title.get_text(strip=True) if title else "No title found"
        print(f"Title: {title_text}")
        
        # Try multiple strategies to find article content
        content_strategies = [
            # Strategy 1: Look for specific NYTimes selectors
            ('.StoryBodyCompanionColumn', 'NY Times story body'),
            ('[data-module="ArticleBody"]', 'Article body module'),
            
            # Strategy 2: Common article selectors
            ('article', 'Article tag'),
            ('.article-content', 'Article content class'),
            ('.story-content', 'Story content class'),
            ('.post-content', 'Post content class'),
            ('main', 'Main content'),
            
            # Strategy 3: Paragraph-based extraction
            ('p', 'Paragraphs')
        ]
        
        content = None
        strategy_used = None
        
        for selector, description in content_strategies:
            try:
                if selector == 'p':
                    # Special handling for paragraphs
                    paragraphs = soup.find_all('p')
                    if paragraphs:
                        # Filter out very short paragraphs and get meaningful content
                        meaningful_paragraphs = [p.get_text(strip=True) for p in paragraphs 
                                               if len(p.get_text(strip=True)) > 50]
                        if meaningful_paragraphs:
                            content = ' '.join(meaningful_paragraphs[:5])  # First 5 meaningful paragraphs
                            strategy_used = f"{description} ({len(meaningful_paragraphs)} found)"
                            break
                else:
                    element = soup.select_one(selector)
                    if element:
                        content = element.get_text(strip=True)
                        if len(content) > 100:  # Only use if substantial content
                            strategy_used = description
                            break
            except Exception as e:
                print(f"Strategy '{description}' failed: {e}")
                continue
        
        if content:
            # Clean the content
            content = ' '.join(content.split())  # Remove extra whitespace
            
            print(f"✓ Content extracted using: {strategy_used}")
            print(f"Content length: {len(content)} characters")
            
            # Truncate if too long
            if len(content) > max_length:
                content = content[:max_length] + "..."
                print(f"Content truncated to {max_length} characters")
            
            return content, title_text
        else:
            return "Could not extract meaningful content from this page", title_text
        
    except Exception as e:
        error_msg = f"Error fetching content: {str(e)}"
        print(f"✗ {error_msg}")
        return error_msg, "Error"

def test_single_url():
    """Test with the NY Times URL"""
    url = "https://www.nytimes.com/live/2025/04/04/business/trump-tariffs-stocks-economy"
    
    print("Content Extractor Test")
    print("=" * 60)
    
    content, title = extract_content_from_url(url, max_length=800)
    
    print(f"\n" + "=" * 60)
    print("EXTRACTED CONTENT:")
    print(f"Title: {title}")
    print(f"\nSummary: {content}")
    print("=" * 60)
    
    # Save as example
    result = {
        "url": url,
        "title": title,
        "summary": content,
        "extraction_timestamp": "2025-09-22"
    }
    
    with open("test_extraction_result.json", 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    
    print(f"✓ Result saved to: test_extraction_result.json")
    
    return result

if __name__ == "__main__":
    test_single_url()