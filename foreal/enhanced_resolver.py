#!/usr/bin/env python3
"""
Enhanced Google News URL resolver with session persistence and better redirect handling
"""

import requests
import re
from urllib.parse import urlparse, unquote
from html import unescape
import time
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def resolve_google_news_enhanced(url: str, max_redirects=10) -> str:
    """Enhanced Google News URL resolver with better redirect handling"""
    
    # Create a session to maintain cookies
    session = requests.Session()
    session.headers.update({
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36',
        'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
        'Accept-Language': 'en-US,en;q=0.5',
        'Accept-Encoding': 'gzip, deflate, br',
        'Connection': 'keep-alive',
        'Upgrade-Insecure-Requests': '1',
    })
    
    current_url = url
    
    for redirect_count in range(max_redirects):
        try:
            logger.info(f"Redirect {redirect_count}: {current_url[:100]}")
            
            # Handle Google News URLs
            if "news.google.com" in current_url:
                # Convert RSS to regular format
                current_url = current_url.replace("/rss/articles/", "/articles/")
                
                # Add locale parameters
                if "hl=" not in current_url:
                    separator = "&" if "?" in current_url else "?"
                    current_url += f"{separator}hl=en-US&gl=US&ceid=US:en"
            
            # Make request
            response = session.get(current_url, allow_redirects=False, timeout=15)
            
            # Check for redirects
            if response.status_code in [301, 302, 303, 307, 308]:
                location = response.headers.get('Location')
                if location:
                    current_url = location
                    continue
            
            # If we're no longer on Google News, we found the target
            if "news.google.com" not in current_url:
                logger.info(f"✓ Resolved to: {current_url}")
                return current_url
            
            # Parse response for redirect URLs
            if response.status_code == 200:
                content = response.text
                
                # Look for meta refresh
                meta_match = re.search(r'<meta[^>]+http-equiv=["\']refresh["\'][^>]+content=["\'][^"\']*url=([^"\']+)', content, re.I)
                if meta_match:
                    current_url = unescape(meta_match.group(1))
                    continue
                
                # Look for JavaScript redirects
                js_patterns = [
                    r'window\.location\.href\s*=\s*["\']([^"\']+)["\']',
                    r'window\.location\s*=\s*["\']([^"\']+)["\']',
                    r'location\.href\s*=\s*["\']([^"\']+)["\']',
                ]
                
                for pattern in js_patterns:
                    js_match = re.search(pattern, content, re.I)
                    if js_match:
                        current_url = unescape(js_match.group(1))
                        break
                else:
                    # Look for any HTTP(S) links that aren't Google
                    links = re.findall(r'href=["\']?(https?://[^"\'>\s]+)["\']?', content, re.I)
                    for link in links:
                        if "news.google.com" not in link and "google.com" not in link:
                            current_url = link
                            break
                    else:
                        break
            else:
                break
                
        except Exception as e:
            logger.warning(f"Error in redirect {redirect_count}: {e}")
            break
    
    # If still on Google News, try to extract from URL structure
    if "news.google.com" in current_url:
        # Some Google News URLs encode the target URL
        if "/articles/" in current_url:
            # Try to decode the article ID
            try:
                import base64
                parts = current_url.split("/articles/")[-1].split("?")[0]
                # This is a complex encoding, might need different approach
                logger.warning(f"Could not fully resolve: {current_url}")
                return current_url
            except:
                pass
    
    return current_url

def test_resolver():
    """Test the resolver with sample URLs"""
    test_urls = [
        "https://news.google.com/rss/articles/CBMigwFBVV95cUxQa2RBOFNlZlZRUFU1ODBLM0hlemxvMFNMOWloalAxN09sLWNwa0tmbTBWT19GRlBJMUljMGh3bGI0YWJxWjE2M2N5NTVET3ZiSXdNVUtaN2dtbVN0TW9jUmJ2UjN1V0FsbjYxNVlWY21pelk3SlU2M0xmcVRsQTR3UFVnZw?oc=5"
    ]
    
    for url in test_urls:
        print(f"Original: {url}")
        resolved = resolve_google_news_enhanced(url)
        print(f"Resolved: {resolved}")
        print()

if __name__ == "__main__":
    test_resolver()