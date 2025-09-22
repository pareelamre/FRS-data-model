#!/usr/bin/env python3
"""
Simple URL content extractor - opens URLs in browser and extracts summaries
"""

import json
import time
import requests
from bs4 import BeautifulSoup
from urllib.parse import urlparse
import webbrowser
from pathlib import Path

def extract_summary_from_url(url, max_length=500):
    """Extract summary from a URL using web scraping"""
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36'
        }
        
        response = requests.get(url, headers=headers, timeout=15)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.content, 'html.parser')
        
        # Try multiple strategies to find article content
        content = None
        
        # Strategy 1: Look for article content
        article = soup.find('article')
        if article:
            content = article.get_text(strip=True)
        
        # Strategy 2: Look for main content areas
        if not content:
            for selector in ['main', '.article-content', '.story-content', '.post-content']:
                element = soup.select_one(selector)
                if element:
                    content = element.get_text(strip=True)
                    break
        
        # Strategy 3: Get all paragraphs
        if not content:
            paragraphs = soup.find_all('p')
            content = ' '.join([p.get_text(strip=True) for p in paragraphs[:5]])
        
        # Clean and truncate
        if content:
            content = ' '.join(content.split())  # Remove extra whitespace
            if len(content) > max_length:
                content = content[:max_length] + "..."
            return content
        
        return "Could not extract content"
        
    except Exception as e:
        return f"Error extracting content: {str(e)}"

def process_urls_with_manual_assist(input_file, max_urls=10):
    """Process URLs with manual assistance for Google News resolution"""
    
    base_dir = Path(__file__).parent
    input_path = base_dir / "frs" / "data" / "processed" / "frs_resolved_readable.json"
    
    # Load data
    with open(input_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"Loaded {len(data)} entries")
    
    # Find entries with Google News URLs and empty summaries
    entries_to_process = []
    for entry_idx, entry in enumerate(data):
        evidence = entry.get('evidence', [])
        for evidence_idx, item in enumerate(evidence):
            url = item.get('url', '')
            summary = item.get('summary', '')
            
            if (url and 'news.google.com' in url and 
                (not summary or summary == "Summary not available" or len(summary) < 50)):
                entries_to_process.append({
                    'entry_idx': entry_idx,
                    'evidence_idx': evidence_idx,
                    'url': url,
                    'current_summary': summary
                })
    
    print(f"Found {len(entries_to_process)} URLs that need summary extraction")
    
    # Process first batch
    processed = 0
    successful = 0
    
    for i in range(min(max_urls, len(entries_to_process))):
        item = entries_to_process[i]
        
        print(f"\n{'='*80}")
        print(f"[{i+1}/{max_urls}] Processing URL...")
        print(f"Current summary: {item['current_summary']}")
        print(f"Google News URL: {item['url']}")
        
        # Open in browser for manual navigation
        print(f"\nOpening URL in browser...")
        webbrowser.open(item['url'])
        
        print(f"\nINSTRUCTIONS:")
        print(f"1. Click through the Google News redirect to reach the actual article")
        print(f"2. Copy the final article URL from your browser")
        print(f"3. Paste it below")
        
        final_url = input("Enter the final article URL (or press Enter to skip): ").strip()
        
        if final_url and final_url != item['url']:
            print(f"Extracting summary from: {final_url}")
            
            # Extract summary from the final URL
            summary = extract_summary_from_url(final_url)
            
            if summary and "Error" not in summary:
                # Update the data
                data[item['entry_idx']]['evidence'][item['evidence_idx']]['url'] = final_url
                data[item['entry_idx']]['evidence'][item['evidence_idx']]['summary'] = summary
                
                print(f"✓ SUCCESS!")
                print(f"Updated URL: {final_url}")
                print(f"Extracted summary: {summary[:200]}...")
                successful += 1
            else:
                print(f"✗ Failed to extract summary: {summary}")
        else:
            print(f"Skipped")
        
        processed += 1
        
        # Ask to continue
        if i < max_urls - 1:
            continue_choice = input(f"\nContinue to next URL? (y/n): ").lower().strip()
            if continue_choice != 'y':
                break
    
    # Save results
    if successful > 0:
        output_file = base_dir / f"frs_resolved_with_summaries_{max_urls}.json"
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        print(f"\n{'='*80}")
        print(f"SUMMARY:")
        print(f"Processed: {processed}")
        print(f"Successful: {successful}")
        print(f"Success rate: {successful/processed*100:.1f}%")
        print(f"Updated data saved to: {output_file}")
    else:
        print(f"\nNo successful extractions to save")

def main():
    """Main function"""
    print("URL Summary Extractor")
    print("=" * 40)
    print("This script will:")
    print("1. Find URLs with missing/poor summaries")
    print("2. Open them in your browser")
    print("3. Let you navigate to the final article")
    print("4. Extract and save the summary")
    
    process_urls_with_manual_assist(max_urls=10)

if __name__ == "__main__":
    main()