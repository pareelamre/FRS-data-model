#!/usr/bin/env python3
"""
Update summaries in the FRS JSON file using content extraction
"""

import json
import requests
from bs4 import BeautifulSoup
from pathlib import Path
import time

def extract_content_from_url(url, max_length=500):
    """Extract content from URL with multiple strategies"""
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.5',
        }
        
        response = requests.get(url, headers=headers, timeout=15)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.content, 'html.parser')
        
        # Content extraction strategies
        strategies = [
            # News site specific
            ('.StoryBodyCompanionColumn', 'NY Times'),
            ('[data-module="ArticleBody"]', 'Article body'),
            ('.article-body', 'Article body class'),
            ('.entry-content', 'Entry content'),
            
            # Generic selectors
            ('article', 'Article tag'),
            ('main', 'Main content'),
            ('.content', 'Content class'),
            
            # Paragraph fallback
            ('p', 'Paragraphs')
        ]
        
        for selector, name in strategies:
            try:
                if selector == 'p':
                    paragraphs = soup.find_all('p')
                    meaningful_p = [p.get_text(strip=True) for p in paragraphs if len(p.get_text(strip=True)) > 30]
                    if meaningful_p:
                        content = ' '.join(meaningful_p[:3])
                        break
                else:
                    element = soup.select_one(selector)
                    if element:
                        content = element.get_text(strip=True)
                        if len(content) > 100:
                            break
            except:
                continue
        else:
            return "Could not extract content"
        
        # Clean and truncate
        content = ' '.join(content.split())
        if len(content) > max_length:
            content = content[:max_length] + "..."
            
        return content
        
    except Exception as e:
        return f"Error: {str(e)}"

def update_summaries_in_json(input_file, max_entries=10):
    """Update summaries in the JSON file"""
    
    # Load the data
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"Loaded {len(data)} entries from {input_file}")
    
    # Find entries that need summary updates
    entries_to_update = []
    
    for entry_idx, entry in enumerate(data):
        evidence = entry.get('evidence', [])
        for evidence_idx, item in enumerate(evidence):
            url = item.get('url', '')
            summary = item.get('summary', '')
            
            # Check if summary needs updating (more lenient criteria)
            needs_update = (
                url and  # Has URL
                not url.startswith('https://news.google.com') and  # Not a Google News redirect
                (not summary or  # No summary
                 summary == "Summary not available" or  # Default summary
                 "Non-personalized content is influenced" in summary or  # Google placeholder
                 "Personalized content and ads" in summary or  # Google placeholder
                 len(summary) < 100)  # Short summary
            )
            
            if needs_update:
                entries_to_update.append({
                    'entry_idx': entry_idx,
                    'evidence_idx': evidence_idx,
                    'url': url,
                    'current_summary': summary
                })
    
    print(f"Found {len(entries_to_update)} entries that need summary updates")
    
    if not entries_to_update:
        print("No entries need updating!")
        return
    
    # Process entries
    updated_count = 0
    failed_count = 0
    
    for i, item in enumerate(entries_to_update[:max_entries]):
        print(f"\n[{i+1}/{min(max_entries, len(entries_to_update))}] Processing...")
        print(f"URL: {item['url']}")
        print(f"Current: {item['current_summary']}")
        
        # Extract content
        new_summary = extract_content_from_url(item['url'])
        
        if new_summary and not new_summary.startswith("Error") and not new_summary.startswith("Could not"):
            # Update the data
            data[item['entry_idx']]['evidence'][item['evidence_idx']]['summary'] = new_summary
            updated_count += 1
            print(f"✓ SUCCESS: {new_summary[:100]}...")
        else:
            failed_count += 1
            print(f"✗ FAILED: {new_summary}")
        
        # Rate limiting
        time.sleep(2)
    
    # Save updated data
    if updated_count > 0:
        output_file = input_file.parent / f"frs_resolved_readable_updated_summaries.json"
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        print(f"\n" + "=" * 60)
        print(f"SUMMARY UPDATE RESULTS:")
        print(f"Processed: {updated_count + failed_count}")
        print(f"Successfully updated: {updated_count}")
        print(f"Failed: {failed_count}")
        print(f"Success rate: {updated_count/(updated_count + failed_count)*100:.1f}%")
        print(f"Updated file saved to: {output_file}")
        print("=" * 60)
    else:
        print("\nNo summaries were successfully updated")

def main():
    """Main function"""
    base_dir = Path(__file__).parent
    input_file = base_dir / "frs" / "data" / "processed" / "frs_resolved_readable.json"
    
    print("FRS Summary Updater")
    print("=" * 40)
    print(f"Input file: {input_file}")
    print("This will extract content from URLs and update summary fields")
    
    update_summaries_in_json(input_file, max_entries=10)

if __name__ == "__main__":
    main()