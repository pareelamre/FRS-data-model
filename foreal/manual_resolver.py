#!/usr/bin/env python3
"""
Tool to help manually extract URLs by providing a convenient interface
"""

import json
import webbrowser
import time
from urllib.parse import urlparse

def extract_urls_manually(input_file, start_index=0, batch_size=10):
    """Extract URLs manually with browser assistance"""
    
    # Load data
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Find all Google News URLs
    google_urls = []
    for entry_idx, entry in enumerate(data):
        evidence = entry.get('evidence', [])
        for evidence_idx, item in enumerate(evidence):
            url = item.get('url', '')
            if url and 'news.google.com' in url:
                google_urls.append({
                    'entry_index': entry_idx,
                    'evidence_index': evidence_idx,
                    'url': url,
                    'summary': item.get('summary', '')
                })
    
    print(f"Found {len(google_urls)} Google News URLs")
    
    # Process batch
    end_index = min(start_index + batch_size, len(google_urls))
    batch = google_urls[start_index:end_index]
    
    print(f"\nProcessing URLs {start_index + 1} to {end_index} of {len(google_urls)}")
    print("=" * 60)
    
    results = []
    
    for i, item in enumerate(batch, start_index + 1):
        print(f"\n[{i}/{len(google_urls)}] Processing URL...")
        print(f"Current summary: {item['summary'][:100]}...")
        print(f"URL: {item['url']}")
        
        # Open in browser
        try:
            webbrowser.open(item['url'])
            print("✓ Opened in browser")
        except Exception as e:
            print(f"✗ Failed to open: {e}")
        
        # Get user input
        print("\nInstructions:")
        print("1. Click the link in your browser")
        print("2. Wait for the page to load")
        print("3. Copy the final URL from the address bar")
        print("4. Paste it below (or press Enter to skip)")
        
        user_input = input("Final URL: ").strip()
        
        if user_input:
            # Validate URL
            try:
                parsed = urlparse(user_input)
                if parsed.scheme and parsed.netloc:
                    results.append({
                        'entry_index': item['entry_index'],
                        'evidence_index': item['evidence_index'],
                        'original_url': item['url'],
                        'resolved_url': user_input
                    })
                    print(f"✓ Saved: {user_input}")
                else:
                    print("✗ Invalid URL format")
                    results.append({
                        'entry_index': item['entry_index'],
                        'evidence_index': item['evidence_index'],
                        'original_url': item['url'],
                        'resolved_url': item['url']  # Keep original
                    })
            except:
                print("✗ Invalid URL")
                results.append({
                    'entry_index': item['entry_index'],
                    'evidence_index': item['evidence_index'],
                    'original_url': item['url'],
                    'resolved_url': item['url']  # Keep original
                })
        else:
            print("Skipped")
            results.append({
                'entry_index': item['entry_index'],
                'evidence_index': item['evidence_index'],
                'original_url': item['url'],
                'resolved_url': item['url']  # Keep original
            })
        
        time.sleep(1)  # Brief pause
    
    # Save results
    results_file = f"manual_resolution_batch_{start_index+1}_{end_index}.json"
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n✓ Results saved to: {results_file}")
    print(f"✓ Processed {len(results)} URLs")
    
    if end_index < len(google_urls):
        print(f"\nNext batch: Run with start_index={end_index}")
    else:
        print("\n✓ All URLs processed!")
    
    return results

def apply_manual_results(input_file, output_file, results_files):
    """Apply manually resolved URLs to the dataset"""
    
    # Load original data
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Load all results
    all_results = []
    for results_file in results_files:
        try:
            with open(results_file, 'r', encoding='utf-8') as f:
                results = json.load(f)
                all_results.extend(results)
            print(f"✓ Loaded {len(results)} results from {results_file}")
        except Exception as e:
            print(f"✗ Failed to load {results_file}: {e}")
    
    # Apply results
    updated_count = 0
    for result in all_results:
        entry_idx = result['entry_index']
        evidence_idx = result['evidence_index']
        resolved_url = result['resolved_url']
        
        if (entry_idx < len(data) and 
            evidence_idx < len(data[entry_idx].get('evidence', [])) and
            resolved_url != result['original_url']):
            
            data[entry_idx]['evidence'][evidence_idx]['url'] = resolved_url
            updated_count += 1
    
    # Save updated data
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    
    print(f"✓ Updated {updated_count} URLs")
    print(f"✓ Saved to: {output_file}")

if __name__ == "__main__":
    print("Manual URL Resolution Tool")
    print("=" * 40)
    
    # Start with first batch
    extract_urls_manually("frs_resolved_readable.json", start_index=0, batch_size=5)