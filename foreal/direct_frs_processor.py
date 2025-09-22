#!/usr/bin/env python3
"""
Direct processor for the FRS dataset using cookie-accepting extractor
"""

import sys
import os
sys.path.append('.')

from cookie_accepting_extractor import CookieAcceptingExtractor
import json
import time
from pathlib import Path

def main():
    """Process the FRS dataset directly"""
    print("Processing FRS Dataset with Cookie-Accepting Extractor")
    print("=" * 60)
    
    input_file = "frs/data/processed/frs_resolved_readable.json"
    
    print(f"Found file: {input_file}")
    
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
                 "influenced by things like the content" in summary or  # Google text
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
    
    # Process ALL entries
    max_entries = len(entries_to_update)  # Process all entries
    print(f"Processing ALL {max_entries} entries...")
    
    # Initialize extractor
    extractor = CookieAcceptingExtractor(headless=True)
    
    try:
        updated_count = 0
        failed_count = 0
        
        for i, item in enumerate(entries_to_update[:max_entries]):
            print(f"\n[{i+1}/{max_entries}] Entry {item['entry_idx']}, Evidence {item['evidence_idx']}")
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
            
            # Rate limiting
            time.sleep(2)
        
        # Save results
        if updated_count > 0:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            output_file = f"frs/data/processed/frs_resolved_cookie_extracted_{timestamp}.json"
            
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            
            print(f"\n" + "="*60)
            print(f"EXTRACTION RESULTS:")
            print(f"Processed: {updated_count + failed_count}")
            print(f"Successfully updated: {updated_count}")
            print(f"Failed: {failed_count}")
            print(f"Success rate: {updated_count/(updated_count + failed_count)*100:.1f}%")
            print(f"Updated file saved to: {output_file}")
        else:
            print("\nNo entries were successfully updated")
    
    finally:
        extractor.close_browser()

if __name__ == "__main__":
    main()