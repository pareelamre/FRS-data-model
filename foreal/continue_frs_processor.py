#!/usr/bin/env python3
"""
Continue processing FRS dataset from where we left off
"""

import sys
import os
from pathlib import Path

# Add current directory to path for imports
sys.path.append(str(Path(__file__).parent))

from cookie_accepting_extractor import CookieAcceptingExtractor
import json
import time
from pathlib import Path

def main():
    """Continue processing the FRS dataset from last checkpoint"""
    print("Continuing FRS Dataset Processing with Cookie-Accepting Extractor")
    print("=" * 60)
    
    # Load original dataset
    base_dir = Path(__file__).parent
    input_file = base_dir / "frs/data/processed/frs_resolved_readable.json"
    with open(input_file, 'r', encoding='utf-8') as f:
        original_data = json.load(f)
    
    # Load already processed data if it exists
    processed_file = base_dir / "frs/data/processed/frs_resolved_cookie_extracted_20250922_123940.json"
    try:
        with open(processed_file, 'r', encoding='utf-8') as f:
            processed_data = json.load(f)
        print(f"Found existing processed file with {len(processed_data)} entries")
    except FileNotFoundError:
        print("No existing processed file found, starting fresh")
        processed_data = original_data.copy()
    
    print(f"Loaded {len(original_data)} total entries")
    
    # Find entries that still need updating
    entries_to_update = []
    for entry_idx, entry in enumerate(processed_data):
        evidence = entry.get('evidence', [])
        for evidence_idx, item in enumerate(evidence):
            url = item.get('url', '')
            summary = item.get('summary', '')
            extracted_at = item.get('extracted_at', '')
            
            # Check if needs updating (hasn't been processed yet)
            needs_update = (
                url and  # Has URL
                not extracted_at and  # Hasn't been extracted yet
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
    
    print(f"Found {len(entries_to_update)} entries still to update")
    
    if len(entries_to_update) == 0:
        print("All entries have already been processed!")
        return
    
    # Process in batches to save progress
    batch_size = 50
    total_batches = (len(entries_to_update) + batch_size - 1) // batch_size
    
    # Initialize extractor
    extractor = CookieAcceptingExtractor(headless=True)
    
    try:
        updated_count = 0
        failed_count = 0
        
        for batch_num in range(total_batches):
            start_idx = batch_num * batch_size
            end_idx = min(start_idx + batch_size, len(entries_to_update))
            batch_items = entries_to_update[start_idx:end_idx]
            
            print(f"\n" + "="*60)
            print(f"PROCESSING BATCH {batch_num + 1}/{total_batches}")
            print(f"Items {start_idx + 1} to {end_idx} of {len(entries_to_update)}")
            print("="*60)
            
            batch_updated = 0
            batch_failed = 0
            
            for i, item in enumerate(batch_items):
                overall_idx = start_idx + i + 1
                print(f"\n[{overall_idx}/{len(entries_to_update)}] Entry {item['entry_idx']}, Evidence {item['evidence_idx']}")
                print(f"URL: {item['url'][:80]}...")
                
                result, error = extractor.extract_content_comprehensive(item['url'], max_length=None)
                
                if result and result.get('content'):
                    # Update the data
                    processed_data[item['entry_idx']]['evidence'][item['evidence_idx']]['summary'] = result['content']
                    
                    # Update URL if it was resolved
                    if result.get('final_url') != item['url']:
                        processed_data[item['entry_idx']]['evidence'][item['evidence_idx']]['url'] = result['final_url']
                    
                    # Add extraction metadata
                    processed_data[item['entry_idx']]['evidence'][item['evidence_idx']]['extraction_method'] = result['method']
                    processed_data[item['entry_idx']]['evidence'][item['evidence_idx']]['word_count'] = result.get('word_count')
                    processed_data[item['entry_idx']]['evidence'][item['evidence_idx']]['extracted_at'] = time.strftime("%Y-%m-%d %H:%M:%S")
                    
                    updated_count += 1
                    batch_updated += 1
                    print(f"✓ SUCCESS: {result['method']} - {result.get('word_count', 0)} words")
                    print(f"Summary: {result['content'][:100]}...")
                else:
                    failed_count += 1
                    batch_failed += 1
                    print(f"✗ FAILED: {error}")
                
                # Rate limiting
                time.sleep(2)
            
            # Save progress after each batch
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            output_file = base_dir / f"frs/data/processed/frs_resolved_cookie_extracted_batch_{batch_num+1}_{timestamp}.json"
            
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(processed_data, f, indent=2, ensure_ascii=False)
            
            print(f"\n" + "-"*40)
            print(f"BATCH {batch_num + 1} RESULTS:")
            print(f"Batch processed: {batch_updated + batch_failed}")
            print(f"Batch successful: {batch_updated}")
            print(f"Batch failed: {batch_failed}")
            if batch_updated + batch_failed > 0:
                print(f"Batch success rate: {batch_updated/(batch_updated + batch_failed)*100:.1f}%")
            print(f"Total processed so far: {updated_count + failed_count}")
            print(f"Total successful so far: {updated_count}")
            print(f"Progress saved to: {output_file}")
            print("-"*40)
        
        # Save final results
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        final_output_file = base_dir / f"frs/data/processed/frs_resolved_cookie_extracted_COMPLETE_{timestamp}.json"
        
        with open(final_output_file, 'w', encoding='utf-8') as f:
            json.dump(processed_data, f, indent=2, ensure_ascii=False)
        
        print(f"\n" + "="*60)
        print(f"FINAL EXTRACTION RESULTS:")
        print(f"Total processed: {updated_count + failed_count}")
        print(f"Successfully updated: {updated_count}")
        print(f"Failed: {failed_count}")
        print(f"Overall success rate: {updated_count/(updated_count + failed_count)*100:.1f}%")
        print(f"Final complete file saved to: {final_output_file}")
        print("="*60)
    
    finally:
        extractor.close_browser()

if __name__ == "__main__":
    main()