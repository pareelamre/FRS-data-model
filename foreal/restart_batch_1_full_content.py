#!/usr/bin/env python3
"""
Restart processing FRS dataset from batch 1 with full article content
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
    """Restart processing the FRS dataset from batch 1 with full content"""
    print("Restarting FRS Dataset Processing from Batch 1 - FULL CONTENT EXTRACTION")
    print("=" * 70)
    
    # Load original dataset
    base_dir = Path(__file__).parent
    input_file = base_dir / "frs/data/processed/frs_resolved_readable.json"
    with open(input_file, 'r', encoding='utf-8') as f:
        original_data = json.load(f)
    
    print(f"Loaded {len(original_data)} total entries")
    
    # Find ALL entries that need full content extraction (ignore previous processing)
    entries_to_update = []
    for entry_idx, entry in enumerate(original_data):
        evidence = entry.get('evidence', [])
        for evidence_idx, item in enumerate(evidence):
            url = item.get('url', '')
            summary = item.get('summary', '')
            
            # Check if has URL and needs full content extraction
            needs_update = (
                url and  # Has URL
                (not summary or  # No summary
                 "Non-personalized content" in summary or  # Google placeholder
                 "influenced by things like the content" in summary or  # Google text
                 len(summary) < 200 or  # Short summary (was inadequate)
                 summary.endswith('...'))  # Truncated summary
            )
            
            if needs_update:
                entries_to_update.append({
                    'entry_idx': entry_idx,
                    'evidence_idx': evidence_idx,
                    'url': url,
                    'current_summary': summary
                })
    
    print(f"Found {len(entries_to_update)} entries needing full content extraction")
    
    if len(entries_to_update) == 0:
        print("All entries already have adequate content!")
        return
    
    # Process in batches to save progress
    batch_size = 25  # Smaller batches for full content (takes more time)
    total_batches = (len(entries_to_update) + batch_size - 1) // batch_size
    
    # Initialize extractor
    extractor = CookieAcceptingExtractor(headless=True)
    
    try:
        updated_count = 0
        failed_count = 0
        
        # Start from batch 1
        for batch_num in range(total_batches):
            start_idx = batch_num * batch_size
            end_idx = min(start_idx + batch_size, len(entries_to_update))
            batch_items = entries_to_update[start_idx:end_idx]
            
            print(f"\n" + "="*70)
            print(f"PROCESSING BATCH {batch_num + 1}/{total_batches} - FULL CONTENT EXTRACTION")
            print(f"Items {start_idx + 1} to {end_idx} of {len(entries_to_update)}")
            print("="*70)
            
            batch_updated = 0
            batch_failed = 0
            
            for i, item in enumerate(batch_items):
                overall_idx = start_idx + i + 1
                print(f"\n[{overall_idx}/{len(entries_to_update)}] Entry {item['entry_idx']}, Evidence {item['evidence_idx']}")
                print(f"URL: {item['url'][:80]}...")
                
                # Extract FULL content with no length limit
                result, error = extractor.extract_content_comprehensive(item['url'], max_length=None)
                
                if result and result.get('content'):
                    # Update with FULL content
                    original_data[item['entry_idx']]['evidence'][item['evidence_idx']]['full_content'] = result['content']
                    # Keep a shorter summary for display but mark it as truncated from full content
                    if len(result['content']) > 800:
                        original_data[item['entry_idx']]['evidence'][item['evidence_idx']]['summary'] = result['content'][:800] + "..."
                        original_data[item['entry_idx']]['evidence'][item['evidence_idx']]['summary_truncated'] = True
                    else:
                        original_data[item['entry_idx']]['evidence'][item['evidence_idx']]['summary'] = result['content']
                        original_data[item['entry_idx']]['evidence'][item['evidence_idx']]['summary_truncated'] = False
                    
                    # Update URL if it was resolved
                    if result.get('final_url') != item['url']:
                        original_data[item['entry_idx']]['evidence'][item['evidence_idx']]['url'] = result['final_url']
                    
                    # Add extraction metadata
                    original_data[item['entry_idx']]['evidence'][item['evidence_idx']]['extraction_method'] = result['method']
                    original_data[item['entry_idx']]['evidence'][item['evidence_idx']]['word_count'] = result.get('word_count')
                    original_data[item['entry_idx']]['evidence'][item['evidence_idx']]['character_count'] = len(result['content'])
                    original_data[item['entry_idx']]['evidence'][item['evidence_idx']]['extracted_at'] = time.strftime("%Y-%m-%d %H:%M:%S")
                    original_data[item['entry_idx']]['evidence'][item['evidence_idx']]['content_type'] = 'full_article'
                    
                    updated_count += 1
                    batch_updated += 1
                    
                    content_preview = result['content'][:200] + "..." if len(result['content']) > 200 else result['content']
                    print(f"✓ SUCCESS: {result['method']} - {result.get('word_count', 0)} words, {len(result['content'])} characters")
                    print(f"Content preview: {content_preview}")
                else:
                    failed_count += 1
                    batch_failed += 1
                    print(f"✗ FAILED: {error}")
                
                # Rate limiting for full content (longer pause)
                time.sleep(3)
            
            # Save progress after each batch
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            output_file = base_dir / f"frs/data/processed/frs_FULL_CONTENT_batch_{batch_num+1}_{timestamp}.json"
            
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(original_data, f, indent=2, ensure_ascii=False)
            
            print(f"\n" + "-"*50)
            print(f"BATCH {batch_num + 1} RESULTS:")
            print(f"Batch processed: {batch_updated + batch_failed}")
            print(f"Batch successful: {batch_updated}")
            print(f"Batch failed: {batch_failed}")
            if batch_updated + batch_failed > 0:
                print(f"Batch success rate: {batch_updated/(batch_updated + batch_failed)*100:.1f}%")
            print(f"Total processed so far: {updated_count + failed_count}")
            print(f"Total successful so far: {updated_count}")
            print(f"Progress saved to: {output_file}")
            print("-"*50)
        
        # Save final results
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        final_output_file = base_dir / f"frs/data/processed/frs_FULL_CONTENT_COMPLETE_{timestamp}.json"
        
        with open(final_output_file, 'w', encoding='utf-8') as f:
            json.dump(original_data, f, indent=2, ensure_ascii=False)
        
        print(f"\n" + "="*70)
        print(f"FULL CONTENT EXTRACTION COMPLETE:")
        print(f"Total processed: {updated_count + failed_count}")
        print(f"Successfully updated: {updated_count}")
        print(f"Failed: {failed_count}")
        print(f"Overall success rate: {updated_count/(updated_count + failed_count)*100:.1f}%")
        print(f"Final complete file saved to: {final_output_file}")
        print("="*70)
    
    finally:
        extractor.close_browser()

if __name__ == "__main__":
    main()