#!/usr/bin/env python3
"""
Batch processor for extracting summaries from all URLs in frs_resolved_readable.json
"""

import sys
import os
sys.path.append('.')

from simple_content_extractor import SimpleContentExtractor
import json
import time
from pathlib import Path

def process_all_urls_in_batches(input_file, batch_size=20, max_total=100):
    """Process URLs in batches to extract summaries"""
    
    print(f"Processing file: {input_file}")
    print(f"Batch size: {batch_size}, Max total: {max_total}")
    
    try:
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
        print(f"Processing first {min(max_total, len(entries_to_update))} entries...")
        
        # Process entries in batches
        extractor = SimpleContentExtractor()
        updated_count = 0
        failed_count = 0
        total_processed = 0
        
        entries_to_process = entries_to_update[:max_total]
        
        for batch_start in range(0, len(entries_to_process), batch_size):
            batch_end = min(batch_start + batch_size, len(entries_to_process))
            batch = entries_to_process[batch_start:batch_end]
            
            print(f"\n{'='*60}")
            print(f"BATCH {batch_start//batch_size + 1}: Processing items {batch_start+1}-{batch_end}")
            print(f"{'='*60}")
            
            for i, item in enumerate(batch):
                item_num = batch_start + i + 1
                total_processed += 1
                
                print(f"\n[{item_num}/{len(entries_to_process)}] Entry {item['entry_idx']}, Evidence {item['evidence_idx']}")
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
                
                # Rate limiting between requests
                time.sleep(1.5)
            
            # Longer pause between batches
            if batch_end < len(entries_to_process):
                print(f"\nBatch complete. Pausing 10 seconds before next batch...")
                time.sleep(10)
        
        # Save results
        if updated_count > 0:
            # Create output filename
            input_path = Path(input_file)
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            output_file = input_path.parent / f"frs_resolved_batch_extracted_{timestamp}.json"
            
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            
            print(f"\n" + "="*80)
            print(f"BATCH EXTRACTION RESULTS:")
            print(f"Total processed: {total_processed}")
            print(f"Successfully updated: {updated_count}")
            print(f"Failed: {failed_count}")
            print(f"Success rate: {updated_count/(updated_count + failed_count)*100:.1f}%")
            print(f"Remaining to process: {len(entries_to_update) - total_processed}")
            print(f"Updated file saved to: {output_file}")
            
            return str(output_file)
        else:
            print("\nNo entries were successfully updated")
            return None
            
    except Exception as e:
        print(f"Error processing file: {e}")
        import traceback
        traceback.print_exc()
        return None

def main():
    """Main function for batch processing"""
    print("Batch URL Summary Extraction")
    print("=" * 40)
    
    # Find the input file
    input_file = "frs/data/processed/frs_resolved_readable.json"
    
    if not Path(input_file).exists():
        print(f"Could not find {input_file}")
        return
    
    print(f"Found file: {input_file}")
    
    # Ask user for batch parameters
    try:
        batch_size = int(input("Batch size (20): ") or "20")
        max_total = int(input("Max total URLs to process (100): ") or "100")
    except ValueError:
        batch_size = 20
        max_total = 100
    
    print(f"\nProcessing with batch_size={batch_size}, max_total={max_total}")
    
    result = process_all_urls_in_batches(input_file, batch_size=batch_size, max_total=max_total)
    
    if result:
        print(f"\n✓ Batch processing complete!")
        print(f"Results saved to: {result}")
    else:
        print("\n✗ Batch processing failed")

if __name__ == "__main__":
    main()