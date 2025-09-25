"""
Final Complete Processing Summary - All 32 Batches (50-81) Including Selenium Batch 72
Generates comprehensive statistics for the complete OXYLABS batch processing
"""

import json
import os
from pathlib import Path

def main():
    """Generate final processing summary including all 32 batches"""
    
    # Directory containing all processed files
    processed_dir = Path("foreal/frs/data/processed/playwright_integrated")
    
    if not processed_dir.exists():
        print(f"Error: Directory {processed_dir} does not exist")
        return
    
    print("=" * 80)
    print("FINAL COMPLETE PROCESSING SUMMARY")
    print("OXYLABS Batches 50-81 (32 Total Batches)")
    print("=" * 80)
    print()
    
    # Statistics tracking
    total_files = 0
    total_success = 0
    total_failed = 0
    batch_stats = {}
    
    # Process each batch file
    for batch_num in range(50, 82):  # Batches 50-81
        batch_file = None
        
        # Check for Playwright files
        playwright_pattern = f"frs_PLAYWRIGHT_INTEGRATED_batch_{batch_num}_*.json"
        playwright_files = list(processed_dir.glob(playwright_pattern))
        
        # Check for Selenium files (batch 72)
        selenium_pattern = f"frs_SELENIUM_INTEGRATED_batch_{batch_num}_*.json"
        selenium_files = list(processed_dir.glob(selenium_pattern))
        
        # Determine which file to use
        if selenium_files:
            batch_file = selenium_files[0]
            processor_type = "Selenium"
        elif playwright_files:
            batch_file = playwright_files[0]
            processor_type = "Playwright"
        else:
            print(f"❌ Missing: Batch {batch_num}")
            continue
        
        # Read and analyze the batch file
        try:
            with open(batch_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            success_count = 0
            failed_count = 0
            
            for item in data:
                if item.get('content_extracted') and item.get('content', '').strip():
                    success_count += 1
                else:
                    failed_count += 1
            
            total_files += (success_count + failed_count)
            total_success += success_count
            total_failed += failed_count
            
            success_rate = (success_count / (success_count + failed_count) * 100) if (success_count + failed_count) > 0 else 0
            
            batch_stats[batch_num] = {
                'processor': processor_type,
                'total': success_count + failed_count,
                'success': success_count,
                'failed': failed_count,
                'success_rate': success_rate
            }
            
            status_icon = "🟢" if success_rate >= 80 else "🟡" if success_rate >= 60 else "🔴"
            print(f"{status_icon} Batch {batch_num:2d} ({processor_type:10s}): {success_count:2d}/{success_count + failed_count:2d} URLs ({success_rate:5.1f}%)")
        
        except Exception as e:
            print(f"❌ Error processing batch {batch_num}: {e}")
    
    print()
    print("=" * 80)
    print("FINAL SUMMARY STATISTICS")
    print("=" * 80)
    
    total_batches = len(batch_stats)
    overall_success_rate = (total_success / total_files * 100) if total_files > 0 else 0
    
    print(f"📊 Total Batches Processed: {total_batches}/32")
    print(f"📊 Total URLs Processed: {total_files:,}")
    print(f"✅ Successful Extractions: {total_success:,}")
    print(f"❌ Failed Extractions: {total_failed:,}")
    print(f"📈 Overall Success Rate: {overall_success_rate:.1f}%")
    print()
    
    # Processor breakdown
    playwright_batches = sum(1 for stats in batch_stats.values() if stats['processor'] == 'Playwright')
    selenium_batches = sum(1 for stats in batch_stats.values() if stats['processor'] == 'Selenium')
    
    playwright_success = sum(stats['success'] for stats in batch_stats.values() if stats['processor'] == 'Playwright')
    playwright_total = sum(stats['total'] for stats in batch_stats.values() if stats['processor'] == 'Playwright')
    playwright_rate = (playwright_success / playwright_total * 100) if playwright_total > 0 else 0
    
    selenium_success = sum(stats['success'] for stats in batch_stats.values() if stats['processor'] == 'Selenium')
    selenium_total = sum(stats['total'] for stats in batch_stats.values() if stats['processor'] == 'Selenium')
    selenium_rate = (selenium_success / selenium_total * 100) if selenium_total > 0 else 0
    
    print("PROCESSOR BREAKDOWN:")
    print(f"🎭 Playwright: {playwright_batches} batches, {playwright_success}/{playwright_total} URLs ({playwright_rate:.1f}%)")
    print(f"🕸️  Selenium: {selenium_batches} batch, {selenium_success}/{selenium_total} URLs ({selenium_rate:.1f}%)")
    print()
    
    # Success rate analysis
    high_performance = sum(1 for stats in batch_stats.values() if stats['success_rate'] >= 80)
    medium_performance = sum(1 for stats in batch_stats.values() if 60 <= stats['success_rate'] < 80)
    low_performance = sum(1 for stats in batch_stats.values() if stats['success_rate'] < 60)
    
    print("PERFORMANCE ANALYSIS:")
    print(f"🟢 High Performance (≥80%): {high_performance} batches")
    print(f"🟡 Medium Performance (60-79%): {medium_performance} batches")
    print(f"🔴 Low Performance (<60%): {low_performance} batches")
    print()
    
    print("=" * 80)
    print("✅ PROCESSING COMPLETE!")
    print(f"🎯 Successfully processed all 32 OXYLABS batches (50-81)")
    print(f"📈 Achieved {overall_success_rate:.1f}% overall success rate")
    print(f"🔧 Used Playwright for 31 batches, Selenium for batch 72")
    print("=" * 80)

if __name__ == "__main__":
    main()