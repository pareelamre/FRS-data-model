#!/usr/bin/env python3
"""
OXYLABS Redirect Processing Monitor
==================================

Monitor the progress of OXYLABS batch processing with redirect resolver in real-time.
"""

import json
import os
import time
from datetime import datetime
from pathlib import Path


def read_progress():
    """Read current processing progress."""
    progress_file = "oxylabs_redirect_progress.json"
    
    if not os.path.exists(progress_file):
        return None
    
    try:
        with open(progress_file, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"Error reading progress: {e}")
        return None


def read_log_tail(filename="oxylabs_redirect_processing.log", lines=10):
    """Read the last few lines from the log file."""
    if not os.path.exists(filename):
        return []
    
    try:
        with open(filename, 'r', encoding='utf-8') as f:
            all_lines = f.readlines()
            return all_lines[-lines:]
    except Exception as e:
        print(f"Error reading log: {e}")
        return []


def count_output_files():
    """Count the number of output files created."""
    output_dir = Path("foreal/frs/data/processed/integrated_redirect")
    if not output_dir.exists():
        return 0
    
    output_files = list(output_dir.glob("frs_INTEGRATED_REDIRECT_batch_*.json"))
    return len(output_files)


def get_latest_output_info():
    """Get information about the latest output file."""
    output_dir = Path("foreal/frs/data/processed/integrated_redirect")
    if not output_dir.exists():
        return None
    
    output_files = list(output_dir.glob("frs_INTEGRATED_REDIRECT_batch_*.json"))
    if not output_files:
        return None
    
    latest_file = max(output_files, key=lambda f: f.stat().st_mtime)
    
    try:
        with open(latest_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        total_entries = len(data)
        successful = sum(1 for entry in data if entry.get('success', False))
        
        return {
            'filename': latest_file.name,
            'total_entries': total_entries,
            'successful': successful,
            'success_rate': (successful / total_entries) * 100 if total_entries > 0 else 0,
            'file_size': latest_file.stat().st_size,
            'modified_time': datetime.fromtimestamp(latest_file.stat().st_mtime)
        }
    except Exception as e:
        return {'filename': latest_file.name, 'error': str(e)}


def display_status():
    """Display comprehensive processing status."""
    print("\n" + "="*70)
    print("OXYLABS REDIRECT PROCESSING STATUS")
    print("="*70)
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Progress information
    progress = read_progress()
    if progress:
        completed_batches = progress.get('completed_batches', [])
        total_batches = 80  # batches 2-81
        
        print(f"\nBatch Progress:")
        print(f"  Completed batches: {len(completed_batches)}/{total_batches}")
        print(f"  Remaining batches: {total_batches - len(completed_batches)}")
        print(f"  Completion rate: {(len(completed_batches)/total_batches)*100:.1f}%")
        
        if completed_batches:
            print(f"  Last completed: Batch {max(completed_batches)}")
            print(f"  Last updated: {progress.get('last_updated', 'Unknown')}")
        
        current_batch = progress.get('current_batch')
        if current_batch:
            print(f"  Currently processing: Batch {current_batch}")
    else:
        print("\nBatch Progress: No progress file found yet")
    
    # Output files information
    output_count = count_output_files()
    print(f"\nOutput Files:")
    print(f"  Files created: {output_count}")
    
    latest_info = get_latest_output_info()
    if latest_info:
        if 'error' in latest_info:
            print(f"  Latest file: {latest_info['filename']} (error reading: {latest_info['error']})")
        else:
            print(f"  Latest file: {latest_info['filename']}")
            print(f"  Entries: {latest_info['total_entries']}")
            print(f"  Successful: {latest_info['successful']} ({latest_info['success_rate']:.1f}%)")
            print(f"  File size: {latest_info['file_size']:,} bytes")
            print(f"  Modified: {latest_info['modified_time'].strftime('%H:%M:%S')}")
    
    # Recent log entries
    log_lines = read_log_tail()
    if log_lines:
        print(f"\nRecent Activity:")
        for line in log_lines[-3:]:  # Show last 3 lines
            clean_line = line.strip()
            if clean_line:
                # Extract just the important part of the log message
                if " - INFO - " in clean_line:
                    message = clean_line.split(" - INFO - ", 1)[1]
                    print(f"  {message}")
                elif " - ERROR - " in clean_line:
                    message = clean_line.split(" - ERROR - ", 1)[1]
                    print(f"  ERROR: {message}")
    
    print("="*70)


def display_overall_statistics():
    """Display overall processing statistics."""
    output_dir = Path("foreal/frs/data/processed/integrated_redirect")
    if not output_dir.exists():
        return
    
    output_files = list(output_dir.glob("frs_INTEGRATED_REDIRECT_batch_*.json"))
    if not output_files:
        return
    
    total_entries = 0
    total_successful = 0
    total_urls_processed = 0
    
    for file in output_files:
        try:
            with open(file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            total_entries += len(data)
            total_successful += sum(1 for entry in data if entry.get('success', False))
            
            # Count URLs processed (some entries might have resolution info)
            for entry in data:
                if 'resolution_info' in entry:
                    total_urls_processed += 1
                
        except Exception as e:
            print(f"Error reading {file.name}: {e}")
    
    if total_entries > 0:
        print(f"\nOverall Statistics:")
        print(f"  Total entries processed: {total_entries:,}")
        print(f"  Successful extractions: {total_successful:,}")
        print(f"  Overall success rate: {(total_successful/total_entries)*100:.1f}%")
        print(f"  URLs resolved: {total_urls_processed:,}")


def main():
    """Main monitoring loop."""
    print("OXYLABS Redirect Processing Monitor")
    print("Press Ctrl+C to stop monitoring")
    print("-" * 40)
    
    try:
        while True:
            display_status()
            display_overall_statistics()
            
            # Check if processing is complete
            progress = read_progress()
            if progress:
                completed = len(progress.get('completed_batches', []))
                if completed >= 80:
                    print("\n🎉 All batches completed!")
                    break
            
            # Wait before next update
            print(f"\nNext update in 60 seconds...")
            time.sleep(60)
            
    except KeyboardInterrupt:
        print("\n\nMonitoring stopped by user.")
    
    print("\nFinal status check...")
    display_status()
    display_overall_statistics()


if __name__ == "__main__":
    main()