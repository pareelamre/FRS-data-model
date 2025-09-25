#!/usr/bin/env python3
"""
OXYLABS Processing Monitor
=========================

Monitor the progress of OXYLABS batch processing in real-time.
"""

import json
import os
import time
from datetime import datetime
from pathlib import Path


def read_progress():
    """Read current processing progress."""
    progress_file = "oxylabs_processing_progress.json"
    
    if not os.path.exists(progress_file):
        return None
    
    try:
        with open(progress_file, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"Error reading progress: {e}")
        return None


def read_log_tail(filename="oxylabs_batch_processing.log", lines=10):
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
    output_dir = Path("foreal/frs/data/processed/integrated")
    if not output_dir.exists():
        return 0
    
    output_files = list(output_dir.glob("frs_INTEGRATED_OXYLABS_batch_*.json"))
    return len(output_files)


def display_status():
    """Display comprehensive processing status."""
    print("\n" + "="*60)
    print("OXYLABS BATCH PROCESSING STATUS")
    print("="*60)
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Progress information
    progress = read_progress()
    if progress:
        completed_batches = progress.get('completed_batches', [])
        total_batches = 80  # batches 2-81
        
        print(f"\nProgress:")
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
        print("\nProgress: No progress file found yet")
    
    # Output files
    output_count = count_output_files()
    print(f"\nOutput files created: {output_count}")
    
    # Recent log entries
    log_lines = read_log_tail()
    if log_lines:
        print(f"\nRecent log entries:")
        for line in log_lines[-5:]:  # Show last 5 lines
            print(f"  {line.strip()}")
    
    print("="*60)


def main():
    """Main monitoring loop."""
    print("OXYLABS Batch Processing Monitor")
    print("Press Ctrl+C to stop monitoring")
    print("-" * 40)
    
    try:
        while True:
            display_status()
            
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


if __name__ == "__main__":
    main()