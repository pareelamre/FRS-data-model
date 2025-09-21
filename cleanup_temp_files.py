#!/usr/bin/env python3

import os
import glob

def cleanup_temp_files():
    """Remove temporary files from the attribute analysis process."""
    
    files_to_remove = []
    
    # Add temp files pattern
    temp_files = glob.glob('forecasting_attribute_analysis_responses_temp_*.json')
    files_to_remove.extend(temp_files)
    
    # Add debug/working scripts
    working_scripts = [
        'debug_parse_attribute_responses.py',
        'parse_attribute_responses.py',
        'parse_attribute_responses_final.py', 
        'parse_attribute_responses_improved.py',
        'fix_missing_response.py'
    ]
    
    # Only add scripts that exist
    for script in working_scripts:
        if os.path.exists(script):
            files_to_remove.append(script)
    
    # Add the original incomplete data file
    if os.path.exists('forecasting_attribute_analysis_responses.json'):
        files_to_remove.append('forecasting_attribute_analysis_responses.json')
    
    print(f"Found {len(files_to_remove)} files to remove:")
    for file in sorted(files_to_remove):
        print(f"  - {file}")
    
    if files_to_remove:
        confirm = input(f"\nRemove these {len(files_to_remove)} files? (y/N): ")
        if confirm.lower() == 'y':
            removed_count = 0
            for file in files_to_remove:
                try:
                    os.remove(file)
                    print(f"✓ Removed: {file}")
                    removed_count += 1
                except OSError as e:
                    print(f"✗ Failed to remove {file}: {e}")
            
            print(f"\n✓ Successfully removed {removed_count}/{len(files_to_remove)} files")
            
            # Show what's left
            print(f"\n=== IMPORTANT FILES KEPT ===")
            important_files = [
                'forecasting_attribute_analysis_responses_fixed.json',
                'Models/DeepSeek-R1/attribute_analysis_responses.json',
                'Models/DeepSeek-R1/predicted_future_events_responses.json'
            ]
            
            for file in important_files:
                if os.path.exists(file):
                    print(f"✓ {file}")
                else:
                    print(f"✗ {file} (not found)")
        else:
            print("Cleanup cancelled.")
    else:
        print("No files found to remove.")

if __name__ == "__main__":
    cleanup_temp_files()