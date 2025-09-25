#!/usr/bin/env python3
"""
Resume processing from batch 50 with careful checking to avoid reprocessing
"""

import asyncio
import json
import logging
import os
import sys
from pathlib import Path
from datetime import datetime

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('resume_batch_50_processing.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def check_processed_urls(batch_num):
    """Check what URLs have already been processed for a batch"""
    output_file = f"foreal/frs/data/processed/integrated_redirect/frs_INTEGRATED_REDIRECT_batch_{batch_num}_*.json"
    
    # Find existing output file
    output_dir = Path("foreal/frs/data/processed/integrated_redirect")
    existing_files = list(output_dir.glob(f"frs_INTEGRATED_REDIRECT_batch_{batch_num}_*.json"))
    
    if existing_files:
        # Load the existing processed file
        with open(existing_files[0], 'r', encoding='utf-8') as f:
            processed_data = json.load(f)
        
        processed_urls = set()
        for item in processed_data:
            if 'original_url' in item:
                processed_urls.add(item['original_url'])
        
        logger.info(f"Found {len(processed_urls)} already processed URLs in batch {batch_num}")
        return processed_urls
    
    return set()

def get_original_batch_urls(batch_num):
    """Get all evidence URLs from original OXYLABS batch file"""
    batch_file = f"foreal/frs/data/processed/frs_OXYLABS_batch_{batch_num}_*.json"
    batch_dir = Path("foreal/frs/data/processed")
    batch_files = list(batch_dir.glob(f"frs_OXYLABS_batch_{batch_num}_*.json"))
    
    if not batch_files:
        logger.error(f"No original batch file found for batch {batch_num}")
        return []
    
    with open(batch_files[0], 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    all_urls = []
    for entry in data:
        if 'evidence' in entry and isinstance(entry['evidence'], list):
            for evidence in entry['evidence']:
                if 'url' in evidence:
                    all_urls.append(evidence['url'])
    
    logger.info(f"Batch {batch_num} has {len(all_urls)} total evidence URLs")
    return all_urls

def main():
    """Main function to check status and determine resumption point"""
    print("Resume Processing Analysis")
    print("=" * 50)
    
    # Check what's been processed
    for batch_num in [50, 51, 52]:
        print(f"\n📊 Checking batch {batch_num}:")
        
        # Get original URLs
        original_urls = get_original_batch_urls(batch_num)
        
        # Get processed URLs
        processed_urls = check_processed_urls(batch_num)
        
        if not original_urls:
            print(f"   ❌ No original batch file found")
            continue
            
        if not processed_urls:
            print(f"   📝 Not processed yet - {len(original_urls)} URLs pending")
            continue
        
        # Calculate what's missing
        original_set = set(original_urls)
        missing_urls = original_set - processed_urls
        
        print(f"   📈 Original URLs: {len(original_urls)}")
        print(f"   ✅ Processed URLs: {len(processed_urls)}")
        print(f"   ⏳ Missing URLs: {len(missing_urls)}")
        
        if missing_urls:
            print(f"   🔄 Batch {batch_num} needs completion ({len(missing_urls)} URLs remaining)")
        else:
            print(f"   ✅ Batch {batch_num} is complete")
    
    print(f"\n🎯 Recommendation:")
    
    # Check batch 50 status
    batch_50_original = set(get_original_batch_urls(50))
    batch_50_processed = check_processed_urls(50)
    batch_50_missing = batch_50_original - batch_50_processed
    
    if batch_50_missing:
        print(f"   Resume from batch 50 (complete {len(batch_50_missing)} remaining URLs)")
        print(f"   Missing URLs from batch 50:")
        for url in sorted(list(batch_50_missing))[:5]:
            print(f"     - {url}")
        if len(batch_50_missing) > 5:
            print(f"     ... and {len(batch_50_missing) - 5} more")
    else:
        print(f"   Start from batch 51 (batch 50 is complete)")

if __name__ == "__main__":
    main()