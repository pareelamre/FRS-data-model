#!/usr/bin/env python3
"""
OXYLABS Batch Processor for FRS Dataset (Batches 2-81)
====================================================

This script processes OXYLABS batch files 2-81 using our proven integrated 
URL resolution and content extraction pipeline that achieved 94.2% success rate.

Features:
- Integrated Playwright URL resolution + Selenium content extraction
- Advanced consent handling with 5-layer nested support
- Progress tracking and checkpoint recovery
- Batch processing with incremental saving
- Error handling and retry mechanisms
- Comprehensive logging and metrics
"""

import asyncio
import json
import logging
import os
import time
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional
import traceback
import sys

# Import our proven integrated resolver/extractor
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('oxylabs_batch_processing.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class OXYLABSBatchProcessor:
    """Process OXYLABS batch files using integrated URL resolution and content extraction."""
    
    def __init__(self, start_batch: int = 2, end_batch: int = 81):
        self.start_batch = start_batch
        self.end_batch = end_batch
        self.base_path = Path("foreal/frs/data/processed")
        self.output_base = Path("foreal/frs/data/processed/integrated")
        self.output_base.mkdir(exist_ok=True)
        
        # Progress tracking
        self.progress_file = "oxylabs_processing_progress.json"
        self.load_progress()
        
        # Statistics
        self.stats = {
            'batches_processed': 0,
            'total_entries': 0,
            'total_evidence_urls': 0,
            'successful_extractions': 0,
            'failed_extractions': 0,
            'start_time': None,
            'end_time': None
        }
    
    def load_progress(self):
        """Load processing progress from checkpoint file."""
        self.progress = {'completed_batches': [], 'current_batch': None, 'last_updated': None}
        if os.path.exists(self.progress_file):
            try:
                with open(self.progress_file, 'r', encoding='utf-8') as f:
                    self.progress = json.load(f)
                logger.info(f"Loaded progress: {len(self.progress['completed_batches'])} batches completed")
            except Exception as e:
                logger.warning(f"Could not load progress file: {e}")
    
    def save_progress(self):
        """Save current processing progress."""
        self.progress['last_updated'] = datetime.now().isoformat()
        try:
            with open(self.progress_file, 'w', encoding='utf-8') as f:
                json.dump(self.progress, f, indent=2)
        except Exception as e:
            logger.error(f"Could not save progress: {e}")
    
    def get_batch_files(self) -> List[Path]:
        """Get list of OXYLABS batch files to process."""
        batch_files = []
        for batch_num in range(self.start_batch, self.end_batch + 1):
            # Skip already completed batches
            if batch_num in self.progress['completed_batches']:
                logger.info(f"Skipping batch {batch_num} (already completed)")
                continue
                
            pattern = f"frs_OXYLABS_batch_{batch_num}_*.json"
            matching_files = list(self.base_path.glob(pattern))
            
            if matching_files:
                batch_files.append(matching_files[0])  # Take the first match
                logger.info(f"Found batch {batch_num}: {matching_files[0].name}")
            else:
                logger.warning(f"No file found for batch {batch_num} with pattern {pattern}")
        
        return batch_files
    
    def load_batch_data(self, batch_file: Path) -> List[Dict[str, Any]]:
        """Load and validate batch data from OXYLABS file."""
        try:
            with open(batch_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            if not isinstance(data, list):
                logger.error(f"Batch file {batch_file} does not contain a list")
                return []
            
            logger.info(f"Loaded {len(data)} entries from {batch_file.name}")
            return data
        
        except Exception as e:
            logger.error(f"Error loading batch file {batch_file}: {e}")
            return []
    
    def extract_evidence_urls(self, batch_data: List[Dict[str, Any]]) -> List[str]:
        """Extract all evidence URLs from batch data."""
        urls = []
        for entry in batch_data:
            try:
                evidence = entry.get('evidence', [])
                for evidence_item in evidence:
                    if isinstance(evidence_item, dict) and 'url' in evidence_item:
                        urls.append(evidence_item['url'])
            except Exception as e:
                logger.warning(f"Error extracting URLs from entry: {e}")
        return urls
    
    async def process_single_batch(self, batch_file: Path) -> Dict[str, Any]:
        """Process a single OXYLABS batch file."""
        batch_num = self.extract_batch_number(batch_file)
        logger.info(f"Processing batch {batch_num}: {batch_file.name}")
        
        # Load batch data
        batch_data = self.load_batch_data(batch_file)
        if not batch_data:
            return {'batch_num': batch_num, 'success': False, 'error': 'Failed to load batch data'}
        
        # Extract evidence URLs
        evidence_urls = self.extract_evidence_urls(batch_data)
        logger.info(f"Batch {batch_num}: Found {len(evidence_urls)} evidence URLs to process")
        
        if not evidence_urls:
            logger.warning(f"Batch {batch_num}: No evidence URLs found")
            return {'batch_num': batch_num, 'success': True, 'urls_processed': 0, 'successful': 0, 'failed': 0}
        
        # Import and run integrated resolver/extractor
        try:
            # Import the integrated resolver/extractor from our proven solution
            from frs_integrated_resolver_extractor import IntegratedProcessor
            
            # Create output filename
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_filename = f"frs_INTEGRATED_OXYLABS_batch_{batch_num}_{timestamp}.json"
            output_path = self.output_base / output_filename
            
            # Initialize and run the integrated processor
            processor = IntegratedProcessor(
                urls=evidence_urls,
                output_file=str(output_path),
                save_interval=5  # Save every 5 entries
            )
            
            # Process the URLs
            results = await processor.process_all_urls()
            
            # Calculate statistics
            successful = sum(1 for r in results if r.get('success', False))
            failed = len(results) - successful
            
            # Update global statistics
            self.stats['total_evidence_urls'] += len(evidence_urls)
            self.stats['successful_extractions'] += successful
            self.stats['failed_extractions'] += failed
            
            # Mark batch as completed
            self.progress['completed_batches'].append(batch_num)
            self.save_progress()
            
            logger.info(f"Batch {batch_num} completed: {successful}/{len(evidence_urls)} successful extractions")
            
            return {
                'batch_num': batch_num,
                'success': True,
                'urls_processed': len(evidence_urls),
                'successful': successful,
                'failed': failed,
                'output_file': str(output_path),
                'success_rate': (successful / len(evidence_urls)) * 100 if evidence_urls else 0
            }
            
        except Exception as e:
            logger.error(f"Error processing batch {batch_num}: {e}")
            logger.error(traceback.format_exc())
            return {'batch_num': batch_num, 'success': False, 'error': str(e)}
    
    def extract_batch_number(self, batch_file: Path) -> int:
        """Extract batch number from filename."""
        try:
            # Pattern: frs_OXYLABS_batch_N_timestamp.json
            parts = batch_file.stem.split('_')
            for i, part in enumerate(parts):
                if part == 'batch' and i + 1 < len(parts):
                    return int(parts[i + 1])
        except:
            pass
        return 0
    
    async def process_all_batches(self):
        """Process all OXYLABS batch files from start_batch to end_batch."""
        logger.info(f"Starting OXYLABS batch processing: batches {self.start_batch}-{self.end_batch}")
        
        # Get batch files to process
        batch_files = self.get_batch_files()
        if not batch_files:
            logger.warning("No batch files to process")
            return
        
        logger.info(f"Found {len(batch_files)} batch files to process")
        
        # Initialize statistics
        self.stats['start_time'] = datetime.now().isoformat()
        
        # Process each batch sequentially (to avoid overwhelming the system)
        batch_results = []
        for i, batch_file in enumerate(batch_files, 1):
            logger.info(f"Processing batch {i}/{len(batch_files)}")
            
            try:
                result = await self.process_single_batch(batch_file)
                batch_results.append(result)
                
                if result['success']:
                    self.stats['batches_processed'] += 1
                    self.stats['total_entries'] += 1  # Each batch is one entry in our processing
                
                # Brief pause between batches to prevent overwhelming
                await asyncio.sleep(2)
                
            except Exception as e:
                logger.error(f"Failed to process batch {batch_file}: {e}")
                batch_results.append({
                    'batch_file': str(batch_file),
                    'success': False,
                    'error': str(e)
                })
        
        # Finalize statistics
        self.stats['end_time'] = datetime.now().isoformat()
        
        # Save final results summary
        await self.save_final_summary(batch_results)
        
        # Print final statistics
        self.print_final_statistics(batch_results)
    
    async def save_final_summary(self, batch_results: List[Dict[str, Any]]):
        """Save final processing summary."""
        summary = {
            'processing_completed': datetime.now().isoformat(),
            'statistics': self.stats,
            'batch_results': batch_results,
            'total_batches_requested': self.end_batch - self.start_batch + 1,
            'total_batches_processed': len([r for r in batch_results if r.get('success')]),
            'total_evidence_urls': sum(r.get('urls_processed', 0) for r in batch_results if r.get('success')),
            'overall_success_rate': (
                sum(r.get('successful', 0) for r in batch_results if r.get('success')) /
                max(1, sum(r.get('urls_processed', 0) for r in batch_results if r.get('success')))
            ) * 100
        }
        
        summary_file = self.output_base / f"oxylabs_processing_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        try:
            with open(summary_file, 'w', encoding='utf-8') as f:
                json.dump(summary, f, indent=2)
            logger.info(f"Final summary saved to: {summary_file}")
        except Exception as e:
            logger.error(f"Could not save final summary: {e}")
    
    def print_final_statistics(self, batch_results: List[Dict[str, Any]]):
        """Print comprehensive final statistics."""
        successful_batches = [r for r in batch_results if r.get('success')]
        failed_batches = [r for r in batch_results if not r.get('success')]
        
        total_urls = sum(r.get('urls_processed', 0) for r in successful_batches)
        total_successful = sum(r.get('successful', 0) for r in successful_batches)
        total_failed = sum(r.get('failed', 0) for r in successful_batches)
        
        overall_success_rate = (total_successful / max(1, total_urls)) * 100
        
        print("\n" + "="*80)
        print("OXYLABS BATCH PROCESSING COMPLETED")
        print("="*80)
        print(f"Batches requested: {self.start_batch}-{self.end_batch} ({self.end_batch - self.start_batch + 1} total)")
        print(f"Batches processed successfully: {len(successful_batches)}")
        print(f"Batches failed: {len(failed_batches)}")
        print(f"Total evidence URLs processed: {total_urls:,}")
        print(f"Successful extractions: {total_successful:,}")
        print(f"Failed extractions: {total_failed:,}")
        print(f"Overall success rate: {overall_success_rate:.1f}%")
        
        if self.stats['start_time'] and self.stats['end_time']:
            start_time = datetime.fromisoformat(self.stats['start_time'])
            end_time = datetime.fromisoformat(self.stats['end_time'])
            duration = end_time - start_time
            print(f"Total processing time: {duration}")
        
        print(f"Output directory: {self.output_base}")
        print("="*80)
        
        if failed_batches:
            print("\nFAILED BATCHES:")
            for batch in failed_batches:
                print(f"  Batch {batch.get('batch_num', 'unknown')}: {batch.get('error', 'Unknown error')}")


async def main():
    """Main entry point for OXYLABS batch processing."""
    print("OXYLABS Batch Processor for FRS Dataset")
    print("Processing batches 2-81 with integrated URL resolution and content extraction")
    print("-" * 80)
    
    # Create processor instance
    processor = OXYLABSBatchProcessor(start_batch=2, end_batch=81)
    
    try:
        # Run the processing
        await processor.process_all_batches()
        
    except KeyboardInterrupt:
        logger.info("Processing interrupted by user")
        print("\nProcessing interrupted. Progress has been saved.")
        
    except Exception as e:
        logger.error(f"Fatal error during processing: {e}")
        logger.error(traceback.format_exc())
        print(f"\nFatal error: {e}")
        
    finally:
        print(f"\nProcessing completed. Check output directory: {processor.output_base}")


if __name__ == "__main__":
    # Install required packages if needed
    try:
        import playwright
        import selenium
    except ImportError:
        print("Installing required packages...")
        os.system("pip install playwright selenium")
        os.system("playwright install")
    
    # Run the async main function
    asyncio.run(main())