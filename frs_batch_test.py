#!/usr/bin/env python3
"""
FRS Batch Content Extractor - TEST VERSION
==========================================

Test version that processes only the first 3 batches to verify cookie handling
and content extraction before running the full 81-batch processing.
"""

import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any
import sys
import io

# Enhanced logging setup for Windows Unicode support
class UnicodeStreamHandler(logging.StreamHandler):
    def __init__(self, stream=None):
        if stream is None:
            stream = sys.stdout
        if hasattr(stream, 'buffer'):
            stream = io.TextIOWrapper(stream.buffer, encoding='utf-8', errors='replace')
        super().__init__(stream)

# Import the main extractor class
sys.path.append('.')
from frs_batch_content_extractor import FRSBatchContentExtractor

def test_batch_processing():
    """
    Test the batch processing with first 3 batches
    """
    # Configuration
    input_file = "foreal/frs/data/processed/frs_resolved_readable.json"
    output_dir = "foreal/frs/data/processed"
    
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[UnicodeStreamHandler()]
    )
    logger = logging.getLogger(__name__)
    
    # Create extractor
    logger.info("Starting FRS Batch Content Extractor - TEST MODE")
    logger.info("Processing only first 3 batches for verification")
    
    extractor = FRSBatchContentExtractor(input_file, output_dir)
    
    try:
        # Test with first 3 batches only
        extractor.run_batch_processing(start_batch=1, end_batch=3)
        
        logger.info("✓ Test processing completed successfully!")
        logger.info("Check the generated batch files to verify content extraction quality")
        logger.info("If results look good, run the full 81-batch processing")
        
    except KeyboardInterrupt:
        logger.info("Test processing interrupted by user")
    except Exception as e:
        logger.error(f"Test processing failed: {e}")
        raise
    finally:
        extractor.close()

if __name__ == "__main__":
    test_batch_processing()