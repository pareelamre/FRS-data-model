#!/usr/bin/env python3
"""
Setup and Run OXYLABS Batch Processing (Batches 2-81)
=====================================================

This script sets up the environment and runs the OXYLABS batch processor
for batches 2-81 using our proven integrated URL resolution and content
extraction pipeline.

Features:
- Automatic dependency installation
- Environment setup
- Progress monitoring
- Error recovery
- Comprehensive logging
"""

import os
import sys
import subprocess
import json
import time
from pathlib import Path
from datetime import datetime


def install_dependencies():
    """Install required Python packages."""
    print("Installing required dependencies...")
    
    packages = [
        "playwright",
        "selenium",
        "aiohttp",
        "beautifulsoup4",
        "requests",
        "lxml"
    ]
    
    for package in packages:
        print(f"Installing {package}...")
        try:
            subprocess.run([sys.executable, "-m", "pip", "install", package], 
                         check=True, capture_output=True)
        except subprocess.CalledProcessError as e:
            print(f"Warning: Failed to install {package}: {e}")
    
    # Install Playwright browsers
    print("Installing Playwright browsers...")
    try:
        subprocess.run([sys.executable, "-m", "playwright", "install"], 
                     check=True, capture_output=True)
        print("Playwright browsers installed successfully")
    except subprocess.CalledProcessError as e:
        print(f"Warning: Failed to install Playwright browsers: {e}")


def setup_directories():
    """Create necessary directories."""
    directories = [
        "foreal/frs/data/processed/integrated",
        "logs"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"Created directory: {directory}")


def check_existing_progress():
    """Check for existing progress and display status."""
    progress_file = "oxylabs_processing_progress.json"
    
    if os.path.exists(progress_file):
        try:
            with open(progress_file, 'r', encoding='utf-8') as f:
                progress = json.load(f)
            
            completed = len(progress.get('completed_batches', []))
            total_expected = 80  # batches 2-81
            
            print(f"\nExisting progress found:")
            print(f"  Completed batches: {completed}/{total_expected}")
            print(f"  Remaining batches: {total_expected - completed}")
            
            if completed > 0:
                print(f"  Completed batch numbers: {sorted(progress['completed_batches'])}")
                
                response = input("\nDo you want to continue from where you left off? (y/n): ")
                if response.lower() != 'y':
                    print("Processing cancelled by user.")
                    return False
            
        except Exception as e:
            print(f"Warning: Could not read progress file: {e}")
    
    return True


def monitor_processing():
    """Monitor the processing progress."""
    progress_file = "oxylabs_processing_progress.json"
    log_file = "oxylabs_batch_processing.log"
    
    print("\nProcessing started. You can monitor progress in real-time:")
    print(f"  Progress file: {progress_file}")
    print(f"  Log file: {log_file}")
    print(f"  Output directory: foreal/frs/data/processed/integrated/")
    print("\nPress Ctrl+C to stop monitoring (processing will continue in background)")
    
    last_completed = 0
    
    try:
        while True:
            time.sleep(30)  # Check every 30 seconds
            
            if os.path.exists(progress_file):
                try:
                    with open(progress_file, 'r', encoding='utf-8') as f:
                        progress = json.load(f)
                    
                    completed = len(progress.get('completed_batches', []))
                    if completed > last_completed:
                        print(f"Progress update: {completed}/80 batches completed")
                        last_completed = completed
                        
                        if completed >= 80:
                            print("All batches completed!")
                            break
                            
                except Exception as e:
                    print(f"Warning: Could not read progress: {e}")
            
    except KeyboardInterrupt:
        print("\nStopped monitoring. Processing continues in background.")


def main():
    """Main setup and execution function."""
    print("OXYLABS Batch Processing Setup and Execution")
    print("=" * 50)
    print("Processing batches 2-81 with integrated URL resolution")
    print("Target: ~80 batches with evidence URL extraction and content processing")
    print("-" * 50)
    
    # Check if user wants to continue with existing progress
    if not check_existing_progress():
        return
    
    # Install dependencies
    print("\n1. Installing dependencies...")
    install_dependencies()
    
    # Setup directories
    print("\n2. Setting up directories...")
    setup_directories()
    
    # Check for integrated resolver
    integrated_resolver = "frs_integrated_resolver_extractor.py"
    if not os.path.exists(integrated_resolver):
        print(f"\nError: {integrated_resolver} not found!")
        print("Please ensure the integrated resolver/extractor is in the current directory.")
        return
    
    print(f"\n3. Found integrated resolver: {integrated_resolver}")
    
    # Run the batch processor
    print("\n4. Starting OXYLABS batch processing...")
    print("This will process batches 2-81 using our proven pipeline.")
    print("Expected processing time: Several hours depending on URL count.")
    
    try:
        # Import and run the processor
        import asyncio
        from process_oxylabs_batches_2_to_81 import main as process_main
        
        # Start processing
        print("\nStarting batch processing...")
        asyncio.run(process_main())
        
        print("\nProcessing completed successfully!")
        
    except KeyboardInterrupt:
        print("\nProcessing interrupted by user.")
        print("Progress has been saved. You can resume by running this script again.")
        
    except ImportError as e:
        print(f"\nError importing processor: {e}")
        print("Please ensure all dependencies are installed correctly.")
        
    except Exception as e:
        print(f"\nError during processing: {e}")
        print("Check the log file for detailed error information.")
    
    finally:
        # Display final status
        print("\n" + "=" * 50)
        print("PROCESSING SUMMARY")
        print("=" * 50)
        
        # Check final progress
        progress_file = "oxylabs_processing_progress.json"
        if os.path.exists(progress_file):
            try:
                with open(progress_file, 'r', encoding='utf-8') as f:
                    progress = json.load(f)
                
                completed = len(progress.get('completed_batches', []))
                print(f"Batches completed: {completed}/80")
                print(f"Output directory: foreal/frs/data/processed/integrated/")
                
                # List output files
                output_dir = Path("foreal/frs/data/processed/integrated")
                if output_dir.exists():
                    output_files = list(output_dir.glob("frs_INTEGRATED_OXYLABS_batch_*.json"))
                    print(f"Output files created: {len(output_files)}")
                    
                    if output_files:
                        print("Recent output files:")
                        for file in sorted(output_files)[-5:]:  # Show last 5 files
                            print(f"  {file.name}")
                
            except Exception as e:
                print(f"Could not read final progress: {e}")
        
        print("Check logs for detailed processing information.")


if __name__ == "__main__":
    main()