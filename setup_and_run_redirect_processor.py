#!/usr/bin/env python3
"""
Setup and Run OXYLABS Processing with Redirect Resolver
=====================================================

This script sets up the environment and runs the OXYLABS processor
that combines redirect resolution with content extraction for batches 2-81.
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
        "webdriver-manager",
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
        "foreal/frs/data/processed/integrated_redirect",
        "logs"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"Created directory: {directory}")


def check_existing_progress():
    """Check for existing progress and display status."""
    progress_file = "oxylabs_redirect_progress.json"
    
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


def main():
    """Main setup and execution function."""
    print("OXYLABS Processing with Redirect Resolver - Setup and Execution")
    print("=" * 65)
    print("Processing batches 2-81 with integrated URL resolution and content extraction")
    print("Features: Playwright URL resolution + Selenium content extraction")
    print("-" * 65)
    
    # Check if user wants to continue with existing progress
    if not check_existing_progress():
        return
    
    # Install dependencies
    print("\n1. Installing dependencies...")
    install_dependencies()
    
    # Setup directories
    print("\n2. Setting up directories...")
    setup_directories()
    
    # Check for processor script
    processor_script = "process_oxylabs_with_redirect_resolver.py"
    if not os.path.exists(processor_script):
        print(f"\nError: {processor_script} not found!")
        print("Please ensure the processor script is in the current directory.")
        return
    
    print(f"\n3. Found processor script: {processor_script}")
    
    # Run the processor
    print("\n4. Starting OXYLABS processing with redirect resolver...")
    print("This will process batches 2-81 using the integrated pipeline.")
    print("Expected processing time: Several hours depending on URL count and website response times.")
    
    try:
        # Import and run the processor
        import asyncio
        sys.path.insert(0, os.getcwd())
        
        print("\nStarting integrated processing...")
        from process_oxylabs_with_redirect_resolver import main as process_main
        
        # Start processing
        asyncio.run(process_main())
        
        print("\nProcessing completed successfully!")
        
    except KeyboardInterrupt:
        print("\nProcessing interrupted by user.")
        print("Progress has been saved. You can resume by running this script again.")
        
    except ImportError as e:
        print(f"\nError importing processor: {e}")
        print("Please ensure all dependencies are installed correctly.")
        print("You may need to run: pip install playwright selenium webdriver-manager")
        
    except Exception as e:
        print(f"\nError during processing: {e}")
        print("Check the log file 'oxylabs_redirect_processing.log' for detailed error information.")
    
    finally:
        # Display final status
        print("\n" + "=" * 65)
        print("PROCESSING SUMMARY")
        print("=" * 65)
        
        # Check final progress
        progress_file = "oxylabs_redirect_progress.json"
        if os.path.exists(progress_file):
            try:
                with open(progress_file, 'r', encoding='utf-8') as f:
                    progress = json.load(f)
                
                completed = len(progress.get('completed_batches', []))
                print(f"Batches completed: {completed}/80")
                print(f"Output directory: foreal/frs/data/processed/integrated_redirect/")
                
                # List output files
                output_dir = Path("foreal/frs/data/processed/integrated_redirect")
                if output_dir.exists():
                    output_files = list(output_dir.glob("frs_INTEGRATED_REDIRECT_batch_*.json"))
                    print(f"Output files created: {len(output_files)}")
                    
                    if output_files:
                        print("Recent output files:")
                        for file in sorted(output_files)[-5:]:  # Show last 5 files
                            print(f"  {file.name}")
                
            except Exception as e:
                print(f"Could not read final progress: {e}")
        
        print("Check logs for detailed processing information:")
        print("  - oxylabs_redirect_processing.log: Main processing log")
        print("  - Processing summary files in output directory")


if __name__ == "__main__":
    main()