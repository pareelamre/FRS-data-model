#!/usr/bin/env python3
"""
Setup and Run FRS Integrated Processing - Batch 1
Installs dependencies and runs the integrated resolver + extractor
"""

import subprocess
import sys
import os
from pathlib import Path

def install_playwright():
    """Install Playwright and its browsers"""
    print("Installing Playwright...")
    try:
        subprocess.run([sys.executable, "-m", "pip", "install", "playwright"], check=True)
        print("Installing Playwright browsers...")
        subprocess.run([sys.executable, "-m", "playwright", "install"], check=True)
        print("Playwright installation complete!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"Failed to install Playwright: {e}")
        return False

def check_selenium():
    """Check if Selenium and webdriver-manager are available"""
    try:
        import selenium
        from webdriver_manager.chrome import ChromeDriverManager
        print("Selenium and webdriver-manager are available")
        return True
    except ImportError:
        print("Installing Selenium and webdriver-manager...")
        try:
            subprocess.run([sys.executable, "-m", "pip", "install", "selenium", "webdriver-manager"], check=True)
            print("Selenium dependencies installed!")
            return True
        except subprocess.CalledProcessError as e:
            print(f"Failed to install Selenium dependencies: {e}")
            return False

def ensure_directories():
    """Ensure required directories exist"""
    directories = [
        "frs_data",
        "frs_data/processed"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"Directory ensured: {directory}")

def run_batch_1():
    """Run the integrated processing for batch 1"""
    print("\n" + "="*60)
    print("STARTING BATCH 1 INTEGRATED PROCESSING")
    print("="*60)
    
    # Check if the input file exists
    input_file = r"c:\Users\paree\Documents\Thesis\foreal\frs\data\processed\frs_ENHANCED_OXYLABS_batch_1_20250923_112801.json"
    if not Path(input_file).exists():
        print(f"Input file not found: {input_file}")
        print("Please ensure the batch 1 file exists.")
        return False
    
    # Copy the input file to our working directory for processing
    import shutil
    working_file = "frs_data/processed/frs_ENHANCED_OXYLABS_batch_1_20250923_112801.json"
    shutil.copy2(input_file, working_file)
    print(f"Copied input file to: {working_file}")
    
    # Run the integrated processor
    cmd = [
        sys.executable,
        "frs_integrated_resolver_extractor.py",
        "--batch", "1",
        "--start-fresh"
    ]
    
    print(f"Running command: {' '.join(cmd)}")
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        print("STDOUT:", result.stdout)
        if result.stderr:
            print("STDERR:", result.stderr)
        print("\nBatch 1 processing completed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"Batch 1 processing failed: {e}")
        print("STDOUT:", e.stdout)
        print("STDERR:", e.stderr)
        return False

def main():
    print("FRS Integrated Processing Setup and Execution")
    print("=" * 50)
    
    # Ensure directories exist
    ensure_directories()
    
    # Check and install Selenium
    if not check_selenium():
        print("Failed to set up Selenium. Exiting.")
        return
    
    # Install Playwright
    if not install_playwright():
        print("Failed to set up Playwright. Exiting.")
        return
    
    # Run batch 1 processing
    if run_batch_1():
        print("\n" + "="*60)
        print("✅ BATCH 1 PROCESSING COMPLETED SUCCESSFULLY!")
        print("="*60)
        print("\nCheck the output files in frs_data/processed/ directory")
        print("Look for files starting with 'frs_INTEGRATED_batch_1_'")
    else:
        print("\n" + "="*60)
        print("❌ BATCH 1 PROCESSING FAILED")
        print("="*60)
        print("Check the logs above for error details")

if __name__ == "__main__":
    main()