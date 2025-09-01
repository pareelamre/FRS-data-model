"""
Simple Dataset Preparation Script

Creates a basic dataset preparation workflow that saves processed datasets to the "datasets" folder.
Focuses on core functionality without complex filtering to ensure reliability.

Author: Research Analysis Script
Date: September 2025
"""

import os
import pandas as pd
import numpy as np
import re
from datetime import datetime
from typing import Dict, List, Optional

def create_datasets_folder():
    """Create the datasets folder structure."""
    datasets_dir = "datasets"
    subdirs = ["raw", "processed", "filtered", "reports"]
    
    # Create main folder
    os.makedirs(datasets_dir, exist_ok=True)
    
    # Create subdirectories
    for subdir in subdirs:
        os.makedirs(os.path.join(datasets_dir, subdir), exist_ok=True)
    
    # Create README
    readme_path = os.path.join(datasets_dir, "README.md")
    with open(readme_path, 'w', encoding='utf-8') as f:
        f.write("# Datasets Folder\n\n")
        f.write("This folder contains processed forecasting datasets.\n\n")
        f.write("## Structure:\n")
        f.write("- `raw/` - Original unprocessed datasets\n")
        f.write("- `processed/` - Standardized and cleaned datasets\n")
        f.write("- `filtered/` - Filtered datasets with extracted features\n")
        f.write("- `reports/` - Processing and analysis reports\n\n")
        f.write("## Files:\n")
        f.write("- `standardized_dataset.csv` - Core dataset in standardized format\n")
        f.write("- `filtered_dataset.csv` - Dataset with basic filters applied\n")
        f.write("- `dataset_summary.txt` - Summary statistics and information\n")
    
    return datasets_dir

def standardize_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Convert dataset to standardized format."""
    
    # Create standardized DataFrame
    standard_df = pd.DataFrame()
    
    # Map columns to standard format with proper handling of missing columns
    standard_df['question'] = df['question'] if 'question' in df.columns else ''
    standard_df['background'] = df['background'] if 'background' in df.columns else (df['rationale_text'] if 'rationale_text' in df.columns else '')
    standard_df['news'] = df['news'] if 'news' in df.columns else ''
    standard_df['resolution'] = df['ground_truth'] if 'ground_truth' in df.columns else (df['resolution'] if 'resolution' in df.columns else '')
    standard_df['answer'] = df['prediction'] if 'prediction' in df.columns else (df['answer'] if 'answer' in df.columns else '')
    standard_df['rationale'] = df['rationale_text'] if 'rationale_text' in df.columns else (df['rationale'] if 'rationale' in df.columns else '')
    standard_df['source_dataset'] = df['model'] if 'model' in df.columns else 'Unknown'
    standard_df['original_id'] = df.index.astype(str)
    
    # Fill NaN values
    for col in ['question', 'background', 'news', 'resolution', 'answer', 'rationale']:
        standard_df[col] = standard_df[col].fillna('')
    standard_df['source_dataset'] = standard_df['source_dataset'].fillna('Unknown')
    
    # Add basic computed features
    standard_df['question_length'] = standard_df['question'].str.len()
    standard_df['background_length'] = standard_df['background'].str.len()
    standard_df['rationale_length'] = standard_df['rationale'].str.len()
    standard_df['total_text_length'] = (
        standard_df['question_length'] + 
        standard_df['background_length'] + 
        standard_df['rationale_length']
    )
    
    return standard_df

def extract_basic_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract basic linguistic features."""
    
    # Create combined text for analysis
    df['combined_text'] = (
        df['question'].fillna('') + ' ' + 
        df['background'].fillna('') + ' ' + 
        df['rationale'].fillna('')
    ).str.strip()
    
    # Basic conditional detection
    conditional_patterns = [
        r'(?i)\bif\b', r'(?i)\bunless\b', r'(?i)\bprovided\s+that\b', r'(?i)\bassuming\b',
        r'(?i)\bdepending\s+on\b', r'(?i)\bin\s+case\b'
    ]
    
    df['has_conditionals'] = False
    df['conditional_count'] = 0
    
    for pattern in conditional_patterns:
        matches = df['combined_text'].str.count(pattern)
        df['conditional_count'] += matches
        df['has_conditionals'] |= (matches > 0)
    
    # Basic confidence markers
    confidence_patterns = [
        r'(?i)\bcertainly\b', r'(?i)\blikely\b', r'(?i)\bprobably\b', r'(?i)\bpossibly\b',
        r'(?i)\bmaybe\b', r'(?i)\bunlikely\b', r'(?i)\bdoubtful\b'
    ]
    
    df['confidence_markers'] = 0
    for pattern in confidence_patterns:
        df['confidence_markers'] += df['combined_text'].str.count(pattern)
    
    df['has_confidence_markers'] = df['confidence_markers'] > 0
    
    # Basic temporal expressions
    temporal_patterns = [
        r'\b\d{4}\b',  # Years
        r'(?i)\b(before|after|by|until|within)\s+\d{4}\b',
        r'(?i)\b(next|this|last)\s+(year|month|week)\b'
    ]
    
    df['temporal_expressions'] = 0
    for pattern in temporal_patterns:
        df['temporal_expressions'] += df['combined_text'].str.count(pattern)
    
    df['has_temporal_expressions'] = df['temporal_expressions'] > 0
    
    # Numerical probabilities
    prob_pattern = r'(\d{1,3})(?:\.\d+)?\s*%'
    df['numerical_probabilities'] = df['combined_text'].str.count(prob_pattern)
    df['has_numerical_probabilities'] = df['numerical_probabilities'] > 0
    
    return df

def apply_basic_filters(df: pd.DataFrame) -> pd.DataFrame:
    """Apply basic filtering."""
    
    initial_count = len(df)
    
    # Remove empty questions
    df = df[df['question'].str.strip() != '']
    
    # Remove very short rationales (less than 10 characters)
    df = df[df['rationale_length'] >= 10]
    
    filtered_count = initial_count - len(df)
    print(f"   Filtered out {filtered_count} records")
    
    return df.reset_index(drop=True)

def generate_summary_report(df: pd.DataFrame, output_path: str):
    """Generate summary report."""
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write("DATASET PROCESSING SUMMARY\n")
        f.write("=" * 40 + "\n\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Total records: {len(df)}\n\n")
        
        f.write("SOURCE DISTRIBUTION:\n")
        f.write("-" * 20 + "\n")
        if 'source_dataset' in df.columns:
            source_counts = df['source_dataset'].value_counts()
            for source, count in source_counts.items():
                f.write(f"  {source}: {count} records\n")
        f.write("\n")
        
        f.write("BASIC STATISTICS:\n")
        f.write("-" * 20 + "\n")
        f.write(f"Average question length: {df['question_length'].mean():.1f} characters\n")
        f.write(f"Average background length: {df['background_length'].mean():.1f} characters\n")
        f.write(f"Average rationale length: {df['rationale_length'].mean():.1f} characters\n")
        f.write(f"Average total text length: {df['total_text_length'].mean():.1f} characters\n\n")
        
        f.write("FEATURE STATISTICS:\n")
        f.write("-" * 20 + "\n")
        if 'has_conditionals' in df.columns:
            cond_pct = df['has_conditionals'].mean() * 100
            f.write(f"Records with conditionals: {df['has_conditionals'].sum()} ({cond_pct:.1f}%)\n")
        
        if 'has_confidence_markers' in df.columns:
            conf_pct = df['has_confidence_markers'].mean() * 100
            f.write(f"Records with confidence markers: {df['has_confidence_markers'].sum()} ({conf_pct:.1f}%)\n")
        
        if 'has_temporal_expressions' in df.columns:
            temp_pct = df['has_temporal_expressions'].mean() * 100
            f.write(f"Records with temporal expressions: {df['has_temporal_expressions'].sum()} ({temp_pct:.1f}%)\n")
        
        if 'has_numerical_probabilities' in df.columns:
            prob_pct = df['has_numerical_probabilities'].mean() * 100
            f.write(f"Records with numerical probabilities: {df['has_numerical_probabilities'].sum()} ({prob_pct:.1f}%)\n")

def main():
    """Main execution function."""
    print("📚 Simple Dataset Preparation")
    print("=" * 40)
    
    # Create datasets folder
    datasets_dir = create_datasets_folder()
    print(f"📁 Created datasets folder structure: {datasets_dir}")
    
    # Check for existing data
    if os.path.exists('combined_with_sureness.csv'):
        print("📊 Loading existing dataset: combined_with_sureness.csv")
        df = pd.read_csv('combined_with_sureness.csv')
        print(f"   Loaded {len(df)} records")
        
        # Step 1: Standardize format
        print("\n🔄 Step 1: Standardizing format...")
        standard_df = standardize_dataset(df)
        
        standardized_path = os.path.join(datasets_dir, "standardized_dataset.csv")
        standard_df.to_csv(standardized_path, index=False)
        print(f"   💾 Saved: {standardized_path}")
        
        # Step 2: Extract basic features
        print("\n🔍 Step 2: Extracting basic features...")
        featured_df = extract_basic_features(standard_df.copy())
        
        featured_path = os.path.join(datasets_dir, "dataset_with_features.csv")
        featured_df.to_csv(featured_path, index=False)
        print(f"   💾 Saved: {featured_path}")
        
        # Step 3: Apply basic filters
        print("\n📋 Step 3: Applying basic filters...")
        filtered_df = apply_basic_filters(featured_df.copy())
        
        filtered_path = os.path.join(datasets_dir, "filtered_dataset.csv")
        filtered_df.to_csv(filtered_path, index=False)
        print(f"   💾 Saved: {filtered_path}")
        
        # Step 4: Generate report
        print("\n📈 Step 4: Generating summary report...")
        report_path = os.path.join(datasets_dir, "processing_summary.txt")
        generate_summary_report(filtered_df, report_path)
        print(f"   📋 Saved: {report_path}")
        
        # Summary
        print(f"\n✅ Processing complete!")
        print(f"   📊 Records: {len(df)} → {len(standard_df)} → {len(filtered_df)}")
        print(f"   📁 Output folder: {os.path.abspath(datasets_dir)}")
        
        # Quick feature stats
        if 'has_conditionals' in filtered_df.columns:
            cond_count = filtered_df['has_conditionals'].sum()
            print(f"   🔍 Conditionals: {cond_count} records ({cond_count/len(filtered_df)*100:.1f}%)")
        
        if 'has_confidence_markers' in filtered_df.columns:
            conf_count = filtered_df['has_confidence_markers'].sum()
            print(f"   💬 Confidence markers: {conf_count} records ({conf_count/len(filtered_df)*100:.1f}%)")
        
        print(f"\n📖 Files created:")
        print(f"   - standardized_dataset.csv ({len(standard_df)} records)")
        print(f"   - dataset_with_features.csv ({len(featured_df)} records)")
        print(f"   - filtered_dataset.csv ({len(filtered_df)} records)")
        print(f"   - processing_summary.txt (report)")
        print(f"   - README.md (documentation)")
        
    else:
        print("❌ No existing dataset found.")
        print("   Expected: combined_with_sureness.csv")
        print("   Created empty datasets folder structure for future use.")

if __name__ == "__main__":
    main()
