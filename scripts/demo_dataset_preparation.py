"""
Dataset Preparation Demo Script

Demonstrates the dataset preparation functionality with the new "datasets" folder structure.
Processes existing data and applies comprehensive filtering and feature extraction.

Author: Research Analysis Script
Date: September 2025
"""

import os
import pandas as pd
from datetime import datetime
import sys

# Import our custom modules
from dataset_preparation import DatasetUnifier
from advanced_dataset_filters import AdvancedDatasetFilters

def main():
    """Demo script for dataset preparation."""
    print("📚 Dataset Preparation Demo")
    print("=" * 50)
    
    # Create datasets folder
    datasets_dir = "datasets"
    os.makedirs(datasets_dir, exist_ok=True)
    print(f"📁 Created datasets folder: {datasets_dir}")
    
    # Check for existing data
    if os.path.exists('combined_with_sureness.csv'):
        print("📊 Found existing dataset: combined_with_sureness.csv")
        
        # Load the existing dataset
        df = pd.read_csv('combined_with_sureness.csv')
        print(f"   Loaded {len(df)} records")
        
        # Initialize the unifier with new datasets folder
        unifier = DatasetUnifier(output_dir=datasets_dir)
        
        # Convert existing CSV to standard format
        print("\n🔄 Converting to standardized format...")
        standard_df = pd.DataFrame()
        standard_df['question'] = df.get('question', '')
        standard_df['background'] = df.get('background', df.get('rationale_text', ''))
        standard_df['news'] = df.get('news', '')
        standard_df['resolution'] = df.get('ground_truth', df.get('resolution', ''))
        standard_df['answer'] = df.get('prediction', df.get('answer', ''))
        standard_df['rationale'] = df.get('rationale_text', df.get('rationale', ''))
        standard_df['source_dataset'] = df.get('model', 'Unknown')
        standard_df['original_id'] = df.index.astype(str)
        
        # Fill NaN values with empty strings
        for col in ['question', 'background', 'news', 'rationale']:
            standard_df[col] = standard_df[col].fillna('')
        
        # Create combined text column for feature extraction
        standard_df['combined_text'] = (
            standard_df['question'] + ' ' + 
            standard_df['background'] + ' ' + 
            standard_df['news'] + ' ' + 
            standard_df['rationale']
        ).str.strip()
        
        # Add computed features
        standard_df = unifier._add_computed_features(standard_df)
        
        # Save the standardized dataset
        standardized_path = os.path.join(datasets_dir, "standardized_dataset.csv")
        standard_df.to_csv(standardized_path, index=False)
        print(f"💾 Standardized dataset saved: {standardized_path}")
        
        # Apply advanced filtering
        print("\n🔍 Applying advanced filters and feature extraction...")
        filters = AdvancedDatasetFilters(cutoff_date='2024-01-01')
        
        original_df = standard_df.copy()
        filtered_df = filters.apply_all_filters(standard_df)
        
        # Save filtered dataset
        filtered_path = os.path.join(datasets_dir, "filtered_dataset_with_features.csv")
        filtered_df.to_csv(filtered_path, index=False)
        print(f"💾 Filtered dataset saved: {filtered_path}")
        
        # Generate comprehensive report
        report_path = os.path.join(datasets_dir, "processing_report.txt")
        filters.generate_filter_report(original_df, filtered_df, report_path)
        print(f"📋 Processing report saved: {report_path}")
        
        # Create dataset catalog
        catalog_path = os.path.join(datasets_dir, "dataset_catalog.txt")
        with open(catalog_path, 'w', encoding='utf-8') as f:
            f.write("DATASET CATALOG\n")
            f.write("=" * 20 + "\n\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            f.write("AVAILABLE DATASETS:\n")
            f.write("-" * 20 + "\n")
            f.write(f"1. standardized_dataset.csv - Raw standardized format ({len(standard_df)} records)\n")
            f.write(f"2. filtered_dataset_with_features.csv - Filtered with linguistic features ({len(filtered_df)} records)\n\n")
            
            f.write("DATASET STRUCTURE:\n")
            f.write("-" * 20 + "\n")
            f.write("Core Fields:\n")
            f.write("  - question: The forecasting question\n")
            f.write("  - background: Background context\n")
            f.write("  - news: Relevant news information\n")
            f.write("  - resolution: Ground truth resolution\n")
            f.write("  - answer: Predicted answer\n")
            f.write("  - rationale: Reasoning/explanation\n\n")
            
            f.write("Feature Fields (filtered dataset only):\n")
            f.write("  - has_conditionals: Boolean indicating conditional language\n")
            f.write("  - confidence_markers: Extracted confidence expressions\n")
            f.write("  - temporal_expressions: Time-related expressions\n")
            f.write("  - numerical_probabilities: Extracted probability values\n")
            f.write("  - forecast_horizon_days: Days from creation to resolution\n")
            f.write("  - horizon_category: Categorized forecast horizon\n")
            f.write("  + Many more linguistic and temporal features...\n")
        
        print(f"📖 Dataset catalog saved: {catalog_path}")
        
        # Summary statistics
        print(f"\n📈 PROCESSING SUMMARY:")
        print(f"   Original records: {len(df)}")
        print(f"   Standardized records: {len(standard_df)}")
        print(f"   Filtered records: {len(filtered_df)}")
        print(f"   Retention rate: {len(filtered_df)/len(df)*100:.1f}%")
        
        if 'has_conditionals' in filtered_df.columns:
            cond_count = filtered_df['has_conditionals'].sum()
            print(f"   Records with conditionals: {cond_count} ({cond_count/len(filtered_df)*100:.1f}%)")
        
        if 'has_confidence_markers' in filtered_df.columns:
            conf_count = filtered_df['has_confidence_markers'].sum()
            print(f"   Records with confidence markers: {conf_count} ({conf_count/len(filtered_df)*100:.1f}%)")
        
        if 'has_temporal_expressions' in filtered_df.columns:
            temp_count = filtered_df['has_temporal_expressions'].sum()
            print(f"   Records with temporal expressions: {temp_count} ({temp_count/len(filtered_df)*100:.1f}%)")
        
        print(f"\n✅ Dataset preparation complete!")
        print(f"   📁 All outputs saved to: {os.path.abspath(datasets_dir)}")
        
    else:
        print("❌ No existing dataset found.")
        print("   Expected: combined_with_sureness.csv")
        print("   To use this demo, ensure your dataset file is available.")
        
        # Create example structure anyway
        print("\n📁 Creating example datasets folder structure...")
        
        # Create subdirectories
        subdirs = ['raw', 'processed', 'filtered', 'reports']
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
            f.write("## Usage:\n")
            f.write("Run `python demo_dataset_preparation.py` to process your datasets.\n")
        
        print(f"   📋 Created README: {readme_path}")
        print(f"   📁 Created subdirectories: {', '.join(subdirs)}")

if __name__ == "__main__":
    main()
