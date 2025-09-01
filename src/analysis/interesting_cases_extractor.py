"""
Interesting Rationale Cases Extractor

Automatically identifies and extracts "interesting" cases from model-generated rationales
for qualitative inclusion in thesis reports. Focuses on extremes, divergent behavior,
and notable linguistic features.

Author: Research Analysis Script
Date: August 2025
"""

import pandas as pd
import numpy as np
import json
import os
from collections import defaultdict
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Configuration
OUTPUT_DIR = "Outputs/Interesting_Cases"
MAX_CASES_PER_CATEGORY = 5  # Maximum cases to extract per category

class InterestingCasesExtractor:
    """Main class for extracting interesting rationale cases."""
    
    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.interesting_cases = []
        
    def extract_sureness_extremes(self):
        """Extract cases with extreme sureness scores."""
        print("🎯 Extracting sureness score extremes...")
        
        for model in self.df['model'].unique():
            model_data = self.df[self.df['model'] == model].copy()
            
            # Highest sureness scores
            highest_sureness = model_data.nlargest(MAX_CASES_PER_CATEGORY, 'sureness_score')
            for _, row in highest_sureness.iterrows():
                self.interesting_cases.append({
                    'category': f'Highest Sureness - {model}',
                    'subcategory': 'Sureness Extremes',
                    'model': row['model'],
                    'question': row['question'],
                    'sureness_score': row['sureness_score'],
                    'sureness_label': row['sureness_label'],
                    'rationale_text': row['rationale_text'],
                    'usefulness_score': row.get('usefulness_score', 'N/A'),
                    'prediction': row.get('prediction', 'N/A'),
                    'ground_truth': row.get('ground_truth', 'N/A'),
                    'correctness': 'N/A',  # Will be computed if ground truth available
                    'rationale_length': len(str(row['rationale_text']).split()),
                    'modal_count': row['modal_low'] + row['modal_mid'] + row['modal_high'],
                    'hedge_count': row['hedge_count'],
                    'conditional_count': row['conditional_count'],
                    'components_json': row['sureness_components_json'],
                    'selection_reason': f'Highest sureness score for {model}: {row["sureness_score"]:.3f}'
                })
            
            # Lowest sureness scores
            lowest_sureness = model_data.nsmallest(MAX_CASES_PER_CATEGORY, 'sureness_score')
            for _, row in lowest_sureness.iterrows():
                self.interesting_cases.append({
                    'category': f'Lowest Sureness - {model}',
                    'subcategory': 'Sureness Extremes',
                    'model': row['model'],
                    'question': row['question'],
                    'sureness_score': row['sureness_score'],
                    'sureness_label': row['sureness_label'],
                    'rationale_text': row['rationale_text'],
                    'usefulness_score': row.get('usefulness_score', 'N/A'),
                    'prediction': row.get('prediction', 'N/A'),
                    'ground_truth': row.get('ground_truth', 'N/A'),
                    'correctness': 'N/A',
                    'rationale_length': len(str(row['rationale_text']).split()),
                    'modal_count': row['modal_low'] + row['modal_mid'] + row['modal_high'],
                    'hedge_count': row['hedge_count'],
                    'conditional_count': row['conditional_count'],
                    'components_json': row['sureness_components_json'],
                    'selection_reason': f'Lowest sureness score for {model}: {row["sureness_score"]:.3f}'
                })
    
    def extract_divergent_model_behavior(self):
        """Extract cases where models show divergent sureness scores."""
        print("🔀 Extracting divergent model behavior...")
        
        # Group by question to compare models
        question_groups = self.df.groupby('question')
        
        divergent_cases = []
        for question, group in question_groups:
            if len(group) >= 2:  # Need at least 2 models for comparison
                sureness_scores = group['sureness_score'].values
                sureness_std = np.std(sureness_scores)
                sureness_range = np.max(sureness_scores) - np.min(sureness_scores)
                
                # Consider divergent if standard deviation > 0.15 or range > 0.3
                if sureness_std > 0.15 or sureness_range > 0.3:
                    divergent_cases.append({
                        'question': question,
                        'sureness_std': sureness_std,
                        'sureness_range': sureness_range,
                        'group': group
                    })
        
        # Sort by divergence and take top cases
        divergent_cases = sorted(divergent_cases, key=lambda x: x['sureness_std'], reverse=True)
        
        for case in divergent_cases[:MAX_CASES_PER_CATEGORY]:
            for _, row in case['group'].iterrows():
                self.interesting_cases.append({
                    'category': 'Divergent Model Behavior',
                    'subcategory': 'Model Comparison',
                    'model': row['model'],
                    'question': row['question'],
                    'sureness_score': row['sureness_score'],
                    'sureness_label': row['sureness_label'],
                    'rationale_text': row['rationale_text'],
                    'usefulness_score': row.get('usefulness_score', 'N/A'),
                    'prediction': row.get('prediction', 'N/A'),
                    'ground_truth': row.get('ground_truth', 'N/A'),
                    'correctness': 'N/A',
                    'rationale_length': len(str(row['rationale_text']).split()),
                    'modal_count': row['modal_low'] + row['modal_mid'] + row['modal_high'],
                    'hedge_count': row['hedge_count'],
                    'conditional_count': row['conditional_count'],
                    'components_json': row['sureness_components_json'],
                    'selection_reason': f'High sureness divergence (std: {case["sureness_std"]:.3f}, range: {case["sureness_range"]:.3f})'
                })
    
    def extract_linguistic_extremes(self):
        """Extract cases with notable linguistic features."""
        print("📝 Extracting linguistic extremes...")
        
        # High modal usage
        self.df['total_modals'] = self.df['modal_low'] + self.df['modal_mid'] + self.df['modal_high']
        high_modal_cases = self.df.nlargest(MAX_CASES_PER_CATEGORY, 'total_modals')
        for _, row in high_modal_cases.iterrows():
            total_modals = row['total_modals']
            self.interesting_cases.append({
                'category': 'High Modal Usage',
                'subcategory': 'Linguistic Features',
                'model': row['model'],
                'question': row['question'],
                'sureness_score': row['sureness_score'],
                'sureness_label': row['sureness_label'],
                'rationale_text': row['rationale_text'],
                'usefulness_score': row.get('usefulness_score', 'N/A'),
                'prediction': row.get('prediction', 'N/A'),
                'ground_truth': row.get('ground_truth', 'N/A'),
                'correctness': 'N/A',
                'rationale_length': len(str(row['rationale_text']).split()),
                'modal_count': total_modals,
                'hedge_count': row['hedge_count'],
                'conditional_count': row['conditional_count'],
                'components_json': row['sureness_components_json'],
                'selection_reason': f'High modal usage: {total_modals} modal expressions'
            })
        
        # High hedge usage
        high_hedge_cases = self.df.nlargest(MAX_CASES_PER_CATEGORY, 'hedge_count')
        for _, row in high_hedge_cases.iterrows():
            if row['hedge_count'] > 0:  # Only include cases with actual hedges
                self.interesting_cases.append({
                    'category': 'High Hedge Usage',
                    'subcategory': 'Linguistic Features',
                    'model': row['model'],
                    'question': row['question'],
                    'sureness_score': row['sureness_score'],
                    'sureness_label': row['sureness_label'],
                    'rationale_text': row['rationale_text'],
                    'usefulness_score': row.get('usefulness_score', 'N/A'),
                    'prediction': row.get('prediction', 'N/A'),
                    'ground_truth': row.get('ground_truth', 'N/A'),
                    'correctness': 'N/A',
                    'rationale_length': len(str(row['rationale_text']).split()),
                    'modal_count': row['modal_low'] + row['modal_mid'] + row['modal_high'],
                    'hedge_count': row['hedge_count'],
                    'conditional_count': row['conditional_count'],
                    'components_json': row['sureness_components_json'],
                    'selection_reason': f'High hedge usage: {row["hedge_count"]} hedge expressions'
                })
        
        # High conditional usage
        high_conditional_cases = self.df.nlargest(MAX_CASES_PER_CATEGORY, 'conditional_count')
        for _, row in high_conditional_cases.iterrows():
            if row['conditional_count'] > 0:  # Only include cases with actual conditionals
                self.interesting_cases.append({
                    'category': 'High Conditional Usage',
                    'subcategory': 'Linguistic Features',
                    'model': row['model'],
                    'question': row['question'],
                    'sureness_score': row['sureness_score'],
                    'sureness_label': row['sureness_label'],
                    'rationale_text': row['rationale_text'],
                    'usefulness_score': row.get('usefulness_score', 'N/A'),
                    'prediction': row.get('prediction', 'N/A'),
                    'ground_truth': row.get('ground_truth', 'N/A'),
                    'correctness': 'N/A',
                    'rationale_length': len(str(row['rationale_text']).split()),
                    'modal_count': row['modal_low'] + row['modal_mid'] + row['modal_high'],
                    'hedge_count': row['hedge_count'],
                    'conditional_count': row['conditional_count'],
                    'components_json': row['sureness_components_json'],
                    'selection_reason': f'High conditional usage: {row["conditional_count"]} conditional expressions'
                })
        
        # Extremely verbose rationales
        self.df['rationale_char_length'] = self.df['rationale_text'].astype(str).str.len()
        verbose_cases = self.df.nlargest(MAX_CASES_PER_CATEGORY, 'rationale_char_length')
        for _, row in verbose_cases.iterrows():
            rationale_length = row['rationale_char_length']
            self.interesting_cases.append({
                'category': 'Verbose Rationales',
                'subcategory': 'Linguistic Features',
                'model': row['model'],
                'question': row['question'],
                'sureness_score': row['sureness_score'],
                'sureness_label': row['sureness_label'],
                'rationale_text': row['rationale_text'],
                'usefulness_score': row.get('usefulness_score', 'N/A'),
                'prediction': row.get('prediction', 'N/A'),
                'ground_truth': row.get('ground_truth', 'N/A'),
                'correctness': 'N/A',
                'rationale_length': len(str(row['rationale_text']).split()),
                'modal_count': row['modal_low'] + row['modal_mid'] + row['modal_high'],
                'hedge_count': row['hedge_count'],
                'conditional_count': row['conditional_count'],
                'components_json': row['sureness_components_json'],
                'selection_reason': f'Verbose rationale: {rationale_length} characters'
            })
        
        # Extremely concise rationales
        concise_cases = self.df.nsmallest(MAX_CASES_PER_CATEGORY, 'rationale_char_length')
        for _, row in concise_cases.iterrows():
            rationale_length = row['rationale_char_length']
            if rationale_length > 10:  # Avoid empty or near-empty rationales
                self.interesting_cases.append({
                    'category': 'Concise Rationales',
                    'subcategory': 'Linguistic Features',
                    'model': row['model'],
                    'question': row['question'],
                    'sureness_score': row['sureness_score'],
                    'sureness_label': row['sureness_label'],
                    'rationale_text': row['rationale_text'],
                    'usefulness_score': row.get('usefulness_score', 'N/A'),
                    'prediction': row.get('prediction', 'N/A'),
                    'ground_truth': row.get('ground_truth', 'N/A'),
                    'correctness': 'N/A',
                    'rationale_length': len(str(row['rationale_text']).split()),
                    'modal_count': row['modal_low'] + row['modal_mid'] + row['modal_high'],
                    'hedge_count': row['hedge_count'],
                    'conditional_count': row['conditional_count'],
                    'components_json': row['sureness_components_json'],
                    'selection_reason': f'Concise rationale: {rationale_length} characters'
                })
    
    def extract_contradictory_cases(self):
        """Extract cases with interesting sureness-correctness contradictions."""
        print("⚖️ Extracting contradictory cases...")
        
        # Check if we have correctness data
        if 'correctness' in self.df.columns or 'is_correct' in self.df.columns:
            correctness_col = 'correctness' if 'correctness' in self.df.columns else 'is_correct'
            
            # High sureness but incorrect
            high_sureness_incorrect = self.df[
                (self.df['sureness_score'] >= 0.7) & 
                (self.df[correctness_col] == False)
            ].nlargest(MAX_CASES_PER_CATEGORY, 'sureness_score')
            
            for _, row in high_sureness_incorrect.iterrows():
                self.interesting_cases.append({
                    'category': 'High Sureness - Incorrect',
                    'subcategory': 'Contradictory Cases',
                    'model': row['model'],
                    'question': row['question'],
                    'sureness_score': row['sureness_score'],
                    'sureness_label': row['sureness_label'],
                    'rationale_text': row['rationale_text'],
                    'usefulness_score': row.get('usefulness_score', 'N/A'),
                    'prediction': row.get('prediction', 'N/A'),
                    'ground_truth': row.get('ground_truth', 'N/A'),
                    'correctness': row[correctness_col],
                    'rationale_length': len(str(row['rationale_text']).split()),
                    'modal_count': row['modal_low'] + row['modal_mid'] + row['modal_high'],
                    'hedge_count': row['hedge_count'],
                    'conditional_count': row['conditional_count'],
                    'components_json': row['sureness_components_json'],
                    'selection_reason': f'High sureness ({row["sureness_score"]:.3f}) but incorrect prediction'
                })
            
            # Low sureness but correct
            low_sureness_correct = self.df[
                (self.df['sureness_score'] <= 0.4) & 
                (self.df[correctness_col] == True)
            ].nsmallest(MAX_CASES_PER_CATEGORY, 'sureness_score')
            
            for _, row in low_sureness_correct.iterrows():
                self.interesting_cases.append({
                    'category': 'Low Sureness - Correct',
                    'subcategory': 'Contradictory Cases',
                    'model': row['model'],
                    'question': row['question'],
                    'sureness_score': row['sureness_score'],
                    'sureness_label': row['sureness_label'],
                    'rationale_text': row['rationale_text'],
                    'usefulness_score': row.get('usefulness_score', 'N/A'),
                    'prediction': row.get('prediction', 'N/A'),
                    'ground_truth': row.get('ground_truth', 'N/A'),
                    'correctness': row[correctness_col],
                    'rationale_length': len(str(row['rationale_text']).split()),
                    'modal_count': row['modal_low'] + row['modal_mid'] + row['modal_high'],
                    'hedge_count': row['hedge_count'],
                    'conditional_count': row['conditional_count'],
                    'components_json': row['sureness_components_json'],
                    'selection_reason': f'Low sureness ({row["sureness_score"]:.3f}) but correct prediction'
                })
        else:
            print("   No correctness data available - skipping contradictory cases")
    
    def extract_special_patterns(self):
        """Extract cases with special linguistic patterns."""
        print("🔍 Extracting special patterns...")
        
        # Cases with numeric probabilities
        numeric_prob_cases = self.df[self.df['numeric_prob'].notna()].copy()
        if len(numeric_prob_cases) > 0:
            # Take cases with highest and lowest numeric probabilities
            highest_numeric = numeric_prob_cases.nlargest(3, 'numeric_prob')
            lowest_numeric = numeric_prob_cases.nsmallest(3, 'numeric_prob')
            
            for _, row in highest_numeric.iterrows():
                self.interesting_cases.append({
                    'category': 'High Numeric Probability',
                    'subcategory': 'Special Patterns',
                    'model': row['model'],
                    'question': row['question'],
                    'sureness_score': row['sureness_score'],
                    'sureness_label': row['sureness_label'],
                    'rationale_text': row['rationale_text'],
                    'usefulness_score': row.get('usefulness_score', 'N/A'),
                    'prediction': row.get('prediction', 'N/A'),
                    'ground_truth': row.get('ground_truth', 'N/A'),
                    'correctness': 'N/A',
                    'rationale_length': len(str(row['rationale_text']).split()),
                    'modal_count': row['modal_low'] + row['modal_mid'] + row['modal_high'],
                    'hedge_count': row['hedge_count'],
                    'conditional_count': row['conditional_count'],
                    'components_json': row['sureness_components_json'],
                    'selection_reason': f'Contains numeric probability: {row["numeric_prob"]:.1%}'
                })
            
            for _, row in lowest_numeric.iterrows():
                self.interesting_cases.append({
                    'category': 'Low Numeric Probability',
                    'subcategory': 'Special Patterns',
                    'model': row['model'],
                    'question': row['question'],
                    'sureness_score': row['sureness_score'],
                    'sureness_label': row['sureness_label'],
                    'rationale_text': row['rationale_text'],
                    'usefulness_score': row.get('usefulness_score', 'N/A'),
                    'prediction': row.get('prediction', 'N/A'),
                    'ground_truth': row.get('ground_truth', 'N/A'),
                    'correctness': 'N/A',
                    'rationale_length': len(str(row['rationale_text']).split()),
                    'modal_count': row['modal_low'] + row['modal_mid'] + row['modal_high'],
                    'hedge_count': row['hedge_count'],
                    'conditional_count': row['conditional_count'],
                    'components_json': row['sureness_components_json'],
                    'selection_reason': f'Contains numeric probability: {row["numeric_prob"]:.1%}'
                })
        
        # Cases with negation
        negation_cases = self.df[self.df['negation_count'] > 0].nlargest(MAX_CASES_PER_CATEGORY, 'negation_count')
        for _, row in negation_cases.iterrows():
            self.interesting_cases.append({
                'category': 'High Negation Usage',
                'subcategory': 'Special Patterns',
                'model': row['model'],
                'question': row['question'],
                'sureness_score': row['sureness_score'],
                'sureness_label': row['sureness_label'],
                'rationale_text': row['rationale_text'],
                'usefulness_score': row.get('usefulness_score', 'N/A'),
                'prediction': row.get('prediction', 'N/A'),
                'ground_truth': row.get('ground_truth', 'N/A'),
                'correctness': 'N/A',
                'rationale_length': len(str(row['rationale_text']).split()),
                'modal_count': row['modal_low'] + row['modal_mid'] + row['modal_high'],
                'hedge_count': row['hedge_count'],
                'conditional_count': row['conditional_count'],
                'components_json': row['sureness_components_json'],
                'selection_reason': f'High negation usage: {row["negation_count"]} negated expressions'
            })

def save_to_csv(cases_list, output_path):
    """Save interesting cases to CSV format."""
    df_cases = pd.DataFrame(cases_list)
    
    # Reorder columns for better readability
    column_order = [
        'category', 'subcategory', 'model', 'question', 'prediction', 'ground_truth', 'correctness',
        'sureness_score', 'sureness_label', 'usefulness_score', 'rationale_length',
        'modal_count', 'hedge_count', 'conditional_count', 'selection_reason', 'rationale_text', 'components_json'
    ]
    
    # Only include columns that exist
    existing_columns = [col for col in column_order if col in df_cases.columns]
    df_cases = df_cases[existing_columns]
    
    df_cases.to_csv(output_path, index=False)
    print(f"💾 CSV saved to: {output_path}")

def save_to_markdown(cases_list, output_path):
    """Save interesting cases to Markdown format for thesis integration."""
    
    # Group cases by category
    cases_by_category = defaultdict(list)
    for case in cases_list:
        cases_by_category[case['category']].append(case)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write("# Interesting Rationale Cases Analysis\n\n")
        f.write(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write(f"**Total Cases:** {len(cases_list)}\n\n")
        f.write("---\n\n")
        
        for category, cases in cases_by_category.items():
            f.write(f"## {category}\n\n")
            f.write(f"*{len(cases)} cases selected*\n\n")
            
            for i, case in enumerate(cases, 1):
                f.write(f"### Case {i}: {case['model']}\n\n")
                f.write(f"**Question:** {case['question']}\n\n")
                f.write(f"**Prediction:** {case['prediction']}\n\n")
                if case['ground_truth'] != 'N/A':
                    f.write(f"**Ground Truth:** {case['ground_truth']}\n\n")
                if case['correctness'] != 'N/A':
                    f.write(f"**Correctness:** {case['correctness']}\n\n")
                f.write(f"**Sureness Score:** {case['sureness_score']:.3f} ({case['sureness_label']})\n\n")
                if case['usefulness_score'] != 'N/A':
                    f.write(f"**Usefulness Score:** {case['usefulness_score']}\n\n")
                f.write(f"**Rationale Length:** {case['rationale_length']} words\n\n")
                f.write(f"**Modal Count:** {case['modal_count']} | **Hedge Count:** {case['hedge_count']} | **Conditional Count:** {case['conditional_count']}\n\n")
                f.write(f"**Selection Reason:** {case['selection_reason']}\n\n")
                f.write("**Full Rationale:**\n")
                f.write("```\n")
                f.write(str(case['rationale_text'])[:2000])  # Limit length for readability
                if len(str(case['rationale_text'])) > 2000:
                    f.write("...\n[Truncated for display]")
                f.write("\n```\n\n")
                f.write("---\n\n")
    
    print(f"📝 Markdown saved to: {output_path}")

def main():
    """Main execution function."""
    print("🔍 Interesting Rationale Cases Extractor")
    print("=" * 50)
    
    # Load data
    print("📊 Loading sureness analysis data...")
    try:
        df = pd.read_csv('combined_with_sureness.csv')
        print(f"✅ Loaded {len(df)} samples with sureness data")
    except FileNotFoundError:
        print("❌ Error: combined_with_sureness.csv not found!")
        print("Please run the sureness extractor first:")
        print("python sureness_extractor.py --in combined_usefulness_scored.csv --out combined_with_sureness.csv")
        return
    
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Initialize extractor
    extractor = InterestingCasesExtractor(df)
    
    # Extract different types of interesting cases
    extractor.extract_sureness_extremes()
    extractor.extract_divergent_model_behavior()
    extractor.extract_linguistic_extremes()
    extractor.extract_contradictory_cases()
    extractor.extract_special_patterns()
    
    print(f"\n✅ Extracted {len(extractor.interesting_cases)} interesting cases")
    
    # Summary by category
    categories = defaultdict(int)
    for case in extractor.interesting_cases:
        categories[case['category']] += 1
    
    print("\n📊 Cases by category:")
    for category, count in categories.items():
        print(f"   {category}: {count} cases")
    
    # Save outputs
    print(f"\n💾 Saving outputs to {OUTPUT_DIR}...")
    
    # CSV format
    csv_path = os.path.join(OUTPUT_DIR, 'interesting_cases.csv')
    save_to_csv(extractor.interesting_cases, csv_path)
    
    # Markdown format
    md_path = os.path.join(OUTPUT_DIR, 'interesting_cases_report.md')
    save_to_markdown(extractor.interesting_cases, md_path)
    
    # Summary statistics
    summary_path = os.path.join(OUTPUT_DIR, 'extraction_summary.txt')
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write("INTERESTING CASES EXTRACTION SUMMARY\n")
        f.write("=" * 40 + "\n\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Total cases extracted: {len(extractor.interesting_cases)}\n")
        f.write(f"Source dataset: combined_with_sureness.csv ({len(df)} samples)\n\n")
        
        f.write("CATEGORIES:\n")
        f.write("-" * 15 + "\n")
        for category, count in sorted(categories.items()):
            f.write(f"{category}: {count} cases\n")
        
        f.write(f"\nOUTPUT FILES:\n")
        f.write("-" * 15 + "\n")
        f.write(f"CSV: {csv_path}\n")
        f.write(f"Markdown: {md_path}\n")
        f.write(f"Summary: {summary_path}\n")
    
    print(f"📄 Summary saved to: {summary_path}")
    print(f"\n✅ Interesting cases extraction complete!")
    print(f"📁 All outputs available in: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
