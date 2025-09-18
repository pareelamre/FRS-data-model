#!/usr/bin/env python3
"""
Comprehensive comparison between Resolution-Aligned and Baseline DeepSeek-R1 responses
Analyzes differences in predictions, confidence scores, accuracy, and reasoning patterns
"""

import json
import pandas as pd
import numpy as np
from collections import Counter, defaultdict
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

def load_responses():
    """Load both response files"""
    print("Loading response files...")
    
    # Load resolution-aligned responses
    with open(r'Models\DeepSeek-R1-ResolutionAligned\resolution_aligned_responses.json', 'r', encoding='utf-8') as f:
        resolution_responses = json.load(f)
    
    # Load baseline responses  
    with open(r'Models\DeepSeek-R1\scads_deepseek_r1_responses.json', 'r', encoding='utf-8') as f:
        baseline_responses = json.load(f)
    
    print(f"Loaded {len(resolution_responses)} resolution-aligned responses")
    print(f"Loaded {len(baseline_responses)} baseline responses")
    
    return resolution_responses, baseline_responses

def extract_data(resolution_responses, baseline_responses):
    """Extract comparable data from both response sets"""
    print("Extracting and aligning data...")
    
    # Extract resolution-aligned data
    res_data = []
    for resp in resolution_responses:
        if resp.get('predicted_answer') != 'error':  # Skip error entries
            res_data.append({
                'question_id': resp.get('question_id'),
                'predicted_answer': resp.get('predicted_answer'),
                'confidence': resp.get('confidence', 0),
                'ground_truth': resp.get('ground_truth'),
                'rationale_length': len(resp.get('rationale', '')),
                'query_timestamp': resp.get('query_timestamp'),
                'has_resolution_criteria': 'resolution_criteria' in resp
            })
    
    # Extract baseline data
    base_data = []
    for resp in baseline_responses:
        if 'response' in resp and resp['response'].get('predicted_answer') != 'error':
            response_data = resp['response']
            base_data.append({
                'question_id': response_data.get('question_id'),
                'predicted_answer': response_data.get('predicted_answer'),
                'confidence': response_data.get('confidence', 0),
                'ground_truth': response_data.get('ground_truth'),
                'rationale_length': len(response_data.get('reasoning', '') + response_data.get('rationale', '')),
                'query_timestamp': resp.get('query_timestamp'),
                'has_resolution_criteria': False  # Baseline doesn't use resolution criteria
            })
    
    # Convert to DataFrames
    res_df = pd.DataFrame(res_data)
    base_df = pd.DataFrame(base_data)
    
    print(f"Processed {len(res_df)} resolution-aligned entries")
    print(f"Processed {len(base_df)} baseline entries")
    
    return res_df, base_df

def align_responses(res_df, base_df):
    """Align responses by question_id for direct comparison"""
    print("Aligning responses by question ID...")
    
    # Find common question IDs
    common_ids = set(res_df['question_id'].dropna()) & set(base_df['question_id'].dropna())
    print(f"Found {len(common_ids)} questions with responses in both datasets")
    
    # Filter to common questions
    res_common = res_df[res_df['question_id'].isin(common_ids)].copy()
    base_common = base_df[base_df['question_id'].isin(common_ids)].copy()
    
    # Sort by question_id for alignment
    res_common = res_common.sort_values('question_id').reset_index(drop=True)
    base_common = base_common.sort_values('question_id').reset_index(drop=True)
    
    return res_common, base_common, common_ids

def calculate_accuracy(df):
    """Calculate accuracy for a dataset"""
    if 'ground_truth' not in df.columns or df['ground_truth'].isna().all():
        return None
    
    # Filter out entries without ground truth
    valid_entries = df.dropna(subset=['ground_truth', 'predicted_answer'])
    
    if len(valid_entries) == 0:
        return None
    
    # Calculate accuracy
    correct = (valid_entries['predicted_answer'] == valid_entries['ground_truth']).sum()
    total = len(valid_entries)
    
    return correct / total

def analyze_prediction_differences(res_df, base_df):
    """Analyze differences in predictions between the two approaches"""
    print("\n=== PREDICTION DIFFERENCES ANALYSIS ===")
    
    # Merge on question_id for direct comparison
    merged = pd.merge(res_df, base_df, on='question_id', suffixes=('_res', '_base'))
    
    # Count prediction differences
    different_predictions = merged[merged['predicted_answer_res'] != merged['predicted_answer_base']]
    
    print(f"Questions with different predictions: {len(different_predictions)} / {len(merged)} ({len(different_predictions)/len(merged)*100:.1f}%)")
    
    if len(different_predictions) > 0:
        print("\nPrediction change patterns:")
        change_patterns = different_predictions.groupby(['predicted_answer_base', 'predicted_answer_res']).size()
        for (base_pred, res_pred), count in change_patterns.items():
            print(f"  {base_pred} → {res_pred}: {count} questions")
        
        # Analyze which changes improved accuracy
        if 'ground_truth_res' in different_predictions.columns:
            truth_data = different_predictions.dropna(subset=['ground_truth_res'])
            if len(truth_data) > 0:
                base_correct = (truth_data['predicted_answer_base'] == truth_data['ground_truth_res']).sum()
                res_correct = (truth_data['predicted_answer_res'] == truth_data['ground_truth_res']).sum()
                
                print(f"\nAccuracy on changed predictions:")
                print(f"  Baseline correct: {base_correct} / {len(truth_data)} ({base_correct/len(truth_data)*100:.1f}%)")
                print(f"  Resolution-aligned correct: {res_correct} / {len(truth_data)} ({res_correct/len(truth_data)*100:.1f}%)")
                print(f"  Net improvement: {res_correct - base_correct} questions")
    
    return different_predictions

def analyze_confidence_differences(res_df, base_df):
    """Analyze differences in confidence scores"""
    print("\n=== CONFIDENCE ANALYSIS ===")
    
    merged = pd.merge(res_df, base_df, on='question_id', suffixes=('_res', '_base'))
    
    # Calculate confidence differences
    merged['confidence_diff'] = merged['confidence_res'] - merged['confidence_base']
    
    print(f"Mean confidence difference (res - base): {merged['confidence_diff'].mean():.3f}")
    print(f"Median confidence difference: {merged['confidence_diff'].median():.3f}")
    print(f"Std deviation of confidence differences: {merged['confidence_diff'].std():.3f}")
    
    # Count direction of changes
    higher_conf = (merged['confidence_diff'] > 0.05).sum()
    lower_conf = (merged['confidence_diff'] < -0.05).sum()
    similar_conf = len(merged) - higher_conf - lower_conf
    
    print(f"\nConfidence changes (threshold: 0.05):")
    print(f"  Higher in resolution-aligned: {higher_conf}")
    print(f"  Lower in resolution-aligned: {lower_conf}")
    print(f"  Similar: {similar_conf}")
    
    # Analyze confidence by prediction accuracy (if ground truth available)
    if 'ground_truth_res' in merged.columns:
        truth_data = merged.dropna(subset=['ground_truth_res'])
        if len(truth_data) > 0:
            # Accuracy analysis
            base_accurate = truth_data['predicted_answer_base'] == truth_data['ground_truth_res']
            res_accurate = truth_data['predicted_answer_res'] == truth_data['ground_truth_res']
            
            print(f"\nConfidence for correct vs incorrect predictions:")
            print(f"  Baseline - Correct: {truth_data[base_accurate]['confidence_base'].mean():.3f}")
            print(f"  Baseline - Incorrect: {truth_data[~base_accurate]['confidence_base'].mean():.3f}")
            print(f"  Resolution - Correct: {truth_data[res_accurate]['confidence_res'].mean():.3f}")
            print(f"  Resolution - Incorrect: {truth_data[~res_accurate]['confidence_res'].mean():.3f}")
    
    return merged

def analyze_overall_performance(res_df, base_df):
    """Compare overall performance metrics"""
    print("\n=== OVERALL PERFORMANCE COMPARISON ===")
    
    # Calculate accuracies
    res_accuracy = calculate_accuracy(res_df)
    base_accuracy = calculate_accuracy(base_df)
    
    print(f"Resolution-aligned accuracy: {res_accuracy*100:.1f}%" if res_accuracy else "Resolution-aligned accuracy: N/A")
    print(f"Baseline accuracy: {base_accuracy*100:.1f}%" if base_accuracy else "Baseline accuracy: N/A")
    
    if res_accuracy and base_accuracy:
        print(f"Accuracy improvement: {(res_accuracy - base_accuracy)*100:.1f} percentage points")
    
    # Confidence statistics
    print(f"\nConfidence statistics:")
    print(f"  Resolution-aligned mean: {res_df['confidence'].mean():.3f} (std: {res_df['confidence'].std():.3f})")
    print(f"  Baseline mean: {base_df['confidence'].mean():.3f} (std: {base_df['confidence'].std():.3f})")
    
    # Answer distribution
    print(f"\nAnswer distributions:")
    res_dist = res_df['predicted_answer'].value_counts()
    base_dist = base_df['predicted_answer'].value_counts()
    
    all_answers = set(res_dist.index) | set(base_dist.index)
    for answer in sorted(all_answers):
        res_count = res_dist.get(answer, 0)
        base_count = base_dist.get(answer, 0)
        res_pct = res_count / len(res_df) * 100
        base_pct = base_count / len(base_df) * 100
        print(f"  {answer}: Resolution {res_count} ({res_pct:.1f}%), Baseline {base_count} ({base_pct:.1f}%)")

def analyze_rationale_differences(res_df, base_df):
    """Analyze differences in rationale length and content"""
    print("\n=== RATIONALE ANALYSIS ===")
    
    print(f"Rationale length statistics:")
    print(f"  Resolution-aligned mean: {res_df['rationale_length'].mean():.0f} chars")
    print(f"  Baseline mean: {base_df['rationale_length'].mean():.0f} chars")
    print(f"  Difference: {res_df['rationale_length'].mean() - base_df['rationale_length'].mean():.0f} chars")

def create_comparison_report():
    """Generate a comprehensive comparison report"""
    print("=== DEEPSEEK-R1 RESPONSE COMPARISON REPORT ===")
    print(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*60)
    
    # Load data
    resolution_responses, baseline_responses = load_responses()
    
    # Extract and process data
    res_df, base_df = extract_data(resolution_responses, baseline_responses)
    
    # Align for direct comparison
    res_common, base_common, common_ids = align_responses(res_df, base_df)
    
    # Perform analyses
    overall_performance = analyze_overall_performance(res_df, base_df)
    prediction_diffs = analyze_prediction_differences(res_common, base_common)
    confidence_analysis = analyze_confidence_differences(res_common, base_common)
    rationale_analysis = analyze_rationale_differences(res_df, base_df)
    
    print("\n=== SUMMARY ===")
    print(f"Total questions analyzed: {len(common_ids)}")
    print(f"Resolution-aligned dataset size: {len(res_df)}")
    print(f"Baseline dataset size: {len(base_df)}")
    
    return {
        'resolution_df': res_df,
        'baseline_df': base_df,
        'common_aligned': (res_common, base_common),
        'prediction_differences': prediction_diffs,
        'total_common': len(common_ids)
    }

if __name__ == "__main__":
    results = create_comparison_report()
    print("\nComparison analysis complete!")
