#!/usr/bin/env python3
"""
Complete Credibility vs Baseline Comparison Analysis
Ensures 206 vs 206 comparison and identifies missing entries
"""

import json
import pandas as pd
from collections import Counter

def load_data():
    """Load both datasets"""
    with open('Models/DeepSeek-R1/credibility_evaluation_responses.json', 'r', encoding='utf-8') as f:
        cred_data = json.load(f)
    
    with open('Models/DeepSeek-R1/scads_deepseek_r1_responses.json', 'r', encoding='utf-8') as f:
        scads_data = json.load(f)
    
    return cred_data, scads_data

def analyze_missing_entries(cred_data, scads_data):
    """Find which entries are missing from credibility file"""
    print("="*80)
    print("MISSING ENTRIES ANALYSIS")
    print("="*80)
    
    # Get question indices from both files
    cred_indices = set()
    for entry in cred_data:
        idx = entry.get('question_index')
        if idx is not None:
            cred_indices.add(idx)
    
    scads_indices = set()
    for entry in scads_data:
        idx = entry.get('question_index')
        if idx is not None:
            scads_indices.add(idx)
    
    print(f"Credibility file question indices: {len(cred_indices)} unique")
    print(f"SCADS file question indices: {len(scads_indices)} unique")
    
    missing_in_cred = scads_indices - cred_indices
    missing_in_scads = cred_indices - scads_indices
    
    print(f"\nMissing in credibility file: {sorted(missing_in_cred)}")
    print(f"Missing in SCADS file: {sorted(missing_in_scads)}")
    
    print(f"\nCommon question indices: {len(cred_indices & scads_indices)}")
    
    return missing_in_cred, missing_in_scads, cred_indices & scads_indices

def calculate_credibility_accuracy(cred_data):
    """Calculate accuracy for credibility evaluation responses"""
    print("\n" + "="*80)
    print("CREDIBILITY EVALUATION ACCURACY")
    print("="*80)
    
    results = []
    missing_data = []
    
    for entry in cred_data:
        question_index = entry.get('question_index')
        
        # Get predicted answer from response.answer
        predicted = entry.get('response', {}).get('answer')
        
        # Get ground truth from original_question_data.answer
        ground_truth = entry.get('original_question_data', {}).get('answer')
        
        if predicted is not None and ground_truth is not None:
            results.append({
                'question_index': question_index,
                'predicted': predicted.lower().strip(),
                'ground_truth': ground_truth.lower().strip(),
                'correct': predicted.lower().strip() == ground_truth.lower().strip()
            })
        else:
            missing_data.append({
                'question_index': question_index,
                'predicted': predicted,
                'ground_truth': ground_truth
            })
    
    # Calculate statistics
    total_with_data = len(results)
    correct = sum(1 for r in results if r['correct'])
    accuracy = correct / total_with_data if total_with_data > 0 else 0
    
    print(f"Total entries: {len(cred_data)}")
    print(f"Entries with both prediction and ground truth: {total_with_data}")
    print(f"Entries with missing data: {len(missing_data)}")
    print(f"Correct predictions: {correct}")
    print(f"Accuracy: {accuracy:.3f} ({accuracy*100:.1f}%)")
    
    # Show prediction distribution
    predictions = [r['predicted'] for r in results]
    ground_truths = [r['ground_truth'] for r in results]
    
    pred_dist = Counter(predictions)
    gt_dist = Counter(ground_truths)
    
    print(f"\nPrediction distribution:")
    for answer, count in pred_dist.most_common():
        print(f"  '{answer}': {count}")
    
    print(f"\nGround truth distribution:")
    for answer, count in gt_dist.most_common():
        print(f"  '{answer}': {count}")
    
    return results, missing_data, accuracy

def compare_on_common_questions(cred_data, scads_data, common_indices):
    """Compare accuracy on questions present in both datasets"""
    print("\n" + "="*80)
    print("COMPARISON ON COMMON QUESTIONS")
    print("="*80)
    
    # Create lookup dictionaries
    cred_dict = {}
    for entry in cred_data:
        idx = entry.get('question_index')
        if idx in common_indices:
            predicted = entry.get('response', {}).get('answer')
            ground_truth = entry.get('original_question_data', {}).get('answer')
            if predicted and ground_truth:
                cred_dict[idx] = {
                    'predicted': predicted.lower().strip(),
                    'ground_truth': ground_truth.lower().strip()
                }
    
    scads_dict = {}
    for entry in scads_data:
        idx = entry.get('question_index')
        if idx in common_indices and 'response' in entry:
            predicted = entry.get('response', {}).get('predicted_answer')
            ground_truth = entry.get('response', {}).get('actual_answer')
            if predicted and ground_truth:
                scads_dict[idx] = {
                    'predicted': predicted.lower().strip(),
                    'ground_truth': ground_truth.lower().strip()
                }
    
    # Compare on questions where both have predictions and ground truth
    comparable_indices = set(cred_dict.keys()) & set(scads_dict.keys())
    
    print(f"Questions comparable in both datasets: {len(comparable_indices)}")
    
    if comparable_indices:
        cred_correct = 0
        scads_correct = 0
        different_predictions = 0
        
        for idx in comparable_indices:
            cred_pred = cred_dict[idx]['predicted']
            scads_pred = scads_dict[idx]['predicted']
            ground_truth = cred_dict[idx]['ground_truth']
            
            # Check if predictions differ
            if cred_pred != scads_pred:
                different_predictions += 1
            
            # Check accuracy
            if cred_pred == ground_truth:
                cred_correct += 1
            if scads_pred == ground_truth:
                scads_correct += 1
        
        cred_accuracy = cred_correct / len(comparable_indices)
        scads_accuracy = scads_correct / len(comparable_indices)
        
        print(f"\nAccuracy comparison on {len(comparable_indices)} common questions:")
        print(f"  Credibility evaluation: {cred_correct}/{len(comparable_indices)} = {cred_accuracy:.3f} ({cred_accuracy*100:.1f}%)")
        print(f"  SCADS baseline: {scads_correct}/{len(comparable_indices)} = {scads_accuracy:.3f} ({scads_accuracy*100:.1f}%)")
        print(f"  Accuracy difference: {(cred_accuracy - scads_accuracy)*100:+.1f} percentage points")
        print(f"  Questions with different predictions: {different_predictions}/{len(comparable_indices)} ({different_predictions/len(comparable_indices)*100:.1f}%)")
        
        return cred_accuracy, scads_accuracy, len(comparable_indices)
    
    return None, None, 0

def main():
    """Main analysis function"""
    print("COMPREHENSIVE CREDIBILITY vs BASELINE COMPARISON")
    print("Using correct field mappings:")
    print("  Credibility predicted: response.answer")
    print("  Credibility ground truth: original_question_data.answer")
    print("  SCADS predicted: response.predicted_answer")
    print("  SCADS ground truth: response.actual_answer")
    
    # Load data
    cred_data, scads_data = load_data()
    
    print(f"\nLoaded {len(cred_data)} credibility entries and {len(scads_data)} SCADS entries")
    
    # Check for missing entries
    missing_in_cred, missing_in_scads, common_indices = analyze_missing_entries(cred_data, scads_data)
    
    # Calculate credibility accuracy
    cred_results, cred_missing, cred_accuracy = calculate_credibility_accuracy(cred_data)
    
    # Compare on common questions
    cred_acc_common, scads_acc_common, common_count = compare_on_common_questions(cred_data, scads_data, common_indices)
    
    # Final summary
    print("\n" + "="*80)
    print("FINAL SUMMARY")
    print("="*80)
    print(f"Expected: 206 vs 206 entries")
    print(f"Actual: {len(cred_data)} vs {len(scads_data)} entries")
    print(f"Missing in credibility file: {len(missing_in_cred)} entries")
    print(f"Credibility accuracy (all questions): {cred_accuracy:.3f} ({cred_accuracy*100:.1f}%)")
    
    if cred_acc_common is not None:
        print(f"Credibility accuracy (common questions): {cred_acc_common:.3f} ({cred_acc_common*100:.1f}%)")
        print(f"SCADS accuracy (common questions): {scads_acc_common:.3f} ({scads_acc_common*100:.1f}%)")
        print(f"Performance difference: {(cred_acc_common - scads_acc_common)*100:+.1f} percentage points")
    
    print(f"\nNote: We need to add {len(missing_in_cred)} more entries to get 206 vs 206 comparison")

if __name__ == "__main__":
    main()