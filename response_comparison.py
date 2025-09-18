#!/usr/bin/env python3
"""
Comprehensive comparison between Resolution-Aligned and Baseline DeepSeek-R1 responses
"""

import json
import pandas as pd
import numpy as np
from collections import Counter

def load_and_process_data():
    """Load both response files and process them for comparison"""
    print("=== DEEPSEEK-R1 RESPONSE COMPARISON ===\n")
    
    # Load resolution-aligned responses
    with open(r'Models\DeepSeek-R1-ResolutionAligned\resolution_aligned_responses.json', 'r', encoding='utf-8') as f:
        resolution_data = json.load(f)
    
    # Load baseline responses  
    with open(r'Models\DeepSeek-R1\scads_deepseek_r1_responses.json', 'r', encoding='utf-8') as f:
        baseline_data = json.load(f)
    
    print(f"Loaded {len(resolution_data)} resolution-aligned responses")
    print(f"Loaded {len(baseline_data)} baseline responses\n")
    
    # Process resolution-aligned data
    res_processed = []
    for item in resolution_data:
        if item.get('predicted_answer') != 'error':
            res_processed.append({
                'question_id': item.get('question_id'),
                'predicted_answer': item.get('predicted_answer'),
                'confidence': float(item.get('confidence', 0)) if item.get('confidence') not in [None, ''] else 0,
                'ground_truth': item.get('ground_truth'),
                'rationale_length': len(item.get('rationale', '')),
                'has_resolution_criteria': bool(item.get('resolution_criteria'))
            })
    
    # Process baseline data
    base_processed = []
    for item in baseline_data:
        if 'response' in item:
            resp = item['response']
            if resp.get('predicted_answer') != 'error':
                base_processed.append({
                    'question_id': resp.get('question_id'),
                    'predicted_answer': resp.get('predicted_answer'),
                    'confidence': float(resp.get('confidence', 0)) if resp.get('confidence') not in [None, ''] else 0,
                    'ground_truth': resp.get('actual_answer'),
                    'rationale_length': len(resp.get('rationale', '') + resp.get('analysis', '')),
                    'has_resolution_criteria': False
                })
    
    print(f"Processed {len(res_processed)} valid resolution-aligned entries")
    print(f"Processed {len(base_processed)} valid baseline entries\n")
    
    return res_processed, base_processed

def calculate_accuracy(data):
    """Calculate accuracy for a dataset"""
    valid_data = [d for d in data if d['ground_truth'] is not None and d['predicted_answer'] is not None]
    if not valid_data:
        return None, 0
    
    correct = sum(1 for d in valid_data if d['predicted_answer'] == d['ground_truth'])
    return correct / len(valid_data), len(valid_data)

def analyze_predictions(res_data, base_data):
    """Compare predictions between the two approaches"""
    print("=== PREDICTION ANALYSIS ===")
    
    # Create dictionaries for quick lookup
    res_dict = {d['question_id']: d for d in res_data if d['question_id'] is not None}
    base_dict = {d['question_id']: d for d in base_data if d['question_id'] is not None}
    
    # Find common question IDs
    common_ids = set(res_dict.keys()) & set(base_dict.keys())
    print(f"Questions present in both datasets: {len(common_ids)}")
    
    if not common_ids:
        print("No common questions found for direct comparison.")
        return
    
    # Compare predictions on common questions
    different_predictions = 0
    prediction_changes = []
    accuracy_data = []
    
    for qid in common_ids:
        res_pred = res_dict[qid]['predicted_answer']
        base_pred = base_dict[qid]['predicted_answer']
        
        if res_pred != base_pred:
            different_predictions += 1
            prediction_changes.append((base_pred, res_pred))
            
        # Collect accuracy data if ground truth is available
        if res_dict[qid]['ground_truth'] is not None:
            accuracy_data.append({
                'question_id': qid,
                'baseline_correct': base_pred == res_dict[qid]['ground_truth'],
                'resolution_correct': res_pred == res_dict[qid]['ground_truth'],
                'baseline_conf': base_dict[qid]['confidence'],
                'resolution_conf': res_dict[qid]['confidence']
            })
    
    print(f"Questions with different predictions: {different_predictions} / {len(common_ids)} ({different_predictions/len(common_ids)*100:.1f}%)")
    
    # Analyze prediction changes
    if prediction_changes:
        change_counter = Counter(prediction_changes)
        print("\nPrediction change patterns:")
        for (base_pred, res_pred), count in change_counter.most_common():
            print(f"  {base_pred} → {res_pred}: {count} questions")
    
    # Analyze accuracy on questions with ground truth
    if accuracy_data:
        base_correct = sum(d['baseline_correct'] for d in accuracy_data)
        res_correct = sum(d['resolution_correct'] for d in accuracy_data)
        total_with_truth = len(accuracy_data)
        
        print(f"\nAccuracy comparison on {total_with_truth} questions with ground truth:")
        print(f"  Baseline accuracy: {base_correct}/{total_with_truth} ({base_correct/total_with_truth*100:.1f}%)")
        print(f"  Resolution-aligned accuracy: {res_correct}/{total_with_truth} ({res_correct/total_with_truth*100:.1f}%)")
        print(f"  Net improvement: {res_correct - base_correct} questions ({((res_correct - base_correct)/total_with_truth)*100:+.1f} percentage points)")
        
        # Analyze confidence on correct vs incorrect predictions
        baseline_conf_correct = np.mean([d['baseline_conf'] for d in accuracy_data if d['baseline_correct']])
        baseline_conf_incorrect = np.mean([d['baseline_conf'] for d in accuracy_data if not d['baseline_correct']])
        resolution_conf_correct = np.mean([d['resolution_conf'] for d in accuracy_data if d['resolution_correct']])
        resolution_conf_incorrect = np.mean([d['resolution_conf'] for d in accuracy_data if not d['resolution_correct']])
        
        print(f"\nConfidence calibration:")
        print(f"  Baseline - Correct predictions: {baseline_conf_correct:.3f}")
        print(f"  Baseline - Incorrect predictions: {baseline_conf_incorrect:.3f}")
        print(f"  Resolution - Correct predictions: {resolution_conf_correct:.3f}")
        print(f"  Resolution - Incorrect predictions: {resolution_conf_incorrect:.3f}")
    
    print()
    return common_ids, accuracy_data

def analyze_overall_performance(res_data, base_data):
    """Compare overall performance metrics"""
    print("=== OVERALL PERFORMANCE ===")
    
    # Calculate accuracies
    res_accuracy, res_with_truth = calculate_accuracy(res_data)
    base_accuracy, base_with_truth = calculate_accuracy(base_data)
    
    print(f"Resolution-aligned accuracy: {res_accuracy*100:.1f}% ({res_with_truth} questions)" if res_accuracy else "Resolution-aligned accuracy: N/A")
    print(f"Baseline accuracy: {base_accuracy*100:.1f}% ({base_with_truth} questions)" if base_accuracy else "Baseline accuracy: N/A")
    
    if res_accuracy and base_accuracy:
        print(f"Accuracy improvement: {(res_accuracy - base_accuracy)*100:+.1f} percentage points")
    
    # Confidence statistics
    res_confidences = [float(d['confidence']) for d in res_data if d['confidence'] is not None and d['confidence'] != '']
    base_confidences = [float(d['confidence']) for d in base_data if d['confidence'] is not None and d['confidence'] != '']
    
    print(f"\nConfidence statistics:")
    print(f"  Resolution-aligned: mean={np.mean(res_confidences):.3f}, std={np.std(res_confidences):.3f}")
    print(f"  Baseline: mean={np.mean(base_confidences):.3f}, std={np.std(base_confidences):.3f}")
    print(f"  Difference: {np.mean(res_confidences) - np.mean(base_confidences):+.3f}")
    
    # Answer distributions
    res_answers = Counter(d['predicted_answer'] for d in res_data if d['predicted_answer'])
    base_answers = Counter(d['predicted_answer'] for d in base_data if d['predicted_answer'])
    
    print(f"\nAnswer distributions:")
    all_answers = set(res_answers.keys()) | set(base_answers.keys())
    for answer in sorted(all_answers):
        res_count = res_answers.get(answer, 0)
        base_count = base_answers.get(answer, 0)
        res_pct = res_count / len(res_data) * 100 if res_data else 0
        base_pct = base_count / len(base_data) * 100 if base_data else 0
        print(f"  {answer}: Resolution {res_count} ({res_pct:.1f}%), Baseline {base_count} ({base_pct:.1f}%)")
    
    # Rationale length comparison
    res_lengths = [d['rationale_length'] for d in res_data]
    base_lengths = [d['rationale_length'] for d in base_data]
    
    print(f"\nRationale length:")
    print(f"  Resolution-aligned: mean={np.mean(res_lengths):.0f} chars")
    print(f"  Baseline: mean={np.mean(base_lengths):.0f} chars")
    print(f"  Difference: {np.mean(res_lengths) - np.mean(base_lengths):+.0f} chars")
    
    print()

def main():
    """Main comparison function"""
    # Load and process data
    res_data, base_data = load_and_process_data()
    
    # Perform analyses
    analyze_overall_performance(res_data, base_data)
    common_ids, accuracy_data = analyze_predictions(res_data, base_data)
    
    print("=== SUMMARY ===")
    print(f"Resolution-aligned approach uses explicit resolution criteria")
    print(f"Baseline approach uses general forecasting reasoning")
    print(f"Both datasets contain {len(res_data)} and {len(base_data)} valid responses respectively")
    if common_ids:
        print(f"Direct comparison possible on {len(common_ids)} common questions")
    
    print("\nComparison analysis complete!")

if __name__ == "__main__":
    main()
