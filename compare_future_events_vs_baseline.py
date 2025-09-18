#!/usr/bin/env python3
"""
Performance comparison between Predicted Future Events and Baseline DeepSeek-R1 responses
"""

import json
import pandas as pd
import numpy as np
from collections import Counter

def load_and_process_data():
    """Load both response files and process them for comparison"""
    print("=== DEEPSEEK-R1 RESPONSE COMPARISON ===")
    print("Predicted Future Events vs Baseline Approach\n")
    
    # Load predicted future events responses
    with open(r'Models\DeepSeek-R1\predicted_future_events_responses.json', 'r', encoding='utf-8') as f:
        future_events_data = json.load(f)
    
    # Load baseline responses  
    with open(r'Models\DeepSeek-R1\scads_deepseek_r1_responses.json', 'r', encoding='utf-8') as f:
        baseline_data = json.load(f)
    
    print(f"Loaded {len(future_events_data)} predicted future events responses")
    print(f"Loaded {len(baseline_data)} baseline responses\n")
    
    # Process future events data
    future_processed = []
    for item in future_events_data:
        if 'response' in item and item['response'].get('parsed_answer'):
            response = item['response']
            original = item.get('original_question_data', {})
            
            future_processed.append({
                'question_id': original.get('id'),
                'predicted_answer': response.get('parsed_answer'),
                'confidence': response.get('parsed_confidence', 0),
                'ground_truth': original.get('answer'),
                'rationale_length': len(response.get('rationale', '')),
                'has_concrete_event': bool(response.get('concrete_event')),
                'prompt_type': 'predicted_future_events'
            })
    
    # Process baseline data
    base_processed = []
    for item in baseline_data:
        if 'response' in item:
            resp = item['response']
            original = item.get('original_question_data', {})
            
            # Handle different response formats
            predicted_answer = None
            confidence = 0
            rationale = ""
            
            if isinstance(resp, dict):
                predicted_answer = resp.get('predicted_answer')
                confidence = resp.get('confidence', 0)
                rationale = resp.get('rationale', '') + resp.get('analysis', '')
            
            if predicted_answer and predicted_answer != 'error':
                base_processed.append({
                    'question_id': original.get('id'),
                    'predicted_answer': predicted_answer,
                    'confidence': float(confidence) if confidence not in [None, ''] else 0,
                    'ground_truth': original.get('answer'),
                    'rationale_length': len(rationale),
                    'has_concrete_event': False,
                    'prompt_type': 'baseline'
                })
    
    print(f"Processed {len(future_processed)} valid future events entries")
    print(f"Processed {len(base_processed)} valid baseline entries\n")
    
    return future_processed, base_processed

def calculate_accuracy(data):
    """Calculate accuracy for a dataset"""
    valid_data = [d for d in data if d['ground_truth'] is not None and d['predicted_answer'] is not None]
    if not valid_data:
        return None, 0
    
    correct = sum(1 for d in valid_data if d['predicted_answer'] == d['ground_truth'])
    return correct / len(valid_data), len(valid_data)

def analyze_predictions(future_data, base_data):
    """Compare predictions between the two approaches"""
    print("=== PREDICTION ANALYSIS ===")
    
    # Create dictionaries for quick lookup
    future_dict = {d['question_id']: d for d in future_data if d['question_id'] is not None}
    base_dict = {d['question_id']: d for d in base_data if d['question_id'] is not None}
    
    # Find common question IDs
    common_ids = set(future_dict.keys()) & set(base_dict.keys())
    print(f"Questions present in both datasets: {len(common_ids)}")
    
    if not common_ids:
        print("No common questions found for direct comparison.")
        return
    
    # Compare predictions on common questions
    different_predictions = 0
    prediction_changes = []
    accuracy_data = []
    
    for qid in common_ids:
        future_pred = future_dict[qid]['predicted_answer']
        base_pred = base_dict[qid]['predicted_answer']
        
        if future_pred != base_pred:
            different_predictions += 1
            prediction_changes.append((base_pred, future_pred))
            
        # Collect accuracy data if ground truth is available
        if future_dict[qid]['ground_truth'] is not None:
            accuracy_data.append({
                'question_id': qid,
                'baseline_correct': base_pred == future_dict[qid]['ground_truth'],
                'future_events_correct': future_pred == future_dict[qid]['ground_truth'],
                'baseline_conf': base_dict[qid]['confidence'],
                'future_events_conf': future_dict[qid]['confidence']
            })
    
    print(f"Questions with different predictions: {different_predictions} / {len(common_ids)} ({different_predictions/len(common_ids)*100:.1f}%)")
    
    # Analyze prediction changes
    if prediction_changes:
        change_counter = Counter(prediction_changes)
        print("\nPrediction change patterns:")
        for (base_pred, future_pred), count in change_counter.most_common():
            print(f"  {base_pred} → {future_pred}: {count} questions")
    
    # Analyze accuracy on questions with ground truth
    if accuracy_data:
        base_correct = sum(d['baseline_correct'] for d in accuracy_data)
        future_correct = sum(d['future_events_correct'] for d in accuracy_data)
        total_with_truth = len(accuracy_data)
        
        print(f"\nAccuracy comparison on {total_with_truth} questions with ground truth:")
        print(f"  Baseline accuracy: {base_correct}/{total_with_truth} ({base_correct/total_with_truth*100:.1f}%)")
        print(f"  Future Events accuracy: {future_correct}/{total_with_truth} ({future_correct/total_with_truth*100:.1f}%)")
        print(f"  Net improvement: {future_correct - base_correct} questions ({((future_correct - base_correct)/total_with_truth)*100:+.1f} percentage points)")
        
        # Analyze confidence on correct vs incorrect predictions
        if any(d['baseline_correct'] for d in accuracy_data):
            # Filter out None values for confidence calculations
            baseline_conf_correct_vals = [d['baseline_conf'] for d in accuracy_data if d['baseline_correct'] and d['baseline_conf'] is not None]
            baseline_conf_incorrect_vals = [d['baseline_conf'] for d in accuracy_data if not d['baseline_correct'] and d['baseline_conf'] is not None]
            
            baseline_conf_correct = np.mean(baseline_conf_correct_vals) if baseline_conf_correct_vals else 0
            baseline_conf_incorrect = np.mean(baseline_conf_incorrect_vals) if baseline_conf_incorrect_vals else 0
        else:
            baseline_conf_correct = baseline_conf_incorrect = 0
            
        if any(d['future_events_correct'] for d in accuracy_data):
            # Filter out None values for confidence calculations
            future_conf_correct_vals = [d['future_events_conf'] for d in accuracy_data if d['future_events_correct'] and d['future_events_conf'] is not None]
            future_conf_incorrect_vals = [d['future_events_conf'] for d in accuracy_data if not d['future_events_correct'] and d['future_events_conf'] is not None]
            
            future_conf_correct = np.mean(future_conf_correct_vals) if future_conf_correct_vals else 0
            future_conf_incorrect = np.mean(future_conf_incorrect_vals) if future_conf_incorrect_vals else 0
        else:
            future_conf_correct = future_conf_incorrect = 0
        
        print(f"\nConfidence calibration:")
        print(f"  Baseline - Correct predictions: {baseline_conf_correct:.3f}")
        print(f"  Baseline - Incorrect predictions: {baseline_conf_incorrect:.3f}")
        print(f"  Future Events - Correct predictions: {future_conf_correct:.3f}")
        print(f"  Future Events - Incorrect predictions: {future_conf_incorrect:.3f}")
    
    print()
    return common_ids, accuracy_data

def analyze_overall_performance(future_data, base_data):
    """Compare overall performance metrics"""
    print("=== OVERALL PERFORMANCE ===")
    
    # Calculate accuracies
    future_accuracy, future_with_truth = calculate_accuracy(future_data)
    base_accuracy, base_with_truth = calculate_accuracy(base_data)
    
    print(f"Future Events accuracy: {future_accuracy*100:.1f}% ({future_with_truth} questions)" if future_accuracy else "Future Events accuracy: N/A")
    print(f"Baseline accuracy: {base_accuracy*100:.1f}% ({base_with_truth} questions)" if base_accuracy else "Baseline accuracy: N/A")
    
    if future_accuracy and base_accuracy:
        print(f"Accuracy improvement: {(future_accuracy - base_accuracy)*100:+.1f} percentage points")
    
    # Confidence statistics
    future_confidences = [float(d['confidence']) for d in future_data if d['confidence'] is not None and d['confidence'] != '']
    base_confidences = [float(d['confidence']) for d in base_data if d['confidence'] is not None and d['confidence'] != '']
    
    print(f"\nConfidence statistics:")
    if future_confidences:
        print(f"  Future Events: mean={np.mean(future_confidences):.3f}, std={np.std(future_confidences):.3f}")
    if base_confidences:
        print(f"  Baseline: mean={np.mean(base_confidences):.3f}, std={np.std(base_confidences):.3f}")
    if future_confidences and base_confidences:
        print(f"  Difference: {np.mean(future_confidences) - np.mean(base_confidences):+.3f}")
    
    # Answer distributions
    future_answers = Counter(d['predicted_answer'] for d in future_data if d['predicted_answer'])
    base_answers = Counter(d['predicted_answer'] for d in base_data if d['predicted_answer'])
    
    print(f"\nAnswer distributions:")
    all_answers = set(future_answers.keys()) | set(base_answers.keys())
    for answer in sorted(all_answers):
        future_count = future_answers.get(answer, 0)
        base_count = base_answers.get(answer, 0)
        future_pct = future_count / len(future_data) * 100 if future_data else 0
        base_pct = base_count / len(base_data) * 100 if base_data else 0
        print(f"  {answer}: Future Events {future_count} ({future_pct:.1f}%), Baseline {base_count} ({base_pct:.1f}%)")
    
    # Rationale length comparison
    future_lengths = [d['rationale_length'] for d in future_data if d['rationale_length'] > 0]
    base_lengths = [d['rationale_length'] for d in base_data if d['rationale_length'] > 0]
    
    print(f"\nRationale length:")
    if future_lengths:
        print(f"  Future Events: mean={np.mean(future_lengths):.0f} chars")
    if base_lengths:
        print(f"  Baseline: mean={np.mean(base_lengths):.0f} chars")
    if future_lengths and base_lengths:
        print(f"  Difference: {np.mean(future_lengths) - np.mean(base_lengths):+.0f} chars")
    
    # Concrete event prediction analysis
    future_with_events = sum(1 for d in future_data if d['has_concrete_event'])
    print(f"\nConcrete event predictions:")
    print(f"  Future Events approach: {future_with_events}/{len(future_data)} ({future_with_events/len(future_data)*100:.1f}%) include concrete events")
    
    print()

def analyze_prompt_effectiveness(future_data, base_data):
    """Analyze the effectiveness of the 'predicted future events' prompt"""
    print("=== PROMPT EFFECTIVENESS ANALYSIS ===")
    
    # Look at the structure of responses
    future_with_concrete = [d for d in future_data if d['has_concrete_event']]
    
    print(f"Concrete event prediction compliance:")
    print(f"  Questions with concrete event predictions: {len(future_with_concrete)}/{len(future_data)} ({len(future_with_concrete)/len(future_data)*100:.1f}%)")
    
    # Confidence distribution comparison
    future_conf_dist = Counter()
    base_conf_dist = Counter()
    
    for d in future_data:
        if d['confidence']:
            conf_bin = round(float(d['confidence']), 1)
            future_conf_dist[conf_bin] += 1
    
    for d in base_data:
        if d['confidence']:
            conf_bin = round(float(d['confidence']), 1)
            base_conf_dist[conf_bin] += 1
    
    print(f"\nConfidence distribution (top ranges):")
    all_conf_bins = set(future_conf_dist.keys()) | set(base_conf_dist.keys())
    for conf_bin in sorted(all_conf_bins, reverse=True)[:5]:
        future_count = future_conf_dist.get(conf_bin, 0)
        base_count = base_conf_dist.get(conf_bin, 0)
        print(f"  {conf_bin}: Future Events {future_count}, Baseline {base_count}")
    
    print()

def main():
    """Main comparison function"""
    # Load and process data
    future_data, base_data = load_and_process_data()
    
    if not future_data:
        print("No valid future events data found. Check file format and content.")
        return
    
    if not base_data:
        print("No valid baseline data found. Check file format and content.")
        return
    
    # Perform analyses
    analyze_overall_performance(future_data, base_data)
    common_ids, accuracy_data = analyze_predictions(future_data, base_data)
    analyze_prompt_effectiveness(future_data, base_data)
    
    print("=== SUMMARY ===")
    print(f"Future Events approach: Uses 'concrete event prediction' prompt format")
    print(f"Baseline approach: Uses general forecasting reasoning")
    print(f"Future Events dataset: {len(future_data)} valid responses")
    print(f"Baseline dataset: {len(base_data)} valid responses")
    if common_ids:
        print(f"Direct comparison possible on {len(common_ids)} common questions")
    
    print("\nKey findings:")
    if len(future_data) > 0 and len(base_data) > 0:
        future_accuracy, _ = calculate_accuracy(future_data)
        base_accuracy, _ = calculate_accuracy(base_data)
        
        if future_accuracy and base_accuracy:
            if future_accuracy > base_accuracy:
                print(f"✓ Future Events approach shows better accuracy (+{(future_accuracy - base_accuracy)*100:.1f}%)")
            elif base_accuracy > future_accuracy:
                print(f"✗ Baseline approach shows better accuracy (+{(base_accuracy - future_accuracy)*100:.1f}%)")
            else:
                print("• Both approaches show similar accuracy")
        
        # Confidence analysis
        future_confidences = [float(d['confidence']) for d in future_data if d['confidence']]
        base_confidences = [float(d['confidence']) for d in base_data if d['confidence']]
        
        if future_confidences and base_confidences:
            if np.mean(future_confidences) > np.mean(base_confidences):
                print(f"• Future Events approach shows higher confidence (+{np.mean(future_confidences) - np.mean(base_confidences):.3f})")
            else:
                print(f"• Baseline approach shows higher confidence (+{np.mean(base_confidences) - np.mean(future_confidences):.3f})")
    
    print("\nComparison analysis complete!")

if __name__ == "__main__":
    main()
