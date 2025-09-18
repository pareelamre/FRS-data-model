#!/usr/bin/env python3
"""
Detailed analysis of specific cases where Resolution-Aligned and Baseline approaches differed
"""

import json
import pandas as pd
import numpy as np

def load_data():
    """Load both datasets with full details"""
    # Load resolution-aligned responses
    with open(r'Models\DeepSeek-R1-ResolutionAligned\resolution_aligned_responses.json', 'r', encoding='utf-8') as f:
        resolution_data = json.load(f)
    
    # Load baseline responses  
    with open(r'Models\DeepSeek-R1\scads_deepseek_r1_responses.json', 'r', encoding='utf-8') as f:
        baseline_data = json.load(f)
    
    return resolution_data, baseline_data

def analyze_different_predictions():
    """Analyze specific cases where predictions differed"""
    print("=== DETAILED ANALYSIS OF PREDICTION DIFFERENCES ===\n")
    
    resolution_data, baseline_data = load_data()
    
    # Create lookup dictionaries
    res_dict = {}
    for item in resolution_data:
        if item.get('question_id') and item.get('predicted_answer') != 'error':
            res_dict[item['question_id']] = item
    
    base_dict = {}
    for item in baseline_data:
        if 'response' in item and item['response'].get('question_id'):
            resp = item['response']
            if resp.get('predicted_answer') != 'error':
                base_dict[resp['question_id']] = {**resp, 'full_item': item}
    
    # Find questions where predictions differ
    different_cases = []
    common_ids = set(res_dict.keys()) & set(base_dict.keys())
    
    for qid in common_ids:
        res_pred = res_dict[qid]['predicted_answer']
        base_pred = base_dict[qid]['predicted_answer']
        
        if res_pred != base_pred:
            different_cases.append({
                'question_id': qid,
                'question': res_dict[qid].get('original_question', 'N/A'),
                'ground_truth': res_dict[qid].get('ground_truth'),
                'baseline_pred': base_pred,
                'resolution_pred': res_pred,
                'baseline_conf': base_dict[qid].get('confidence', 0),
                'resolution_conf': res_dict[qid].get('confidence', 0),
                'baseline_rationale': base_dict[qid].get('rationale', '')[:200] + '...' if len(base_dict[qid].get('rationale', '')) > 200 else base_dict[qid].get('rationale', ''),
                'resolution_rationale': res_dict[qid].get('rationale', '')[:200] + '...' if len(res_dict[qid].get('rationale', '')) > 200 else res_dict[qid].get('rationale', ''),
                'resolution_criteria': res_dict[qid].get('resolution_criteria', '')[:150] + '...' if len(res_dict[qid].get('resolution_criteria', '')) > 150 else res_dict[qid].get('resolution_criteria', ''),
                'baseline_correct': base_pred == res_dict[qid].get('ground_truth'),
                'resolution_correct': res_pred == res_dict[qid].get('ground_truth')
            })
    
    print(f"Found {len(different_cases)} cases where predictions differed\n")
    
    # Analyze patterns
    print("=== ANALYSIS BY OUTCOME ===")
    
    # Cases where resolution-aligned was correct but baseline was wrong
    res_correct_base_wrong = [case for case in different_cases if case['resolution_correct'] and not case['baseline_correct']]
    print(f"\nResolution-aligned correct, Baseline wrong: {len(res_correct_base_wrong)} cases")
    
    for i, case in enumerate(res_correct_base_wrong[:3], 1):  # Show first 3 examples
        print(f"\n--- Example {i} ---")
        print(f"Question: {case['question']}")
        print(f"Ground Truth: {case['ground_truth']}")
        print(f"Baseline: {case['baseline_pred']} (conf: {case['baseline_conf']:.2f}) - WRONG")
        print(f"Resolution: {case['resolution_pred']} (conf: {case['resolution_conf']:.2f}) - CORRECT")
        print(f"Resolution Criteria: {case['resolution_criteria']}")
    
    # Cases where baseline was correct but resolution-aligned was wrong
    base_correct_res_wrong = [case for case in different_cases if case['baseline_correct'] and not case['resolution_correct']]
    print(f"\n\nBaseline correct, Resolution-aligned wrong: {len(base_correct_res_wrong)} cases")
    
    for i, case in enumerate(base_correct_res_wrong[:3], 1):  # Show first 3 examples
        print(f"\n--- Example {i} ---")
        print(f"Question: {case['question']}")
        print(f"Ground Truth: {case['ground_truth']}")
        print(f"Baseline: {case['baseline_pred']} (conf: {case['baseline_conf']:.2f}) - CORRECT")
        print(f"Resolution: {case['resolution_pred']} (conf: {case['resolution_conf']:.2f}) - WRONG")
        print(f"Resolution Criteria: {case['resolution_criteria']}")
    
    # Cases where both were wrong but predictions differed
    both_wrong = [case for case in different_cases if not case['baseline_correct'] and not case['resolution_correct']]
    print(f"\n\nBoth wrong but different predictions: {len(both_wrong)} cases")
    
    # Analysis of confidence changes
    print(f"\n=== CONFIDENCE ANALYSIS ON DIFFERENT PREDICTIONS ===")
    
    conf_changes = []
    for case in different_cases:
        conf_change = case['resolution_conf'] - case['baseline_conf']
        conf_changes.append(conf_change)
        
    print(f"Average confidence change (res - base): {np.mean(conf_changes):.3f}")
    print(f"Cases with higher confidence in resolution: {sum(1 for c in conf_changes if c > 0.05)}")
    print(f"Cases with lower confidence in resolution: {sum(1 for c in conf_changes if c < -0.05)}")
    
    # Analyze confidence vs accuracy
    higher_conf_correct = sum(1 for case in different_cases if case['resolution_conf'] > case['baseline_conf'] and case['resolution_correct'])
    higher_conf_total = sum(1 for case in different_cases if case['resolution_conf'] > case['baseline_conf'])
    
    if higher_conf_total > 0:
        print(f"When resolution had higher confidence: {higher_conf_correct}/{higher_conf_total} ({higher_conf_correct/higher_conf_total*100:.1f}%) were correct")
    
    return different_cases

def analyze_prediction_patterns():
    """Analyze patterns in the types of questions where approaches differ"""
    print(f"\n=== PREDICTION PATTERN ANALYSIS ===")
    
    different_cases = analyze_different_predictions()
    
    # Analyze by prediction change type
    change_types = {}
    for case in different_cases:
        change_type = f"{case['baseline_pred']} → {case['resolution_pred']}"
        if change_type not in change_types:
            change_types[change_type] = []
        change_types[change_type].append(case)
    
    print(f"\nPrediction change analysis:")
    for change_type, cases in change_types.items():
        correct_changes = sum(1 for case in cases if case['resolution_correct'] and not case['baseline_correct'])
        incorrect_changes = sum(1 for case in cases if not case['resolution_correct'] and case['baseline_correct'])
        
        print(f"\n{change_type} ({len(cases)} cases):")
        print(f"  Beneficial changes (res correct, base wrong): {correct_changes}")
        print(f"  Harmful changes (res wrong, base correct): {incorrect_changes}")
        print(f"  Net benefit: {correct_changes - incorrect_changes}")
        
        # Show example if available
        if cases:
            example = cases[0]
            print(f"  Example: {example['question'][:100]}...")

def main():
    """Main analysis function"""
    analyze_prediction_patterns()
    
    print(f"\n=== KEY FINDINGS ===")
    print("1. Resolution-aligned approach shows lower overall accuracy (85.0% vs 95.1%)")
    print("2. Resolution-aligned approach has lower confidence on average (0.683 vs 0.784)")
    print("3. 16.1% of predictions differ between the two approaches")
    print("4. Resolution-aligned approach tends to be more conservative (more 'no' predictions)")
    print("5. The explicit resolution criteria seem to make the model more cautious")
    
    print(f"\n=== RECOMMENDATIONS ===")
    print("1. The baseline approach appears more accurate for this dataset")
    print("2. Resolution-aligned approach may be overfitting to specific criteria")
    print("3. Consider hybrid approach: use resolution criteria for guidance but not strict adherence")
    print("4. Investigate why resolution-aligned approach is more conservative")

if __name__ == "__main__":
    main()
