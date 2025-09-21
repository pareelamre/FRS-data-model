#!/usr/bin/env python3
"""
Compare Attribute Analysis vs Baseline DeepSeek-R1 responses
"""

import json
import pandas as pd
import numpy as np
from collections import Counter
import re

def load_data():
    """Load both response datasets"""
    print("=== ATTRIBUTE ANALYSIS vs BASELINE COMPARISON ===\n")
    
    # Load attribute analysis responses
    with open(r'Models\DeepSeek-R1\attribute_analysis_responses.json', 'r', encoding='utf-8') as f:
        attribute_data = json.load(f)
    
    # Load baseline responses
    with open(r'Models\DeepSeek-R1\scads_deepseek_r1_responses.json', 'r', encoding='utf-8') as f:
        baseline_data = json.load(f)
    
    print(f"Loaded {len(attribute_data)} attribute analysis responses")
    print(f"Loaded {len(baseline_data)} baseline responses\n")
    
    return attribute_data, baseline_data

def process_attribute_data(data):
    """Process attribute analysis data"""
    processed = []
    for item in data:
        if 'response' in item and item['response'].get('parsed_answer'):
            processed.append({
                'question_id': item['original_question_data'].get('id'),
                'question': item['original_question_data'].get('question'),
                'predicted_answer': item['response'].get('parsed_answer'),
                'confidence': item['response'].get('parsed_confidence'),
                'ground_truth': item['original_question_data'].get('answer'),
                'most_important_attribute': item['response'].get('most_important_attribute'),
                'rationale': item['response'].get('rationale', ''),
                'rationale_length': len(item['response'].get('rationale', '')),
                'prompt_type': 'attribute_analysis'
            })
    return processed

def process_baseline_data(data):
    """Process baseline data"""
    processed = []
    for item in data:
        if 'response' in item and item['response'].get('predicted_answer'):
            processed.append({
                'question_id': item['original_question_data'].get('id'),
                'question': item['original_question_data'].get('question'),
                'predicted_answer': item['response'].get('predicted_answer'),
                'confidence': item['response'].get('confidence'),
                'ground_truth': item['original_question_data'].get('answer'),
                'most_important_attribute': None,
                'rationale': item['response'].get('reasoning', ''),
                'rationale_length': len(item['response'].get('reasoning', '')),
                'prompt_type': 'baseline'
            })
    return processed

def calculate_accuracy(data):
    """Calculate accuracy for a dataset"""
    valid_data = [d for d in data if d['ground_truth'] and d['predicted_answer']]
    if not valid_data:
        return 0, 0
    
    correct = sum(1 for d in valid_data if d['predicted_answer'] == d['ground_truth'])
    return correct / len(valid_data), len(valid_data)

def analyze_attribute_distribution(attr_data):
    """Analyze the distribution of identified attributes"""
    print("=== ATTRIBUTE ANALYSIS ===")
    
    attributes = [d['most_important_attribute'] for d in attr_data if d['most_important_attribute']]
    
    # Extract attribute types (time, quantity, actor)
    attribute_types = []
    for attr in attributes:
        if attr:
            attr_lower = attr.lower()
            if 'time' in attr_lower:
                attribute_types.append('time')
            elif 'quantity' in attr_lower:
                attribute_types.append('quantity')
            elif 'actor' in attr_lower:
                attribute_types.append('actor')
            else:
                attribute_types.append('other')
    
    type_counts = Counter(attribute_types)
    print(f"Attribute type distribution:")
    for attr_type, count in type_counts.most_common():
        print(f"  {attr_type}: {count} ({count/len(attribute_types)*100:.1f}%)")
    
    print(f"\nSample attribute identifications:")
    for i, attr in enumerate(attributes[:5]):
        print(f"  {i+1}. {attr[:80]}...")
    
    print()

def compare_accuracy_by_attribute(attr_data):
    """Compare accuracy by identified attribute type"""
    print("=== ACCURACY BY ATTRIBUTE TYPE ===")
    
    # Group by attribute type
    by_type = {}
    for d in attr_data:
        if d['most_important_attribute'] and d['ground_truth'] and d['predicted_answer']:
            attr_lower = d['most_important_attribute'].lower()
            if 'time' in attr_lower:
                attr_type = 'time'
            elif 'quantity' in attr_lower:
                attr_type = 'quantity'
            elif 'actor' in attr_lower:
                attr_type = 'actor'
            else:
                attr_type = 'other'
            
            if attr_type not in by_type:
                by_type[attr_type] = []
            by_type[attr_type].append(d)
    
    for attr_type, questions in by_type.items():
        correct = sum(1 for q in questions if q['predicted_answer'] == q['ground_truth'])
        accuracy = correct / len(questions)
        avg_conf = np.mean([q['confidence'] for q in questions if q['confidence'] is not None])
        print(f"  {attr_type}: {correct}/{len(questions)} ({accuracy*100:.1f}%) accuracy, {avg_conf:.3f} avg confidence")
    
    print()

def compare_predictions(attr_data, base_data):
    """Compare predictions between attribute and baseline approaches"""
    print("=== PREDICTION COMPARISON ===")
    
    # Create lookup dictionaries
    attr_dict = {d['question_id']: d for d in attr_data if d['question_id']}
    base_dict = {d['question_id']: d for d in base_data if d['question_id']}
    
    # Find common questions
    common_ids = set(attr_dict.keys()) & set(base_dict.keys())
    print(f"Common questions: {len(common_ids)}")
    
    if not common_ids:
        print("No common questions found for direct comparison.\n")
        return
    
    # Compare predictions
    different_predictions = 0
    prediction_changes = []
    accuracy_comparisons = []
    
    for qid in common_ids:
        attr_pred = attr_dict[qid]['predicted_answer']
        base_pred = base_dict[qid]['predicted_answer']
        
        if attr_pred != base_pred:
            different_predictions += 1
            prediction_changes.append((base_pred, attr_pred))
        
        # Compare accuracy if ground truth available
        ground_truth = attr_dict[qid]['ground_truth']
        if ground_truth:
            accuracy_comparisons.append({
                'question_id': qid,
                'ground_truth': ground_truth,
                'attr_pred': attr_pred,
                'base_pred': base_pred,
                'attr_correct': attr_pred == ground_truth,
                'base_correct': base_pred == ground_truth,
                'attr_conf': attr_dict[qid]['confidence'],
                'base_conf': base_dict[qid]['confidence'],
                'attribute': attr_dict[qid]['most_important_attribute']
            })
    
    print(f"Questions with different predictions: {different_predictions}/{len(common_ids)} ({different_predictions/len(common_ids)*100:.1f}%)")
    
    # Show prediction change patterns
    if prediction_changes:
        change_counts = Counter(prediction_changes)
        print(f"\nPrediction change patterns:")
        for (base_pred, attr_pred), count in change_counts.most_common():
            print(f"  {base_pred} → {attr_pred}: {count} questions")
    
    # Accuracy comparison on common questions
    if accuracy_comparisons:
        attr_correct = sum(d['attr_correct'] for d in accuracy_comparisons)
        base_correct = sum(d['base_correct'] for d in accuracy_comparisons)
        total = len(accuracy_comparisons)
        
        print(f"\nAccuracy on {total} common questions with ground truth:")
        print(f"  Attribute analysis: {attr_correct}/{total} ({attr_correct/total*100:.1f}%)")
        print(f"  Baseline: {base_correct}/{total} ({base_correct/total*100:.1f}%)")
        print(f"  Net improvement: {attr_correct - base_correct} questions ({(attr_correct - base_correct)/total*100:+.1f} pp)")
        
        # Show questions where attribute analysis was right but baseline was wrong
        attr_wins = [d for d in accuracy_comparisons if d['attr_correct'] and not d['base_correct']]
        base_wins = [d for d in accuracy_comparisons if d['base_correct'] and not d['attr_correct']]
        
        print(f"\nQuestions where attribute analysis succeeded but baseline failed: {len(attr_wins)}")
        for i, win in enumerate(attr_wins[:3]):
            print(f"  {i+1}. Q{win['question_id']}: {win['attribute'][:50]}...")
        
        print(f"\nQuestions where baseline succeeded but attribute analysis failed: {len(base_wins)}")
        for i, win in enumerate(base_wins[:3]):
            print(f"  {i+1}. Q{win['question_id']}: {win['attribute'][:50]}...")
    
    print()

def analyze_confidence_patterns(attr_data, base_data):
    """Analyze confidence patterns"""
    print("=== CONFIDENCE ANALYSIS ===")
    
    attr_confs = [float(d['confidence']) for d in attr_data if d['confidence'] is not None and d['confidence'] != '']
    base_confs = [float(d['confidence']) for d in base_data if d['confidence'] is not None and d['confidence'] != '' and isinstance(d['confidence'], (int, float, str)) and str(d['confidence']).replace('.', '').isdigit()]
    
    print(f"Confidence statistics:")
    print(f"  Attribute analysis: mean={np.mean(attr_confs):.3f}, std={np.std(attr_confs):.3f}, n={len(attr_confs)}")
    print(f"  Baseline: mean={np.mean(base_confs):.3f}, std={np.std(base_confs):.3f}, n={len(base_confs)}")
    print(f"  Difference: {np.mean(attr_confs) - np.mean(base_confs):+.3f}")
    
    # Confidence calibration
    attr_correct_confs = [float(d['confidence']) for d in attr_data if d['confidence'] is not None and d['confidence'] != '' and d['ground_truth'] and d['predicted_answer'] == d['ground_truth']]
    attr_wrong_confs = [float(d['confidence']) for d in attr_data if d['confidence'] is not None and d['confidence'] != '' and d['ground_truth'] and d['predicted_answer'] != d['ground_truth']]
    
    base_correct_confs = [float(d['confidence']) for d in base_data if d['confidence'] is not None and d['confidence'] != '' and isinstance(d['confidence'], (int, float, str)) and str(d['confidence']).replace('.', '').isdigit() and d['ground_truth'] and d['predicted_answer'] == d['ground_truth']]
    base_wrong_confs = [float(d['confidence']) for d in base_data if d['confidence'] is not None and d['confidence'] != '' and isinstance(d['confidence'], (int, float, str)) and str(d['confidence']).replace('.', '').isdigit() and d['ground_truth'] and d['predicted_answer'] != d['ground_truth']]
    
    print(f"\nConfidence calibration:")
    if attr_correct_confs and attr_wrong_confs:
        print(f"  Attribute analysis - Correct: {np.mean(attr_correct_confs):.3f}, Wrong: {np.mean(attr_wrong_confs):.3f}")
    if base_correct_confs and base_wrong_confs:
        print(f"  Baseline - Correct: {np.mean(base_correct_confs):.3f}, Wrong: {np.mean(base_wrong_confs):.3f}")
    
    print()

def analyze_rationale_differences(attr_data, base_data):
    """Analyze differences in rationale length and content"""
    print("=== RATIONALE ANALYSIS ===")
    
    attr_lengths = [d['rationale_length'] for d in attr_data]
    base_lengths = [d['rationale_length'] for d in base_data]
    
    print(f"Rationale length statistics:")
    print(f"  Attribute analysis: mean={np.mean(attr_lengths):.0f} chars, median={np.median(attr_lengths):.0f}")
    print(f"  Baseline: mean={np.mean(base_lengths):.0f} chars, median={np.median(base_lengths):.0f}")
    print(f"  Difference: {np.mean(attr_lengths) - np.mean(base_lengths):+.0f} chars")
    
    print()

def main():
    """Main comparison function"""
    # Load data
    attr_data_raw, base_data_raw = load_data()
    
    # Process data
    attr_data = process_attribute_data(attr_data_raw)
    base_data = process_baseline_data(base_data_raw)
    
    print(f"Processed {len(attr_data)} attribute analysis entries")
    print(f"Processed {len(base_data)} baseline entries\n")
    
    # Overall accuracy comparison
    attr_accuracy, attr_n = calculate_accuracy(attr_data)
    base_accuracy, base_n = calculate_accuracy(base_data)
    
    print("=== OVERALL ACCURACY ===")
    print(f"Attribute analysis: {attr_accuracy*100:.1f}% ({attr_n} questions)")
    print(f"Baseline: {base_accuracy*100:.1f}% ({base_n} questions)")
    print(f"Improvement: {(attr_accuracy - base_accuracy)*100:+.1f} percentage points\n")
    
    # Specific analyses
    analyze_attribute_distribution(attr_data)
    compare_accuracy_by_attribute(attr_data)
    compare_predictions(attr_data, base_data)
    analyze_confidence_patterns(attr_data, base_data)
    analyze_rationale_differences(attr_data, base_data)
    
    # Answer distribution comparison
    print("=== ANSWER DISTRIBUTION ===")
    attr_answers = Counter(d['predicted_answer'] for d in attr_data)
    base_answers = Counter(d['predicted_answer'] for d in base_data)
    
    all_answers = set(attr_answers.keys()) | set(base_answers.keys())
    for answer in sorted(all_answers):
        attr_count = attr_answers.get(answer, 0)
        base_count = base_answers.get(answer, 0)
        attr_pct = attr_count / len(attr_data) * 100 if attr_data else 0
        base_pct = base_count / len(base_data) * 100 if base_data else 0
        print(f"  {answer}: Attribute {attr_count} ({attr_pct:.1f}%), Baseline {base_count} ({base_pct:.1f}%)")
    
    print(f"\n=== SUMMARY ===")
    print(f"Attribute analysis approach focuses on identifying key determining factors")
    print(f"Baseline approach uses general forecasting reasoning")
    print(f"Both use DeepSeek-R1 model via SCADS API")
    print(f"Comparison complete!")

if __name__ == "__main__":
    main()