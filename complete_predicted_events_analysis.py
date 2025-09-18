#!/usr/bin/env python3
"""
Complete analysis of Predicted Future Events vs Baseline DeepSeek-R1 responses
Following the detailed format from the resolution-aligned analysis
"""

import json
import numpy as np
from collections import Counter
import statistics

def load_data():
    """Load both response files"""
    print("=== COMPLETE PREDICTED FUTURE EVENTS ANALYSIS ===\n")
    
    # Load predicted future events responses
    with open(r'Models\DeepSeek-R1\predicted_future_events_responses.json', 'r', encoding='utf-8') as f:
        future_events_data = json.load(f)
    
    # Load baseline responses  
    with open(r'Models\DeepSeek-R1\scads_deepseek_r1_responses.json', 'r', encoding='utf-8') as f:
        baseline_data = json.load(f)
    
    print(f"Loaded {len(future_events_data)} predicted future events responses")
    print(f"Loaded {len(baseline_data)} baseline responses")
    
    return future_events_data, baseline_data

def process_entries(data, approach_name):
    """Process entries and extract relevant information"""
    processed = []
    
    for entry in data:
        if 'original_question_data' not in entry:
            continue
            
        original = entry['original_question_data']
        
        # Extract prediction info based on approach
        if approach_name == "future_events":
            response = entry.get('response', {})
            predicted_answer = response.get('parsed_answer', 'unknown').lower()
            confidence = response.get('parsed_confidence')
            rationale = response.get('rationale', '')
            concrete_event = response.get('concrete_event', '')
        else:  # baseline
            response = entry.get('response', {})
            if isinstance(response, dict) and ('rationale' in response or 'reasoning' in response or 'predicted_answer' in response):
                predicted_answer = response.get('predicted_answer', 'unknown').lower()
                confidence = response.get('confidence')
                rationale = response.get('rationale', response.get('reasoning', ''))
                concrete_event = ''
            else:
                # Try to parse from raw response
                try:
                    import re
                    raw_response = str(response)
                    
                    # Extract answer
                    answer_match = re.search(r'(?:answer|prediction):\s*(\w+)', raw_response, re.IGNORECASE)
                    predicted_answer = answer_match.group(1).lower() if answer_match else 'unknown'
                    
                    # Extract confidence
                    conf_match = re.search(r'confidence:\s*(\d+\.?\d*)', raw_response, re.IGNORECASE)
                    confidence = float(conf_match.group(1)) if conf_match else None
                    if confidence and confidence > 1:
                        confidence = confidence / 100
                    
                    rationale = raw_response
                    concrete_event = ''
                except:
                    predicted_answer = 'unknown'
                    confidence = None
                    rationale = str(response)
                    concrete_event = ''
        
        # Normalize answers
        if predicted_answer in ['yes', 'y', 'true', '1']:
            predicted_answer = 'yes'
        elif predicted_answer in ['no', 'n', 'false', '0']:
            predicted_answer = 'no'
        elif predicted_answer in ['uncertain', 'unsure', 'maybe']:
            predicted_answer = 'uncertain'
        else:
            predicted_answer = 'unknown'
        
        processed.append({
            'id': original.get('id'),
            'question': original.get('question', ''),
            'actual_answer': original.get('answer', '').lower(),
            'predicted_answer': predicted_answer,
            'confidence': confidence,
            'rationale': rationale,
            'rationale_length': len(rationale) if rationale else 0,
            'concrete_event': concrete_event,
            'concrete_event_length': len(concrete_event) if concrete_event else 0,
            'categories': original.get('categories', [])
        })
    
    return processed

def calculate_accuracy_stats(processed_data):
    """Calculate accuracy statistics"""
    total = len(processed_data)
    
    # Filter out entries with unknown predictions or actual answers
    valid_entries = [
        entry for entry in processed_data 
        if entry['predicted_answer'] != 'unknown' and entry['actual_answer'] in ['yes', 'no']
    ]
    
    if not valid_entries:
        return {
            'total_questions': total,
            'valid_questions': 0,
            'accuracy': 0.0,
            'correct_count': 0
        }
    
    correct = sum(1 for entry in valid_entries if entry['predicted_answer'] == entry['actual_answer'])
    accuracy = correct / len(valid_entries)
    
    return {
        'total_questions': total,
        'valid_questions': len(valid_entries),
        'accuracy': accuracy,
        'correct_count': correct
    }

def analyze_confidence_stats(processed_data):
    """Analyze confidence statistics"""
    confidences = []
    for entry in processed_data:
        conf = entry['confidence']
        if conf is not None:
            try:
                # Convert to float if it's a string
                if isinstance(conf, str):
                    conf = float(conf)
                if isinstance(conf, (int, float)) and 0 <= conf <= 1:
                    confidences.append(float(conf))
            except (ValueError, TypeError):
                continue
    
    if not confidences:
        return {
            'mean': 0,
            'std': 0,
            'count': 0
        }
    
    return {
        'mean': np.mean(confidences),
        'std': np.std(confidences),
        'count': len(confidences)
    }

def analyze_answer_distribution(processed_data):
    """Analyze answer distribution"""
    answers = [entry['predicted_answer'] for entry in processed_data if entry['predicted_answer'] != 'unknown']
    answer_counts = Counter(answers)
    total = len(answers)
    
    distribution = {}
    for answer in ['yes', 'no', 'uncertain']:
        count = answer_counts.get(answer, 0)
        percentage = (count / total * 100) if total > 0 else 0
        distribution[answer] = {'count': count, 'percentage': percentage}
    
    return distribution, total

def analyze_rationale_stats(processed_data):
    """Analyze rationale length statistics"""
    lengths = [entry['rationale_length'] for entry in processed_data if entry['rationale_length'] > 0]
    
    if not lengths:
        return {'mean': 0, 'std': 0}
    
    return {
        'mean': np.mean(lengths),
        'std': np.std(lengths)
    }

def find_common_questions(future_events_data, baseline_data):
    """Find questions present in both datasets"""
    future_ids = {entry['id'] for entry in future_events_data if 'id' in entry}
    baseline_ids = {entry['id'] for entry in baseline_data if 'id' in entry}
    
    common_ids = future_ids.intersection(baseline_ids)
    
    # Create lookup dictionaries
    future_lookup = {entry['id']: entry for entry in future_events_data if entry['id'] in common_ids}
    baseline_lookup = {entry['id']: entry for entry in baseline_data if entry['id'] in common_ids}
    
    return common_ids, future_lookup, baseline_lookup

def analyze_prediction_changes(common_ids, future_lookup, baseline_lookup):
    """Analyze prediction changes between approaches"""
    changes = []
    
    for qid in common_ids:
        future_pred = future_lookup[qid]['predicted_answer']
        baseline_pred = baseline_lookup[qid]['predicted_answer']
        actual = future_lookup[qid]['actual_answer']
        
        if future_pred != baseline_pred:
            changes.append({
                'id': qid,
                'question': future_lookup[qid]['question'][:100] + '...',
                'baseline_pred': baseline_pred,
                'future_pred': future_pred,
                'actual': actual,
                'baseline_correct': baseline_pred == actual,
                'future_correct': future_pred == actual
            })
    
    # Count change patterns
    change_patterns = Counter(f"{change['baseline_pred']} → {change['future_pred']}" for change in changes)
    
    return changes, change_patterns

def analyze_calibration(processed_data):
    """Analyze confidence calibration"""
    correct_confidences = []
    incorrect_confidences = []
    
    for entry in processed_data:
        conf = entry['confidence']
        if conf is not None and entry['predicted_answer'] != 'unknown' and entry['actual_answer'] in ['yes', 'no']:
            try:
                # Convert to float if it's a string
                if isinstance(conf, str):
                    conf = float(conf)
                if isinstance(conf, (int, float)) and 0 <= conf <= 1:
                    is_correct = entry['predicted_answer'] == entry['actual_answer']
                    if is_correct:
                        correct_confidences.append(float(conf))
                    else:
                        incorrect_confidences.append(float(conf))
            except (ValueError, TypeError):
                continue
    
    return {
        'correct_mean': np.mean(correct_confidences) if correct_confidences else 0,
        'incorrect_mean': np.mean(incorrect_confidences) if incorrect_confidences else 0,
        'correct_count': len(correct_confidences),
        'incorrect_count': len(incorrect_confidences)
    }

def main():
    # Load data
    future_events_raw, baseline_raw = load_data()
    
    # Process entries
    print("\nProcessing entries...")
    future_events_processed = process_entries(future_events_raw, "future_events")
    baseline_processed = process_entries(baseline_raw, "baseline")
    
    print(f"Processed {len(future_events_processed)} future events entries")
    print(f"Processed {len(baseline_processed)} baseline entries")
    
    # Calculate overall performance
    print("\n" + "="*60)
    print("OVERALL PERFORMANCE")
    print("="*60)
    
    future_accuracy = calculate_accuracy_stats(future_events_processed)
    baseline_accuracy = calculate_accuracy_stats(baseline_processed)
    
    print(f"• Baseline accuracy: {baseline_accuracy['accuracy']:.1%} ({baseline_accuracy['correct_count']}/{baseline_accuracy['valid_questions']} questions with ground truth)")
    print(f"• Predicted Future Events accuracy: {future_accuracy['accuracy']:.1%} ({future_accuracy['correct_count']}/{future_accuracy['valid_questions']} questions with ground truth)")
    print(f"• Net difference: {future_accuracy['accuracy'] - baseline_accuracy['accuracy']:+.1%} percentage points")
    
    # Confidence levels
    future_conf = analyze_confidence_stats(future_events_processed)
    baseline_conf = analyze_confidence_stats(baseline_processed)
    
    print(f"• Confidence levels:")
    print(f"  o Baseline mean confidence = {baseline_conf['mean']:.3f} (std {baseline_conf['std']:.3f})")
    print(f"  o Predicted Future Events mean confidence = {future_conf['mean']:.3f} (std {future_conf['std']:.3f})")
    
    if future_conf['std'] > baseline_conf['std']:
        print(f"  o Predicted Future Events responses were both {'less' if future_conf['mean'] < baseline_conf['mean'] else 'more'} confident and more variable.")
    else:
        print(f"  o Predicted Future Events responses were {'less' if future_conf['mean'] < baseline_conf['mean'] else 'more'} confident and less variable.")
    
    # Answer distribution
    future_dist, future_total = analyze_answer_distribution(future_events_processed)
    baseline_dist, baseline_total = analyze_answer_distribution(baseline_processed)
    
    print(f"• Answer distribution:")
    print(f"  o Baseline: {baseline_dist['no']['percentage']:.1f}% \"no\", {baseline_dist['yes']['percentage']:.1f}% \"yes\", {baseline_dist['uncertain']['percentage']:.1f}% \"uncertain\"")
    print(f"  o Predicted Future Events: {future_dist['no']['percentage']:.1f}% \"no\", {future_dist['yes']['percentage']:.1f}% \"yes\", {future_dist['uncertain']['percentage']:.1f}% \"uncertain\"")
    
    if future_dist['uncertain']['count'] > 0 and baseline_dist['uncertain']['count'] == 0:
        print(f"  o Predicted Future Events prompt occasionally produced an \"uncertain\" category that was absent in baseline runs.")
    
    # Rationale length
    future_rationale = analyze_rationale_stats(future_events_processed)
    baseline_rationale = analyze_rationale_stats(baseline_processed)
    
    print(f"• Rationale length:")
    print(f"  o Baseline = {baseline_rationale['mean']:.0f} characters (mean)")
    print(f"  o Predicted Future Events = {future_rationale['mean']:.0f} characters (mean)")
    print(f"  o Predicted Future Events rationales were {'shorter' if future_rationale['mean'] < baseline_rationale['mean'] else 'longer'} on average ({future_rationale['mean'] - baseline_rationale['mean']:+.0f} chars).")
    
    # Concrete event analysis
    concrete_events = [entry for entry in future_events_processed if entry['concrete_event_length'] > 0]
    print(f"• Concrete event predictions:")
    print(f"  o Predicted Future Events approach: {len(concrete_events)}/{len(future_events_processed)} ({len(concrete_events)/len(future_events_processed)*100:.1f}%) include concrete events")
    
    # Paired prediction analysis
    print("\n" + "="*60)
    print("PAIRED PREDICTION ANALYSIS")
    print("="*60)
    
    common_ids, future_lookup, baseline_lookup = find_common_questions(future_events_processed, baseline_processed)
    print(f"Common questions: {len(common_ids)}")
    
    if len(common_ids) > 0:
        changes, change_patterns = analyze_prediction_changes(common_ids, future_lookup, baseline_lookup)
        
        print(f"• Prediction shifts: {len(changes)}/{len(common_ids)} ({len(changes)/len(common_ids)*100:.1f}%) answers changed between baseline and predicted future events.")
        
        for pattern, count in change_patterns.most_common():
            print(f"  o {count}: {pattern}")
        
        # Accuracy comparison on common questions
        common_future = [future_lookup[qid] for qid in common_ids]
        common_baseline = [baseline_lookup[qid] for qid in common_ids]
        
        future_common_accuracy = calculate_accuracy_stats(common_future)
        baseline_common_accuracy = calculate_accuracy_stats(common_baseline)
        
        print(f"• Accuracy comparison:")
        print(f"  o Baseline = {baseline_common_accuracy['correct_count']}/{baseline_common_accuracy['valid_questions']} correct ({baseline_common_accuracy['accuracy']:.1%})")
        print(f"  o Predicted Future Events = {future_common_accuracy['correct_count']}/{future_common_accuracy['valid_questions']} correct ({future_common_accuracy['accuracy']:.1%})")
        print(f"  o Net difference = {future_common_accuracy['correct_count'] - baseline_common_accuracy['correct_count']:+d} correct predictions ({future_common_accuracy['accuracy'] - baseline_common_accuracy['accuracy']:+.1%} points).")
    
    # Calibration analysis
    print("\n" + "="*60)
    print("CALIBRATION")
    print("="*60)
    
    future_cal = analyze_calibration(future_events_processed)
    baseline_cal = analyze_calibration(baseline_processed)
    
    print(f"• Baseline:")
    print(f"  o Correct predictions confidence = {baseline_cal['correct_mean']:.3f}")
    print(f"  o Incorrect predictions confidence = {baseline_cal['incorrect_mean']:.3f}")
    print(f"• Predicted Future Events:")
    print(f"  o Correct predictions confidence = {future_cal['correct_mean']:.3f}")
    print(f"  o Incorrect predictions confidence = {future_cal['incorrect_mean']:.3f}")
    
    print(f"\nAnalysis complete!")

if __name__ == "__main__":
    main()
