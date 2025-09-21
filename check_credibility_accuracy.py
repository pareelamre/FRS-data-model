#!/usr/bin/env python3
"""
Accuracy Check for Credibility Evaluation Responses
Compares predicted answers vs ground truth answers
"""

import json
import pandas as pd

def load_json_file(filepath):
    """Load JSON file with error handling"""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"Error loading {filepath}: {e}")
        return []

def check_credibility_accuracy():
    """Check accuracy of credibility evaluation responses"""
    
    print("="*80)
    print("CREDIBILITY EVALUATION ACCURACY CHECK")
    print("="*80)
    
    # Load credibility file
    cred_data = load_json_file('Models/DeepSeek-R1/credibility_evaluation_responses.json')
    print(f"Loaded credibility file: {len(cred_data)} entries")
    
    # Check structure
    if not cred_data:
        print("No data loaded!")
        return
    
    print(f"\nFirst entry structure check:")
    first_entry = cred_data[0]
    print(f"  Has 'response': {'response' in first_entry}")
    print(f"  Has 'original_question_data': {'original_question_data' in first_entry}")
    
    if 'response' in first_entry:
        print(f"  Response keys: {list(first_entry['response'].keys())}")
    if 'original_question_data' in first_entry:
        print(f"  Original question data keys: {list(first_entry['original_question_data'].keys())}")
    
    # Extract predictions and ground truth
    predictions = []
    ground_truths = []
    question_indices = []
    missing_data = []
    
    for i, entry in enumerate(cred_data):
        question_index = entry.get('question_index', i)
        
        # Get predicted answer from response.answer
        predicted = entry.get('response', {}).get('answer')
        
        # Get ground truth from original_question_data.answer
        ground_truth = entry.get('original_question_data', {}).get('answer')
        
        if predicted is not None and ground_truth is not None:
            predictions.append(predicted.lower().strip())
            ground_truths.append(ground_truth.lower().strip())
            question_indices.append(question_index)
        else:
            missing_data.append({
                'index': i,
                'question_index': question_index,
                'predicted': predicted,
                'ground_truth': ground_truth
            })
    
    print(f"\n" + "="*60)
    print("DATA EXTRACTION RESULTS")
    print("="*60)
    print(f"Total entries: {len(cred_data)}")
    print(f"Entries with both prediction and ground truth: {len(predictions)}")
    print(f"Entries with missing data: {len(missing_data)}")
    
    if missing_data:
        print(f"\nFirst 10 entries with missing data:")
        for item in missing_data[:10]:
            print(f"  Index {item['index']} (Q{item['question_index']}): Pred='{item['predicted']}', GT='{item['ground_truth']}'")
    
    if not predictions:
        print("No valid predictions found!")
        return
    
    # Calculate accuracy
    correct = 0
    incorrect = 0
    detailed_results = []
    
    for i, (pred, gt) in enumerate(zip(predictions, ground_truths)):
        is_correct = pred == gt
        if is_correct:
            correct += 1
        else:
            incorrect += 1
        
        detailed_results.append({
            'question_index': question_indices[i],
            'predicted': pred,
            'ground_truth': gt,
            'correct': is_correct
        })
    
    accuracy = correct / len(predictions) if predictions else 0
    
    print(f"\n" + "="*60)
    print("ACCURACY RESULTS")
    print("="*60)
    print(f"Total comparisons: {len(predictions)}")
    print(f"Correct predictions: {correct}")
    print(f"Incorrect predictions: {incorrect}")
    print(f"Accuracy: {accuracy:.3f} ({accuracy*100:.1f}%)")
    
    # Show prediction distribution
    from collections import Counter
    pred_dist = Counter(predictions)
    gt_dist = Counter(ground_truths)
    
    print(f"\nPrediction distribution:")
    for answer, count in pred_dist.most_common():
        print(f"  '{answer}': {count}")
    
    print(f"\nGround truth distribution:")
    for answer, count in gt_dist.most_common():
        print(f"  '{answer}': {count}")
    
    # Show some incorrect predictions
    incorrect_cases = [r for r in detailed_results if not r['correct']]
    if incorrect_cases:
        print(f"\nFirst 10 incorrect predictions:")
        for case in incorrect_cases[:10]:
            print(f"  Q{case['question_index']}: Predicted '{case['predicted']}', Actual '{case['ground_truth']}'")
    
    # Create summary table
    summary_df = pd.DataFrame({
        'Metric': ['Total Entries', 'Valid Comparisons', 'Correct Predictions', 'Incorrect Predictions', 'Accuracy Rate'],
        'Value': [len(cred_data), len(predictions), correct, incorrect, f"{accuracy:.3f}"]
    })
    
    print(f"\n" + "="*60)
    print("SUMMARY TABLE")
    print("="*60)
    print(summary_df.to_string(index=False))
    
    # Save detailed results
    results_df = pd.DataFrame(detailed_results)
    results_df.to_csv('credibility_accuracy_results.csv', index=False)
    print(f"\nDetailed results saved to: credibility_accuracy_results.csv")

if __name__ == "__main__":
    check_credibility_accuracy()