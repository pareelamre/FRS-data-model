#!/usr/bin/env python3
"""
Debug why baseline shows only 182 valid entries when all 206 have ground truth
"""

import json
import numpy as np
from collections import Counter

def load_data():
    """Load both response files"""
    # Load predicted future events responses
    with open(r'Models\DeepSeek-R1\predicted_future_events_responses.json', 'r', encoding='utf-8') as f:
        future_events_data = json.load(f)
    
    # Load baseline responses  
    with open(r'Models\DeepSeek-R1\scads_deepseek_r1_responses.json', 'r', encoding='utf-8') as f:
        baseline_data = json.load(f)
    
    return future_events_data, baseline_data

def debug_baseline_processing(baseline_data):
    """Debug baseline data processing to see why entries are filtered out"""
    print("=== DEBUGGING BASELINE PROCESSING ===")
    
    processed = []
    filtered_out = []
    
    for i, entry in enumerate(baseline_data):
        if 'original_question_data' not in entry:
            filtered_out.append({
                'index': i,
                'reason': 'No original_question_data',
                'entry_keys': list(entry.keys())
            })
            continue
            
        original = entry['original_question_data']
        
        # Extract prediction info for baseline
        response = entry.get('response', {})
        if isinstance(response, dict) and 'rationale' in response:
            predicted_answer = response.get('predicted_answer', 'unknown').lower()
            confidence = response.get('confidence')
            rationale = response.get('rationale', '')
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
            except:
                predicted_answer = 'unknown'
                confidence = None
                rationale = str(response)
        
        # Normalize answers
        if predicted_answer in ['yes', 'y', 'true', '1']:
            predicted_answer = 'yes'
        elif predicted_answer in ['no', 'n', 'false', '0']:
            predicted_answer = 'no'
        elif predicted_answer in ['uncertain', 'unsure', 'maybe']:
            predicted_answer = 'uncertain'
        else:
            predicted_answer = 'unknown'
        
        # Check actual answer
        actual_answer = original.get('answer', '').lower()
        
        entry_info = {
            'index': i,
            'id': original.get('id'),
            'question': original.get('question', '')[:50] + '...',
            'actual_answer': actual_answer,
            'predicted_answer': predicted_answer,
            'confidence': confidence,
            'response_type': type(response).__name__,
            'response_keys': list(response.keys()) if isinstance(response, dict) else 'not_dict'
        }
        
        processed.append(entry_info)
    
    print(f"Total entries: {len(baseline_data)}")
    print(f"Processed entries: {len(processed)}")
    print(f"Filtered out entries: {len(filtered_out)}")
    
    if filtered_out:
        print("\nFiltered out entries:")
        for entry in filtered_out[:5]:
            print(f"  Index {entry['index']}: {entry['reason']}")
            print(f"    Keys: {entry['entry_keys']}")
    
    # Now check what gets filtered in accuracy calculation
    print(f"\n=== ACCURACY CALCULATION FILTERING ===")
    
    # Filter out entries with unknown predictions or actual answers
    valid_for_accuracy = [
        entry for entry in processed 
        if entry['predicted_answer'] != 'unknown' and entry['actual_answer'] in ['yes', 'no']
    ]
    
    print(f"Entries after processing: {len(processed)}")
    print(f"Valid for accuracy calculation: {len(valid_for_accuracy)}")
    print(f"Filtered out in accuracy calc: {len(processed) - len(valid_for_accuracy)}")
    
    # Analyze what gets filtered out
    filtered_in_accuracy = [
        entry for entry in processed 
        if not (entry['predicted_answer'] != 'unknown' and entry['actual_answer'] in ['yes', 'no'])
    ]
    
    print(f"\nReasons for filtering in accuracy calculation:")
    unknown_predictions = [e for e in filtered_in_accuracy if e['predicted_answer'] == 'unknown']
    invalid_actual = [e for e in filtered_in_accuracy if e['actual_answer'] not in ['yes', 'no']]
    
    print(f"- Unknown predictions: {len(unknown_predictions)}")
    print(f"- Invalid actual answers: {len(invalid_actual)}")
    
    if unknown_predictions:
        print(f"\nFirst 5 entries with unknown predictions:")
        for entry in unknown_predictions[:5]:
            print(f"  Index {entry['index']}: ID {entry['id']}")
            print(f"    Question: {entry['question']}")
            print(f"    Predicted: '{entry['predicted_answer']}'")
            print(f"    Response type: {entry['response_type']}")
            print(f"    Response keys: {entry['response_keys']}")
            print()
    
    if invalid_actual:
        print(f"\nFirst 5 entries with invalid actual answers:")
        for entry in invalid_actual[:5]:
            print(f"  Index {entry['index']}: ID {entry['id']}")
            print(f"    Question: {entry['question']}")
            print(f"    Actual answer: '{entry['actual_answer']}'")
            print()
    
    return len(valid_for_accuracy)

def main():
    # Load data
    future_events_data, baseline_data = load_data()
    
    print(f"Loaded {len(future_events_data)} future events responses")
    print(f"Loaded {len(baseline_data)} baseline responses")
    
    # Debug baseline processing
    valid_baseline_count = debug_baseline_processing(baseline_data)
    
    print(f"\nFinal valid baseline entries for accuracy: {valid_baseline_count}")

if __name__ == "__main__":
    main()
