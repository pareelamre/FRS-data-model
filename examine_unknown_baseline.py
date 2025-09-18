#!/usr/bin/env python3
"""
Examine specific baseline entries that are being parsed as 'unknown'
"""

import json

def examine_unknown_entries():
    """Examine entries that are being parsed as unknown"""
    
    # Load baseline responses  
    with open(r'Models\DeepSeek-R1\scads_deepseek_r1_responses.json', 'r', encoding='utf-8') as f:
        baseline_data = json.load(f)
    
    # Find entries with parsing issues
    unknown_indices = [4, 14, 15, 32, 44]  # From debug output
    
    print("=== EXAMINING ENTRIES PARSED AS 'UNKNOWN' ===")
    
    for idx in unknown_indices[:3]:  # Look at first 3
        print(f"\n--- Entry {idx} ---")
        entry = baseline_data[idx]
        
        print(f"Question ID: {entry['original_question_data']['id']}")
        print(f"Question: {entry['original_question_data']['question'][:100]}...")
        print(f"Ground truth: {entry['original_question_data']['answer']}")
        
        response = entry['response']
        print(f"\nResponse type: {type(response)}")
        print(f"Response keys: {list(response.keys()) if isinstance(response, dict) else 'Not a dict'}")
        
        if isinstance(response, dict):
            print(f"Predicted answer field: '{response.get('predicted_answer', 'NOT FOUND')}'")
            print(f"Confidence field: '{response.get('confidence', 'NOT FOUND')}'")
            
            # Check all fields
            for key, value in response.items():
                print(f"  {key}: {str(value)[:200]}...")
        else:
            print(f"Raw response: {str(response)[:500]}...")
    
    print(f"\n=== SUMMARY ===")
    print(f"Need to check if baseline entries have different structure than expected")

if __name__ == "__main__":
    examine_unknown_entries()
