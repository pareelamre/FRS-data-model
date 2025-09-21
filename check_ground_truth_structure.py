#!/usr/bin/env python3
"""
Quick check of ground truth data structure
"""

import json

def check_ground_truth_structure():
    """Check how ground truth is stored in both files"""
    
    print("Checking ground truth structure...")
    
    # Check credibility file
    try:
        with open('Models/DeepSeek-R1/credibility_evaluation_responses.json', 'r', encoding='utf-8') as f:
            cred_data = json.load(f)
        
        print(f"\nCredibility file: {len(cred_data)} entries")
        
        # Check first few entries for ground truth
        ground_truth_count = 0
        sample_entries = []
        
        for i, entry in enumerate(cred_data[:10]):
            # Check different possible locations for ground truth
            gt1 = entry.get('ground_truth_answer')
            gt2 = entry.get('original_question_data', {}).get('ground_truth_answer')
            
            if gt1 or gt2:
                ground_truth_count += 1
                sample_entries.append({
                    'index': i,
                    'question_index': entry.get('question_index'),
                    'ground_truth_direct': gt1,
                    'ground_truth_nested': gt2,
                    'predicted_answer': entry.get('response', {}).get('answer')
                })
        
        print(f"Ground truth found in first 10 entries: {ground_truth_count}")
        
        # Count total ground truth entries
        total_gt = 0
        for entry in cred_data:
            if entry.get('ground_truth_answer') or entry.get('original_question_data', {}).get('ground_truth_answer'):
                total_gt += 1
        
        print(f"Total entries with ground truth: {total_gt}")
        
        if sample_entries:
            print("\nSample entries with ground truth:")
            for se in sample_entries[:3]:
                print(f"  Index {se['index']}: GT={se['ground_truth_direct'] or se['ground_truth_nested']}, Predicted={se['predicted_answer']}")
        
    except Exception as e:
        print(f"Error with credibility file: {e}")
    
    # Check SCADS file
    try:
        with open('Models/DeepSeek-R1/scads_deepseek_r1_responses.json', 'r', encoding='utf-8') as f:
            scads_data = json.load(f)
        
        print(f"\nSCADS file: {len(scads_data)} entries")
        
        # Check first few entries for ground truth
        ground_truth_count = 0
        sample_entries = []
        
        for i, entry in enumerate(scads_data[:10]):
            # Check different possible locations for ground truth
            gt1 = entry.get('ground_truth_answer')
            gt2 = entry.get('original_question_data', {}).get('ground_truth_answer')
            
            if gt1 or gt2:
                ground_truth_count += 1
                sample_entries.append({
                    'index': i,
                    'question_index': entry.get('question_index'),
                    'ground_truth_direct': gt1,
                    'ground_truth_nested': gt2,
                    'predicted_answer': entry.get('response', {}).get('predicted_answer')
                })
        
        print(f"Ground truth found in first 10 entries: {ground_truth_count}")
        
        # Count total ground truth entries
        total_gt = 0
        for entry in scads_data:
            if entry.get('ground_truth_answer') or entry.get('original_question_data', {}).get('ground_truth_answer'):
                total_gt += 1
        
        print(f"Total entries with ground truth: {total_gt}")
        
        if sample_entries:
            print("\nSample entries with ground truth:")
            for se in sample_entries[:3]:
                print(f"  Index {se['index']}: GT={se['ground_truth_direct'] or se['ground_truth_nested']}, Predicted={se['predicted_answer']}")
        
    except Exception as e:
        print(f"Error with SCADS file: {e}")

if __name__ == "__main__":
    check_ground_truth_structure()