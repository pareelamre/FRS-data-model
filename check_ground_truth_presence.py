#!/usr/bin/env python3
"""
Check if ground truth is present in all entries of both datasets
"""

import json

def check_ground_truth(data, dataset_name):
    """Check ground truth presence in a dataset"""
    print(f"\n=== CHECKING GROUND TRUTH IN {dataset_name.upper()} ===")
    
    total_entries = len(data)
    entries_with_ground_truth = 0
    entries_without_ground_truth = []
    
    for i, entry in enumerate(data):
        has_ground_truth = False
        ground_truth_value = None
        
        # Check if original_question_data exists and has answer
        if 'original_question_data' in entry:
            original = entry['original_question_data']
            if 'answer' in original and original['answer']:
                answer = str(original['answer']).strip().lower()
                if answer in ['yes', 'no', 'true', 'false', '1', '0']:
                    has_ground_truth = True
                    ground_truth_value = answer
        
        if has_ground_truth:
            entries_with_ground_truth += 1
        else:
            entries_without_ground_truth.append({
                'index': i,
                'question_id': entry.get('original_question_data', {}).get('id', 'unknown'),
                'question': entry.get('original_question_data', {}).get('question', 'No question found')[:100] + '...',
                'answer_field': entry.get('original_question_data', {}).get('answer', 'No answer field'),
                'has_original_data': 'original_question_data' in entry
            })
    
    print(f"Total entries: {total_entries}")
    print(f"Entries with ground truth: {entries_with_ground_truth}")
    print(f"Entries without ground truth: {len(entries_without_ground_truth)}")
    print(f"Coverage: {entries_with_ground_truth/total_entries*100:.1f}%")
    
    if entries_without_ground_truth:
        print(f"\nEntries missing ground truth:")
        for entry in entries_without_ground_truth[:10]:  # Show first 10
            print(f"  Index {entry['index']}: ID {entry['question_id']}")
            print(f"    Question: {entry['question']}")
            print(f"    Answer field: {entry['answer_field']}")
            print(f"    Has original_question_data: {entry['has_original_data']}")
            print()
        
        if len(entries_without_ground_truth) > 10:
            print(f"    ... and {len(entries_without_ground_truth) - 10} more")
    
    return entries_with_ground_truth, len(entries_without_ground_truth)

def main():
    print("=== GROUND TRUTH PRESENCE CHECK ===")
    
    # Load predicted future events responses
    try:
        with open(r'Models\DeepSeek-R1\predicted_future_events_responses.json', 'r', encoding='utf-8') as f:
            future_events_data = json.load(f)
        print(f"Loaded predicted future events responses: {len(future_events_data)} entries")
    except FileNotFoundError:
        print("ERROR: predicted_future_events_responses.json not found")
        return
    except json.JSONDecodeError as e:
        print(f"ERROR: Invalid JSON in predicted future events file: {e}")
        return
    
    # Load baseline responses  
    try:
        with open(r'Models\DeepSeek-R1\scads_deepseek_r1_responses.json', 'r', encoding='utf-8') as f:
            baseline_data = json.load(f)
        print(f"Loaded baseline responses: {len(baseline_data)} entries")
    except FileNotFoundError:
        print("ERROR: scads_deepseek_r1_responses.json not found")
        return
    except json.JSONDecodeError as e:
        print(f"ERROR: Invalid JSON in baseline file: {e}")
        return
    
    # Check ground truth in both datasets
    future_with_gt, future_without_gt = check_ground_truth(future_events_data, "Predicted Future Events")
    baseline_with_gt, baseline_without_gt = check_ground_truth(baseline_data, "Baseline")
    
    # Summary
    print(f"\n=== SUMMARY ===")
    print(f"Predicted Future Events: {future_with_gt}/{len(future_events_data)} have ground truth ({future_with_gt/len(future_events_data)*100:.1f}%)")
    print(f"Baseline: {baseline_with_gt}/{len(baseline_data)} have ground truth ({baseline_with_gt/len(baseline_data)*100:.1f}%)")
    
    if future_without_gt == 0 and baseline_without_gt == 0:
        print("\n✓ All entries in both datasets have ground truth!")
    else:
        print(f"\n⚠ Missing ground truth in {future_without_gt + baseline_without_gt} total entries")
    
    # Check for specific patterns in missing ground truth
    print(f"\n=== ANALYZING MISSING GROUND TRUTH PATTERNS ===")
    
    # Check a few entries in detail
    if future_without_gt > 0:
        print("\nDetailed analysis of first missing entry in Future Events:")
        for i, entry in enumerate(future_events_data):
            if 'original_question_data' not in entry or not entry['original_question_data'].get('answer'):
                print(f"Entry {i}:")
                print(f"  Full entry structure: {list(entry.keys())}")
                if 'original_question_data' in entry:
                    print(f"  Original question data keys: {list(entry['original_question_data'].keys())}")
                    print(f"  Answer field content: '{entry['original_question_data'].get('answer', 'NOT FOUND')}'")
                break
    
    if baseline_without_gt > 0:
        print("\nDetailed analysis of first missing entry in Baseline:")
        for i, entry in enumerate(baseline_data):
            if 'original_question_data' not in entry or not entry['original_question_data'].get('answer'):
                print(f"Entry {i}:")
                print(f"  Full entry structure: {list(entry.keys())}")
                if 'original_question_data' in entry:
                    print(f"  Original question data keys: {list(entry['original_question_data'].keys())}")
                    print(f"  Answer field content: '{entry['original_question_data'].get('answer', 'NOT FOUND')}'")
                break

if __name__ == "__main__":
    main()
