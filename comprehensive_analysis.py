#!/usr/bin/env python3
"""
Comprehensive analysis of the datasets to find discrepancies
"""

import json

def main():
    # Load original filtered dataset
    with open('forecasting_qa_news_after_2024_filtered.json', 'r', encoding='utf-8') as f:
        original_data = json.load(f)

    # Load processed responses
    with open('Models/DeepSeek-R1-ResolutionAligned/resolution_aligned_responses.json', 'r', encoding='utf-8') as f:
        processed_data = json.load(f)

    # Check if there's an unfiltered version
    try:
        with open('forecasting_qa_news_after_2024.json', 'r', encoding='utf-8') as f:
            unfiltered_data = json.load(f)
        print(f'Unfiltered dataset: {len(unfiltered_data)} questions')
    except (FileNotFoundError, json.JSONDecodeError) as e:
        print(f'Error loading unfiltered dataset: {e}')
        unfiltered_data = None

    # Check other possible datasets
    try:
        with open('forecasting_qa_news.json', 'r', encoding='utf-8') as f:
            full_data = json.load(f)
        print(f'Full dataset: {len(full_data)} questions')
    except (FileNotFoundError, json.JSONDecodeError) as e:
        print(f'Error loading full dataset: {e}')
        full_data = None

    print(f'Filtered dataset: {len(original_data)} questions')
    print(f'Processed responses: {len(processed_data)} questions')

    # Get IDs from processed data
    processed_ids = set()
    error_entries = []
    
    for i, entry in enumerate(processed_data):
        if 'question_id' in entry:
            processed_ids.add(entry['question_id'])
        if 'error' in entry or entry.get('predicted_answer') == 'error':
            error_entries.append((i, entry.get('question_id', 'unknown'), entry.get('error', entry.get('rationale', 'Unknown error'))))

    original_ids = {entry['id'] for entry in original_data}

    print(f'\nIDs analysis:')
    print(f'Original IDs: {len(original_ids)}')
    print(f'Processed IDs: {len(processed_ids)}')
    print(f'Error entries: {len(error_entries)}')

    # Find missing IDs
    missing_ids = original_ids - processed_ids
    print(f'Missing IDs: {sorted(missing_ids)}')

    # Show error entries
    if error_entries:
        print('\nError entries that need re-querying:')
        for idx, qid, error in error_entries:
            print(f'Index {idx}, Question ID {qid}: {error[:100]}...')

    # Check if there are duplicate IDs
    processed_id_list = [entry.get('question_id') for entry in processed_data if 'question_id' in entry]
    duplicates = []
    seen = set()
    for qid in processed_id_list:
        if qid in seen:
            duplicates.append(qid)
        seen.add(qid)
    
    if duplicates:
        print(f'\nDuplicate question IDs found: {duplicates}')

    return missing_ids, error_entries, unfiltered_data

if __name__ == "__main__":
    missing, errors, unfiltered = main()
