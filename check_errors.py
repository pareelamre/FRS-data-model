#!/usr/bin/env python3
"""
Check for error entries that need to be re-queried
"""

import json

def main():
    # Load processed responses
    with open('Models/DeepSeek-R1-ResolutionAligned/resolution_aligned_responses.json', 'r', encoding='utf-8') as f:
        processed_data = json.load(f)

    print(f'Total entries in file: {len(processed_data)}')

    # Check for error entries
    error_entries = []
    successful_entries = []

    for i, entry in enumerate(processed_data):
        if 'error' in entry or entry.get('predicted_answer') == 'error':
            error_entries.append((i, entry.get('question_id', 'unknown'), entry.get('error', entry.get('rationale', 'Unknown error'))))
        else:
            successful_entries.append(entry)

    print(f'Successful entries: {len(successful_entries)}')
    print(f'Error entries: {len(error_entries)}')

    if error_entries:
        print('\nError entries:')
        print("=" * 60)
        for idx, qid, error in error_entries:
            print(f'Index {idx}, Question ID {qid}: {error}')
            print("-" * 40)
        return error_entries
    else:
        print("\nNo error entries found!")
        return []

if __name__ == "__main__":
    errors = main()
