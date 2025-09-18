#!/usr/bin/env python3
"""
Find missing questions from the resolution-aligned responses
"""

import json

def main():
    # Load original dataset
    with open('forecasting_qa_news_after_2024_filtered.json', 'r', encoding='utf-8') as f:
        original_data = json.load(f)

    # Load processed responses
    with open('Models/DeepSeek-R1-ResolutionAligned/resolution_aligned_responses.json', 'r', encoding='utf-8') as f:
        processed_data = json.load(f)

    # Get IDs from processed data
    processed_ids = {entry['question_id'] for entry in processed_data}
    original_ids = {entry['id'] for entry in original_data}

    print(f'Total original questions: {len(original_ids)}')
    print(f'Total processed questions: {len(processed_ids)}')

    # Find missing IDs
    missing_ids = original_ids - processed_ids
    print(f'Missing questions: {len(missing_ids)}')
    print(f'Missing IDs: {sorted(missing_ids)}')

    # Find the missing questions
    missing_questions = [q for q in original_data if q['id'] in missing_ids]
    
    print("\nMissing Questions:")
    print("=" * 60)
    for q in missing_questions:
        print(f"ID {q['id']}: {q['question']}")
        print(f"Ground truth: {q.get('answer', 'unknown')}")
        print("-" * 40)

    return missing_questions

if __name__ == "__main__":
    missing = main()
