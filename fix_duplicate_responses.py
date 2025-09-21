#!/usr/bin/env python3
"""
Fix the duplicate responses issue in the complete credibility evaluation file
and create a clean version with exactly 206 responses (one per question)
"""

import json

def main():
    # Load all files
    with open('forecasting_qa_news_after_2024_filtered.json', 'r', encoding='utf-8') as f:
        forecasting_data = json.load(f)

    with open('Models/DeepSeek-R1/credibility_evaluation_responses.json', 'r', encoding='utf-8') as f:
        original_credibility_data = json.load(f)

    with open('Models/DeepSeek-R1/credibility_evaluation_responses_complete.json', 'r', encoding='utf-8') as f:
        complete_data = json.load(f)

    print(f"Forecasting questions: {len(forecasting_data)}")
    print(f"Original credibility responses: {len(original_credibility_data)}")
    print(f"Complete file (with duplicates): {len(complete_data)}")

    # Create a mapping of unique responses by question_index
    unique_responses = {}
    
    # First, add all responses from the complete file
    # The later ones (new responses) should overwrite earlier ones if duplicate
    for response in complete_data:
        if 'question_index' in response:
            question_idx = response['question_index']
            unique_responses[question_idx] = response

    print(f"Unique responses after deduplication: {len(unique_responses)}")

    # Check what indices we have vs what we should have
    expected_indices = set(range(206))
    actual_indices = set(unique_responses.keys())
    
    missing_indices = expected_indices - actual_indices
    extra_indices = actual_indices - expected_indices

    print(f"Missing indices: {sorted(list(missing_indices))}")
    print(f"Extra indices: {sorted(list(extra_indices))}")

    # Create the final clean list sorted by question_index
    final_responses = []
    for i in range(206):
        if i in unique_responses:
            final_responses.append(unique_responses[i])
        else:
            print(f"Warning: Missing response for question index {i}")

    print(f"Final responses count: {len(final_responses)}")

    # Save the clean version
    output_file = 'Models/DeepSeek-R1/credibility_evaluation_responses_clean.json'
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(final_responses, f, indent=2, ensure_ascii=False)

    print(f"Saved clean version to: {output_file}")

    # Verify the result
    with open(output_file, 'r', encoding='utf-8') as f:
        verification_data = json.load(f)

    question_indices = [item.get('question_index', -1) for item in verification_data]
    print(f"Verification - total responses: {len(verification_data)}")
    print(f"Verification - unique indices: {len(set(question_indices))}")
    print(f"Verification - index range: {min(question_indices)} to {max(question_indices)}")

if __name__ == "__main__":
    main()