#!/usr/bin/env python3
"""
Verify the parsing results and show examples of improvements
"""

import json

def main():
    # Load the updated file
    with open('Models/DeepSeek-R1/credibility_evaluation_responses.json', 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"Verification of {len(data)} responses:\n")
    
    # Check for null values
    null_counts = {
        'source_credibility': 0,
        'predicted_answer': 0,
        'answer': 0,
        'confidence': 0,
        'predicted_confidence': 0,
        'rationale': 0
    }
    
    answer_distribution = {}
    confidence_values = []
    
    print("Sample of parsed responses:")
    print("=" * 80)
    
    for i, response in enumerate(data[:10]):  # Show first 10 as examples
        if 'response' not in response:
            continue
            
        resp = response['response']
        
        # Count nulls
        for field in null_counts:
            if field in resp and resp[field] is None:
                null_counts[field] += 1
        
        # Collect statistics
        answer = resp.get('predicted_answer') or resp.get('answer', 'unknown')
        confidence = resp.get('predicted_confidence') or resp.get('confidence', 0)
        
        answer_distribution[answer] = answer_distribution.get(answer, 0) + 1
        if confidence is not None:
            confidence_values.append(confidence)
        
        # Show example
        question = response['original_question_data']['question'][:100] + "..."
        source_cred = resp.get('source_credibility', 'N/A')[:80] + "..."
        rationale = resp.get('rationale', 'N/A')[:80] + "..."
        
        print(f"Response {i+1}:")
        print(f"  Question: {question}")
        print(f"  Answer: {answer}")
        print(f"  Confidence: {confidence}")
        print(f"  Source Credibility: {source_cred}")
        print(f"  Rationale: {rationale}")
        print("-" * 80)
    
    # Overall statistics
    print(f"\nOverall Statistics:")
    print(f"Total responses: {len(data)}")
    print(f"Answer distribution: {answer_distribution}")
    print(f"Average confidence: {sum(confidence_values) / len(confidence_values):.3f}")
    print(f"Confidence range: {min(confidence_values):.3f} - {max(confidence_values):.3f}")
    
    print(f"\nNull value counts:")
    for field, count in null_counts.items():
        print(f"  {field}: {count}")
    
    # Check for missing question indices
    indices = [resp.get('question_index', -1) for resp in data]
    missing_indices = []
    for i in range(206):
        if i not in indices:
            missing_indices.append(i)
    
    print(f"\nMissing question indices: {missing_indices}")
    print(f"Total coverage: {len(data)}/206 questions ({len(data)/206*100:.1f}%)")

if __name__ == "__main__":
    main()