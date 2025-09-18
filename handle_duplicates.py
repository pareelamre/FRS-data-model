#!/usr/bin/env python3
"""
Handle duplicate entries and missing questions to reach 206 total
"""

import json

def main():
    # Load the filtered dataset
    with open('forecasting_qa_news_after_2024_filtered.json', 'r', encoding='utf-8') as f:
        questions = json.load(f)
    
    print(f"Total questions in filtered dataset: {len(questions)}")
    
    # Find questions with duplicate IDs
    seen_ids = set()
    duplicate_questions = []
    unique_questions = []
    
    for q in questions:
        qid = q.get('id')
        if qid in seen_ids:
            duplicate_questions.append(q)
            print(f"Duplicate ID {qid}: {q.get('question', '')[:80]}...")
        else:
            seen_ids.add(qid)
            unique_questions.append(q)
    
    print(f"Unique questions: {len(unique_questions)}")
    print(f"Duplicate questions: {len(duplicate_questions)}")
    
    # If we have 202 unique + 4 duplicates = 206 total, we need to add the duplicates back
    # with modified IDs to reach 206 unique questions
    
    if len(duplicate_questions) == 4:
        print(f"\nProcessing {len(duplicate_questions)} duplicate questions to create unique entries...")
        
        # Find the maximum ID to avoid conflicts
        max_id = max(q['id'] for q in unique_questions)
        
        # Create new entries for duplicates with new IDs
        for i, dup_q in enumerate(duplicate_questions):
            new_id = max_id + i + 1
            new_question = dup_q.copy()
            new_question['id'] = new_id
            unique_questions.append(new_question)
            print(f"Created new entry with ID {new_id} for duplicate of {dup_q['id']}")
    
    print(f"Final question count: {len(unique_questions)}")
    
    # Save the processed dataset
    if len(unique_questions) == 206:
        output_path = 'forecasting_qa_news_after_2024_unique.json'
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(unique_questions, f, indent=2, ensure_ascii=False)
        print(f"Saved {len(unique_questions)} unique questions to {output_path}")
        return unique_questions
    else:
        print(f"Expected 206 questions but got {len(unique_questions)}")
        return None

if __name__ == "__main__":
    result = main()
