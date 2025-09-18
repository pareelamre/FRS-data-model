#!/usr/bin/env python3
"""
Identify failed queries from the DeepSeek-R1 responses file
"""

import json

def identify_failed_queries():
    """Load responses and identify failed queries"""
    with open('Models/DeepSeek-R1/scads_deepseek_r1_responses.json', 'r', encoding='utf-8') as f:
        responses = json.load(f)
    
    failed_queries = []
    successful_queries = []
    
    print("Analyzing DeepSeek-R1 response data...")
    print("=" * 60)
    
    for i, response_data in enumerate(responses):
        question_id = response_data.get('original_question_data', {}).get('id', f'Entry_{i+1}')
        question_text = response_data.get('original_question_data', {}).get('question', 'Unknown question')
        
        # Check for different types of failures
        if 'error' in response_data:
            failed_queries.append({
                'index': i + 1,
                'question_id': question_id,
                'question': question_text,
                'error_type': 'API Error',
                'error_message': response_data['error']
            })
            print(f"❌ Entry {i+1} (ID: {question_id}): API Error - {response_data['error']}")
        
        elif 'response' not in response_data or not response_data.get('response'):
            failed_queries.append({
                'index': i + 1,
                'question_id': question_id,
                'question': question_text,
                'error_type': 'No Response',
                'error_message': 'Missing or empty response field'
            })
            print(f"❌ Entry {i+1} (ID: {question_id}): No Response")
        
        elif 'error' in response_data.get('response', {}):
            failed_queries.append({
                'index': i + 1,
                'question_id': question_id,
                'question': question_text,
                'error_type': 'Response Error',
                'error_message': response_data['response']['error']
            })
            print(f"❌ Entry {i+1} (ID: {question_id}): Response Error - {response_data['response']['error']}")
        
        else:
            successful_queries.append({
                'index': i + 1,
                'question_id': question_id,
                'question': question_text
            })
            print(f"✅ Entry {i+1} (ID: {question_id}): Success")
    
    print("\n" + "=" * 60)
    print("SUMMARY:")
    print(f"Total entries: {len(responses)}")
    print(f"Successful queries: {len(successful_queries)}")
    print(f"Failed queries: {len(failed_queries)}")
    
    if failed_queries:
        print(f"\n📋 FAILED QUERIES ({len(failed_queries)}):")
        for fail in failed_queries:
            print(f"  {fail['index']}. ID {fail['question_id']}: {fail['error_type']}")
            print(f"     Question: {fail['question'][:80]}...")
            print(f"     Error: {fail['error_message']}")
            print()
    
    # Save failed queries to a file
    with open('Models/DeepSeek-R1/failed_queries.json', 'w', encoding='utf-8') as f:
        json.dump(failed_queries, f, indent=2, ensure_ascii=False)
    
    print(f"💾 Failed queries saved to: Models/DeepSeek-R1/failed_queries.json")
    
    return failed_queries

if __name__ == "__main__":
    identify_failed_queries()
