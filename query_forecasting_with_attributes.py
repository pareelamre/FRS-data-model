#!/usr/bin/env python3
"""
Query DeepSeek-R1 for forecasting questions with attribute analysis
Format: Most important attribute, Yes/No, rationale, confidence
"""

import json
import time
from datetime import datetime
from typing import Dict, Any, List
import os
from openai import OpenAI

# SCADS API configuration
API_KEY = "sk-992ZHrtsP8xs-Yzf6Vy98A"

def load_questions(file_path: str) -> List[Dict[str, Any]]:
    """Load questions from JSON file"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        print(f"Loaded {len(data)} questions from {file_path}")
        return data
    except Exception as e:
        print(f"Error loading questions: {e}")
        return []

def create_prompt(question: str) -> str:
    """Create the custom prompt with attribute analysis requirement"""
    return f"""When answering, also state the most important attribute (time, quantity, actor) that determines the outcome.
Then give Yes/No, rationale, and confidence.

Question: {question}

Please provide your response in the following format:
- Most Important Attribute: [time/quantity/actor and explanation]
- Answer: [Yes/No]
- Rationale: [Your reasoning]
- Confidence: [0.0-1.0]"""

def query_deepseek_r1(question: str, question_data: Dict[str, Any]) -> Dict[str, Any]:
    """Query DeepSeek-R1 via SCADS API using OpenAI client"""
    
    # Initialize OpenAI client for SCADS.ai
    client = OpenAI(
        api_key=API_KEY,
        base_url="https://llm.scads.ai/v1"
    )
    
    prompt = create_prompt(question)
    
    try:
        response = client.chat.completions.create(
            model="deepseek-ai/DeepSeek-R1",
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.1,
            max_tokens=2000
        )
        
        # Extract the response content
        if response.choices and len(response.choices) > 0:
            content = response.choices[0].message.content
            
            return {
                "query_timestamp": datetime.now().isoformat(),
                "model": "deepseek-ai/DeepSeek-R1",
                "api_source": "SCADS.ai",
                "response": {
                    "raw_response": content,
                    "prompt_used": prompt
                },
                "original_question_data": question_data
            }
        else:
            print(f"Unexpected API response format")
            return None
            
    except Exception as e:
        print(f"Error querying API: {e}")
        return None

def save_responses(responses: List[Dict[str, Any]], output_file: str):
    """Save responses to JSON file"""
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(responses, f, indent=2, ensure_ascii=False)
        print(f"Saved {len(responses)} responses to {output_file}")
    except Exception as e:
        print(f"Error saving responses: {e}")

def main():
    print("=== QUERYING DEEPSEEK-R1 FOR FORECASTING WITH ATTRIBUTE ANALYSIS ===")
    
    # Load questions
    questions_file = "forecasting_qa_news_after_2024_filtered.json"
    questions_data = load_questions(questions_file)
    
    if not questions_data:
        print("No questions loaded. Exiting.")
        return
    
    responses = []
    failed_queries = []
    
    print(f"Starting to query {len(questions_data)} questions...")
    
    for i, question_entry in enumerate(questions_data):
        question = question_entry.get('question', '')
        question_id = question_entry.get('id', f'unknown_{i}')
        
        if not question:
            print(f"Skipping entry {i}: No question found")
            continue
        
        print(f"\nProcessing question {i+1}/{len(questions_data)} (ID: {question_id})")
        print(f"Question: {question[:100]}...")
        
        # Query the API
        response = query_deepseek_r1(question, question_entry)
        
        if response:
            response['question_index'] = i
            responses.append(response)
            print(f"✓ Successfully processed question {i+1}")
        else:
            failed_queries.append({
                'index': i,
                'question_id': question_id,
                'question': question
            })
            print(f"✗ Failed to process question {i+1}")
        
        # Add delay to respect rate limits
        time.sleep(2)
        
        # Save progress every 10 questions
        if (i + 1) % 10 == 0:
            temp_file = f"forecasting_attribute_analysis_responses_temp_{i+1}.json"
            save_responses(responses, temp_file)
            print(f"Saved progress to {temp_file}")
    
    # Save final results
    output_file = "forecasting_attribute_analysis_responses.json"
    save_responses(responses, output_file)
    
    # Summary
    print(f"\n=== SUMMARY ===")
    print(f"Total questions: {len(questions_data)}")
    print(f"Successful queries: {len(responses)}")
    print(f"Failed queries: {len(failed_queries)}")
    print(f"Success rate: {len(responses)/len(questions_data)*100:.1f}%")
    
    if failed_queries:
        print(f"\nFailed questions:")
        for failure in failed_queries[:5]:  # Show first 5
            print(f"  Index {failure['index']}: ID {failure['question_id']}")
        if len(failed_queries) > 5:
            print(f"  ... and {len(failed_queries) - 5} more")
    
    print(f"\nResponses saved to: {output_file}")

if __name__ == "__main__":
    main()