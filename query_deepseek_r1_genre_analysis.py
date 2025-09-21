#!/usr/bin/env python3
"""
Query DeepSeek-R1 for forecasting questions with genre-based reasoning analysis
Format: Genre classification (speculation/stated plan/expert forecast/past trend), Yes/No, rationale, confidence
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

def create_genre_prompt(question: str) -> str:
    """Create the genre-based prompt"""
    return f"""{question}
When answering, indicate if your reasoning is based mainly on: (a) speculation, (b) a stated plan, (c) an expert forecast, or (d) past trend.
Then give Yes/No, rationale, and confidence.

Please provide your response in the following format:
- Reasoning Type: [a) speculation / b) stated plan / c) expert forecast / d) past trend and brief explanation]
- Answer: [Yes/No]
- Rationale: [Your reasoning]
- Confidence: [0.0-1.0]"""

def parse_response(raw_response: str) -> Dict[str, Any]:
    """Parse the structured response from DeepSeek-R1"""
    parsed = {
        "reasoning_type": None,
        "answer": None,
        "rationale": None,
        "confidence": None,
        "raw_response": raw_response
    }
    
    # Handle case where raw_response is None or empty
    if not raw_response:
        return parsed
    
    lines = raw_response.strip().split('\n')
    
    for line in lines:
        line = line.strip()
        
        # Parse reasoning type
        if line.startswith('- Reasoning Type:') or line.startswith('**Reasoning Type:**'):
            parsed["reasoning_type"] = line.split(':', 1)[1].strip().lstrip('*').rstrip('*').strip()
        
        # Parse answer
        elif line.startswith('- Answer:') or line.startswith('**Answer:**'):
            answer_text = line.split(':', 1)[1].strip().lstrip('*').rstrip('*').strip().lower()
            if 'yes' in answer_text:
                parsed["answer"] = "Yes"
                parsed["parsed_answer"] = "yes"
            elif 'no' in answer_text:
                parsed["answer"] = "No"  
                parsed["parsed_answer"] = "no"
        
        # Parse rationale
        elif line.startswith('- Rationale:') or line.startswith('**Rationale:**'):
            parsed["rationale"] = line.split(':', 1)[1].strip().lstrip('*').rstrip('*').strip()
        
        # Parse confidence
        elif line.startswith('- Confidence:') or line.startswith('**Confidence:**'):
            confidence_text = line.split(':', 1)[1].strip().lstrip('*').rstrip('*').strip()
            try:
                # Extract number from confidence text
                confidence_str = ''.join(c for c in confidence_text if c.isdigit() or c == '.')
                parsed["confidence"] = confidence_str
                parsed["parsed_confidence"] = float(confidence_str)
            except:
                parsed["confidence"] = confidence_text
                parsed["parsed_confidence"] = None
    
    return parsed

def query_deepseek_r1(question: str, question_data: Dict[str, Any]) -> Dict[str, Any]:
    """Query DeepSeek-R1 via SCADS API using OpenAI client"""
    
    # Initialize OpenAI client for SCADS.ai
    client = OpenAI(
        api_key=API_KEY,
        base_url="https://llm.scads.ai/v1"
    )
    
    prompt = create_genre_prompt(question)
    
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
            
            # Check if content is valid
            if content is None:
                print(f"API returned None content")
                return None
            
            # Parse the structured response
            parsed_response = parse_response(content)
            
            return {
                "query_timestamp": datetime.now().isoformat(),
                "model": "deepseek-ai/DeepSeek-R1",
                "api_source": "SCADS.ai",
                "prompt_type": "genre_analysis",
                "prompt_used": prompt,
                "response": parsed_response,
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
        # Ensure the Models/DeepSeek-R1 directory exists
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(responses, f, indent=2, ensure_ascii=False)
        print(f"Saved {len(responses)} responses to {output_file}")
    except Exception as e:
        print(f"Error saving responses: {e}")

def main():
    print("=== QUERYING DEEPSEEK-R1 FOR FORECASTING WITH GENRE ANALYSIS ===")
    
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
            
            # Show parsed answer for verification
            if response['response'].get('parsed_answer') and response['response'].get('parsed_confidence'):
                print(f"  Answer: {response['response']['parsed_answer']}, Confidence: {response['response']['parsed_confidence']}")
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
            temp_file = f"Models/DeepSeek-R1/genre_analysis_responses_temp_{i+1}.json"
            save_responses(responses, temp_file)
            print(f"Saved progress to {temp_file}")
    
    # Save final results
    output_file = "Models/DeepSeek-R1/genre_analysis_responses.json"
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