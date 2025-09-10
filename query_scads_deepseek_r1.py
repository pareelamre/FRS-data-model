#!/usr/bin/env python3
"""
Query DeepSeek-R1 via SCADS.ai for forecasting questions with rationales
Reads questions from forecasting_qa_news_after_2024_filtered.json
Stores responses in Models/DeepSeek-R1/ directory
"""

import json
import os
import time
from datetime import datetime
from openai import OpenAI

def load_forecasting_data():
    """Load the filtered forecasting questions"""
    with open('forecasting_qa_news_after_2024_filtered.json', 'r', encoding='utf-8') as f:
        return json.load(f)

def create_output_directory():
    """Create output directory if it doesn't exist"""
    output_dir = "Models/DeepSeek-R1"
    os.makedirs(output_dir, exist_ok=True)
    return output_dir

def format_question_prompt(question_data):
    """Format the question for DeepSeek-R1"""
    question = question_data.get('question', '')
    description = question_data.get('description_text', '')
    resolution_criteria = question_data.get('resolution_criteria_text', '')
    actual_answer = question_data.get('answer', 'unknown')
    
    prompt = f"""Please analyze this forecasting question and provide your answer with detailed rationale.

Question: {question}

Description: {description}

Resolution Criteria: {resolution_criteria}

The actual answer was: {actual_answer}

Please provide your response in the following JSON format:
{{
    "question_id": {question_data.get('id', 'unknown')},
    "question": "{question}",
    "predicted_answer": "yes/no/uncertain",
    "confidence": "0.0-1.0",
    "rationale": "Your detailed reasoning for this prediction",
    "key_factors": ["factor1", "factor2", "factor3"],
    "reasoning_steps": [
        "Step 1: ...",
        "Step 2: ...",
        "Step 3: ..."
    ],
    "actual_answer": "{actual_answer}",
    "analysis": "How well does your prediction match the actual outcome and why?"
}}

Focus on providing clear reasoning that explains your prediction process and analyze how your reasoning compares to the actual outcome."""

    return prompt

def query_deepseek_r1(client, prompt):
    """Query DeepSeek-R1 with retry logic"""
    max_retries = 3
    
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model="deepseek-ai/DeepSeek-R1",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.7,
                max_tokens=2000
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            print(f"Attempt {attempt + 1} failed: {e}")
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)  # Exponential backoff
            else:
                raise e

def parse_json_response(response_text):
    """Try to extract JSON from the response"""
    try:
        # Try to find JSON in the response
        start_idx = response_text.find('{')
        end_idx = response_text.rfind('}') + 1
        
        if start_idx != -1 and end_idx != 0:
            json_str = response_text[start_idx:end_idx]
            return json.loads(json_str)
        else:
            # If no JSON found, create a structured response
            return {
                "error": "No JSON found in response",
                "raw_response": response_text
            }
    except json.JSONDecodeError as e:
        return {
            "error": f"JSON decode error: {e}",
            "raw_response": response_text
        }

def save_progress(results, output_dir, filename="scads_deepseek_r1_responses.json"):
    """Save current progress to file"""
    filepath = os.path.join(output_dir, filename)
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    return filepath

def load_existing_progress(output_dir, filename="scads_deepseek_r1_responses.json"):
    """Load existing progress to resume processing"""
    filepath = os.path.join(output_dir, filename)
    if os.path.exists(filepath):
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                existing_results = json.load(f)
            processed_ids = {result['original_question_data']['id'] for result in existing_results if 'original_question_data' in result}
            return existing_results, processed_ids
        except Exception as e:
            print(f"Error loading existing progress: {e}")
            return [], set()
    return [], set()

def main():
    print("DeepSeek-R1 Forecasting Question Analysis via SCADS.ai")
    print("=" * 60)
    
    # Initialize OpenAI client for SCADS.ai
    client = OpenAI(
        base_url="https://llm.scads.ai/v1",
        api_key="sk-992ZHrtsP8xs-Yzf6Vy98A"
    )
    
    # Load data and create output directory
    print("Loading forecasting data...")
    questions = load_forecasting_data()
    output_dir = create_output_directory()
    
    # Load existing progress
    existing_results, processed_ids = load_existing_progress(output_dir)
    
    # Filter out already processed questions
    remaining_questions = [q for q in questions if q.get('id') not in processed_ids]
    
    print(f"Found {len(questions)} total questions")
    print(f"Already processed: {len(processed_ids)}")
    print(f"Remaining to process: {len(remaining_questions)}")
    print(f"Output directory: {output_dir}")
    
    if not remaining_questions:
        print("All questions have already been processed!")
        return existing_results
    
    # Process questions
    results = existing_results.copy()
    start_time = time.time()
    
    for i, question_data in enumerate(remaining_questions):
        try:
            print(f"\nProcessing question {i+1}/{len(remaining_questions)}")
            print(f"ID: {question_data.get('id', 'unknown')}")
            print(f"Question: {question_data.get('question', '')[:100]}...")
            
            # Format prompt
            prompt = format_question_prompt(question_data)
            
            # Query DeepSeek-R1
            print("Querying DeepSeek-R1...")
            response = query_deepseek_r1(client, prompt)
            
            # Parse response
            parsed_response = parse_json_response(response)
            
            # Add metadata
            result = {
                "query_timestamp": datetime.now().isoformat(),
                "question_index": len(processed_ids) + i,
                "model": "deepseek-ai/DeepSeek-R1",
                "api_source": "SCADS.ai",
                "response": parsed_response,
                "original_question_data": question_data
            }
            
            results.append(result)
            
            # Save progress every 5 questions
            if (i + 1) % 5 == 0:
                save_path = save_progress(results, output_dir)
                print(f"Progress saved to: {save_path}")
            
            # Rate limiting
            time.sleep(2)
            
        except Exception as e:
            print(f"Error processing question {i+1}: {e}")
            error_result = {
                "query_timestamp": datetime.now().isoformat(),
                "question_index": len(processed_ids) + i,
                "model": "deepseek-ai/DeepSeek-R1",
                "api_source": "SCADS.ai",
                "error": str(e),
                "original_question_data": question_data
            }
            results.append(error_result)
    
    # Final save
    final_path = save_progress(results, output_dir)
    
    # Summary
    elapsed_time = time.time() - start_time
    successful_queries = len([r for r in results if "error" not in r])
    
    print(f"\n" + "=" * 60)
    print("Processing Complete!")
    print(f"Total questions processed: {len(results)}")
    print(f"Successful queries: {successful_queries}")
    print(f"Failed queries: {len(results) - successful_queries}")
    print(f"Time elapsed: {elapsed_time:.2f} seconds")
    print(f"Final results saved to: {final_path}")
    
    return results

if __name__ == "__main__":
    results = main()
