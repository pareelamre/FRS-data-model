#!/usr/bin/env python3
"""
Re-query failed questions from DeepSeek-R1 resolution-aligned responses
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

def load_processed_responses():
    """Load processed responses to find error entries"""
    with open('Models/DeepSeek-R1-ResolutionAligned/resolution_aligned_responses.json', 'r', encoding='utf-8') as f:
        return json.load(f)

def format_resolution_aligned_prompt(question_data):
    """Format the question for DeepSeek-R1 with explicit resolution criteria alignment"""
    question = question_data.get('question', '')
    description = question_data.get('description_text', '')
    resolution_criteria = question_data.get('resolution_criteria_text', '')
    actual_answer = question_data.get('answer', 'unknown')
    
    prompt = f"""You are a forecasting expert analyzing a binary prediction question. Your task is to predict the outcome while explicitly considering the resolution criteria.

**Question:** {question}

**Background:** {description}

**Resolution Criteria:** {resolution_criteria}

**Actual Outcome:** {actual_answer}

Please provide your prediction by carefully considering how the resolution criteria would be applied. Think step-by-step about:
1. What specific conditions must be met according to the resolution criteria
2. What evidence or reporting would be required
3. How likely those conditions are to be satisfied

Respond in this exact JSON format:
{{
    "answer": "yes/no/uncertain", 
    "confidence": 0.0-1.0,
    "rationale": "Your detailed reasoning that explicitly references the resolution criteria and explains how you arrived at your prediction"
}}

Focus on the resolution criteria when making your prediction."""

    return prompt

def query_deepseek_r1(client, prompt):
    """Query DeepSeek-R1 with retry logic"""
    max_retries = 5
    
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
            parsed = json.loads(json_str)
            return parsed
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

def main():
    print("Re-querying Failed Questions - DeepSeek-R1 Resolution-Aligned")
    print("=" * 70)
    
    # Initialize OpenAI client for SCADS.ai
    client = OpenAI(
        base_url="https://llm.scads.ai/v1",
        api_key="sk-992ZHrtsP8xs-Yzf6Vy98A"
    )
    
    # Load data
    questions = load_forecasting_data()
    processed_responses = load_processed_responses()
    
    # Create lookup for questions by ID
    questions_by_id = {q['id']: q for q in questions}
    
    # Find error entries that need re-querying
    error_entries = []
    for i, entry in enumerate(processed_responses):
        if 'error' in entry or entry.get('predicted_answer') == 'error':
            question_id = entry.get('question_id')
            if question_id and question_id in questions_by_id:
                error_entries.append((i, question_id, entry))
    
    print(f"Found {len(error_entries)} error entries to re-query")
    
    if not error_entries:
        print("No error entries found!")
        return
    
    # Process each error entry
    successful_fixes = 0
    
    for idx, question_id, original_entry in error_entries:
        question_data = questions_by_id[question_id]
        
        print(f"\nRe-querying Index {idx}, Question ID {question_id}")
        print(f"Question: {question_data.get('question', '')[:80]}...")
        
        try:
            # Format prompt
            prompt = format_resolution_aligned_prompt(question_data)
            
            # Query DeepSeek-R1
            print("Querying DeepSeek-R1...")
            response = query_deepseek_r1(client, prompt)
            
            # Parse response
            parsed_response = parse_json_response(response)
            
            if "error" not in parsed_response:
                # Update the entry with new response
                new_entry = {
                    "question_id": question_id,
                    "predicted_answer": parsed_response.get("answer", "uncertain"),
                    "confidence": parsed_response.get("confidence", 0.5),
                    "rationale": parsed_response.get("rationale", ""),
                    "prompt_variant": "resolution_alignment",
                    "query_timestamp": datetime.now().isoformat(),
                    "model": "deepseek-ai/DeepSeek-R1",
                    "api_source": "SCADS.ai",
                    "raw_response": response,
                    "parsed_json": parsed_response,
                    "original_question": question_data.get('question', ''),
                    "ground_truth": question_data.get('answer', 'unknown'),
                    "resolution_criteria": question_data.get('resolution_criteria_text', '')
                }
                
                # Replace the error entry
                processed_responses[idx] = new_entry
                successful_fixes += 1
                print(f"✓ Successfully fixed entry {idx}")
                
            else:
                print(f"✗ Still getting error: {parsed_response.get('error', 'Unknown error')}")
            
            # Rate limiting
            time.sleep(3)
            
        except Exception as e:
            print(f"✗ Error processing question {question_id}: {e}")
    
    # Save updated responses
    if successful_fixes > 0:
        output_path = 'Models/DeepSeek-R1-ResolutionAligned/resolution_aligned_responses.json'
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(processed_responses, f, indent=2, ensure_ascii=False)
        
        print(f"\n" + "=" * 70)
        print(f"Re-querying Complete!")
        print(f"Successfully fixed: {successful_fixes}/{len(error_entries)} entries")
        print(f"Updated responses saved to: {output_path}")
    else:
        print("\nNo entries were successfully fixed.")

if __name__ == "__main__":
    main()
