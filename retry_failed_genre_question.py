#!/usr/bin/env python3
"""
Retry the failed question from genre analysis
"""

import json
import time
from datetime import datetime
from typing import Dict, Any, List
import os
from openai import OpenAI

# SCADS API configuration
API_KEY = "sk-992ZHrtsP8xs-Yzf6Vy98A"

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

def main():
    print("=== RETRYING FAILED QUESTION (ID 20334) ===")
    
    # Load the specific question
    with open("forecasting_qa_news_after_2024_filtered.json", 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Find question ID 20334
    failed_question = None
    for i, question_entry in enumerate(data):
        if question_entry.get('id') == 20334:
            failed_question = question_entry
            question_index = i
            break
    
    if not failed_question:
        print("Question ID 20334 not found!")
        return
    
    question = failed_question.get('question', '')
    print(f"Found question: {question[:100]}...")
    
    # Query the API
    response = query_deepseek_r1(question, failed_question)
    
    if response:
        response['question_index'] = question_index
        
        # Load existing responses
        try:
            with open("Models/DeepSeek-R1/genre_analysis_responses.json", 'r', encoding='utf-8') as f:
                existing_responses = json.load(f)
        except:
            existing_responses = []
        
        # Add the new response
        existing_responses.append(response)
        
        # Save updated responses
        with open("Models/DeepSeek-R1/genre_analysis_responses.json", 'w', encoding='utf-8') as f:
            json.dump(existing_responses, f, indent=2, ensure_ascii=False)
        
        print(f"✓ Successfully processed failed question!")
        print(f"  Answer: {response['response'].get('parsed_answer', 'N/A')}")
        print(f"  Confidence: {response['response'].get('parsed_confidence', 'N/A')}")
        print(f"  Reasoning Type: {response['response'].get('reasoning_type', 'N/A')[:60]}...")
        print(f"Total responses now: {len(existing_responses)}")
    else:
        print("✗ Failed again to process the question")

if __name__ == "__main__":
    main()