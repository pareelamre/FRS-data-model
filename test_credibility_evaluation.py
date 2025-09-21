#!/usr/bin/env python3
"""
Test script to query first 5 questions with credibility evaluation prompt.
"""

import json
import time
from datetime import datetime
import os
from openai import OpenAI

def load_api_key():
    """Load API key from file."""
    try:
        with open('apiKey.txt', 'r') as f:
            return f.read().strip()
    except FileNotFoundError:
        print("Error: apiKey.txt file not found!")
        return None

def query_deepseek_r1(question, description, client, question_id):
    """Query DeepSeek-R1 with credibility evaluation prompt."""
    
    # Create the credibility evaluation prompt
    prompt = f"""{question}
When answering, evaluate the credibility of the main sources or actors involved (high, medium, low).
Then give Yes/No, rationale, and confidence.

Please provide your response in the following format:
- Source Credibility: [High/Medium/Low and brief explanation]
- Answer: [Yes/No]
- Rationale: [Your reasoning]
- Confidence: [0.0-1.0]

Context: {description}"""

    try:
        print(f"Sending request for question {question_id}...")
        response = client.chat.completions.create(
            model="deepseek-ai/DeepSeek-R1",
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.1,
            max_tokens=1000
        )
        
        print(f"Received response for question {question_id}")
        return response.choices[0].message.content, prompt
        
    except Exception as e:
        print(f"API request failed for question {question_id}: {e}")
        return None, prompt

def parse_response(response_text):
    """Parse the structured response from DeepSeek-R1."""
    if not response_text:
        return None
    
    parsed = {
        "source_credibility": None,
        "answer": None,
        "rationale": None,
        "confidence": None,
        "raw_response": response_text
    }
    
    lines = response_text.strip().split('\n')
    
    for line in lines:
        line = line.strip()
        if line.startswith('- Source Credibility:') or line.startswith('**Source Credibility**:'):
            parsed["source_credibility"] = line.replace('- Source Credibility:', '').replace('**Source Credibility**:', '').strip()
        elif line.startswith('- Answer:') or line.startswith('**Answer**:'):
            answer = line.replace('- Answer:', '').replace('**Answer**:', '').strip().lower()
            parsed["answer"] = answer
        elif line.startswith('- Rationale:') or line.startswith('**Rationale**:'):
            parsed["rationale"] = line.replace('- Rationale:', '').replace('**Rationale**:', '').strip()
        elif line.startswith('- Confidence:') or line.startswith('**Confidence**:'):
            conf_text = line.replace('- Confidence:', '').replace('**Confidence**:', '').strip()
            try:
                # Extract just the number, handling various formats
                import re
                conf_match = re.search(r'(\d+\.?\d*)', conf_text)
                if conf_match:
                    conf_val = float(conf_match.group(1))
                    # Handle confidence values > 1.0 (assume they're percentages)
                    if conf_val > 1.0:
                        conf_val = conf_val / 100.0
                    parsed["confidence"] = conf_val
            except (ValueError, AttributeError):
                parsed["confidence"] = None
    
    return parsed

def main():
    """Test function to query first 5 questions."""
    
    # Load API key
    api_key = load_api_key()
    if not api_key:
        return
    
    # Initialize OpenAI client for SCADS.ai
    client = OpenAI(
        api_key=api_key,
        base_url="https://llm.scads.ai/v1"
    )
    
    # Load the forecasting dataset
    try:
        with open('forecasting_qa_news_after_2024_filtered.json', 'r', encoding='utf-8') as f:
            data = json.load(f)
    except FileNotFoundError:
        print("Error: forecasting_qa_news_after_2024_filtered.json not found!")
        return
    
    print(f"Loaded {len(data)} questions from dataset")
    print("Testing with first 5 questions...")
    
    # Create output directory if it doesn't exist
    output_dir = "Models/DeepSeek-R1"
    os.makedirs(output_dir, exist_ok=True)
    
    results = []
    
    # Process first 5 questions
    for i in range(min(5, len(data))):
        question_data = data[i]
        question_id = question_data['id']
        
        print(f"\nProcessing question {i+1}/5 (ID: {question_id})")
        print(f"Question: {question_data['question']}")
        
        # Query the model
        response, prompt_used = query_deepseek_r1(
            question_data['question'],
            question_data['description_text'],
            client,
            question_id
        )
        
        if response is None:
            print(f"Failed to get response for question {question_id}")
            continue
        
        # Parse the response
        parsed_response = parse_response(response)
        
        # Create the output structure
        result = {
            "query_timestamp": datetime.now().isoformat(),
            "model": "deepseek-ai/DeepSeek-R1",
            "api_source": "SCADS.ai",
            "prompt_type": "credibility_evaluation",
            "prompt_used": prompt_used,
            "response": parsed_response,
            "original_question_data": question_data,
            "question_index": i
        }
        
        results.append(result)
        
        print(f"Answer: {parsed_response.get('answer') if parsed_response else 'Failed to parse'}")
        print(f"Confidence: {parsed_response.get('confidence') if parsed_response else 'Failed to parse'}")
        
        # Small delay
        time.sleep(0.5)
    
    # Save test results
    output_file = os.path.join(output_dir, "credibility_evaluation_test_5.json")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\nTest completed! Processed {len(results)} questions.")
    print(f"Results saved to: {output_file}")

if __name__ == "__main__":
    main()