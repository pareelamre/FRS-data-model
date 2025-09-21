#!/usr/bin/env python3
"""
Query DeepSeek-R1 with credibility evaluation prompt for forecasting questions.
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

def query_deepseek_r1(question, description, client):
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
        print("Sending request to DeepSeek-R1...")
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
        
        print("Response received successfully!")
        return response.choices[0].message.content, prompt
        
    except Exception as e:
        print(f"API request failed: {e}")
        print(f"Error type: {type(e)}")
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
        if line.startswith('- Source Credibility:'):
            parsed["source_credibility"] = line.replace('- Source Credibility:', '').strip()
        elif line.startswith('- Answer:'):
            answer = line.replace('- Answer:', '').strip().lower()
            parsed["answer"] = answer
        elif line.startswith('- Rationale:'):
            parsed["rationale"] = line.replace('- Rationale:', '').strip()
        elif line.startswith('- Confidence:'):
            conf_text = line.replace('- Confidence:', '').strip()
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
    """Main function to query DeepSeek-R1 for the Mickey Mouse copyright question."""
    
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
    
    # Find the Mickey Mouse copyright question (ID 8771)
    target_question = None
    for item in data:
        if item['id'] == 8771:
            target_question = item
            break
    
    if not target_question:
        print("Error: Mickey Mouse copyright question (ID 8771) not found!")
        return
    
    print(f"Found question: {target_question['question']}")
    print("Querying DeepSeek-R1...")
    
    # Query the model
    response, prompt_used = query_deepseek_r1(
        target_question['question'],
        target_question['description_text'],
        client
    )
    
    print(f"Response type: {type(response)}")
    print(f"Response is None: {response is None}")
    if response:
        print(f"Response length: {len(response)}")
        print(f"First 200 chars: {response[:200]}")
    
    if response is None:
        print("Failed to get response from DeepSeek-R1")
        return
    
    # Parse the response
    parsed_response = parse_response(response)
    
    # Create the output structure
    output = {
        "query_timestamp": datetime.now().isoformat(),
        "model": "deepseek-ai/DeepSeek-R1",
        "api_source": "SCADS.ai",
        "prompt_type": "credibility_evaluation",
        "prompt_used": prompt_used,
        "response": parsed_response,
        "original_question_data": target_question
    }
    
    # Create output directory if it doesn't exist
    output_dir = "Models/DeepSeek-R1"
    os.makedirs(output_dir, exist_ok=True)
    
    # Save the response
    output_file = os.path.join(output_dir, "credibility_evaluation_response.json")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    
    print(f"\nResponse saved to: {output_file}")
    print(f"\nParsed Response:")
    print(f"Source Credibility: {parsed_response['source_credibility']}")
    print(f"Answer: {parsed_response['answer']}")
    print(f"Rationale: {parsed_response['rationale']}")
    print(f"Confidence: {parsed_response['confidence']}")
    
    print(f"\nRaw Response:")
    print(f"{response}")

if __name__ == "__main__":
    main()