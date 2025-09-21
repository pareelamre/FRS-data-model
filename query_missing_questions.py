#!/usr/bin/env python3
"""
Query the 25 missing questions to complete the credibility evaluation dataset.
"""

import json
import time
from datetime import datetime
import os
import re
from openai import OpenAI

def load_api_key():
    """Load API key from file."""
    try:
        with open('apiKey.txt', 'r') as f:
            return f.read().strip()
    except FileNotFoundError:
        print("Error: apiKey.txt file not found!")
        return None

def improved_parse_response(response_text):
    """Improved parsing function to handle different response formats."""
    if not response_text:
        return {
            "source_credibility": None,
            "answer": None,
            "rationale": None,
            "confidence": None,
            "raw_response": response_text
        }
    
    parsed = {
        "source_credibility": None,
        "answer": None,
        "rationale": None,
        "confidence": None,
        "raw_response": response_text
    }
    
    # Extract Source Credibility - handle both formats
    source_match = re.search(r'(?:\*\*)?Source Credibility(?:\*\*)?\s*:?\s*(.*?)(?=(?:\*\*)?Answer(?:\*\*)?|\n\n|$)', response_text, re.DOTALL | re.IGNORECASE)
    if source_match:
        source_text = source_match.group(1).strip()
        # Clean up formatting
        source_text = re.sub(r'\n\s*-\s*', '; ', source_text)
        source_text = re.sub(r'\s+', ' ', source_text)
        parsed["source_credibility"] = source_text[:500]  # Limit length
    
    # Extract Answer - look for **No** or **Yes** format as well
    answer_match = re.search(r'(?:\*\*)?Answer(?:\*\*)?\s*:?\s*(?:\*\*)?(Yes|No)(?:\*\*)?', response_text, re.IGNORECASE)
    if answer_match:
        parsed["answer"] = answer_match.group(1).lower()
    
    # Extract Rationale
    rationale_match = re.search(r'(?:\*\*)?Rationale(?:\*\*)?\s*:?\s*(.*?)(?=(?:\*\*)?Confidence(?:\*\*)?|\n\n|$)', response_text, re.DOTALL | re.IGNORECASE)
    if rationale_match:
        rationale_text = rationale_match.group(1).strip()
        # Clean up formatting and remove trailing dashes
        rationale_text = re.sub(r'\s+', ' ', rationale_text)
        rationale_text = rationale_text.rstrip(' -')  # Remove trailing dashes
        parsed["rationale"] = rationale_text[:1000]  # Limit length
    
    # Extract Confidence - look for **0.75** format as well
    confidence_match = re.search(r'(?:\*\*)?Confidence(?:\*\*)?\s*:?\s*(?:\*\*)?((?:[0-9]*\.?[0-9]+))(?:\*\*)?', response_text, re.IGNORECASE)
    if confidence_match:
        try:
            conf_val = float(confidence_match.group(1))
            # Handle confidence values > 1.0 (assume they're percentages)
            if conf_val > 1.0:
                conf_val = conf_val / 100.0
            parsed["confidence"] = conf_val
        except (ValueError, AttributeError):
            parsed["confidence"] = None
    
    return parsed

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
        print(f"Querying DeepSeek-R1...")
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
        
        return response.choices[0].message.content, prompt
        
    except Exception as e:
        print(f"API request failed: {e}")
        return None, prompt

def query_missing_questions():
    """Query the missing 25 questions."""
    
    # Missing question IDs
    missing_ids = [8139, 8148, 8539, 8588, 12457, 13809, 14181, 14450, 15651, 16327, 16411, 17660, 17989, 18047, 18857, 19741, 20218, 20334, 20919, 21005, 21109, 21488, 25753, 25874, 25954]
    
    print(f"Querying {len(missing_ids)} missing questions...")
    
    # Load API key
    api_key = load_api_key()
    if not api_key:
        return
    
    # Initialize OpenAI client for SCADS.ai
    client = OpenAI(
        api_key=api_key,
        base_url="https://llm.scads.ai/v1"
    )
    
    # Load the original dataset to get question details
    with open('forecasting_qa_news_after_2024_filtered.json', 'r', encoding='utf-8') as f:
        original_data = json.load(f)
    
    # Create a lookup for questions by ID
    questions_by_id = {q['id']: q for q in original_data}
    
    # Process missing questions
    new_responses = []
    
    for i, question_id in enumerate(missing_ids):
        if question_id not in questions_by_id:
            print(f"Warning: Question ID {question_id} not found in original dataset")
            continue
            
        question_data = questions_by_id[question_id]
        
        print(f"\nProcessing missing question {i+1}/{len(missing_ids)}: ID {question_id}")
        print(f"Question: {question_data['question'][:100]}...")
        
        # Query the model
        response, prompt_used = query_deepseek_r1(
            question_data['question'],
            question_data['description_text'],
            client
        )
        
        if response is None:
            print(f"Failed to get response for question {question_id}")
            continue
        
        # Parse the response
        parsed_response = improved_parse_response(response)
        
        # Create the output structure
        output = {
            "query_timestamp": datetime.now().isoformat(),
            "model": "deepseek-ai/DeepSeek-R1",
            "api_source": "SCADS.ai",
            "prompt_type": "credibility_evaluation",
            "prompt_used": prompt_used,
            "response": parsed_response,
            "original_question_data": question_data,
            "question_index": i
        }
        
        new_responses.append(output)
        
        print(f"Answer: {parsed_response['answer']}")
        print(f"Confidence: {parsed_response['confidence']}")
        
        # Add delay to avoid rate limiting
        time.sleep(2)
    
    # Save the new responses
    output_dir = "Models/DeepSeek-R1"
    missing_file = os.path.join(output_dir, "credibility_evaluation_missing_25.json")
    
    with open(missing_file, 'w', encoding='utf-8') as f:
        json.dump(new_responses, f, indent=2, ensure_ascii=False)
    
    print(f"\n✅ Missing responses saved to: {missing_file}")
    print(f"Successfully queried {len(new_responses)}/{len(missing_ids)} missing questions")
    
    # Now combine with the cleaned data to create the complete dataset
    clean_file = "Models/DeepSeek-R1/credibility_evaluation_206_cleaned.json"
    if os.path.exists(clean_file):
        with open(clean_file, 'r', encoding='utf-8') as f:
            existing_responses = json.load(f)
        
        # Combine the responses
        all_responses = existing_responses + new_responses
        
        # Sort by question ID
        all_responses.sort(key=lambda x: x["original_question_data"]["id"])
        
        # Save the complete dataset
        complete_file = os.path.join(output_dir, "credibility_evaluation_complete_206.json")
        with open(complete_file, 'w', encoding='utf-8') as f:
            json.dump(all_responses, f, indent=2, ensure_ascii=False)
        
        print(f"\n✅ Complete dataset saved to: {complete_file}")
        print(f"Total responses: {len(all_responses)}")
        
        # Final verification
        response_ids = set(r["original_question_data"]["id"] for r in all_responses)
        original_ids = set(q['id'] for q in original_data)
        
        if len(all_responses) == 206 and response_ids == original_ids:
            print("🎉 Perfect! Complete dataset with all 206 unique questions")
        else:
            print(f"⚠️  Issue: {len(all_responses)} responses, missing: {original_ids - response_ids}")

def main():
    """Main function."""
    print("=== Query Missing Questions ===")
    query_missing_questions()

if __name__ == "__main__":
    main()