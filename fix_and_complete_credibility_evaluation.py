#!/usr/bin/env python3
"""
Fix parsing for existing credibility evaluation responses and complete all 206 questions.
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
    
    # Extract Answer
    answer_match = re.search(r'(?:\*\*)?Answer(?:\*\*)?\s*:?\s*(Yes|No)', response_text, re.IGNORECASE)
    if answer_match:
        parsed["answer"] = answer_match.group(1).lower()
    
    # Extract Rationale
    rationale_match = re.search(r'(?:\*\*)?Rationale(?:\*\*)?\s*:?\s*(.*?)(?=(?:\*\*)?Confidence(?:\*\*)?|\n\n|$)', response_text, re.DOTALL | re.IGNORECASE)
    if rationale_match:
        rationale_text = rationale_match.group(1).strip()
        # Clean up formatting
        rationale_text = re.sub(r'\s+', ' ', rationale_text)
        parsed["rationale"] = rationale_text[:1000]  # Limit length
    
    # Extract Confidence
    confidence_match = re.search(r'(?:\*\*)?Confidence(?:\*\*)?\s*:?\s*([0-9]*\.?[0-9]+)', response_text, re.IGNORECASE)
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

def fix_existing_responses():
    """Fix parsing for existing response files."""
    files_to_fix = []
    
    # Check for existing files
    models_dir = "Models/DeepSeek-R1"
    if os.path.exists(models_dir):
        for filename in os.listdir(models_dir):
            if filename.startswith("credibility_evaluation") and filename.endswith(".json"):
                files_to_fix.append(os.path.join(models_dir, filename))
    
    for file_path in files_to_fix:
        print(f"Fixing parsing for: {file_path}")
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # Check if it's a single response or list of responses
            if isinstance(data, list):
                # Multiple responses
                fixed_count = 0
                for item in data:
                    if "response" in item and "raw_response" in item["response"]:
                        if (item["response"]["source_credibility"] is None or 
                            item["response"]["answer"] is None):
                            # Re-parse the response
                            new_parsed = improved_parse_response(item["response"]["raw_response"])
                            item["response"].update(new_parsed)
                            fixed_count += 1
                
                print(f"Fixed {fixed_count} responses in {file_path}")
                
            else:
                # Single response
                if "response" in data and "raw_response" in data["response"]:
                    if (data["response"]["source_credibility"] is None or 
                        data["response"]["answer"] is None):
                        # Re-parse the response
                        new_parsed = improved_parse_response(data["response"]["raw_response"])
                        data["response"].update(new_parsed)
                        print(f"Fixed response in {file_path}")
            
            # Save the fixed file
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
                
        except Exception as e:
            print(f"Error fixing {file_path}: {e}")

def process_all_questions():
    """Process all 206 questions with credibility evaluation."""
    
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
    
    # Check what questions we already have
    processed_ids = set()
    output_dir = "Models/DeepSeek-R1"
    os.makedirs(output_dir, exist_ok=True)
    
    # Check existing files for already processed questions
    for filename in os.listdir(output_dir):
        if filename.startswith("credibility_evaluation") and filename.endswith(".json"):
            try:
                with open(os.path.join(output_dir, filename), 'r', encoding='utf-8') as f:
                    existing_data = json.load(f)
                    if isinstance(existing_data, list):
                        for item in existing_data:
                            if "original_question_data" in item and "id" in item["original_question_data"]:
                                processed_ids.add(item["original_question_data"]["id"])
                    else:
                        if "original_question_data" in existing_data and "id" in existing_data["original_question_data"]:
                            processed_ids.add(existing_data["original_question_data"]["id"])
            except Exception as e:
                print(f"Error reading {filename}: {e}")
    
    print(f"Already processed {len(processed_ids)} questions")
    
    # Process remaining questions
    all_responses = []
    remaining_questions = [q for q in data if q['id'] not in processed_ids]
    
    print(f"Processing {len(remaining_questions)} remaining questions...")
    
    for i, question_data in enumerate(remaining_questions):
        print(f"\nProcessing question {i+1}/{len(remaining_questions)}: ID {question_data['id']}")
        print(f"Question: {question_data['question'][:100]}...")
        
        # Query the model
        response, prompt_used = query_deepseek_r1(
            question_data['question'],
            question_data['description_text'],
            client
        )
        
        if response is None:
            print(f"Failed to get response for question {question_data['id']}")
            continue
        
        # Parse the response with improved function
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
        
        all_responses.append(output)
        
        print(f"Answer: {parsed_response['answer']}")
        print(f"Confidence: {parsed_response['confidence']}")
        
        # Save progress every 10 questions
        if (i + 1) % 10 == 0:
            progress_file = os.path.join(output_dir, f"credibility_evaluation_progress_{i+1}.json")
            with open(progress_file, 'w', encoding='utf-8') as f:
                json.dump(all_responses, f, indent=2, ensure_ascii=False)
            print(f"Progress saved to {progress_file}")
        
        # Add delay to avoid rate limiting
        time.sleep(2)
    
    # Combine with existing responses
    final_responses = []
    
    # Add existing responses
    for filename in os.listdir(output_dir):
        if filename.startswith("credibility_evaluation") and filename.endswith(".json") and not filename.startswith("credibility_evaluation_all"):
            try:
                with open(os.path.join(output_dir, filename), 'r', encoding='utf-8') as f:
                    existing_data = json.load(f)
                    if isinstance(existing_data, list):
                        final_responses.extend(existing_data)
                    else:
                        final_responses.append(existing_data)
            except Exception as e:
                print(f"Error reading {filename}: {e}")
    
    # Add new responses
    final_responses.extend(all_responses)
    
    # Sort by question ID
    final_responses.sort(key=lambda x: x["original_question_data"]["id"])
    
    # Save final combined file
    final_file = os.path.join(output_dir, "credibility_evaluation_all_206_responses.json")
    with open(final_file, 'w', encoding='utf-8') as f:
        json.dump(final_responses, f, indent=2, ensure_ascii=False)
    
    print(f"\nCompleted! Final results saved to: {final_file}")
    print(f"Total questions processed: {len(final_responses)}")
    
    # Generate summary statistics
    successful_answers = sum(1 for r in final_responses if r["response"]["answer"] is not None)
    successful_confidence = sum(1 for r in final_responses if r["response"]["confidence"] is not None)
    
    print(f"Successfully parsed answers: {successful_answers}/{len(final_responses)}")
    print(f"Successfully parsed confidence: {successful_confidence}/{len(final_responses)}")

def main():
    """Main function."""
    print("=== Credibility Evaluation - Fix and Complete ===")
    
    # First, fix existing response files
    print("\n1. Fixing existing response files...")
    fix_existing_responses()
    
    # Then, process all remaining questions
    print("\n2. Processing all 206 questions...")
    process_all_questions()

if __name__ == "__main__":
    main()