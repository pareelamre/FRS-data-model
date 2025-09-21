#!/usr/bin/env python3
"""
Query the remaining missing questions with retry logic to complete all 206 questions.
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
        answer_text = answer_match.group(1).strip('*').lower()
        parsed["answer"] = answer_text
    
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

def query_deepseek_r1_with_retry(question, description, client, max_retries=3):
    """Query DeepSeek-R1 with retry logic."""
    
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

    for attempt in range(max_retries):
        try:
            print(f"  Attempt {attempt + 1}/{max_retries}...")
            response = client.chat.completions.create(
                model="deepseek-ai/DeepSeek-R1",
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.1,
                max_tokens=1000,
                timeout=30  # 30 second timeout
            )
            
            return response.choices[0].message.content, prompt
            
        except Exception as e:
            print(f"  Attempt {attempt + 1} failed: {e}")
            if attempt < max_retries - 1:
                print(f"  Waiting 5 seconds before retry...")
                time.sleep(5)
            else:
                print(f"  All attempts failed for this question")
                return None, prompt

def complete_missing_questions():
    """Complete the remaining missing questions."""
    
    # Check what we currently have
    complete_file = "Models/DeepSeek-R1/credibility_evaluation_complete_206.json"
    
    if os.path.exists(complete_file):
        with open(complete_file, 'r', encoding='utf-8') as f:
            current_data = json.load(f)
        print(f"Current dataset has {len(current_data)} responses")
    else:
        print("No complete file found, starting fresh...")
        current_data = []
    
    # Get the IDs we already have
    existing_ids = set()
    if current_data:
        for item in current_data:
            if "original_question_data" in item and "id" in item["original_question_data"]:
                existing_ids.add(item["original_question_data"]["id"])
    
    print(f"Already have responses for {len(existing_ids)} questions")
    
    # Load the original dataset to find missing questions
    with open('forecasting_qa_news_after_2024_filtered.json', 'r', encoding='utf-8') as f:
        original_data = json.load(f)
    
    all_question_ids = set(q['id'] for q in original_data)
    missing_ids = all_question_ids - existing_ids
    
    print(f"Missing {len(missing_ids)} questions: {sorted(missing_ids)}")
    
    if not missing_ids:
        print("✅ All 206 questions already have responses!")
        return
    
    # Load API key
    api_key = load_api_key()
    if not api_key:
        return
    
    # Initialize OpenAI client for SCADS.ai
    client = OpenAI(
        api_key=api_key,
        base_url="https://llm.scads.ai/v1"
    )
    
    # Create a lookup for questions by ID
    questions_by_id = {q['id']: q for q in original_data}
    
    # Process missing questions with retry
    new_responses = []
    successful_queries = 0
    
    for i, question_id in enumerate(sorted(missing_ids)):
        if question_id not in questions_by_id:
            print(f"Warning: Question ID {question_id} not found in original dataset")
            continue
            
        question_data = questions_by_id[question_id]
        
        print(f"\nProcessing missing question {i+1}/{len(missing_ids)}: ID {question_id}")
        print(f"Question: {question_data['question'][:100]}...")
        
        # Query the model with retry logic
        response, prompt_used = query_deepseek_r1_with_retry(
            question_data['question'],
            question_data['description_text'],
            client,
            max_retries=3
        )
        
        if response is None:
            print(f"❌ Failed to get response for question {question_id} after all retries")
            continue
        
        successful_queries += 1
        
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
            "question_index": i,
            "predicted_answer": parsed_response["answer"],
            "predicted_confidence": parsed_response["confidence"],
            "ground_truth_answer": question_data["answer"]
        }
        
        new_responses.append(output)
        
        print(f"✅ Answer: {parsed_response['answer']}, Confidence: {parsed_response['confidence']}")
        
        # Add longer delay to avoid rate limiting
        time.sleep(3)
    
    print(f"\n📊 Query Results:")
    print(f"Attempted: {len(missing_ids)} questions")
    print(f"Successful: {successful_queries} questions")
    print(f"Failed: {len(missing_ids) - successful_queries} questions")
    
    if new_responses:
        # Save the new responses
        output_dir = "Models/DeepSeek-R1"
        new_missing_file = os.path.join(output_dir, f"credibility_evaluation_missing_retry_{len(new_responses)}.json")
        
        with open(new_missing_file, 'w', encoding='utf-8') as f:
            json.dump(new_responses, f, indent=2, ensure_ascii=False)
        
        print(f"\n✅ New responses saved to: {new_missing_file}")
        
        # Combine with existing data
        all_responses = current_data + new_responses
        
        # Remove any duplicates based on question ID
        seen_ids = set()
        unique_responses = []
        for item in all_responses:
            question_id = item["original_question_data"]["id"]
            if question_id not in seen_ids:
                seen_ids.add(question_id)
                unique_responses.append(item)
        
        # Sort by question ID
        unique_responses.sort(key=lambda x: x["original_question_data"]["id"])
        
        # Save the complete dataset
        final_complete_file = os.path.join(output_dir, "credibility_evaluation_final_complete.json")
        with open(final_complete_file, 'w', encoding='utf-8') as f:
            json.dump(unique_responses, f, indent=2, ensure_ascii=False)
        
        print(f"\n🎉 Final complete dataset saved to: {final_complete_file}")
        print(f"Total unique responses: {len(unique_responses)}")
        
        # Final verification
        final_ids = set(r["original_question_data"]["id"] for r in unique_responses)
        still_missing = all_question_ids - final_ids
        
        if len(unique_responses) == 206 and not still_missing:
            print("🎉 Perfect! Complete dataset with all 206 unique questions!")
        else:
            print(f"⚠️  Still missing {len(still_missing)} questions: {sorted(still_missing)}")
    
    else:
        print("❌ No new responses were successfully obtained")

def main():
    """Main function."""
    print("=== Complete Missing Questions with Retry ===")
    complete_missing_questions()

if __name__ == "__main__":
    main()