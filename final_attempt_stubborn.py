#!/usr/bin/env python3
"""
Final attempt to query the last 9 stubborn questions using a simplified approach.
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

def simple_parse_response(response_text):
    """Simple parsing function for basic answer extraction."""
    if not response_text:
        return {"answer": None, "confidence": None, "raw_response": response_text}
    
    # Look for Yes/No answers in various formats
    answer = None
    confidence = None
    
    # Try to find yes/no
    if re.search(r'\b(yes|no)\b', response_text, re.IGNORECASE):
        answer_match = re.search(r'\b(yes|no)\b', response_text, re.IGNORECASE)
        if answer_match:
            answer = answer_match.group(1).lower()
    
    # Try to find confidence score
    conf_patterns = [
        r'confidence[:\s]*([0-9]*\.?[0-9]+)',
        r'([0-9]*\.?[0-9]+)\s*confidence',
        r'([0-9]*\.?[0-9]+)\s*%',
        r'([0-9]*\.?[0-9]+)\s*percent'
    ]
    
    for pattern in conf_patterns:
        conf_match = re.search(pattern, response_text, re.IGNORECASE)
        if conf_match:
            try:
                conf_val = float(conf_match.group(1))
                if conf_val > 1.0:
                    conf_val = conf_val / 100.0
                confidence = conf_val
                break
            except:
                continue
    
    return {
        "source_credibility": "Not parsed - simplified approach",
        "answer": answer,
        "rationale": response_text[:500] if response_text else None,
        "confidence": confidence,
        "raw_response": response_text
    }

def simple_query_deepseek(question, description, client):
    """Very simple query without complex formatting."""
    
    # Simple prompt
    prompt = f"Question: {question}\n\nContext: {description}\n\nPlease answer Yes or No and provide your confidence level (0.0 to 1.0)."

    try:
        response = client.chat.completions.create(
            model="deepseek-ai/DeepSeek-R1",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=500,
            timeout=60
        )
        return response.choices[0].message.content, prompt
    except Exception as e:
        print(f"Error: {e}")
        return None, prompt

def final_attempt_missing():
    """Final attempt to get the last stubborn questions."""
    
    # These are the questions that keep failing
    stubborn_ids = [8139, 8539, 15651, 16327, 17660, 18047, 18857, 19741, 21488]
    
    print(f"Final attempt for {len(stubborn_ids)} stubborn questions...")
    
    # Load API key
    api_key = load_api_key()
    if not api_key:
        return
    
    # Initialize client
    client = OpenAI(
        api_key=api_key,
        base_url="https://llm.scads.ai/v1"
    )
    
    # Load original dataset
    with open('forecasting_qa_news_after_2024_filtered.json', 'r', encoding='utf-8') as f:
        original_data = json.load(f)
    
    questions_by_id = {q['id']: q for q in original_data}
    
    new_responses = []
    
    for i, question_id in enumerate(stubborn_ids):
        if question_id not in questions_by_id:
            continue
            
        question_data = questions_by_id[question_id]
        
        print(f"\nFinal attempt {i+1}/{len(stubborn_ids)}: ID {question_id}")
        print(f"Question: {question_data['question'][:80]}...")
        
        # Try the simple approach
        response, prompt_used = simple_query_deepseek(
            question_data['question'],
            question_data['description_text'][:200],  # Shortened context
            client
        )
        
        if response:
            parsed_response = simple_parse_response(response)
            
            output = {
                "query_timestamp": datetime.now().isoformat(),
                "model": "deepseek-ai/DeepSeek-R1",
                "api_source": "SCADS.ai",
                "prompt_type": "simplified_credibility",
                "prompt_used": prompt_used,
                "response": parsed_response,
                "original_question_data": question_data,
                "question_index": i,
                "predicted_answer": parsed_response["answer"],
                "predicted_confidence": parsed_response["confidence"],
                "ground_truth_answer": question_data["answer"]
            }
            
            new_responses.append(output)
            print(f"✅ Got response: {parsed_response['answer']}")
        else:
            print(f"❌ Still failed")
        
        # Longer delay
        time.sleep(5)
    
    print(f"\nFinal attempt results: {len(new_responses)}/{len(stubborn_ids)} successful")
    
    if new_responses:
        # Save new responses
        output_dir = "Models/DeepSeek-R1"
        final_file = os.path.join(output_dir, f"credibility_evaluation_final_stubborn_{len(new_responses)}.json")
        
        with open(final_file, 'w', encoding='utf-8') as f:
            json.dump(new_responses, f, indent=2, ensure_ascii=False)
        
        # Load existing complete dataset
        complete_file = os.path.join(output_dir, "credibility_evaluation_final_complete.json")
        if os.path.exists(complete_file):
            with open(complete_file, 'r', encoding='utf-8') as f:
                existing_data = json.load(f)
        else:
            existing_data = []
        
        # Combine
        all_responses = existing_data + new_responses
        
        # Remove duplicates
        seen_ids = set()
        unique_responses = []
        for item in all_responses:
            question_id = item["original_question_data"]["id"]
            if question_id not in seen_ids:
                seen_ids.add(question_id)
                unique_responses.append(item)
        
        # Sort and save
        unique_responses.sort(key=lambda x: x["original_question_data"]["id"])
        
        ultimate_file = os.path.join(output_dir, "credibility_evaluation_ultimate_complete.json")
        with open(ultimate_file, 'w', encoding='utf-8') as f:
            json.dump(unique_responses, f, indent=2, ensure_ascii=False)
        
        print(f"\n🎉 Ultimate dataset saved: {ultimate_file}")
        print(f"Total responses: {len(unique_responses)}/206")
        
        # Final check
        all_question_ids = set(q['id'] for q in original_data)
        response_ids = set(r["original_question_data"]["id"] for r in unique_responses)
        still_missing = all_question_ids - response_ids
        
        if len(unique_responses) == 206:
            print("🎉🎉🎉 PERFECT! All 206 questions completed!")
        else:
            print(f"Final status: {len(unique_responses)}/206 complete")
            print(f"Still missing: {sorted(still_missing)}")

def main():
    print("=== Final Attempt for Stubborn Questions ===")
    final_attempt_missing()

if __name__ == "__main__":
    main()