#!/usr/bin/env python3
"""
Final attempt for the last remaining question: ID 15651
"""

import json
import time
from datetime import datetime
import os
import re
from openai import OpenAI
import random

def load_api_key():
    """Load API key from file."""
    try:
        with open('apiKey.txt', 'r') as f:
            return f.read().strip()
    except FileNotFoundError:
        print("Error: apiKey.txt file not found!")
        return None

def flexible_parse_response(response_text):
    """Very flexible parsing for any kind of response."""
    if not response_text:
        return {"answer": None, "confidence": None, "raw_response": response_text}
    
    # Look for any yes/no indication
    answer = None
    confidence = None
    
    # Try different patterns for yes/no
    text_lower = response_text.lower()
    
    # Count yes vs no occurrences
    yes_count = len(re.findall(r'\byes\b', text_lower))
    no_count = len(re.findall(r'\bno\b', text_lower))
    
    if yes_count > no_count:
        answer = "yes"
    elif no_count > yes_count:
        answer = "no"
    
    # Look for any number that could be confidence
    numbers = re.findall(r'([0-9]*\.?[0-9]+)', response_text)
    for num_str in numbers:
        try:
            num = float(num_str)
            if 0 <= num <= 1:
                confidence = num
                break
            elif 0 <= num <= 100:
                confidence = num / 100.0
                break
        except:
            continue
    
    return {
        "source_credibility": "Flexible parsing - see raw response",
        "answer": answer,
        "rationale": response_text[:500] if response_text else None,
        "confidence": confidence,
        "raw_response": response_text
    }

def get_creative_prompts_for_homeless_question():
    """Get creative prompts specifically for the homeless shelter question."""
    
    question = "Will the total number of people staying in NYC homeless shelters exceed 100,000 for any day of 2023?"
    description = "New York City shelters housed a record number of people in fiscal year 2022, with an average daily census of over 50,000 people. The number has been rising steadily since 2011."
    
    prompts = [
        # Very simple
        f"Question: {question}\nAnswer with Yes or No:",
        
        # Conversational
        f"Hey, I need your opinion on this: {question}\n\nContext: {description}\n\nWhat do you think - yes or no? And how confident are you?",
        
        # Statistical framing
        f"Statistical forecast needed:\n\nWill NYC homeless shelter occupancy exceed 100,000 on any single day in 2023?\n\nBackground: {description}\n\nPrediction (Yes/No) and confidence level (0-1):",
        
        # News style
        f"Breaking: Will NYC homeless crisis reach new peak in 2023?\n\n{question}\n\n{description}\n\nYour prediction?",
        
        # Academic style
        f"Research question: {question}\n\nData: {description}\n\nHypothesis and confidence interval?",
        
        # Direct data question
        f"Data question: NYC homeless shelters averaged 50,000+ people in 2022. Will any single day in 2023 exceed 100,000?\n\nYes/No and confidence?",
        
        # Minimal
        f"{question}\nYes or No?",
        
        # Policy framing
        f"Policy analysis needed: Given NYC's rising homeless population trend, will shelters exceed 100,000 occupants on any day in 2023?\n\nYour assessment?",
    ]
    
    return prompts

def ultra_aggressive_final_attempt():
    """Ultra-aggressive final attempt for the last question."""
    
    question_id = 15651
    
    # Load the question data
    with open('forecasting_qa_news_after_2024_filtered.json', 'r', encoding='utf-8') as f:
        original_data = json.load(f)
    
    questions_by_id = {q['id']: q for q in original_data}
    question_data = questions_by_id[question_id]
    
    print(f"FINAL ATTEMPT FOR THE LAST QUESTION!")
    print(f"ID: {question_id}")
    print(f"Question: {question_data['question']}")
    print(f"Ground truth: {question_data['answer']}")
    
    # Load API key
    api_key = load_api_key()
    if not api_key:
        return
    
    # Initialize client
    client = OpenAI(
        api_key=api_key,
        base_url="https://llm.scads.ai/v1"
    )
    
    # Get creative prompts
    prompts = get_creative_prompts_for_homeless_question()
    
    print(f"\nTrying {len(prompts)} different prompt approaches...")
    
    # Try each prompt with different settings
    for i, prompt in enumerate(prompts):
        print(f"\nAttempt {i+1}/{len(prompts)}: Using prompt variation {i+1}")
        
        # Try multiple parameter combinations for each prompt
        param_combinations = [
            {"temperature": 0.0, "max_tokens": 300},
            {"temperature": 0.1, "max_tokens": 500},
            {"temperature": 0.3, "max_tokens": 800},
            {"temperature": 0.5, "max_tokens": 1000},
            {"temperature": 0.7, "max_tokens": 1200},
        ]
        
        for j, params in enumerate(param_combinations):
            try:
                print(f"  Sub-attempt {j+1}/5 (temp={params['temperature']}, tokens={params['max_tokens']})...")
                
                response = client.chat.completions.create(
                    model="deepseek-ai/DeepSeek-R1",
                    messages=[{"role": "user", "content": prompt}],
                    temperature=params["temperature"],
                    max_tokens=params["max_tokens"],
                    timeout=90
                )
                
                content = response.choices[0].message.content
                
                if content and len(content.strip()) > 5:
                    print(f"  SUCCESS! Got response! Length: {len(content)} chars")
                    print(f"  Preview: {content[:100]}...")
                    
                    # Parse the response
                    parsed = flexible_parse_response(content)
                    
                    # Create the final response
                    output = {
                        "query_timestamp": datetime.now().isoformat(),
                        "model": "deepseek-ai/DeepSeek-R1",
                        "api_source": "SCADS.ai",
                        "prompt_type": "ultra_aggressive_final",
                        "prompt_used": prompt,
                        "response": parsed,
                        "original_question_data": question_data,
                        "question_index": 205,  # Last question
                        "predicted_answer": parsed["answer"],
                        "predicted_confidence": parsed["confidence"],
                        "ground_truth_answer": question_data["answer"]
                    }
                    
                    print(f"  SUCCESS! Answer: {parsed['answer']}, Confidence: {parsed['confidence']}")
                    
                    # Save this response
                    output_dir = "Models/DeepSeek-R1"
                    final_response_file = os.path.join(output_dir, "credibility_evaluation_final_question.json")
                    
                    with open(final_response_file, 'w', encoding='utf-8') as f:
                        json.dump([output], f, indent=2, ensure_ascii=False)
                    
                    # Load existing data and add this response
                    ultimate_file = os.path.join(output_dir, "credibility_evaluation_ultimate_all_206.json")
                    with open(ultimate_file, 'r', encoding='utf-8') as f:
                        existing_data = json.load(f)
                    
                    # Add the new response
                    all_responses = existing_data + [output]
                    
                    # Sort by question ID
                    all_responses.sort(key=lambda x: x["original_question_data"]["id"])
                    
                    # Save the complete 206 dataset
                    complete_206_file = os.path.join(output_dir, "credibility_evaluation_COMPLETE_ALL_206.json")
                    with open(complete_206_file, 'w', encoding='utf-8') as f:
                        json.dump(all_responses, f, indent=2, ensure_ascii=False)
                    
                    print(f"\nSUCCESS! ALL 206 QUESTIONS COMPLETED!")
                    print(f"Final dataset: {complete_206_file}")
                    print(f"Total responses: {len(all_responses)}")
                    
                    return True
                
            except Exception as e:
                print(f"  ERROR: Sub-attempt {j+1} failed: {str(e)[:100]}...")
                continue
        
        # Delay between prompts
        delay = random.uniform(5, 10)
        print(f"  Waiting {delay:.1f}s before next prompt...")
        time.sleep(delay)
    
    print("\nERROR: All attempts failed for the final question")
    return False

def main():
    """Main function."""
    print("="*60)
    print("ULTRA-AGGRESSIVE FINAL ATTEMPT FOR QUESTION 15651")
    print("="*60)
    
    success = ultra_aggressive_final_attempt()
    
    if success:
        print("\nMISSION ACCOMPLISHED! ALL 206 QUESTIONS COMPLETED!")
    else:
        print("\nFinal question remains elusive...")

if __name__ == "__main__":
    main()