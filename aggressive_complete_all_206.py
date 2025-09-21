#!/usr/bin/env python3
"""
Aggressive attempt to get ALL 206 questions using multiple strategies.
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
    
    # Multiple patterns for source credibility
    source_patterns = [
        r'(?:\*\*)?Source Credibility(?:\*\*)?\s*:?\s*(.*?)(?=(?:\*\*)?Answer(?:\*\*)?|\n\n|$)',
        r'(?:\*\*)?Credibility(?:\*\*)?\s*:?\s*(.*?)(?=(?:\*\*)?Answer(?:\*\*)?|\n\n|$)',
        r'Sources?\s*:?\s*(.*?)(?=(?:\*\*)?Answer(?:\*\*)?|\n\n|$)'
    ]
    
    for pattern in source_patterns:
        source_match = re.search(pattern, response_text, re.DOTALL | re.IGNORECASE)
        if source_match:
            source_text = source_match.group(1).strip()
            source_text = re.sub(r'\n\s*-\s*', '; ', source_text)
            source_text = re.sub(r'\s+', ' ', source_text)
            parsed["source_credibility"] = source_text[:500]
            break
    
    # Multiple patterns for answer
    answer_patterns = [
        r'(?:\*\*)?Answer(?:\*\*)?\s*:?\s*(?:\*\*)?(Yes|No)(?:\*\*)?',
        r'(?:\*\*)?Response(?:\*\*)?\s*:?\s*(?:\*\*)?(Yes|No)(?:\*\*)?',
        r'\b(Yes|No)\b(?:\s*-|\s*,|\s*\.|\s*$)'
    ]
    
    for pattern in answer_patterns:
        answer_match = re.search(pattern, response_text, re.IGNORECASE)
        if answer_match:
            answer_text = answer_match.group(1).strip('*').lower()
            parsed["answer"] = answer_text
            break
    
    # Multiple patterns for rationale
    rationale_patterns = [
        r'(?:\*\*)?Rationale(?:\*\*)?\s*:?\s*(.*?)(?=(?:\*\*)?Confidence(?:\*\*)?|\n\n|$)',
        r'(?:\*\*)?Reasoning(?:\*\*)?\s*:?\s*(.*?)(?=(?:\*\*)?Confidence(?:\*\*)?|\n\n|$)',
        r'(?:\*\*)?Explanation(?:\*\*)?\s*:?\s*(.*?)(?=(?:\*\*)?Confidence(?:\*\*)?|\n\n|$)'
    ]
    
    for pattern in rationale_patterns:
        rationale_match = re.search(pattern, response_text, re.DOTALL | re.IGNORECASE)
        if rationale_match:
            rationale_text = rationale_match.group(1).strip()
            rationale_text = re.sub(r'\s+', ' ', rationale_text)
            rationale_text = rationale_text.rstrip(' -')
            parsed["rationale"] = rationale_text[:1000]
            break
    
    # Multiple patterns for confidence
    confidence_patterns = [
        r'(?:\*\*)?Confidence(?:\*\*)?\s*:?\s*(?:\*\*)?((?:[0-9]*\.?[0-9]+))(?:\*\*)?',
        r'(?:\*\*)?Certainty(?:\*\*)?\s*:?\s*(?:\*\*)?((?:[0-9]*\.?[0-9]+))(?:\*\*)?',
        r'([0-9]*\.?[0-9]+)\s*confidence',
        r'([0-9]*\.?[0-9]+)(?:\s*%|\s*percent)'
    ]
    
    for pattern in confidence_patterns:
        confidence_match = re.search(pattern, response_text, re.IGNORECASE)
        if confidence_match:
            try:
                conf_val = float(confidence_match.group(1))
                if conf_val > 1.0:
                    conf_val = conf_val / 100.0
                parsed["confidence"] = conf_val
                break
            except (ValueError, AttributeError):
                continue
    
    return parsed

def get_prompt_variations(question, description):
    """Get different prompt variations to try."""
    
    variations = [
        # Original credibility evaluation prompt
        f"""{question}
When answering, evaluate the credibility of the main sources or actors involved (high, medium, low).
Then give Yes/No, rationale, and confidence.

Please provide your response in the following format:
- Source Credibility: [High/Medium/Low and brief explanation]
- Answer: [Yes/No]
- Rationale: [Your reasoning]
- Confidence: [0.0-1.0]

Context: {description}""",
        
        # Simplified version
        f"""Question: {question}

Context: {description}

Please provide:
1. Answer: Yes or No
2. Confidence: 0.0 to 1.0
3. Brief reasoning
4. Source credibility assessment""",
        
        # Very minimal version
        f"""{question}

{description}

Answer (Yes/No):
Confidence (0-1):""",
        
        # Direct approach
        f"""Based on the context below, will this event happen?

Question: {question}
Context: {description}

Respond with Yes/No and your confidence level.""",
        
        # Alternative format
        f"""Forecasting Question: {question}

Background: {description}

Please evaluate:
- Will this happen? (Yes/No)
- How confident are you? (0.0-1.0)
- What sources would you trust for this information?
- Why?"""
    ]
    
    return variations

def aggressive_query_with_variations(question, description, client, max_attempts=15):
    """Try multiple prompt variations and strategies."""
    
    prompt_variations = get_prompt_variations(question, description)
    
    for attempt in range(max_attempts):
        try:
            # Choose prompt variation
            prompt = prompt_variations[attempt % len(prompt_variations)]
            
            # Vary parameters
            temperature = 0.1 + (attempt * 0.05)  # Gradually increase temperature
            max_tokens = 800 + (attempt * 50)     # Gradually increase tokens
            
            print(f"    Attempt {attempt + 1}/{max_attempts} (temp={temperature:.2f}, tokens={max_tokens})...")
            
            response = client.chat.completions.create(
                model="deepseek-ai/DeepSeek-R1",
                messages=[{"role": "user", "content": prompt}],
                temperature=min(temperature, 0.7),  # Cap at 0.7
                max_tokens=min(max_tokens, 1500),   # Cap at 1500
                timeout=60  # Longer timeout
            )
            
            content = response.choices[0].message.content
            if content and len(content.strip()) > 10:  # Basic content check
                return content, prompt
            
        except Exception as e:
            print(f"    Attempt {attempt + 1} error: {str(e)[:100]}...")
            
            # Progressive delay
            delay = min(3 + (attempt * 2), 30)  # 3s to 30s max
            if attempt < max_attempts - 1:
                print(f"    Waiting {delay}s...")
                time.sleep(delay)
    
    return None, None

def get_remaining_questions():
    """Get the list of questions we still need."""
    
    # Load current responses
    final_file = "Models/DeepSeek-R1/credibility_evaluation_final_complete.json"
    if os.path.exists(final_file):
        with open(final_file, 'r', encoding='utf-8') as f:
            current_data = json.load(f)
        existing_ids = set(item["original_question_data"]["id"] for item in current_data)
    else:
        existing_ids = set()
    
    # Load original dataset
    with open('forecasting_qa_news_after_2024_filtered.json', 'r', encoding='utf-8') as f:
        original_data = json.load(f)
    
    all_ids = set(q['id'] for q in original_data)
    missing_ids = all_ids - existing_ids
    
    return missing_ids, {q['id']: q for q in original_data}, current_data

def aggressive_complete_all_206():
    """Aggressively attempt to complete all 206 questions."""
    
    missing_ids, questions_by_id, current_data = get_remaining_questions()
    
    print(f"Current responses: {len(current_data)}")
    print(f"Missing questions: {len(missing_ids)}")
    print(f"Missing IDs: {sorted(missing_ids)}")
    
    if not missing_ids:
        print("✅ All 206 questions already completed!")
        return
    
    # Load API key
    api_key = load_api_key()
    if not api_key:
        return
    
    # Initialize client
    client = OpenAI(
        api_key=api_key,
        base_url="https://llm.scads.ai/v1"
    )
    
    new_responses = []
    successful_count = 0
    
    for i, question_id in enumerate(sorted(missing_ids)):
        if question_id not in questions_by_id:
            continue
        
        question_data = questions_by_id[question_id]
        
        print(f"\n🔄 Processing missing question {i+1}/{len(missing_ids)}: ID {question_id}")
        print(f"Question: {question_data['question'][:100]}...")
        
        # Try aggressive approach
        response, prompt_used = aggressive_query_with_variations(
            question_data['question'],
            question_data['description_text'],
            client
        )
        
        if response:
            print(f"✅ SUCCESS! Got response for question {question_id}")
            
            # Parse response
            parsed_response = improved_parse_response(response)
            
            # Create output structure
            output = {
                "query_timestamp": datetime.now().isoformat(),
                "model": "deepseek-ai/DeepSeek-R1",
                "api_source": "SCADS.ai",
                "prompt_type": "aggressive_credibility_evaluation",
                "prompt_used": prompt_used,
                "response": parsed_response,
                "original_question_data": question_data,
                "question_index": i,
                "predicted_answer": parsed_response["answer"],
                "predicted_confidence": parsed_response["confidence"],
                "ground_truth_answer": question_data["answer"]
            }
            
            new_responses.append(output)
            successful_count += 1
            
            print(f"    Answer: {parsed_response['answer']}")
            print(f"    Confidence: {parsed_response['confidence']}")
        else:
            print(f"❌ FAILED after all attempts for question {question_id}")
        
        # Random delay to avoid patterns
        delay = random.uniform(3, 8)
        print(f"    Waiting {delay:.1f}s...")
        time.sleep(delay)
    
    print(f"\n📊 Final Results:")
    print(f"Attempted: {len(missing_ids)} questions")
    print(f"Successful: {successful_count} questions")
    print(f"Failed: {len(missing_ids) - successful_count} questions")
    
    if new_responses:
        # Save new responses
        output_dir = "Models/DeepSeek-R1"
        aggressive_file = os.path.join(output_dir, f"credibility_evaluation_aggressive_{len(new_responses)}.json")
        
        with open(aggressive_file, 'w', encoding='utf-8') as f:
            json.dump(new_responses, f, indent=2, ensure_ascii=False)
        
        print(f"\n✅ New responses saved to: {aggressive_file}")
        
        # Combine with existing data
        all_responses = current_data + new_responses
        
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
        
        ultimate_file = os.path.join(output_dir, "credibility_evaluation_ultimate_all_206.json")
        with open(ultimate_file, 'w', encoding='utf-8') as f:
            json.dump(unique_responses, f, indent=2, ensure_ascii=False)
        
        print(f"\n🎉 ULTIMATE dataset saved: {ultimate_file}")
        print(f"Total responses: {len(unique_responses)}/206")
        
        if len(unique_responses) == 206:
            print("🎉🎉🎉 SUCCESS! ALL 206 QUESTIONS COMPLETED! 🎉🎉🎉")
        else:
            remaining = 206 - len(unique_responses)
            print(f"⚠️  Still {remaining} questions remaining")

def main():
    """Main function."""
    print("=== AGGRESSIVE ATTEMPT TO GET ALL 206 QUESTIONS ===")
    print("Using multiple prompt variations, temperatures, and retry strategies...")
    aggressive_complete_all_206()

if __name__ == "__main__":
    main()