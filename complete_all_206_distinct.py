#!/usr/bin/env python3
"""
Complete all 206 distinct questions - treating duplicate IDs as separate entries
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
    """Parse response for answer and confidence."""
    if not response_text:
        return {"answer": None, "confidence": None, "raw_response": response_text}
    
    answer = None
    confidence = None
    
    # Look for structured format first
    answer_patterns = [
        r"Answer:\s*\*?\*?([YN][eo][s]?)\*?\*?",
        r"- Answer:\s*\*?\*?([YN][eo][s]?)\*?\*?",
        r"\*\*Answer\*\*:\s*\*?\*?([YN][eo][s]?)\*?\*?",
        r"(?:Answer|Prediction):\s*([YN][eo][s]?)",
    ]
    
    for pattern in answer_patterns:
        match = re.search(pattern, response_text, re.IGNORECASE)
        if match:
            answer_text = match.group(1).lower()
            if answer_text.startswith('y'):
                answer = "yes"
            elif answer_text.startswith('n'):
                answer = "no"
            break
    
    # Look for confidence patterns
    confidence_patterns = [
        r"Confidence:\s*\*?\*?([0-9]*\.?[0-9]+)\*?\*?",
        r"- Confidence:\s*\*?\*?([0-9]*\.?[0-9]+)\*?\*?",
        r"\*\*Confidence\*\*:\s*\*?\*?([0-9]*\.?[0-9]+)\*?\*?",
        r"confidence[:\s]+([0-9]*\.?[0-9]+)",
    ]
    
    for pattern in confidence_patterns:
        match = re.search(pattern, response_text, re.IGNORECASE)
        if match:
            try:
                conf_val = float(match.group(1))
                if 0 <= conf_val <= 1:
                    confidence = conf_val
                elif 0 <= conf_val <= 100:
                    confidence = conf_val / 100.0
                break
            except:
                continue
    
    # Fallback: look for any yes/no and any number
    if not answer:
        text_lower = response_text.lower()
        yes_count = len(re.findall(r'\byes\b', text_lower))
        no_count = len(re.findall(r'\bno\b', text_lower))
        if yes_count > no_count:
            answer = "yes"
        elif no_count > yes_count:
            answer = "no"
    
    if not confidence:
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
        "source_credibility": "Parsed from response",
        "answer": answer,
        "rationale": response_text[:500] if response_text else None,
        "confidence": confidence,
        "raw_response": response_text
    }

def get_missing_entries():
    """Find all missing entries by index."""
    # Load original data
    with open('forecasting_qa_news_after_2024_filtered.json', 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Load current responses
    output_dir = "Models/DeepSeek-R1"
    ultimate_file = os.path.join(output_dir, "credibility_evaluation_ultimate_all_206.json")
    with open(ultimate_file, 'r', encoding='utf-8') as f:
        responses = json.load(f)
    
    # Get indices we already have
    have_indices = set()
    for resp in responses:
        if 'question_index' in resp:
            have_indices.add(resp['question_index'])
    
    # Find missing indices
    missing_indices = []
    for i in range(len(data)):
        if i not in have_indices:
            missing_indices.append(i)
    
    print(f"Total questions: {len(data)}")
    print(f"Have responses for: {len(have_indices)} indices")
    print(f"Missing: {len(missing_indices)} indices")
    print(f"Missing indices: {missing_indices}")
    
    return data, responses, missing_indices

def query_single_question(client, question_data, question_index):
    """Query a single question with multiple retry strategies."""
    
    # Multiple prompt variations
    prompts = [
        f"""Question: {question_data['question']}
Context: {question_data.get('context', '')}

When answering, evaluate the credibility of the main sources or actors involved (high, medium, low).
Then give Yes/No, rationale, and confidence.

Please provide your response in the following format:
- Source Credibility: [High/Medium/Low and brief explanation]
- Answer: [Yes/No]
- Rationale: [Your reasoning]
- Confidence: [0.0-1.0]""",
        
        f"""Based on the context below, will this event happen?

Question: {question_data['question']}
Context: {question_data.get('context', '')}

Respond with Yes/No and your confidence level.""",
        
        f"""Question: {question_data['question']}

Answer with Yes or No and confidence (0-1):""",
        
        f"""{question_data['question']}

Your prediction (Yes/No) and confidence?""",
    ]
    
    # Try different parameter combinations
    param_sets = [
        {"temperature": 0.0, "max_tokens": 500},
        {"temperature": 0.3, "max_tokens": 800},
        {"temperature": 0.5, "max_tokens": 1000},
        {"temperature": 0.7, "max_tokens": 1200},
        {"temperature": 0.1, "max_tokens": 600},
    ]
    
    for prompt_idx, prompt in enumerate(prompts):
        for param_idx, params in enumerate(param_sets):
            try:
                print(f"    Trying prompt {prompt_idx+1}/{len(prompts)}, params {param_idx+1}/{len(param_sets)}...")
                
                response = client.chat.completions.create(
                    model="deepseek-ai/DeepSeek-R1",
                    messages=[{"role": "user", "content": prompt}],
                    temperature=params["temperature"],
                    max_tokens=params["max_tokens"],
                    timeout=60
                )
                
                content = response.choices[0].message.content
                
                if content and len(content.strip()) > 10:
                    print(f"    SUCCESS! Got response: {len(content)} chars")
                    
                    # Parse the response
                    parsed = flexible_parse_response(content)
                    
                    # Create the response object
                    output = {
                        "query_timestamp": datetime.now().isoformat(),
                        "model": "deepseek-ai/DeepSeek-R1",
                        "api_source": "SCADS.ai",
                        "prompt_type": "complete_all_206_distinct",
                        "prompt_used": prompt,
                        "response": parsed,
                        "original_question_data": question_data,
                        "question_index": question_index,
                        "predicted_answer": parsed["answer"],
                        "predicted_confidence": parsed["confidence"],
                        "ground_truth_answer": question_data["answer"]
                    }
                    
                    return output
                
            except Exception as e:
                print(f"    Error: {str(e)[:100]}...")
                continue
            
            # Small delay between attempts
            time.sleep(1)
    
    print("    All attempts failed for this question")
    return None

def complete_all_missing():
    """Complete all missing questions."""
    
    # Load API key
    api_key = load_api_key()
    if not api_key:
        return
    
    # Initialize client
    client = OpenAI(
        api_key=api_key,
        base_url="https://llm.scads.ai/v1"
    )
    
    # Get missing entries
    data, existing_responses, missing_indices = get_missing_entries()
    
    if not missing_indices:
        print("No missing entries! All 206 questions are complete.")
        return
    
    print(f"\nQuerying {len(missing_indices)} missing questions...")
    
    new_responses = []
    
    for i, idx in enumerate(missing_indices):
        question_data = data[idx]
        print(f"\n[{i+1}/{len(missing_indices)}] Processing index {idx}")
        print(f"  ID: {question_data['id']}")
        print(f"  Question: {question_data['question'][:100]}...")
        
        response = query_single_question(client, question_data, idx)
        
        if response:
            new_responses.append(response)
            print(f"  ADDED: Answer={response['predicted_answer']}, Confidence={response['predicted_confidence']}")
        else:
            print(f"  FAILED: Could not get response")
        
        # Delay between questions
        delay = random.uniform(3, 8)
        print(f"  Waiting {delay:.1f}s...")
        time.sleep(delay)
    
    # Combine with existing responses
    all_responses = existing_responses + new_responses
    
    # Sort by question index
    all_responses.sort(key=lambda x: x.get("question_index", 0))
    
    # Save complete dataset
    output_dir = "Models/DeepSeek-R1"
    os.makedirs(output_dir, exist_ok=True)
    
    complete_file = os.path.join(output_dir, "credibility_evaluation_COMPLETE_ALL_206_DISTINCT.json")
    with open(complete_file, 'w', encoding='utf-8') as f:
        json.dump(all_responses, f, indent=2, ensure_ascii=False)
    
    print(f"\n=== COMPLETION SUMMARY ===")
    print(f"Successfully queried: {len(new_responses)}/{len(missing_indices)} missing questions")
    print(f"Total responses: {len(all_responses)}/206")
    print(f"Complete dataset saved to: {complete_file}")
    
    if len(all_responses) == 206:
        print("\nSUCCESS! All 206 distinct questions are now complete!")
    else:
        remaining = 206 - len(all_responses)
        print(f"\nStill missing {remaining} questions")

def main():
    """Main function."""
    print("="*60)
    print("COMPLETE ALL 206 DISTINCT QUESTIONS")
    print("="*60)
    
    complete_all_missing()

if __name__ == "__main__":
    main()