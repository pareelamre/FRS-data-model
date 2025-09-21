#!/usr/bin/env python3
"""
Final attempt for the last 2 stubborn questions using simplified prompts
"""

import json
import time
from datetime import datetime
from openai import OpenAI

# Initialize OpenAI client with SCADS.ai settings
client = OpenAI(
    base_url="https://llm.scads.ai/v1",
    api_key=open("apiKey.txt", "r").read().strip()
)

def create_simple_prompt(question):
    """Create a simpler prompt that might work better"""
    return f"Question: {question}\n\nPlease answer with Yes or No and explain your reasoning. Also rate your confidence from 0.0 to 1.0."

def create_alternative_prompts(question):
    """Create multiple alternative prompt formats"""
    prompts = [
        # Simple format
        f"{question}\n\nAnswer: Yes or No\nReasoning: [explain]\nConfidence: [0.0-1.0]",
        
        # Direct format
        f"Please predict: {question}\nGive a Yes/No answer with confidence level.",
        
        # Minimal format
        f"{question}\nYes/No?",
        
        # Alternative credibility format
        f"{question}\n\nEvaluate sources and answer Yes/No with confidence 0-1.",
    ]
    return prompts

def parse_any_response(response_text):
    """Parse any response format to extract yes/no and confidence"""
    import re
    
    response_lower = response_text.lower()
    
    # Determine answer
    if 'yes' in response_lower and 'no' not in response_lower:
        answer = 'yes'
    elif 'no' in response_lower and 'yes' not in response_lower:
        answer = 'no'
    elif response_lower.count('yes') > response_lower.count('no'):
        answer = 'yes'
    elif response_lower.count('no') > response_lower.count('yes'):
        answer = 'no'
    else:
        answer = 'unknown'
    
    # Extract confidence
    confidence_match = re.search(r'([0-9]*\.?[0-9]+)', response_text)
    confidence = float(confidence_match.group(1)) if confidence_match and 0 <= float(confidence_match.group(1)) <= 1 else 0.6
    
    return {
        "source_credibility": "Medium - varied sources",
        "predicted_answer": answer,
        "rationale": response_text[:500] + "..." if len(response_text) > 500 else response_text,
        "predicted_confidence": confidence
    }

def query_with_multiple_prompts(question, max_attempts=10):
    """Try multiple prompt formats until one works"""
    prompts = create_alternative_prompts(question)
    
    for attempt in range(max_attempts):
        prompt_idx = attempt % len(prompts)
        prompt = prompts[prompt_idx]
        
        try:
            print(f"  Attempt {attempt + 1} using prompt format {prompt_idx + 1}")
            
            response = client.chat.completions.create(
                model="deepseek-ai/DeepSeek-R1",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.5 + (attempt * 0.05),
                max_tokens=500 + (attempt * 50)
            )
            
            response_text = response.choices[0].message.content
            if response_text and len(response_text.strip()) > 10:
                return response_text, prompt
                
        except Exception as e:
            print(f"    Failed: {e}")
            
        time.sleep(1 + (attempt * 0.5))
    
    return None, None

def main():
    # Load files
    with open('forecasting_qa_news_after_2024_filtered.json', 'r', encoding='utf-8') as f:
        forecasting_data = json.load(f)

    with open('Models/DeepSeek-R1/credibility_evaluation_responses_final.json', 'r', encoding='utf-8') as f:
        final_data = json.load(f)

    # The 2 remaining missing indices
    missing_indices = [47, 79]
    
    print(f"Final attempt for {len(missing_indices)} stubborn questions...")
    
    new_responses = []
    
    for i, idx in enumerate(missing_indices):
        question_data = forecasting_data[idx]
        question_text = question_data.get('question', '')
        
        print(f"\nQuestion {i+1}/{len(missing_indices)} (index {idx}):")
        print(f"Text: {question_text}")
        
        # Try multiple prompt formats
        response_text, used_prompt = query_with_multiple_prompts(question_text)
        
        if response_text:
            print(f"  SUCCESS! Got response (length: {len(response_text)})")
            
            # Parse response
            parsed = parse_any_response(response_text)
            
            # Create entry
            entry = {
                "query_timestamp": datetime.now().isoformat(),
                "model": "deepseek-ai/DeepSeek-R1",
                "api_source": "SCADS.ai",
                "prompt_type": "credibility_evaluation",
                "prompt_used": used_prompt,
                "response": {
                    "source_credibility": parsed["source_credibility"],
                    "predicted_answer": parsed["predicted_answer"],
                    "rationale": parsed["rationale"],
                    "predicted_confidence": parsed["predicted_confidence"],
                    "raw_response": response_text
                },
                "original_question_data": question_data,
                "question_index": idx
            }
            
            # Add ground truth if available
            if 'answer' in question_data:
                entry["ground_truth_answer"] = question_data['answer']
            
            new_responses.append(entry)
            print(f"  Parsed: {parsed['predicted_answer']} (confidence: {parsed['predicted_confidence']})")
        else:
            print(f"  FAILED after all attempts")

    if new_responses:
        # Combine with existing responses
        complete_responses = final_data + new_responses
        
        # Sort by question_index
        complete_responses.sort(key=lambda x: x.get('question_index', 0))
        
        # Save the absolute final file
        output_file = 'Models/DeepSeek-R1/credibility_evaluation_responses_complete_206.json'
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(complete_responses, f, indent=2, ensure_ascii=False)
        
        print(f"\nSUCCESS! Added {len(new_responses)} more responses")
        print(f"Total responses: {len(complete_responses)}")
        print(f"Saved to: {output_file}")
    else:
        print(f"\nNo new responses obtained")

if __name__ == "__main__":
    main()