#!/usr/bin/env python3
"""
Query the 3 remaining missing questions individually with retry logic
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

def create_credibility_prompt(question, context=None):
    """Create the credibility evaluation prompt"""
    prompt = f"{question}\nWhen answering, evaluate the credibility of the main sources or actors involved (high, medium, low).\nThen give Yes/No, rationale, and confidence.\n\nPlease provide your response in the following format:\n- Source Credibility: [High/Medium/Low and brief explanation]\n- Answer: [Yes/No]\n- Rationale: [Your reasoning]\n- Confidence: [0.0-1.0]"
    
    if context:
        prompt += f"\n\nContext: {context}"
    
    return prompt

def parse_credibility_response(response_text):
    """Parse the credibility evaluation response with improved regex"""
    import re
    
    try:
        # Extract source credibility
        source_credibility_match = re.search(r'Source Credibility:\s*([^-]+?)(?=\n-|\n\n|$)', response_text, re.IGNORECASE | re.DOTALL)
        source_credibility = source_credibility_match.group(1).strip() if source_credibility_match else "Unknown"
        
        # Extract answer - handle various formats including **Yes** and **No**
        answer_match = re.search(r'Answer:\s*\*?\*?(Yes|No)\*?\*?', response_text, re.IGNORECASE)
        if not answer_match:
            # Try alternative patterns
            answer_match = re.search(r'(Yes|No)', response_text, re.IGNORECASE)
        
        answer = answer_match.group(1).lower() if answer_match else "unknown"
        
        # Extract rationale
        rationale_match = re.search(r'Rationale:\s*([^-]+?)(?=\n-|\n\n|$)', response_text, re.IGNORECASE | re.DOTALL)
        rationale = rationale_match.group(1).strip() if rationale_match else "Unknown"
        
        # Extract confidence - handle various formats
        confidence_match = re.search(r'Confidence:\s*\*?\*?([0-9]*\.?[0-9]+)\*?\*?', response_text, re.IGNORECASE)
        confidence = float(confidence_match.group(1)) if confidence_match else 0.5
        
        return {
            "source_credibility": source_credibility,
            "predicted_answer": answer,
            "rationale": rationale,
            "predicted_confidence": confidence
        }
    except Exception as e:
        print(f"Error parsing response: {e}")
        return {
            "source_credibility": "Parse error",
            "predicted_answer": "unknown",
            "rationale": "Parse error occurred",
            "predicted_confidence": 0.0
        }

def query_deepseek_with_aggressive_retry(prompt, max_retries=5):
    """Query DeepSeek-R1 with aggressive retry logic"""
    for attempt in range(max_retries):
        try:
            # Vary parameters slightly to avoid cached responses
            temperature = 0.7 + (attempt * 0.1)
            max_tokens = 1000 + (attempt * 100)
            
            response = client.chat.completions.create(
                model="deepseek-ai/DeepSeek-R1",
                messages=[{"role": "user", "content": prompt}],
                temperature=min(temperature, 1.0),
                max_tokens=min(max_tokens, 1500)
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"Attempt {attempt + 1} failed: {e}")
            if attempt < max_retries - 1:
                sleep_time = (2 ** attempt) + attempt  # Exponential backoff with jitter
                print(f"Waiting {sleep_time} seconds before retry...")
                time.sleep(sleep_time)
            else:
                return None

def main():
    # Load files
    with open('forecasting_qa_news_after_2024_filtered.json', 'r', encoding='utf-8') as f:
        forecasting_data = json.load(f)

    with open('Models/DeepSeek-R1/credibility_evaluation_responses_clean.json', 'r', encoding='utf-8') as f:
        clean_data = json.load(f)

    # The 3 missing indices
    missing_indices = [47, 79, 192]
    
    print(f"Querying {len(missing_indices)} missing questions...")
    
    new_responses = []
    
    for i, idx in enumerate(missing_indices):
        question_data = forecasting_data[idx]
        question_text = question_data.get('question', '')
        context = question_data.get('description_text', '')
        
        print(f"\nProcessing missing question {i+1}/{len(missing_indices)} (index {idx})")
        print(f"Question: {question_text}")
        
        # Create prompt
        prompt = create_credibility_prompt(question_text, context)
        
        # Query DeepSeek-R1 with aggressive retry
        response = query_deepseek_with_aggressive_retry(prompt)
        
        if response:
            print(f"Got response (length: {len(response)})")
            
            # Parse response
            parsed = parse_credibility_response(response)
            
            # Create entry matching the existing format
            entry = {
                "query_timestamp": datetime.now().isoformat(),
                "model": "deepseek-ai/DeepSeek-R1",
                "api_source": "SCADS.ai",
                "prompt_type": "credibility_evaluation",
                "prompt_used": prompt,
                "response": {
                    "source_credibility": parsed["source_credibility"],
                    "predicted_answer": parsed["predicted_answer"],
                    "rationale": parsed["rationale"],
                    "predicted_confidence": parsed["predicted_confidence"],
                    "raw_response": response
                },
                "original_question_data": question_data,
                "question_index": idx
            }
            
            # Add ground truth if available
            if 'answer' in question_data:
                entry["ground_truth_answer"] = question_data['answer']
            
            new_responses.append(entry)
            print(f"Successfully processed: {parsed['predicted_answer']} (confidence: {parsed['predicted_confidence']})")
        else:
            print(f"Failed to get response for question {idx} after all retries")
        
        # Add delay between requests
        time.sleep(2)

    # Combine with existing responses
    final_responses = clean_data + new_responses
    
    # Sort by question_index
    final_responses.sort(key=lambda x: x.get('question_index', 0))
    
    # Save final complete file
    output_file = 'Models/DeepSeek-R1/credibility_evaluation_responses_final.json'
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(final_responses, f, indent=2, ensure_ascii=False)
    
    print(f"\nCompleted! Added {len(new_responses)} new responses")
    print(f"Total responses: {len(final_responses)}")
    print(f"Saved to: {output_file}")

if __name__ == "__main__":
    main()