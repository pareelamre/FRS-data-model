#!/usr/bin/env python3
"""
Complete missing credibility evaluation questions by querying DeepSeek-R1
"""

import json
import re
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
    """Parse the credibility evaluation response"""
    try:
        # Extract source credibility
        source_credibility_match = re.search(r'Source Credibility:\s*([^-]+?)(?=\n-|\n\n|$)', response_text, re.IGNORECASE | re.DOTALL)
        source_credibility = source_credibility_match.group(1).strip() if source_credibility_match else "Unknown"
        
        # Extract answer
        answer_match = re.search(r'Answer:\s*([^-]+?)(?=\n-|\n\n|$)', response_text, re.IGNORECASE | re.DOTALL)
        answer = answer_match.group(1).strip() if answer_match else "Unknown"
        
        # Extract rationale
        rationale_match = re.search(r'Rationale:\s*([^-]+?)(?=\n-|\n\n|$)', response_text, re.IGNORECASE | re.DOTALL)
        rationale = rationale_match.group(1).strip() if rationale_match else "Unknown"
        
        # Extract confidence
        confidence_match = re.search(r'Confidence:\s*([0-9]*\.?[0-9]+)', response_text, re.IGNORECASE)
        confidence = float(confidence_match.group(1)) if confidence_match else 0.0
        
        return {
            "source_credibility": source_credibility,
            "predicted_answer": answer.lower() if answer.lower() in ['yes', 'no'] else answer,
            "rationale": rationale,
            "predicted_confidence": confidence
        }
    except Exception as e:
        print(f"Error parsing response: {e}")
        return {
            "source_credibility": "Unknown",
            "predicted_answer": "Unknown",
            "rationale": "Parse error",
            "predicted_confidence": 0.0
        }

def query_deepseek_with_retry(prompt, max_retries=3):
    """Query DeepSeek-R1 with retry logic"""
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model="deepseek-ai/DeepSeek-R1",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.7,
                max_tokens=1000
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"Attempt {attempt + 1} failed: {e}")
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)  # Exponential backoff
            else:
                return None

def main():
    # Load both files
    with open('forecasting_qa_news_after_2024_filtered.json', 'r', encoding='utf-8') as f:
        forecasting_data = json.load(f)

    with open('Models/DeepSeek-R1/credibility_evaluation_responses.json', 'r', encoding='utf-8') as f:
        credibility_data = json.load(f)

    # Find missing indices
    credibility_indices = set()
    for item in credibility_data:
        if 'question_index' in item:
            credibility_indices.add(item['question_index'])

    all_indices = set(range(len(forecasting_data)))
    missing_indices = sorted(list(all_indices - credibility_indices))

    print(f"Found {len(missing_indices)} missing questions")
    print(f"Missing indices: {missing_indices}")

    # Process each missing question
    new_responses = []
    
    for i, idx in enumerate(missing_indices):
        if idx >= len(forecasting_data):
            print(f"Index {idx} is out of range, skipping")
            continue
            
        question_data = forecasting_data[idx]
        question_text = question_data.get('question', '')
        context = question_data.get('description_text', '')
        
        print(f"\nProcessing question {i+1}/{len(missing_indices)} (index {idx})")
        print(f"Question: {question_text[:100]}...")
        
        # Create prompt
        prompt = create_credibility_prompt(question_text, context)
        
        # Query DeepSeek-R1
        response = query_deepseek_with_retry(prompt)
        
        if response:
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
            print(f"Failed to get response for question {idx}")
        
        # Add delay between requests
        time.sleep(1)

    # Combine with existing responses
    combined_responses = credibility_data + new_responses
    
    # Sort by question_index
    combined_responses.sort(key=lambda x: x.get('question_index', 0))
    
    # Save updated file
    output_file = 'Models/DeepSeek-R1/credibility_evaluation_responses_complete.json'
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(combined_responses, f, indent=2, ensure_ascii=False)
    
    print(f"\nCompleted! Added {len(new_responses)} new responses")
    print(f"Total responses: {len(combined_responses)}")
    print(f"Saved to: {output_file}")

if __name__ == "__main__":
    main()