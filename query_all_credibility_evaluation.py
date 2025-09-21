#!/usr/bin/env python3
"""
Query DeepSeek-R1 with credibility evaluation prompt for all forecasting questions.
"""

import json
import time
from datetime import datetime
import os
from openai import OpenAI

def load_api_key():
    """Load API key from file."""
    try:
        with open('apiKey.txt', 'r') as f:
            return f.read().strip()
    except FileNotFoundError:
        print("Error: apiKey.txt file not found!")
        return None

def query_deepseek_r1(question, description, client, question_id):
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
        print(f"Querying question {question_id}...")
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
        print(f"API request failed for question {question_id}: {e}")
        return None, prompt

def parse_response(response_text):
    """Parse the structured response from DeepSeek-R1."""
    if not response_text:
        return None
    
    parsed = {
        "source_credibility": None,
        "answer": None,
        "rationale": None,
        "confidence": None,
        "raw_response": response_text
    }
    
    lines = response_text.strip().split('\n')
    
    for line in lines:
        line = line.strip()
        if line.startswith('- Source Credibility:') or line.startswith('**Source Credibility**:'):
            parsed["source_credibility"] = line.replace('- Source Credibility:', '').replace('**Source Credibility**:', '').strip()
        elif line.startswith('- Answer:') or line.startswith('**Answer**:'):
            answer = line.replace('- Answer:', '').replace('**Answer**:', '').strip().lower()
            parsed["answer"] = answer
        elif line.startswith('- Rationale:') or line.startswith('**Rationale**:'):
            parsed["rationale"] = line.replace('- Rationale:', '').replace('**Rationale**:', '').strip()
        elif line.startswith('- Confidence:') or line.startswith('**Confidence**:'):
            conf_text = line.replace('- Confidence:', '').replace('**Confidence**:', '').strip()
            try:
                # Extract just the number, handling various formats
                import re
                conf_match = re.search(r'(\d+\.?\d*)', conf_text)
                if conf_match:
                    conf_val = float(conf_match.group(1))
                    # Handle confidence values > 1.0 (assume they're percentages)
                    if conf_val > 1.0:
                        conf_val = conf_val / 100.0
                    parsed["confidence"] = conf_val
            except (ValueError, AttributeError):
                parsed["confidence"] = None
    
    return parsed

def main():
    """Main function to query DeepSeek-R1 for all forecasting questions."""
    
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
    
    # Create output directory if it doesn't exist
    output_dir = "Models/DeepSeek-R1"
    os.makedirs(output_dir, exist_ok=True)
    
    # Check if we have existing results to resume from
    output_file = os.path.join(output_dir, "credibility_evaluation_all_responses.json")
    existing_results = []
    processed_ids = set()
    
    if os.path.exists(output_file):
        try:
            with open(output_file, 'r', encoding='utf-8') as f:
                existing_results = json.load(f)
                processed_ids = {result['original_question_data']['id'] for result in existing_results}
            print(f"Found {len(existing_results)} existing results. Resuming from where we left off...")
        except Exception as e:
            print(f"Error loading existing results: {e}")
            existing_results = []
            processed_ids = set()
    
    results = existing_results.copy()
    failed_questions = []
    
    # Process each question
    for i, question_data in enumerate(data):
        question_id = question_data['id']
        
        # Skip if already processed
        if question_id in processed_ids:
            print(f"Skipping question {question_id} (already processed)")
            continue
        
        print(f"\nProcessing question {i+1}/{len(data)} (ID: {question_id})")
        print(f"Question: {question_data['question'][:100]}...")
        
        # Query the model
        response, prompt_used = query_deepseek_r1(
            question_data['question'],
            question_data['description_text'],
            client,
            question_id
        )
        
        if response is None:
            print(f"Failed to get response for question {question_id}")
            failed_questions.append(question_id)
            continue
        
        # Parse the response
        parsed_response = parse_response(response)
        
        # Create the output structure
        result = {
            "query_timestamp": datetime.now().isoformat(),
            "model": "deepseek-ai/DeepSeek-R1",
            "api_source": "SCADS.ai",
            "prompt_type": "credibility_evaluation",
            "prompt_used": prompt_used,
            "response": parsed_response,
            "original_question_data": question_data,
            "question_index": i
        }
        
        results.append(result)
        
        # Save results incrementally (every 5 questions)
        if len(results) % 5 == 0:
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            print(f"Saved {len(results)} results so far...")
        
        # Add a small delay to avoid overwhelming the API
        time.sleep(0.5)
    
    # Final save
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\nCompleted! Processed {len(results)} questions total.")
    print(f"Results saved to: {output_file}")
    
    if failed_questions:
        print(f"Failed questions ({len(failed_questions)}): {failed_questions}")
        
        # Save failed questions for retry
        failed_file = os.path.join(output_dir, "credibility_evaluation_failed_questions.json")
        with open(failed_file, 'w', encoding='utf-8') as f:
            json.dump(failed_questions, f, indent=2)
        print(f"Failed question IDs saved to: {failed_file}")
    
    # Generate summary statistics
    successful_results = [r for r in results if r['response'] and r['response'].get('answer')]
    print(f"\nSummary:")
    print(f"Total questions: {len(data)}")
    print(f"Successfully processed: {len(successful_results)}")
    print(f"Failed: {len(failed_questions)}")
    
    if successful_results:
        yes_answers = sum(1 for r in successful_results if 'yes' in str(r['response'].get('answer', '')).lower())
        no_answers = sum(1 for r in successful_results if 'no' in str(r['response'].get('answer', '')).lower())
        print(f"Yes answers: {yes_answers}")
        print(f"No answers: {no_answers}")
        
        # Calculate average confidence
        confidences = [r['response'].get('confidence') for r in successful_results if r['response'].get('confidence') is not None]
        if confidences:
            avg_confidence = sum(confidences) / len(confidences)
            print(f"Average confidence: {avg_confidence:.3f}")

if __name__ == "__main__":
    main()