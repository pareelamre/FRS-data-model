#!/usr/bin/env python3
"""
Query DeepSeek-R1 via SCADS.ai using resolution-aligned prompts
This version explicitly mirrors the resolution criteria in the reasoning
"""

import json
import os
import time
from datetime import datetime
from openai import OpenAI

def load_forecasting_data():
    """Load the filtered forecasting questions"""
    with open('forecasting_qa_news_after_2024_filtered.json', 'r', encoding='utf-8') as f:
        return json.load(f)

def create_output_directory():
    """Create output directory if it doesn't exist"""
    output_dir = "Models/DeepSeek-R1-ResolutionAligned"
    os.makedirs(output_dir, exist_ok=True)
    return output_dir

def format_resolution_aligned_prompt(question_data):
    """Format the question with explicit resolution criteria alignment"""
    question = question_data.get('question', '')
    description = question_data.get('description_text', '')
    resolution_criteria = question_data.get('resolution_criteria_text', '')
    
    prompt = f"""[QUESTION]
{question}

[CONTEXT]
{description}

[RESOLUTION CRITERIA]
{resolution_criteria}

[INSTRUCTIONS]
When answering, explicitly mirror the resolution criteria in your reasoning.
Then answer yes/no, add a brief rationale, and a confidence in [0,1].
Output JSON: {{"answer":"yes|no","confidence":float,"rationale":"..."}}

IMPORTANT: Your reasoning must directly address the specific conditions outlined in the resolution criteria. Explain how each relevant criterion would be satisfied or not satisfied."""

    return prompt

def query_deepseek_r1(client, prompt):
    """Query DeepSeek-R1 with retry logic"""
    max_retries = 3
    
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model="deepseek-ai/DeepSeek-R1",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.7,
                max_tokens=1500
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            print(f"Attempt {attempt + 1} failed: {e}")
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)  # Exponential backoff
            else:
                raise e

def parse_json_response(response_text):
    """Try to extract JSON from the response"""
    try:
        # Try to find JSON in the response
        start_idx = response_text.find('{')
        end_idx = response_text.rfind('}') + 1
        
        if start_idx != -1 and end_idx != 0:
            json_str = response_text[start_idx:end_idx]
            parsed = json.loads(json_str)
            
            # Ensure we have the required fields
            if 'answer' not in parsed:
                parsed['answer'] = 'uncertain'
            if 'confidence' not in parsed:
                parsed['confidence'] = 0.5
            if 'rationale' not in parsed:
                parsed['rationale'] = response_text
                
            return parsed
        else:
            # If no JSON found, create a structured response
            return {
                "answer": "uncertain",
                "confidence": 0.5,
                "rationale": response_text,
                "error": "No JSON found in response"
            }
    except json.JSONDecodeError as e:
        return {
            "answer": "uncertain", 
            "confidence": 0.5,
            "rationale": response_text,
            "error": f"JSON decode error: {e}"
        }

def save_progress(results, output_dir, filename="resolution_aligned_responses.json"):
    """Save current progress to file"""
    filepath = os.path.join(output_dir, filename)
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    return filepath

def load_existing_progress(output_dir, filename="resolution_aligned_responses.json"):
    """Load existing progress to resume processing"""
    filepath = os.path.join(output_dir, filename)
    if os.path.exists(filepath):
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                existing_results = json.load(f)
            processed_ids = {result['question_id'] for result in existing_results if 'question_id' in result}
            return existing_results, processed_ids
        except Exception as e:
            print(f"Error loading existing progress: {e}")
            return [], set()
    return [], set()

def main():
    print("DeepSeek-R1 Resolution-Aligned Forecasting Analysis")
    print("=" * 60)
    
    # Initialize OpenAI client for SCADS.ai
    client = OpenAI(
        base_url="https://llm.scads.ai/v1",
        api_key="sk-992ZHrtsP8xs-Yzf6Vy98A"
    )
    
    # Load data and create output directory
    print("Loading forecasting data...")
    questions = load_forecasting_data()
    output_dir = create_output_directory()
    
    # Load existing progress
    existing_results, processed_ids = load_existing_progress(output_dir)
    
    # Filter out already processed questions
    remaining_questions = [q for q in questions if q.get('id') not in processed_ids]
    
    print(f"Found {len(questions)} total questions")
    print(f"Already processed: {len(processed_ids)}")
    print(f"Remaining to process: {len(remaining_questions)}")
    print(f"Output directory: {output_dir}")
    
    if not remaining_questions:
        print("All questions have already been processed!")
        return existing_results
    
    # Process questions
    results = existing_results.copy()
    start_time = time.time()
    
    for i, question_data in enumerate(remaining_questions):
        try:
            print(f"\nProcessing question {i+1}/{len(remaining_questions)}")
            print(f"ID: {question_data.get('id', 'unknown')}")
            print(f"Question: {question_data.get('question', '')[:100]}...")
            
            # Format resolution-aligned prompt
            prompt = format_resolution_aligned_prompt(question_data)
            
            # Query DeepSeek-R1
            print("Querying DeepSeek-R1 with resolution-aligned prompt...")
            response = query_deepseek_r1(client, prompt)
            
            # Parse response
            parsed_response = parse_json_response(response)
            
            # Add metadata and structure for analysis
            result = {
                "question_id": question_data.get('id'),
                "predicted_answer": parsed_response.get('answer', 'uncertain'),
                "confidence": float(parsed_response.get('confidence', 0.5)),
                "rationale": parsed_response.get('rationale', ''),
                "prompt_variant": "resolution_alignment",
                "query_timestamp": datetime.now().isoformat(),
                "model": "deepseek-ai/DeepSeek-R1",
                "api_source": "SCADS.ai",
                "raw_response": response,
                "parsed_json": parsed_response,
                "original_question": question_data.get('question', ''),
                "ground_truth": question_data.get('answer', 'unknown'),
                "resolution_criteria": question_data.get('resolution_criteria_text', '')
            }
            
            results.append(result)
            
            # Save progress every 10 questions
            if (i + 1) % 10 == 0:
                save_path = save_progress(results, output_dir)
                print(f"Progress saved to: {save_path}")
            
            # Rate limiting - be respectful to the API
            time.sleep(3)
            
        except Exception as e:
            print(f"Error processing question {i+1}: {e}")
            error_result = {
                "question_id": question_data.get('id'),
                "predicted_answer": "error",
                "confidence": 0.0,
                "rationale": f"Error: {str(e)}",
                "prompt_variant": "resolution_alignment",
                "query_timestamp": datetime.now().isoformat(),
                "model": "deepseek-ai/DeepSeek-R1",
                "api_source": "SCADS.ai",
                "error": str(e),
                "original_question": question_data.get('question', ''),
                "ground_truth": question_data.get('answer', 'unknown')
            }
            results.append(error_result)
            
            # Continue with next question after error
            time.sleep(1)
    
    # Final save
    final_path = save_progress(results, output_dir)
    
    # Summary
    elapsed_time = time.time() - start_time
    successful_queries = len([r for r in results if r.get('predicted_answer') != 'error'])
    
    print(f"\n" + "=" * 60)
    print("Resolution-Aligned Processing Complete!")
    print(f"Total questions processed: {len(results)}")
    print(f"Successful queries: {successful_queries}")
    print(f"Failed queries: {len(results) - successful_queries}")
    print(f"Time elapsed: {elapsed_time:.2f} seconds")
    print(f"Average time per question: {elapsed_time/len(results):.2f} seconds")
    print(f"Final results saved to: {final_path}")
    
    # Quick analysis
    if successful_queries > 0:
        yes_answers = len([r for r in results if r.get('predicted_answer') == 'yes'])
        no_answers = len([r for r in results if r.get('predicted_answer') == 'no'])
        avg_confidence = sum([r.get('confidence', 0) for r in results if r.get('predicted_answer') != 'error']) / successful_queries
        
        print(f"\nQuick Analysis:")
        print(f"Yes predictions: {yes_answers} ({yes_answers/successful_queries*100:.1f}%)")
        print(f"No predictions: {no_answers} ({no_answers/successful_queries*100:.1f}%)")
        print(f"Average confidence: {avg_confidence:.3f}")
    
    return results

if __name__ == "__main__":
    results = main()
