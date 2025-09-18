#!/usr/bin/env python3
"""
Query DeepSeek-R1 via SCADS.ai for forecasting questions using "predicted future event" prompt criteria
Uses format: [question] When answering, first state what concrete event you think will occur. Then give Yes/No, rationale, and confidence.
"""

import json
import os
import time
from datetime import datetime
from openai import OpenAI
import unicodedata

def normalize_text(text):
    """Normalize Unicode text to prevent encoding errors"""
    if isinstance(text, str):
        # Normalize Unicode and remove problematic characters
        text = unicodedata.normalize('NFKC', text)
        # Replace any remaining problematic characters
        text = text.encode('utf-8', errors='replace').decode('utf-8')
    return text

def load_forecasting_data():
    """Load the filtered forecasting questions"""
    with open('forecasting_qa_news_after_2024_filtered.json', 'r', encoding='utf-8') as f:
        return json.load(f)

def create_output_directory():
    """Create output directory if it doesn't exist"""
    output_dir = "Models/DeepSeek-R1"
    os.makedirs(output_dir, exist_ok=True)
    return output_dir

def format_predicted_future_event_prompt(question_data):
    """Format the question using the predicted future event prompt criteria"""
    question = normalize_text(question_data.get('question', ''))
    description = normalize_text(question_data.get('description_text', ''))
    resolution_criteria = normalize_text(question_data.get('resolution_criteria_text', ''))
    
    # Build the context information
    context_parts = []
    if description:
        context_parts.append(f"Description: {description}")
    if resolution_criteria:
        context_parts.append(f"Resolution Criteria: {resolution_criteria}")
    
    context = "\n\n".join(context_parts) if context_parts else ""
    
    # Create the prompt using the specified format - [question] should be the actual question text
    prompt = f"""{question}

{context}

When answering, first state what concrete event you think will occur. Then give Yes/No, rationale, and confidence.

Please structure your response as follows:
1. Concrete Event Prediction: [Describe the specific event you predict will happen]
2. Answer: [Yes/No]
3. Rationale: [Your detailed reasoning]
4. Confidence: [0.0 to 1.0]"""

    return prompt

def query_deepseek_r1(client, prompt):
    """Query DeepSeek-R1 with retry logic and Unicode safety"""
    max_retries = 3
    
    for attempt in range(max_retries):
        try:
            # Ensure prompt is properly encoded
            normalized_prompt = normalize_text(prompt)
            
            response = client.chat.completions.create(
                model="deepseek-ai/DeepSeek-R1",
                messages=[{"role": "user", "content": normalized_prompt}],
                temperature=0.7,
                max_tokens=2000
            )
            
            # Normalize the response content
            response_content = normalize_text(response.choices[0].message.content)
            return response_content
            
        except Exception as e:
            print(f"Attempt {attempt + 1} failed: {e}")
            if attempt < max_retries - 1:
                wait_time = 2 ** attempt
                print(f"Waiting {wait_time} seconds before retry...")
                time.sleep(wait_time)
            else:
                raise e

def parse_structured_response(response_text):
    """Parse the structured response format"""
    try:
        # Initialize result dictionary
        result = {
            "concrete_event": "",
            "answer": "",
            "rationale": "",
            "confidence": "",
            "raw_response": normalize_text(response_text)
        }
        
        # Split response into lines for parsing
        lines = response_text.split('\n')
        current_section = None
        current_content = []
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
                
            # Check for section headers
            if "concrete event" in line.lower() and ":" in line:
                if current_section and current_content:
                    result[current_section] = ' '.join(current_content).strip()
                current_section = "concrete_event"
                current_content = [line.split(':', 1)[1].strip()] if ':' in line else []
            elif "answer:" in line.lower():
                if current_section and current_content:
                    result[current_section] = ' '.join(current_content).strip()
                current_section = "answer"
                current_content = [line.split(':', 1)[1].strip()] if ':' in line else []
            elif "rationale:" in line.lower():
                if current_section and current_content:
                    result[current_section] = ' '.join(current_content).strip()
                current_section = "rationale"
                current_content = [line.split(':', 1)[1].strip()] if ':' in line else []
            elif "confidence:" in line.lower():
                if current_section and current_content:
                    result[current_section] = ' '.join(current_content).strip()
                current_section = "confidence"
                current_content = [line.split(':', 1)[1].strip()] if ':' in line else []
            else:
                # Continue accumulating content for current section
                if current_section:
                    current_content.append(line)
        
        # Don't forget the last section
        if current_section and current_content:
            result[current_section] = ' '.join(current_content).strip()
        
        # Extract simple yes/no from answer
        answer_text = result.get("answer", "").lower()
        if "yes" in answer_text:
            result["parsed_answer"] = "yes"
        elif "no" in answer_text:
            result["parsed_answer"] = "no"
        else:
            result["parsed_answer"] = "uncertain"
        
        # Try to extract numeric confidence
        confidence_text = result.get("confidence", "")
        try:
            # Look for decimal number in confidence
            import re
            confidence_match = re.search(r'(\d+\.?\d*)', confidence_text)
            if confidence_match:
                confidence_value = float(confidence_match.group(1))
                # Normalize to 0-1 range if needed
                if confidence_value > 1:
                    confidence_value = confidence_value / 100
                result["parsed_confidence"] = confidence_value
            else:
                result["parsed_confidence"] = None
        except:
            result["parsed_confidence"] = None
        
        return result
        
    except Exception as e:
        return {
            "error": f"Parsing error: {e}",
            "raw_response": normalize_text(response_text)
        }

def save_progress(results, output_dir, filename="predicted_future_events_responses.json"):
    """Save current progress to file"""
    filepath = os.path.join(output_dir, filename)
    
    # Normalize all text in results before saving
    normalized_results = []
    for result in results:
        normalized_result = {}
        for key, value in result.items():
            if isinstance(value, str):
                normalized_result[key] = normalize_text(value)
            elif isinstance(value, dict):
                normalized_dict = {}
                for k, v in value.items():
                    normalized_dict[k] = normalize_text(v) if isinstance(v, str) else v
                normalized_result[key] = normalized_dict
            else:
                normalized_result[key] = value
        normalized_results.append(normalized_result)
    
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(normalized_results, f, indent=2, ensure_ascii=False)
    return filepath

def load_existing_progress(output_dir, filename="predicted_future_events_responses.json"):
    """Load existing progress to resume processing"""
    filepath = os.path.join(output_dir, filename)
    if os.path.exists(filepath):
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                existing_results = json.load(f)
            processed_ids = {
                result['original_question_data']['id'] 
                for result in existing_results 
                if 'original_question_data' in result and 'id' in result['original_question_data']
            }
            return existing_results, processed_ids
        except Exception as e:
            print(f"Error loading existing progress: {e}")
            return [], set()
    return [], set()

def main():
    print("DeepSeek-R1 Predicted Future Events Analysis via SCADS.ai")
    print("=" * 60)
    print("Prompt Format: [question] When answering, first state what concrete event you think will occur.")
    print("Then give Yes/No, rationale, and confidence.")
    print()
    
    # Initialize OpenAI client for SCADS.ai
    api_key = "sk-992ZHrtsP8xs-Yzf6Vy98A"
    client = OpenAI(
        base_url="https://llm.scads.ai/v1",
        api_key=api_key
    )
    
    # Test API connection first
    print("Testing API connection...")
    try:
        test_response = client.chat.completions.create(
            model="deepseek-ai/DeepSeek-R1",
            messages=[{"role": "user", "content": "Hello, please respond with 'API connection successful'"}],
            max_tokens=50
        )
        print(f"✓ API connection successful: {test_response.choices[0].message.content}")
    except Exception as e:
        print(f"✗ API connection failed: {e}")
        return
    
    # Load data and create output directory
    print("\nLoading forecasting data...")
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
    
    # Process all remaining questions
    print(f"\nReady to process {len(remaining_questions)} questions.")
    print("Processing ALL questions...")
    
    questions_to_process = remaining_questions
    
    # Process questions
    results = existing_results.copy()
    start_time = time.time()
    successful_count = 0
    error_count = 0
    
    for i, question_data in enumerate(questions_to_process):
        try:
            print(f"\n{'='*50}")
            print(f"Processing question {i+1}/{len(questions_to_process)}")
            print(f"ID: {question_data.get('id', 'unknown')}")
            print(f"Question: {question_data.get('question', '')[:100]}...")
            
            # Format prompt using predicted future event criteria
            prompt = format_predicted_future_event_prompt(question_data)
            print(f"Prompt length: {len(prompt)} characters")
            
            # Query DeepSeek-R1
            print("Querying DeepSeek-R1...")
            response = query_deepseek_r1(client, prompt)
            
            # Parse response
            parsed_response = parse_structured_response(response)
            
            # Create result entry
            result = {
                "query_timestamp": datetime.now().isoformat(),
                "question_index": len(processed_ids) + i + 1,
                "model": "deepseek-ai/DeepSeek-R1",
                "api_source": "SCADS.ai",
                "prompt_type": "predicted_future_events",
                "prompt_used": normalize_text(prompt),
                "response": parsed_response,
                "original_question_data": question_data
            }
            
            results.append(result)
            
            # Print summary
            if "error" not in parsed_response:
                print(f"✓ Successfully processed")
                print(f"  Concrete Event: {parsed_response.get('concrete_event', '')[:100]}...")
                print(f"  Answer: {parsed_response.get('parsed_answer', 'N/A')}")
                print(f"  Confidence: {parsed_response.get('parsed_confidence', 'N/A')}")
                successful_count += 1
            else:
                print(f"✗ Parsing failed: {parsed_response.get('error', 'Unknown error')}")
                error_count += 1
            
            # Save progress every 3 questions for better safety
            if (i + 1) % 3 == 0:
                save_path = save_progress(results, output_dir)
                print(f"\nProgress saved to: {save_path}")
                print(f"Processed {i + 1}/{len(questions_to_process)} questions so far...")
            
            # Rate limiting to avoid overwhelming the API (reduced for efficiency)
            time.sleep(2)
            
        except Exception as e:
            print(f"✗ Error processing question {i+1}: {e}")
            error_result = {
                "query_timestamp": datetime.now().isoformat(),
                "question_index": len(processed_ids) + i + 1,
                "model": "deepseek-ai/DeepSeek-R1",
                "api_source": "SCADS.ai",
                "prompt_type": "predicted_future_events",
                "error": normalize_text(str(e)),
                "original_question_data": question_data
            }
            results.append(error_result)
            error_count += 1
    
    # Final save
    final_path = save_progress(results, output_dir)
    
    # Summary
    elapsed_time = time.time() - start_time
    
    print(f"\n" + "=" * 60)
    print("PROCESSING COMPLETE!")
    print(f"Questions processed this session: {len(questions_to_process)}")
    print(f"Successful queries: {successful_count}")
    print(f"Failed queries: {error_count}")
    print(f"Total questions in dataset: {len(results)}")
    print(f"Time elapsed: {elapsed_time:.2f} seconds")
    print(f"Average time per question: {elapsed_time/len(questions_to_process):.2f} seconds")
    print(f"Final results saved to: {final_path}")
    
    # Show some sample results
    if successful_count > 0:
        print(f"\nSample successful responses:")
        sample_count = 0
        for result in reversed(results):
            if "error" not in result.get("response", {}) and sample_count < 3:
                response = result["response"]
                original_q = result["original_question_data"]
                print(f"\n--- Sample {sample_count + 1} ---")
                print(f"Question: {original_q.get('question', '')[:80]}...")
                print(f"Actual Answer: {original_q.get('answer', 'N/A')}")
                print(f"Predicted Event: {response.get('concrete_event', '')[:80]}...")
                print(f"Model Answer: {response.get('parsed_answer', 'N/A')}")
                print(f"Confidence: {response.get('parsed_confidence', 'N/A')}")
                sample_count += 1
    
    return results

if __name__ == "__main__":
    results = main()
