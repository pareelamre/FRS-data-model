#!/usr/bin/env python3
"""
Retry failed queries from the DeepSeek-R1 forecasting run
Uses the SCADS.ai API to re-query the questions that previously failed
"""

import json
import os
import time
from openai import OpenAI

def load_failed_queries():
    """Load the list of failed queries"""
    with open('Models/DeepSeek-R1/failed_queries.json', 'r', encoding='utf-8') as f:
        return json.load(f)

def load_original_data():
    """Load the original filtered dataset"""
    with open('forecasting_qa_news_after_2024_filtered.json', 'r', encoding='utf-8') as f:
        return json.load(f)

def setup_client():
    """Setup OpenAI client for SCADS.ai"""
    api_key = "sk-992ZHrtsP8xs-Yzf6Vy98A"  # SCADS.ai API key
    
    client = OpenAI(
        api_key=api_key,
        base_url="https://llm.scads.ai/v1"
    )
    
    return client

def create_prompt(question_data):
    """Create a standardized prompt for forecasting questions"""
    question = question_data.get('question', '')
    description = question_data.get('description_text', '')
    resolution_criteria = question_data.get('resolution_criteria_text', '')
    
    prompt = f"""You are an expert forecaster analyzing prediction questions. Please analyze this forecasting question and provide your prediction.

Question: {question}

Background: {description}

Resolution Criteria: {resolution_criteria}

Please provide your analysis in the following JSON format:
{{
    "predicted_answer": "yes/no/uncertain",
    "confidence": 0.75,
    "reasoning": "Your detailed reasoning here",
    "key_factors": ["factor1", "factor2", "factor3"],
    "confidence_explanation": "Why you chose this confidence level"
}}

Focus on:
1. Analyzing the specific conditions for resolution
2. Considering available evidence and trends
3. Providing a clear yes/no/uncertain prediction
4. Explaining your confidence level (0.0 to 1.0)
5. Returning valid JSON only"""

    return prompt

def query_single_question(client, question_data, retry_count=3):
    """Query a single question with retry logic"""
    prompt = create_prompt(question_data)
    
    for attempt in range(retry_count):
        try:
            print(f"  Attempt {attempt + 1}/{retry_count}...")
            
            response = client.chat.completions.create(
                model="deepseek-ai/DeepSeek-R1",
                messages=[
                    {"role": "user", "content": prompt}
                ],
                temperature=0.1,
                max_tokens=2000
            )
            
            response_text = response.choices[0].message.content.strip()
            
            # Try to extract JSON from the response
            try:
                # Look for JSON block
                if '```json' in response_text:
                    json_start = response_text.find('```json') + 7
                    json_end = response_text.find('```', json_start)
                    json_text = response_text[json_start:json_end].strip()
                elif '{' in response_text:
                    # Find first { and last }
                    json_start = response_text.find('{')
                    json_end = response_text.rfind('}') + 1
                    json_text = response_text[json_start:json_end]
                else:
                    raise ValueError("No JSON found in response")
                
                # Parse the JSON
                parsed_response = json.loads(json_text)
                
                # Validate required fields
                required_fields = ['predicted_answer', 'confidence', 'reasoning']
                if not all(field in parsed_response for field in required_fields):
                    raise ValueError(f"Missing required fields. Got: {list(parsed_response.keys())}")
                
                return {
                    'response': parsed_response,
                    'raw_response': response_text,
                    'original_question_data': question_data
                }
                
            except (json.JSONDecodeError, ValueError) as e:
                if attempt == retry_count - 1:  # Last attempt
                    return {
                        'error': f"JSON decode error: {str(e)}",
                        'raw_response': response_text,
                        'original_question_data': question_data
                    }
                else:
                    print(f"    JSON parsing failed: {e}. Retrying...")
                    time.sleep(2)
                    continue
                    
        except Exception as e:
            if attempt == retry_count - 1:  # Last attempt
                return {
                    'error': str(e),
                    'original_question_data': question_data
                }
            else:
                print(f"    API error: {e}. Retrying...")
                time.sleep(5)
                continue
    
    return {
        'error': 'Max retries exceeded',
        'original_question_data': question_data
    }

def retry_failed_queries():
    """Main function to retry failed queries"""
    print("🔄 RETRYING FAILED DEEPSEEK-R1 QUERIES")
    print("=" * 60)
    
    # Load data
    failed_queries = load_failed_queries()
    original_data = load_original_data()
    
    print(f"Found {len(failed_queries)} failed queries to retry")
    
    # Create mapping of question IDs to original data
    id_to_data = {item['id']: item for item in original_data}
    
    # Setup API client
    client = setup_client()
    
    # Results storage
    retry_results = []
    successful_retries = 0
    failed_retries = 0
    
    for i, failed_query in enumerate(failed_queries):
        question_id = failed_query['question_id']
        
        # Find the original question data
        if question_id not in id_to_data:
            print(f"❌ Entry {i+1}: Question ID {question_id} not found in original data")
            continue
        
        question_data = id_to_data[question_id]
        question_text = question_data.get('question', '')[:80] + "..."
        
        print(f"\n🔄 Retrying {i+1}/{len(failed_queries)}: ID {question_id}")
        print(f"   Question: {question_text}")
        print(f"   Original error: {failed_query.get('error_type', 'Unknown')}")
        
        # Query the question
        result = query_single_question(client, question_data)
        
        if 'error' in result:
            print(f"   ❌ Still failed: {result['error']}")
            failed_retries += 1
        else:
            print(f"   ✅ Success!")
            print(f"   Prediction: {result['response'].get('predicted_answer', 'N/A')}")
            print(f"   Confidence: {result['response'].get('confidence', 'N/A')}")
            successful_retries += 1
        
        retry_results.append(result)
        
        # Rate limiting
        time.sleep(3)
    
    print(f"\n" + "=" * 60)
    print("RETRY SUMMARY:")
    print(f"Successful retries: {successful_retries}")
    print(f"Failed retries: {failed_retries}")
    print(f"Success rate: {(successful_retries / len(failed_queries) * 100):.1f}%")
    
    # Save retry results
    output_file = 'Models/DeepSeek-R1/retry_results.json'
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(retry_results, f, indent=2, ensure_ascii=False)
    
    print(f"\n💾 Retry results saved to: {output_file}")
    
    # If we have successful retries, update the main responses file
    if successful_retries > 0:
        print(f"\n🔧 Updating main responses file...")
        update_main_responses(retry_results, failed_queries)
    
    return retry_results

def update_main_responses(retry_results, failed_queries):
    """Update the main responses file with successful retries"""
    try:
        # Load the current responses
        with open('Models/DeepSeek-R1/scads_deepseek_r1_responses.json', 'r', encoding='utf-8') as f:
            main_responses = json.load(f)
        
        # Create a mapping of failed query indices
        failed_indices = {fq['index'] - 1: fq for fq in failed_queries}  # Convert to 0-based index
        
        # Update successful retries
        updated_count = 0
        for i, retry_result in enumerate(retry_results):
            if 'error' not in retry_result:  # Successful retry
                failed_query = failed_queries[i]
                response_index = failed_query['index'] - 1  # Convert to 0-based index
                
                if response_index < len(main_responses):
                    main_responses[response_index] = retry_result
                    updated_count += 1
        
        # Save the updated responses
        backup_file = 'Models/DeepSeek-R1/scads_deepseek_r1_responses_backup.json'
        with open(backup_file, 'w', encoding='utf-8') as f:
            json.dump(main_responses, f, indent=2, ensure_ascii=False)
        
        print(f"   ✅ Updated {updated_count} entries in main responses file")
        print(f"   📦 Backup saved to: {backup_file}")
        
        # Replace the original file
        os.replace(backup_file, 'Models/DeepSeek-R1/scads_deepseek_r1_responses.json')
        print(f"   ✅ Main responses file updated successfully")
        
    except Exception as e:
        print(f"   ❌ Error updating main responses file: {e}")

if __name__ == "__main__":
    retry_failed_queries()
