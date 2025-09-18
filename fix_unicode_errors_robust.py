#!/usr/bin/env python3
"""
Robust script to fix error entries in resolution_aligned_responses.json
Includes Unicode handling, multiple retry attempts, and improved error handling
"""

import json
import time
import logging
import unicodedata
import re
from datetime import datetime
from openai import OpenAI
from typing import Dict, Any, Optional

# Setup logging with UTF-8 encoding
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('unicode_error_fix.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class UnicodeRobustAPIClient:
    def __init__(self, api_key_file: str = "apiKey.txt"):
        """Initialize the API client with robust Unicode handling"""
        try:
            with open(api_key_file, 'r', encoding='utf-8') as f:
                api_key = f.read().strip()
            
            self.client = OpenAI(
                api_key=api_key,
                base_url="https://llm.scads.ai/v1"
            )
            logger.info("API client initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize API client: {e}")
            raise

    def clean_unicode_text(self, text: str) -> str:
        """Clean and normalize Unicode text to prevent API issues"""
        if not isinstance(text, str):
            return str(text)
        
        # Normalize Unicode to NFKC form
        text = unicodedata.normalize('NFKC', text)
        
        # Remove or replace problematic Unicode characters
        # Keep only printable ASCII and common Unicode characters
        cleaned_chars = []
        for char in text:
            if ord(char) < 128:  # ASCII characters
                cleaned_chars.append(char)
            elif unicodedata.category(char).startswith('L'):  # Letters
                cleaned_chars.append(char)
            elif unicodedata.category(char).startswith('N'):  # Numbers
                cleaned_chars.append(char)
            elif unicodedata.category(char).startswith('P'):  # Punctuation
                cleaned_chars.append(char)
            elif unicodedata.category(char).startswith('Z'):  # Separators
                cleaned_chars.append(char)
            elif unicodedata.category(char).startswith('S'):  # Symbols
                # Replace problematic symbols with ASCII equivalents
                if char in ['—', '–']:
                    cleaned_chars.append('-')
                elif char in ['"', '"']:
                    cleaned_chars.append('"')
                elif char in [''', ''']:
                    cleaned_chars.append("'")
                else:
                    cleaned_chars.append(char)
            else:
                # Replace other characters with space
                cleaned_chars.append(' ')
        
        text = ''.join(cleaned_chars)
        
        # Remove multiple consecutive spaces
        text = re.sub(r'\s+', ' ', text)
        
        # Ensure text doesn't exceed reasonable length
        if len(text) > 8000:
            text = text[:8000] + "... [truncated]"
        
        return text.strip()

    def create_robust_prompt(self, question: str, resolution_criteria: str) -> str:
        """Create a robust prompt with cleaned Unicode text"""
        # Clean the input texts
        clean_question = self.clean_unicode_text(question)
        clean_criteria = self.clean_unicode_text(resolution_criteria)
        
        prompt = f"""You are an expert forecaster tasked with analyzing a forecasting question that has specific resolution criteria. Your goal is to predict whether the question will resolve as "Yes" or "No" based on the given criteria.

Question: {clean_question}

Resolution Criteria: {clean_criteria}

Please analyze this question carefully and provide your forecast in the following JSON format:

{{
    "answer": "yes" or "no",
    "confidence": confidence_score_between_0_and_1,
    "rationale": "detailed_explanation_of_your_reasoning"
}}

Important guidelines:
1. Answer must be either "yes" or "no" (lowercase)
2. Confidence should be a decimal between 0.0 and 1.0
3. Rationale should explain your reasoning based on the resolution criteria
4. Focus on what the resolution criteria specifically require
5. Consider available information up to the resolution date
6. Be precise and analytical in your reasoning

Respond only with the JSON object, no additional text."""

        return prompt

    def query_with_retries(self, question: str, resolution_criteria: str, max_retries: int = 3) -> Dict[str, Any]:
        """Query the API with multiple retry attempts and robust error handling"""
        
        for attempt in range(max_retries):
            try:
                logger.info(f"Attempt {attempt + 1}/{max_retries} for question: {question[:100]}...")
                
                # Create robust prompt
                prompt = self.create_robust_prompt(question, resolution_criteria)
                
                # Make API call with timeout and specific parameters
                response = self.client.chat.completions.create(
                    model="deepseek-ai/DeepSeek-R1",
                    messages=[
                        {
                            "role": "system", 
                            "content": "You are a precise forecasting expert. Always respond with valid JSON."
                        },
                        {
                            "role": "user", 
                            "content": prompt
                        }
                    ],
                    max_tokens=1000,
                    temperature=0.1,
                    timeout=60
                )
                
                # Extract and clean response
                raw_response = response.choices[0].message.content
                
                if not raw_response:
                    raise ValueError("Empty response from API")
                
                # Clean the response text
                cleaned_response = self.clean_unicode_text(raw_response)
                
                # Try to extract JSON from the response
                json_match = re.search(r'\{.*\}', cleaned_response, re.DOTALL)
                if json_match:
                    json_str = json_match.group()
                else:
                    json_str = cleaned_response
                
                # Parse JSON
                try:
                    parsed_response = json.loads(json_str)
                except json.JSONDecodeError:
                    # Try to fix common JSON issues
                    json_str = json_str.replace("'", '"')
                    json_str = re.sub(r'(\w+):', r'"\1":', json_str)
                    parsed_response = json.loads(json_str)
                
                # Validate response structure
                required_fields = ['answer', 'confidence', 'rationale']
                for field in required_fields:
                    if field not in parsed_response:
                        raise ValueError(f"Missing required field: {field}")
                
                # Validate answer format
                if parsed_response['answer'].lower() not in ['yes', 'no']:
                    raise ValueError(f"Invalid answer: {parsed_response['answer']}")
                
                # Validate confidence
                confidence = float(parsed_response['confidence'])
                if not 0.0 <= confidence <= 1.0:
                    raise ValueError(f"Invalid confidence: {confidence}")
                
                logger.info(f"Successfully processed question on attempt {attempt + 1}")
                
                return {
                    'predicted_answer': parsed_response['answer'].lower(),
                    'confidence': confidence,
                    'rationale': self.clean_unicode_text(parsed_response['rationale']),
                    'raw_response': cleaned_response,
                    'parsed_json': parsed_response,
                    'attempt': attempt + 1
                }
                
            except Exception as e:
                error_msg = str(e)
                logger.warning(f"Attempt {attempt + 1} failed: {error_msg}")
                
                if attempt == max_retries - 1:
                    logger.error(f"All {max_retries} attempts failed for question")
                    return {
                        'predicted_answer': 'error',
                        'confidence': 0.0,
                        'rationale': f"Error after {max_retries} attempts: {error_msg}",
                        'error': error_msg,
                        'attempt': max_retries
                    }
                
                # Wait before retry with exponential backoff
                wait_time = 2 ** attempt
                logger.info(f"Waiting {wait_time} seconds before retry...")
                time.sleep(wait_time)
        
        return {
            'predicted_answer': 'error',
            'confidence': 0.0,
            'rationale': f"Error: Maximum retries ({max_retries}) exceeded",
            'error': f"Maximum retries ({max_retries}) exceeded"
        }

def load_dataset() -> Dict[int, Dict[str, Any]]:
    """Load the original dataset to get question details"""
    try:
        with open('forecasting_qa_news_after_2024_filtered.json', 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Create lookup by id (not question_id)
        dataset = {}
        for item in data:
            dataset[item['id']] = item
        
        logger.info(f"Loaded dataset with {len(dataset)} questions")
        return dataset
    except Exception as e:
        logger.error(f"Failed to load dataset: {e}")
        raise

def find_error_entries(responses_file: str) -> list:
    """Find all entries with error as predicted_answer"""
    try:
        with open(responses_file, 'r', encoding='utf-8') as f:
            responses = json.load(f)
        
        error_entries = []
        for i, entry in enumerate(responses):
            if entry.get('predicted_answer') == 'error':
                error_entries.append((i, entry))
        
        logger.info(f"Found {len(error_entries)} error entries to fix")
        return error_entries
    except Exception as e:
        logger.error(f"Failed to load responses file: {e}")
        raise

def fix_error_entries():
    """Main function to fix error entries"""
    responses_file = r'Models\DeepSeek-R1-ResolutionAligned\resolution_aligned_responses.json'
    
    # Initialize components
    api_client = UnicodeRobustAPIClient()
    dataset = load_dataset()
    error_entries = find_error_entries(responses_file)
    
    if not error_entries:
        logger.info("No error entries found to fix")
        return
    
    # Load current responses
    with open(responses_file, 'r', encoding='utf-8') as f:
        responses = json.load(f)
    
    fixed_count = 0
    total_errors = len(error_entries)
    
    logger.info(f"Starting to fix {total_errors} error entries...")
    
    for i, (entry_index, error_entry) in enumerate(error_entries):
        question_id = error_entry['question_id']
        logger.info(f"\n--- Processing error entry {i + 1}/{total_errors} (Question ID: {question_id}) ---")
        
        # Get original question data
        if question_id not in dataset:
            logger.error(f"Question ID {question_id} not found in dataset")
            continue
        
        original_data = dataset[question_id]
        question_text = original_data['question']
        resolution_criteria = original_data.get('resolution_criteria', '')
        
        logger.info(f"Question: {question_text[:100]}...")
        
        # Query with retries (minimum 3 attempts)
        result = api_client.query_with_retries(
            question=question_text,
            resolution_criteria=resolution_criteria,
            max_retries=3
        )
        
        # Update the entry
        responses[entry_index].update({
            'predicted_answer': result['predicted_answer'],
            'confidence': result['confidence'],
            'rationale': result['rationale'],
            'prompt_variant': 'resolution_alignment',
            'query_timestamp': datetime.now().isoformat(),
            'model': 'deepseek-ai/DeepSeek-R1',
            'api_source': 'SCADS.ai',
            'raw_response': result.get('raw_response', ''),
            'parsed_json': result.get('parsed_json', {}),
            'retry_attempt': result.get('attempt', 0),
            'unicode_cleaned': True
        })
        
        # Remove error field if it exists and we got a valid response
        if result['predicted_answer'] != 'error' and 'error' in responses[entry_index]:
            del responses[entry_index]['error']
        elif result['predicted_answer'] == 'error':
            responses[entry_index]['error'] = result.get('error', 'Unknown error')
        
        if result['predicted_answer'] != 'error':
            fixed_count += 1
            logger.info(f"Successfully fixed entry {i + 1}: {result['predicted_answer']} (confidence: {result['confidence']})")
        else:
            logger.error(f"Failed to fix entry {i + 1}: {result.get('error', 'Unknown error')}")
        
        # Save progress after each fix
        with open(responses_file, 'w', encoding='utf-8') as f:
            json.dump(responses, f, indent=2, ensure_ascii=False)
        
        # Rate limiting - wait between requests
        time.sleep(2)
    
    logger.info(f"\n=== COMPLETION SUMMARY ===")
    logger.info(f"Total error entries processed: {total_errors}")
    logger.info(f"Successfully fixed: {fixed_count}")
    logger.info(f"Still have errors: {total_errors - fixed_count}")
    logger.info(f"Success rate: {(fixed_count / total_errors * 100):.1f}%")

if __name__ == "__main__":
    try:
        fix_error_entries()
    except KeyboardInterrupt:
        logger.info("\nProcess interrupted by user")
    except Exception as e:
        logger.error(f"Process failed with error: {e}")
        raise
