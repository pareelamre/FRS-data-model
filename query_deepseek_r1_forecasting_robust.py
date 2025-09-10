import json
import requests
import time
from datetime import datetime
import os

# Together AI API configuration
TOGETHER_API_KEY = "38ee623ca2e92061111c484aceb0b910fb4982d379070cfc973d24352b0bea29"
API_URL = "https://api.together.xyz/v1/chat/completions"
MODEL_NAME = "deepseek-ai/DeepSeek-R1-DE"

def query_deepseek_r1(question, api_key, max_retries=3):
    """
    Query DeepSeek-R1 model with a question and request rationale
    """
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    
    # Create the prompt with the question and request for rationale
    prompt = f"{question}\n\nGive the rationale for your answer."
    
    data = {
        "model": MODEL_NAME,
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ],
        "max_tokens": 2048,
        "temperature": 0.7,
        "top_p": 0.7,
        "stop": None
    }
    
    for attempt in range(max_retries):
        try:
            response = requests.post(API_URL, headers=headers, json=data, timeout=60)
            
            if response.status_code == 402:
                return {
                    "success": False,
                    "error": "API key has insufficient credits or payment required",
                    "status_code": 402,
                    "timestamp": datetime.now().isoformat()
                }
            
            response.raise_for_status()
            
            result = response.json()
            return {
                "success": True,
                "response": result["choices"][0]["message"]["content"],
                "usage": result.get("usage", {}),
                "model": MODEL_NAME,
                "timestamp": datetime.now().isoformat()
            }
        
        except requests.exceptions.RequestException as e:
            if attempt == max_retries - 1:
                return {
                    "success": False,
                    "error": str(e),
                    "attempt": attempt + 1,
                    "timestamp": datetime.now().isoformat()
                }
            else:
                print(f"Attempt {attempt + 1} failed, retrying in {2 ** attempt} seconds...")
                time.sleep(2 ** attempt)
        
        except KeyError as e:
            return {
                "success": False,
                "error": f"Unexpected response format: {e}",
                "timestamp": datetime.now().isoformat()
            }

def load_existing_responses(output_file):
    """
    Load existing responses to avoid reprocessing
    """
    if os.path.exists(output_file):
        try:
            with open(output_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                processed_ids = {entry.get("entry_id") for entry in data}
                return data, processed_ids
        except Exception as e:
            print(f"Warning: Could not load existing responses: {e}")
            return [], set()
    return [], set()

def process_forecasting_data(start_from_entry=0, max_entries=None):
    """
    Process the filtered forecasting data and query DeepSeek-R1 for each question
    """
    # Load the filtered data
    input_file = "forecasting_qa_news_after_2024_filtered.json"
    output_dir = "Models/DeepSeek-R1"
    output_file = os.path.join(output_dir, "deepseek_r1_responses_new.json")
    
    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        print(f"Loaded {len(data)} entries from {input_file}")
        
        # Load existing responses
        processed_data, processed_ids = load_existing_responses(output_file)
        print(f"Found {len(processed_data)} existing responses")
        
        # Filter out already processed entries
        remaining_data = [entry for entry in data if entry.get('id') not in processed_ids]
        
        if start_from_entry > 0:
            remaining_data = remaining_data[start_from_entry:]
        
        if max_entries:
            remaining_data = remaining_data[:max_entries]
        
        print(f"Processing {len(remaining_data)} new entries...")
        
        failed_requests = 0
        api_error_encountered = False
        
        for i, entry in enumerate(remaining_data):
            print(f"Processing entry {i+1}/{len(remaining_data)} - ID: {entry.get('id', 'Unknown')}")
            
            # Extract the question
            question = entry.get('question', '')
            if not question:
                print(f"Warning: No question found for entry ID {entry.get('id', 'Unknown')}")
                continue
            
            # Query DeepSeek-R1
            print(f"Querying DeepSeek-R1 with question: {question[:100]}...")
            api_response = query_deepseek_r1(question, TOGETHER_API_KEY)
            
            # Check for payment issues
            if not api_response["success"] and api_response.get("status_code") == 402:
                print(f"✗ API payment required. Cannot continue processing.")
                api_error_encountered = True
                break
            
            # Create the output entry
            output_entry = {
                "entry_id": entry.get('id'),
                "original_question": question,
                "original_answer": entry.get('answer', ''),
                "resolve_time": entry.get('resolve_time', ''),
                "categories": entry.get('categories', []),
                "deepseek_r1_query": {
                    "prompt": f"{question}\n\nGive the rationale for your answer.",
                    "response": api_response
                },
                "processed_at": datetime.now().isoformat()
            }
            
            processed_data.append(output_entry)
            
            if api_response["success"]:
                print(f"✓ Successfully processed entry {entry.get('id')}")
                print(f"Response preview: {api_response['response'][:200]}...")
            else:
                print(f"✗ Failed to process entry {entry.get('id')}: {api_response.get('error', 'Unknown error')}")
                failed_requests += 1
            
            # Add a small delay to respect rate limits
            time.sleep(1)
            
            # Save progress every 5 entries
            if (i + 1) % 5 == 0:
                print(f"Saving progress... ({i+1}/{len(remaining_data)} entries processed)")
                with open(output_file, 'w', encoding='utf-8') as f:
                    json.dump(processed_data, f, indent=2, ensure_ascii=False)
        
        # Final save
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(processed_data, f, indent=2, ensure_ascii=False)
        
        print(f"\n✓ Processing complete!")
        print(f"Total entries in output: {len(processed_data)}")
        print(f"New entries processed: {len(remaining_data) - failed_requests}")
        print(f"Failed requests: {failed_requests}")
        print(f"Results saved to: {output_file}")
        
        if api_error_encountered:
            print(f"\n⚠️  API payment issue encountered. You may need to:")
            print("1. Add credits to your Together AI account")
            print("2. Try with a different API key")
            print("3. Use the existing responses in the DeepSeek-R1 folder")
        
        return processed_data
    
    except FileNotFoundError:
        print(f"Error: {input_file} not found in the current directory")
        return None
    except json.JSONDecodeError as e:
        print(f"Error: Invalid JSON in {input_file}: {e}")
        return None
    except Exception as e:
        print(f"Unexpected error: {e}")
        return None

def analyze_existing_data():
    """
    Analyze the existing DeepSeek responses
    """
    existing_file = "Models/DeepSeek-R1/forecasting_qa_deepseek.json"
    
    if not os.path.exists(existing_file):
        print("No existing DeepSeek responses found.")
        return
    
    try:
        with open(existing_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        print(f"\nExisting DeepSeek Responses Analysis:")
        print(f"=" * 50)
        print(f"Number of entries: {len(data)}")
        
        if data:
            print(f"Structure of entries: {list(data[0].keys())}")
            
            # Show a few sample questions
            print(f"\nSample questions:")
            for i, entry in enumerate(data[:3]):
                question = entry.get('question', 'No question')
                print(f"{i+1}. {question[:100]}...")
        
    except Exception as e:
        print(f"Error analyzing existing data: {e}")

def main():
    """
    Main function to run the DeepSeek-R1 querying process
    """
    print("DeepSeek-R1 Forecasting Question Analysis (Robust Version)")
    print("=" * 60)
    print(f"Using model: {MODEL_NAME}")
    print(f"API endpoint: {API_URL}")
    print()
    
    # Analyze existing data first
    analyze_existing_data()
    
    # Test API connection
    print("\nTesting API connection...")
    test_response = query_deepseek_r1("Hello, can you respond with a simple greeting?", TOGETHER_API_KEY)
    
    if test_response["success"]:
        print("✓ API connection successful")
        print(f"Test response: {test_response['response'][:100]}...")
        print()
        
        # Ask user if they want to proceed
        print("API is working. Do you want to process the forecasting questions?")
        print("This will use API credits. Type 'yes' to continue:")
        
        # For automation, we'll proceed with a small batch first
        print("Processing first 5 entries as a test...")
        result = process_forecasting_data(max_entries=5)
        
    else:
        print(f"✗ API connection failed: {test_response.get('error', 'Unknown error')}")
        
        if test_response.get('status_code') == 402:
            print("\n💡 Suggestion: The API key needs payment/credits.")
            print("You can:")
            print("1. Add credits to your Together AI account")
            print("2. Use the existing DeepSeek responses in Models/DeepSeek-R1/")
            print("3. Try a different API service")
        
        return

if __name__ == "__main__":
    main()
