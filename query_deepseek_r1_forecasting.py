import json
import requests
import time
from datetime import datetime
import os

# Together AI API configuration
TOGETHER_API_KEY = "38ee623ca2e92061111c484aceb0b910fb4982d379070cfc973d24352b0bea29"
API_URL = "https://api.together.xyz/v1/chat/completions"
MODEL_NAME = "deepseek-ai/DeepSeek-R1-DE"

def query_deepseek_r1(question, api_key):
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
    
    try:
        response = requests.post(API_URL, headers=headers, json=data, timeout=60)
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
        return {
            "success": False,
            "error": str(e),
            "timestamp": datetime.now().isoformat()
        }
    except KeyError as e:
        return {
            "success": False,
            "error": f"Unexpected response format: {e}",
            "timestamp": datetime.now().isoformat()
        }

def process_forecasting_data():
    """
    Process the filtered forecasting data and query DeepSeek-R1 for each question
    """
    # Load the filtered data
    input_file = "forecasting_qa_news_after_2024_filtered.json"
    output_dir = "Models/DeepSeek-R1"
    output_file = os.path.join(output_dir, "deepseek_r1_responses.json")
    
    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        print(f"Loaded {len(data)} entries from {input_file}")
        
        processed_data = []
        failed_requests = 0
        
        for i, entry in enumerate(data):
            print(f"Processing entry {i+1}/{len(data)} - ID: {entry.get('id', 'Unknown')}")
            
            # Extract the question
            question = entry.get('question', '')
            if not question:
                print(f"Warning: No question found for entry ID {entry.get('id', 'Unknown')}")
                continue
            
            # Query DeepSeek-R1
            print(f"Querying DeepSeek-R1 with question: {question[:100]}...")
            api_response = query_deepseek_r1(question, TOGETHER_API_KEY)
            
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
            
            # Save progress every 10 entries
            if (i + 1) % 10 == 0:
                print(f"Saving progress... ({i+1}/{len(data)} entries processed)")
                with open(output_file, 'w', encoding='utf-8') as f:
                    json.dump(processed_data, f, indent=2, ensure_ascii=False)
        
        # Final save
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(processed_data, f, indent=2, ensure_ascii=False)
        
        print(f"\n✓ Processing complete!")
        print(f"Total entries processed: {len(processed_data)}")
        print(f"Successful requests: {len(processed_data) - failed_requests}")
        print(f"Failed requests: {failed_requests}")
        print(f"Results saved to: {output_file}")
        
        # Generate summary statistics
        successful_entries = [entry for entry in processed_data if entry["deepseek_r1_query"]["response"]["success"]]
        
        if successful_entries:
            total_tokens_used = sum(
                entry["deepseek_r1_query"]["response"].get("usage", {}).get("total_tokens", 0)
                for entry in successful_entries
            )
            print(f"Total tokens used: {total_tokens_used}")
            print(f"Average tokens per request: {total_tokens_used / len(successful_entries):.1f}")
        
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

def main():
    """
    Main function to run the DeepSeek-R1 querying process
    """
    print("DeepSeek-R1 Forecasting Question Analysis")
    print("=" * 50)
    print(f"Using model: {MODEL_NAME}")
    print(f"API endpoint: {API_URL}")
    print()
    
    # Test API connection first
    print("Testing API connection...")
    test_response = query_deepseek_r1("Hello, can you respond with a simple greeting?", TOGETHER_API_KEY)
    
    if test_response["success"]:
        print("✓ API connection successful")
        print(f"Test response: {test_response['response'][:100]}...")
        print()
    else:
        print(f"✗ API connection failed: {test_response.get('error', 'Unknown error')}")
        print("Please check your API key and try again.")
        return
    
    # Process the forecasting data
    result = process_forecasting_data()
    
    if result:
        print("\n" + "=" * 50)
        print("Processing completed successfully!")
    else:
        print("\n" + "=" * 50)
        print("Processing failed. Please check the error messages above.")

if __name__ == "__main__":
    main()
