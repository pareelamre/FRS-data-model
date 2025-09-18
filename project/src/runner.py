import time
import json
import pandas as pd
import requests
import os

def call_model_fn(prompt: str, question_id: int) -> str:
    """Call the DeepSeek-R1 model via API."""
    
    # Read API key
    with open("../apiKey.txt", "r") as f:
        api_key = f.read().strip()
    
    # DeepSeek API endpoint (updated to correct URL)
    url = "https://api.deepseek.com/chat/completions"
    
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    
    payload = {
        "model": "deepseek-chat",  # Updated model name
        "messages": [
            {
                "role": "user", 
                "content": prompt
            }
        ],
        "max_tokens": 1000,
        "temperature": 0.1,
        "stream": False
    }
    
    try:
        response = requests.post(url, headers=headers, json=payload, timeout=30)
        response.raise_for_status()
        
        result = response.json()
        content = result["choices"][0]["message"]["content"]
        
        # Try to parse the JSON response from the model
        try:
            parsed_response = json.loads(content)
            return json.dumps({
                "answer": parsed_response.get("answer", "no"),
                "confidence": float(parsed_response.get("confidence", 0.5)),
                "rationale": parsed_response.get("rationale", "No rationale provided"),
                "question_id": int(question_id)
            })
        except json.JSONDecodeError:
            # If model doesn't return valid JSON, extract what we can
            return json.dumps({
                "answer": "no",
                "confidence": 0.5,
                "rationale": content[:500],  # Truncate if too long
                "question_id": int(question_id)
            })
            
    except Exception as e:
        print(f"API call failed for question {question_id}: {str(e)}")
        # Return a fallback response
        return json.dumps({
            "answer": "no",
            "confidence": 0.5,
            "rationale": f"API call failed: {str(e)}",
            "question_id": int(question_id)
        })

def run_variant(df: pd.DataFrame, variant: str) -> pd.DataFrame:
    """Run a specific prompt variant."""
    from src.prompts import build_baseline, build_resolution_alignment

    results = []
    for _, row in df.iterrows():
        if variant == "baseline":
            prompt = build_baseline(row['question'])
        elif variant == "resolution_alignment":
            prompt = build_resolution_alignment(row['question'], row['resolution_criteria_text'])
        else:
            raise ValueError("Unknown variant")

        response = call_model_fn(prompt, row['question_id'])
        response_data = json.loads(response)
        results.append({
            "question_id": row['question_id'],
            "predicted_answer": response_data['answer'],
            "confidence": response_data['confidence'],
            "rationale": response_data['rationale'],
            "prompt_variant": variant
        })

    return pd.DataFrame(results)
