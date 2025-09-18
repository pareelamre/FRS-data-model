#!/usr/bin/env python3
"""
Test SCADS.ai API connection before running full retry
"""

import json
from openai import OpenAI

def test_api_connection():
    """Test the SCADS.ai API connection"""
    print("Testing SCADS.ai API connection...")
    
    api_key = "sk-992ZHrtsP8xs-Yzf6Vy98A"
    
    client = OpenAI(
        api_key=api_key,
        base_url="https://llm.scads.ai/v1"
    )
    
    try:
        response = client.chat.completions.create(
            model="deepseek-ai/DeepSeek-R1",
            messages=[
                {"role": "user", "content": "Please respond with a simple JSON: {\"test\": \"success\", \"message\": \"API is working\"}"}
            ],
            temperature=0.1,
            max_tokens=100
        )
        
        response_text = response.choices[0].message.content.strip()
        print(f"✅ API Response: {response_text}")
        
        # Try to parse JSON
        if '{' in response_text:
            json_start = response_text.find('{')
            json_end = response_text.rfind('}') + 1
            json_text = response_text[json_start:json_end]
            parsed = json.loads(json_text)
            print(f"✅ JSON parsing successful: {parsed}")
        
        return True
        
    except Exception as e:
        print(f"❌ API test failed: {e}")
        return False

if __name__ == "__main__":
    test_api_connection()
