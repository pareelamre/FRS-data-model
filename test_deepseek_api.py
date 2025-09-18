#!/usr/bin/env python3
"""
Quick test of DeepSeek-R1 API via SCADS.ai
"""

import json
from openai import OpenAI

def test_api():
    client = OpenAI(
        base_url="https://llm.scads.ai/v1",
        api_key="sk-992ZHrtsP8xs-Yzf6Vy98A"
    )
    
    test_prompt = """[QUESTION]
Will it rain tomorrow?

[RESOLUTION CRITERIA]
This question resolves positively if there is measurable precipitation.

[INSTRUCTIONS]
When answering, explicitly mirror the resolution criteria in your reasoning.
Then answer yes/no, add a brief rationale, and a confidence in [0,1].
Output JSON: {"answer":"yes|no","confidence":float,"rationale":"..."}"""

    try:
        print("Testing DeepSeek-R1 API...")
        response = client.chat.completions.create(
            model="deepseek-ai/DeepSeek-R1",
            messages=[{"role": "user", "content": test_prompt}],
            temperature=0.7,
            max_tokens=500
        )
        
        print("API Response:")
        print(response.choices[0].message.content)
        return True
        
    except Exception as e:
        print(f"API Test Failed: {e}")
        return False

if __name__ == "__main__":
    test_api()
