#!/usr/bin/env python3
"""
Quick manual attempt for question 15651
"""

import json
import os
from datetime import datetime
from openai import OpenAI

def load_api_key():
    """Load API key from file."""
    try:
        with open('apiKey.txt', 'r') as f:
            return f.read().strip()
    except FileNotFoundError:
        print("Error: apiKey.txt file not found!")
        return None

def quick_attempt():
    """Quick manual attempt."""
    
    # Load API key
    api_key = load_api_key()
    if not api_key:
        return None
    
    # Initialize client
    client = OpenAI(
        api_key=api_key,
        base_url="https://llm.scads.ai/v1"
    )
    
    # Simple prompt
    prompt = """Question: Will the total number of people staying in NYC homeless shelters exceed 100,000 for any day of 2023?

Context: New York City shelters housed a record number of people in fiscal year 2022, with an average daily census of over 50,000 people. The number has been rising steadily since 2011.

Answer with Yes or No and your confidence level (0-1):"""
    
    print("Attempting quick query...")
    
    try:
        response = client.chat.completions.create(
            model="deepseek-ai/DeepSeek-R1",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=500,
            timeout=30
        )
        
        content = response.choices[0].message.content
        print(f"Raw response: {content}")
        
        return content
        
    except Exception as e:
        print(f"Error: {e}")
        return None

def main():
    content = quick_attempt()
    if content:
        print("SUCCESS!")
    else:
        print("Failed")

if __name__ == "__main__":
    main()