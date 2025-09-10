#!/usr/bin/env python
# Test script to check SCADS.ai models availability
import os
from openai import OpenAI

# Initialize client with SCADS.ai endpoint
client = OpenAI(
    base_url="https://assistant.llm.scads.ai",
    api_key="sk-992ZHrtsP8xs-Yzf6Vy98A"
)

print("Testing SCADS.ai model access...")
print("=" * 50)

try:
    # Get available models
    print("Available models:")
    print("-" * 20)
    
    models = client.models.list()
    for model in models.data:
        print(f"- {model.id}")
    
    print(f"\nTotal models found: {len(models.data)}")
    
    # Test with a simple question
    if models.data:
        test_model = "HPC-Buddy"  # Default from example
        
        # Check if HPC-Buddy is available
        available_models = [m.id for m in models.data]
        if test_model not in available_models:
            test_model = available_models[0]  # Use first available model
        
        print(f"\nTesting model: {test_model}")
        print("-" * 30)
        
        test_question = "Hello, can you tell me what kind of assistant you are?"
        print(f"Test question: {test_question}")
        
        response = client.chat.completions.create(
            messages=[{"role": "user", "content": test_question}],
            model=test_model
        )
        
        answer = response.choices[0].message.content
        print(f"\nResponse from {test_model}:")
        print(answer)
        
    else:
        print("No models found!")

except Exception as e:
    print(f"Error accessing SCADS.ai models: {e}")
    print(f"Error type: {type(e).__name__}")
    
    # Check if this might be an SSH/authentication issue
    if "authentication" in str(e).lower() or "ssh" in str(e).lower() or "key" in str(e).lower():
        print("\nThis might be an SSH key authentication issue.")
        print("Please provide the SSH key file when ready.")
