#!/usr/bin/env python
# Check for DeepSeek-R1 model availability on SCADS.ai
import os
import requests

# Use your SSH key as the token
token = "sk-992ZHrtsP8xs-Yzf6Vy98A"
url = "https://llm.scads.ai/v1/models"
headers = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {token}"
}

print("Checking SCADS.ai for DeepSeek-R1 model...")
print("=" * 50)

try:
    # Get all available models
    print("Fetching all available models...")
    response = requests.get(url, headers=headers)
    
    if response.ok:
        models = response.json()
        available_models = [m.get("id") for m in models.get("data", [])]
        
        print(f"\nTotal models available: {len(available_models)}")
        print("\nAll available models:")
        print("-" * 30)
        
        # Look for DeepSeek models specifically
        deepseek_models = []
        
        for model_id in available_models:
            print(f"- {model_id}")
            if "deepseek" in model_id.lower() or "deep-seek" in model_id.lower():
                deepseek_models.append(model_id)
        
        print(f"\nDeepSeek models found: {len(deepseek_models)}")
        if deepseek_models:
            print("DeepSeek models:")
            for model in deepseek_models:
                print(f"  ✓ {model}")
        else:
            print("  ❌ No DeepSeek models found")
        
        # Check for R1 specifically
        r1_models = []
        for model_id in available_models:
            if "r1" in model_id.lower():
                r1_models.append(model_id)
        
        print(f"\nR1 models found: {len(r1_models)}")
        if r1_models:
            print("R1 models:")
            for model in r1_models:
                print(f"  ✓ {model}")
        else:
            print("  ❌ No R1 models found")
        
        # Test if we can use any DeepSeek or R1 models
        if deepseek_models or r1_models:
            test_models = deepseek_models + r1_models
            test_model = test_models[0]
            
            print(f"\nTesting model: {test_model}")
            print("-" * 30)
            
            test_question = "What is 2+2? Please provide a brief answer."
            
            try:
                response = client.chat.completions.create(
                    messages=[{"role": "user", "content": test_question}],
                    model=test_model,
                    max_tokens=100
                )
                
                answer = response.choices[0].message.content
                print(f"✅ Model {test_model} is working!")
                print(f"Test response: {answer}")
                
            except Exception as e:
                print(f"❌ Error testing model {test_model}: {e}")
        
        else:
            print("\n❌ No DeepSeek or R1 models available to test")
    
    else:
        print("Error:", response.status_code, response.text)

except Exception as e:
    print(f"❌ Error accessing SCADS.ai: {e}")
    print(f"Error type: {type(e).__name__}")
