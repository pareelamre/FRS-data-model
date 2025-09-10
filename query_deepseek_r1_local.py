import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from datetime import datetime
import os
import gc

def setup_model():
    """
    Setup the DeepSeek-R1 model using transformers
    """
    model_name = "deepseek-ai/DeepSeek-R1-Distill-Llama-70B"
    
    print(f"Loading model: {model_name}")
    print("This may take a while as it's a large model...")
    
    try:
        # Check if CUDA is available
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {device}")
        
        # Load tokenizer
        print("Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # Load model with appropriate settings for large model
        print("Loading model...")
        if device == "cuda":
            # Use float16 to save memory
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.float16,
                device_map="auto",
                trust_remote_code=True
            )
        else:
            print("Warning: Running on CPU will be very slow for this large model")
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.float32,
                trust_remote_code=True
            )
            model = model.to(device)
        
        print("✓ Model loaded successfully")
        return tokenizer, model, device
        
    except Exception as e:
        print(f"✗ Error loading model: {e}")
        print("This might be due to:")
        print("1. Insufficient GPU memory (model is 70B parameters)")
        print("2. Missing transformers dependencies")
        print("3. Network issues downloading the model")
        return None, None, None

def query_deepseek_local(question, tokenizer, model, device):
    """
    Query DeepSeek-R1 model locally with a question and request rationale
    """
    try:
        # Create the prompt with the question and request for rationale
        prompt = f"{question}\n\nGive the rationale for your answer."
        
        messages = [
            {"role": "user", "content": prompt}
        ]
        
        # Apply chat template
        inputs = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(device)
        
        # Generate response
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=1024,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )
        
        # Decode the response
        response = tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[-1]:], 
            skip_special_tokens=True
        )
        
        return {
            "success": True,
            "response": response.strip(),
            "model": "deepseek-ai/DeepSeek-R1-Distill-Llama-70B",
            "timestamp": datetime.now().isoformat(),
            "device": device
        }
        
    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "timestamp": datetime.now().isoformat()
        }

def query_deepseek_pipeline(question, pipe):
    """
    Alternative method using pipeline (might be more memory efficient)
    """
    try:
        prompt = f"{question}\n\nGive the rationale for your answer."
        
        messages = [
            {"role": "user", "content": prompt}
        ]
        
        # Generate response using pipeline
        response = pipe(messages, max_new_tokens=1024, temperature=0.7, top_p=0.9)
        
        return {
            "success": True,
            "response": response[0]["generated_text"][-1]["content"],
            "model": "deepseek-ai/DeepSeek-R1-Distill-Llama-70B",
            "method": "pipeline",
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "timestamp": datetime.now().isoformat()
        }

def process_forecasting_data_local(max_entries=None, use_pipeline_method=False):
    """
    Process the filtered forecasting data using local DeepSeek-R1 model
    """
    # Load the filtered data
    input_file = "forecasting_qa_news_after_2024_filtered.json"
    output_dir = "Models/DeepSeek-R1"
    output_file = os.path.join(output_dir, "deepseek_r1_local_responses.json")
    
    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        print(f"Loaded {len(data)} entries from {input_file}")
        
        if max_entries:
            data = data[:max_entries]
            print(f"Processing first {max_entries} entries as requested")
        
        # Setup model
        if use_pipeline_method:
            print("Setting up model using pipeline method...")
            try:
                pipe = pipeline(
                    "text-generation", 
                    model="deepseek-ai/DeepSeek-R1-Distill-Llama-70B",
                    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                    device_map="auto" if torch.cuda.is_available() else None
                )
                tokenizer, model, device = None, None, None
                print("✓ Pipeline setup complete")
            except Exception as e:
                print(f"✗ Pipeline setup failed: {e}")
                return None
        else:
            tokenizer, model, device = setup_model()
            if tokenizer is None:
                return None
            pipe = None
        
        processed_data = []
        failed_requests = 0
        
        for i, entry in enumerate(data):
            print(f"\nProcessing entry {i+1}/{len(data)} - ID: {entry.get('id', 'Unknown')}")
            
            # Extract the question
            question = entry.get('question', '')
            if not question:
                print(f"Warning: No question found for entry ID {entry.get('id', 'Unknown')}")
                continue
            
            print(f"Question: {question[:100]}...")
            
            # Query DeepSeek-R1
            if use_pipeline_method and pipe:
                api_response = query_deepseek_pipeline(question, pipe)
            else:
                api_response = query_deepseek_local(question, tokenizer, model, device)
            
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
            
            # Save progress every 5 entries and clear memory
            if (i + 1) % 5 == 0:
                print(f"\nSaving progress... ({i+1}/{len(data)} entries processed)")
                with open(output_file, 'w', encoding='utf-8') as f:
                    json.dump(processed_data, f, indent=2, ensure_ascii=False)
                
                # Clear GPU memory
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()
        
        # Final save
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(processed_data, f, indent=2, ensure_ascii=False)
        
        print(f"\n✓ Processing complete!")
        print(f"Total entries processed: {len(processed_data)}")
        print(f"Successful requests: {len(processed_data) - failed_requests}")
        print(f"Failed requests: {failed_requests}")
        print(f"Results saved to: {output_file}")
        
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

def test_model_setup():
    """
    Test if the model can be loaded and run a simple query
    """
    print("Testing model setup...")
    
    # Test with pipeline method first (usually more stable)
    try:
        print("Testing pipeline method...")
        pipe = pipeline(
            "text-generation", 
            model="deepseek-ai/DeepSeek-R1-Distill-Llama-70B",
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None
        )
        
        test_response = query_deepseek_pipeline("What is 2+2?", pipe)
        
        if test_response["success"]:
            print("✓ Pipeline method works!")
            print(f"Test response: {test_response['response'][:100]}...")
            return True, True  # success, use_pipeline
        else:
            print(f"✗ Pipeline method failed: {test_response['error']}")
    
    except Exception as e:
        print(f"✗ Pipeline method error: {e}")
    
    # Test with direct model loading
    try:
        print("Testing direct model loading...")
        tokenizer, model, device = setup_model()
        
        if tokenizer and model:
            test_response = query_deepseek_local("What is 2+2?", tokenizer, model, device)
            
            if test_response["success"]:
                print("✓ Direct model loading works!")
                print(f"Test response: {test_response['response'][:100]}...")
                return True, False  # success, don't use_pipeline
            else:
                print(f"✗ Direct model loading failed: {test_response['error']}")
    
    except Exception as e:
        print(f"✗ Direct model loading error: {e}")
    
    return False, False

def main():
    """
    Main function to run the local DeepSeek-R1 querying process
    """
    print("DeepSeek-R1 Local Forecasting Question Analysis")
    print("=" * 60)
    print("Using Transformers library for local inference")
    print()
    
    # Check system requirements
    print("System check:")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA devices: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            print(f"  GPU {i}: {props.name} ({props.total_memory / 1e9:.1f} GB)")
    print()
    
    # Test model setup
    success, use_pipeline = test_model_setup()
    
    if not success:
        print("✗ Model setup failed. This could be due to:")
        print("1. Insufficient GPU memory (70B model needs ~140GB GPU memory)")
        print("2. Missing dependencies (pip install transformers torch)")
        print("3. Network issues downloading the model")
        print("\nSuggestions:")
        print("- Try a smaller model like DeepSeek-R1-7B if available")
        print("- Use the API version instead")
        print("- Run on a machine with more GPU memory")
        return
    
    print(f"\n✓ Model setup successful! Using {'pipeline' if use_pipeline else 'direct'} method")
    
    # Ask user how many entries to process
    print("\nHow many entries would you like to process?")
    print("- Enter a number (e.g., 5 for testing)")
    print("- Press Enter for all 206 entries (will take a long time)")
    
    try:
        # For automation, let's start with 3 entries
        max_entries = 3
        print(f"Processing first {max_entries} entries for testing...")
        
        result = process_forecasting_data_local(max_entries=max_entries, use_pipeline_method=use_pipeline)
        
        if result:
            print("\n" + "=" * 60)
            print("Processing completed successfully!")
            print("If this worked well, you can run again with more entries.")
        else:
            print("\n" + "=" * 60)
            print("Processing failed. Please check the error messages above.")
    
    except KeyboardInterrupt:
        print("\nProcessing interrupted by user.")
    except Exception as e:
        print(f"\nUnexpected error: {e}")

if __name__ == "__main__":
    main()
