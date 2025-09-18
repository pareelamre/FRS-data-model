import sys
from pathlib import Path

# Add the project directory to the Python path
project_dir = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_dir))

from src.data_io import load_questions
from src.prompts import build_resolution_alignment
from src.runner import call_model_fn
import json

def main():
    # Load the dataset
    IN = "../forecasting_qa_news_after_2024_filtered.json"
    dfq = load_questions(IN)
    
    # Get the first question
    first_question = dfq.iloc[0]
    question_text = first_question['question']
    resolution_criteria = first_question['resolution_criteria_text']
    question_id = first_question['question_id']
    
    print(f"Testing with question: {question_text}")
    print(f"Resolution criteria: {resolution_criteria[:200]}...")
    
    # Build the resolution-alignment prompt
    prompt = build_resolution_alignment(question_text, resolution_criteria)
    print(f"\nPrompt:\n{prompt}")
    
    # Test the API call
    print("\nCalling DeepSeek API...")
    try:
        response = call_model_fn(prompt, question_id)
        parsed_response = json.loads(response)
        
        print("\n=== API Response ===")
        print(f"Answer: {parsed_response['answer']}")
        print(f"Confidence: {parsed_response['confidence']}")
        print(f"Rationale: {parsed_response['rationale']}")
        
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()
