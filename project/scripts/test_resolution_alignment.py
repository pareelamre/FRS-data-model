import sys
from pathlib import Path

# Add the project directory to the Python path
project_dir = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_dir))

from src.data_io import load_questions
from src.runner import run_variant, call_model_fn
from src.prompts import build_resolution_alignment
import json
import pandas as pd

def main():
    # Load the filtered dataset
    IN = "../forecasting_qa_news_after_2024_filtered.json"
    dfq = load_questions(IN)
    
    print(f"Loaded {len(dfq)} questions")
    
    # Test on a small sample first (first 5 questions)
    sample_df = dfq.head(5).copy()
    
    print("Testing resolution-alignment prompt on sample questions...")
    
    # Run resolution alignment variant
    df_res = run_variant(sample_df, "resolution_alignment")
    
    # Save the test results
    output_file = "runs/test_resolution_alignment_sample.jsonl"
    df_res.to_json(output_file, lines=True, orient="records", force_ascii=False)
    
    print(f"Results saved to: {output_file}")
    
    # Display sample results
    print("\n=== Sample Results ===")
    for _, row in df_res.head(3).iterrows():
        print(f"\nQuestion ID: {row['question_id']}")
        print(f"Answer: {row['predicted_answer']}")
        print(f"Confidence: {row['confidence']}")
        print(f"Rationale: {row['rationale'][:200]}...")
        print("-" * 50)

if __name__ == "__main__":
    main()
