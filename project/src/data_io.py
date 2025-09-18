import pandas as pd
import json

def load_questions(path: str) -> pd.DataFrame:
    """Load questions from a JSONL file or JSON array file."""
    with open(path, 'r', encoding='utf-8') as f:
        content = f.read().strip()
        
    # Try to parse as JSON array first
    try:
        data = json.loads(content)
        if isinstance(data, list):
            # It's a JSON array
            pass
        else:
            # It's a single JSON object, wrap it in a list
            data = [data]
    except json.JSONDecodeError:
        # If JSON array parsing fails, try JSONL format
        lines = content.split('\n')
        data = [json.loads(line) for line in lines if line.strip()]
    
    df = pd.DataFrame(data)
    
    # Handle different field names for the question ID
    if 'id' in df.columns and 'question_id' not in df.columns:
        df['question_id'] = df['id']
    
    # Handle different field names for the actual answer
    if 'actual_answer' in df.columns:
        df['y_true'] = df['actual_answer'].map({'yes': 1, 'no': 0})
    elif 'answer' in df.columns:
        df['y_true'] = df['answer'].map({'yes': 1, 'no': 0})
    else:
        # If no answer field found, set a default or raise an error
        print("Warning: No answer field found in dataset")
        df['y_true'] = 0  # Default value
    
    return df
