import sys
from pathlib import Path

# Add the project directory to the Python path
project_dir = Path(__file__).resolve().parent
sys.path.insert(0, str(project_dir))

from src.data_io import load_questions

# Load the data and check what columns we have
df = load_questions("../forecasting_qa_news_after_2024_filtered.json")
print(f"Columns: {list(df.columns)}")
print(f"First row: {df.iloc[0].to_dict()}")
print(f"Shape: {df.shape}")
