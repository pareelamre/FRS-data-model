import os
import json
import pandas as pd
import numpy as np
from datetime import datetime
import spacy
import re
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns

# NOTE: For Flesch Reading Ease, install textstat: pip install textstat

# ========== CONFIGURATION ========== #
FILES = [
    ("Models/DeepSeek-R1/forecasting_qa_deepseek.json", "DeepSeek-R1"),
    ("Models/Llama-3.3-70B-Instruct/forecasting_qa_llama3.3.json", "Llama-3.3-70B"),
    ("Models/Llama-4-Scout-17B-16E-Instruct/forecasting_qa_llama4.json", "Llama-4-Scout-17B"),
]

# ========== LOAD DATA ========== #
all_rows = []
for file_path, model_name in FILES:
    with open(file_path, encoding="utf-8") as f:
        data = json.load(f)
    for entry in data:
        question = entry.get("question", "")
        answer = entry.get("ground_truth", entry.get("answer", ""))
        rationale = entry.get("rationale", "")
        # If rationale is a dict or list, convert to string
        if isinstance(rationale, (dict, list)):
            rationale_str = json.dumps(rationale, ensure_ascii=False)
        else:
            rationale_str = str(rationale)
        all_rows.append({
            "file": model_name,
            "question": question,
            "answer": answer,
            "rationale_text": rationale_str,
        })

rationale_df = pd.DataFrame(all_rows)

# ========== SURFACE-LEVEL METRICS (ANALYTICALLY USEFUL ONLY) ========== #
nlp = spacy.load("en_core_web_sm")

modal_verbs = {"may", "might", "could", "should", "would", "can", "must", "will", "shall"}

# --- Metric functions ---
def count_words(text):
    return len(text.split())

def count_named_entities(text):
    doc = nlp(text)
    return len([ent for ent in doc.ents])

def count_modal_verbs(text):
    tokens = [t.text.lower() for t in nlp(text)]
    return sum(1 for t in tokens if t in modal_verbs)

def type_token_ratio(text):
    tokens = [t.text.lower() for t in nlp(text) if t.is_alpha]
    if not tokens:
        return 0
    return len(set(tokens)) / len(tokens)

def flesch_reading_ease(text):
    try:
        import textstat
        return textstat.flesch_reading_ease(text)
    except ImportError:
        return None

# ========== APPLY METRICS ========== #
rationale_df["rationale_length_words"] = rationale_df["rationale_text"].apply(count_words)
rationale_df["num_named_entities"] = rationale_df["rationale_text"].apply(count_named_entities)
rationale_df["num_modal_verbs"] = rationale_df["rationale_text"].apply(count_modal_verbs)
rationale_df["type_token_ratio"] = rationale_df["rationale_text"].apply(type_token_ratio)
try:
    rationale_df["flesch_reading_ease"] = rationale_df["rationale_text"].apply(flesch_reading_ease)
    # Flesch Reading Ease can be negative for very complex or malformed text; set negative values to NaN
    rationale_df.loc[rationale_df["flesch_reading_ease"] < 0, "flesch_reading_ease"] = np.nan
    flesch_available = bool(rationale_df["flesch_reading_ease"].notnull().any())
except Exception:
    rationale_df["flesch_reading_ease"] = None
    flesch_available = False

# ========== OUTPUT ========== #
output_dir = "rationale_analysis_plots"
os.makedirs(output_dir, exist_ok=True)
run_id = datetime.now().strftime("run_%Y%m%d_%H%M%S")
eval_dir = os.path.join(output_dir, run_id)
os.makedirs(eval_dir, exist_ok=True)

output_path = os.path.join(eval_dir, "surface_rationale_metrics.csv")
rationale_df.to_csv(output_path, index=False)
print(f"Surface-level rationale metrics saved to: {output_path}")

# ========== VISUALIZATION ========== #
metrics_to_plot = [
    "rationale_length_words",
    "num_named_entities",
    "num_modal_verbs",
    "type_token_ratio",
    "flesch_reading_ease"
]
if not flesch_available and "flesch_reading_ease" in metrics_to_plot:
    metrics_to_plot.remove("flesch_reading_ease")

for metric in metrics_to_plot:
    plt.figure(figsize=(6, 5))
    sns.boxplot(x="file", y=metric, data=rationale_df)
    plt.title(metric.replace("_", " ").title())
    plt.xlabel("")
    plt.tight_layout()
    plot_path = os.path.join(eval_dir, f"boxplot_{metric}.png")
    plt.savefig(plot_path)
    plt.close()
    print(f"Saved boxplot for {metric} to: {plot_path}") 