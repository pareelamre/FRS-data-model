import os
import json
import pandas as pd
from datetime import datetime
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
import requests

# ---- Together AI API Setup ----
# Set your Together AI API key as an environment variable: TOGETHER_API_KEY
TOGETHER_API_KEY = "tgp_v1_FAcHDI21_dSOoWELgVHqBxNAyquQQ7cYiVxA1PQOd4w"
if not TOGETHER_API_KEY:
    print("[WARNING] No TOGETHER_API_KEY found in environment. Please set it for secure use.")
    TOGETHER_API_KEY = "your-together-ai-api-key"  # fallback, not recommended

TOGETHER_API_URL = "https://api.together.xyz/v1/chat/completions"
MODEL_NAME = "meta-llama/Llama-3-70b-chat-hf"  # Together AI's Llama-3 70B chat model

# ---- Metric Design and Prompt Construction ----
"""
Metrics:
- Usefulness: Does the rationale help a human make a better forecast or decision?
- Helpfulness: Is the rationale actionable, clarifying, or does it provide relevant context?
- Correspondence: Does the rationale actually relate to the question, or is it off-topic?

Prompt:
Question: {question}
Rationale: {rationale}
Please rate the rationale on the following attributes (1-5) and provide a brief justification for each:
- Usefulness
- Helpfulness
- Correspondence
"""

def construct_prompt(question, rationale):
    return f"""Question: {question}
Rationale: {rationale}

Please rate the rationale on the following attributes (1-5) and provide a brief justification for each:
- Usefulness
- Helpfulness
- Correspondence

Respond in JSON format as:
{{
  \"usefulness\": <1-5>,
  \"helpfulness\": <1-5>,
  \"correspondence\": <1-5>,
  \"justification\": \"<short explanation>\"
}}
"""

def llm_score_rationale_together(question, rationale, model=MODEL_NAME):
    prompt = construct_prompt(question, rationale)
    headers = {
        "Authorization": f"Bearer {TOGETHER_API_KEY}",
        "Content-Type": "application/json"
    }
    data = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are an expert evaluator of rationales for forecasting questions."},
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.0,
        "max_tokens": 256
    }
    try:
        response = requests.post(TOGETHER_API_URL, headers=headers, json=data)
        response.raise_for_status()
        result = response.json()
        content = result["choices"][0]["message"]["content"] if result.get("choices") and result["choices"][0].get("message") else None
        if content is not None:
            try:
                start = content.find('{')
                end = content.rfind('}') + 1
                if start != -1 and end != -1 and end > start:
                    json_str = content[start:end]
                    scores = json.loads(json_str)
                else:
                    scores = {"usefulness": None, "helpfulness": None, "correspondence": None, "justification": content}
            except Exception:
                scores = {"usefulness": None, "helpfulness": None, "correspondence": None, "justification": content}
        else:
            scores = {"usefulness": None, "helpfulness": None, "correspondence": None, "justification": "No response content."}
        return scores
    except Exception as e:
        print(f"API error: {e}")
        return {"usefulness": None, "helpfulness": None, "correspondence": None, "justification": str(e)}

# ---- Load Data ----
FILES = [
    ("Models/DeepSeek-R1/forecasting_qa_deepseek.json", "DeepSeek-R1"),
    ("Models/Llama-3.3-70B-Instruct/forecasting_qa_llama3.3.json", "Llama-3.3-70B"),
    ("Models/Llama-4-Scout-17B-16E-Instruct/forecasting_qa_llama4.json", "Llama-4-Scout-17B"),
]

all_rows = []
for file_path, model_name in FILES:
    with open(file_path, encoding="utf-8") as f:
        data = json.load(f)
    for entry in data:
        question = entry.get("question", "")
        answer = entry.get("ground_truth", entry.get("answer", ""))
        rationale = entry.get("rationale", "")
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

df = pd.DataFrame(all_rows)

# ---- Run LLM Evaluation ----
results = []
for idx, row in tqdm(df.iterrows(), total=len(df), desc="LLM rationale evaluation (Together AI)"):
    scores = llm_score_rationale_together(row["question"], row["rationale_text"])
    results.append(scores)

scores_df = pd.DataFrame(results)
df = pd.concat([df, scores_df], axis=1)

# ---- Output ----
output_dir = "rationale_analysis_plots"
os.makedirs(output_dir, exist_ok=True)
run_id = datetime.now().strftime("run_%Y%m%d_%H%M%S")
eval_dir = os.path.join(output_dir, run_id)
os.makedirs(eval_dir, exist_ok=True)

output_path = os.path.join(eval_dir, "llm_rationale_metrics_together.csv")
df.to_csv(output_path, index=False)
print(f"LLM rationale metrics (Together AI) saved to: {output_path}")

# ---- Visualization ----
# Clean, multi-faceted visual summary of LLM evaluation results
import numpy as np

metrics = ["usefulness", "helpfulness", "correspondence"]
model_col = "file"

# 1. Boxplots for each metric by model (side by side)
for metric in metrics:
    if bool(df[metric].notna().any()):
        plt.figure(figsize=(8, 6))
        sns.boxplot(x=model_col, y=metric, data=df)
        plt.title(f"LLM {metric.title()} Score by Model (Together AI)")
        plt.ylabel(f"{metric.title()} Score")
        plt.xlabel("Model")
        plt.tight_layout()
        plot_path = os.path.join(eval_dir, f"boxplot_llm_{metric}_together.png")
        plt.savefig(plot_path)
        plt.close()
        print(f"Saved boxplot for LLM {metric} (Together AI) to: {plot_path}")

# 2. Summary barplot: average score for each metric by model
avg_scores = df.groupby(model_col)[metrics].mean().reset_index()
plt.figure(figsize=(10, 6))
for metric in metrics:
    plt.bar(avg_scores[model_col] + f"\n{metric.title()}", avg_scores[metric], label=metric)
plt.title("Average LLM Metric Scores by Model (Together AI)")
plt.ylabel("Average Score")
plt.xlabel("Model + Metric")
plt.legend()
plt.tight_layout()
barplot_path = os.path.join(eval_dir, "barplot_llm_avg_scores_together.png")
plt.savefig(barplot_path)
plt.close()
print(f"Saved barplot of average LLM scores to: {barplot_path}")

# 3. Heatmap of average scores (models as rows, metrics as columns)
plt.figure(figsize=(8, 5))
heatmap_data = avg_scores.set_index(model_col)[metrics]
sns.heatmap(heatmap_data, annot=True, cmap="YlGnBu", vmin=1, vmax=5, cbar_kws={"label": "Average Score"})
plt.title("LLM Metric Score Heatmap by Model (Together AI)")
plt.ylabel("Model")
plt.xlabel("Metric")
plt.tight_layout()
heatmap_path = os.path.join(eval_dir, "heatmap_llm_avg_scores_together.png")
plt.savefig(heatmap_path)
plt.close()
print(f"Saved heatmap of average LLM scores to: {heatmap_path}") 