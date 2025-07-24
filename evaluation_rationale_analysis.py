import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict
from datetime import datetime

from hinteval.cores import Instance
from hinteval.evaluation.relevance import Rouge
from hinteval.evaluation.readability import MachineLearningBased
from hinteval.evaluation.convergence import LlmBased
from hinteval.evaluation.familiarity import Wikipedia
from hinteval.evaluation.answer_leakage import ContextualEmbeddings

# ========== CONFIGURATION ========== #
FILES = [
    ("Models/DeepSeek-R1/forecasting_qa_deepseek.json", "DeepSeek-R1"),
    ("Models/Llama-3.3-70B-Instruct/forecasting_qa_llama3.3.json", "Llama-3.3-70B"),
    ("Models/Llama-4-Scout-17B-16E-Instruct/forecasting_qa_llama4.json", "Llama-4-Scout-17B"),
]

# ========== UTILITY FUNCTIONS ========== #
def flatten_rationale(rationale, parent_key="", sep="."):
    """
    Recursively flatten a rationale dict into a list of (key, value) pairs.
    """
    items = []
    if isinstance(rationale, dict):
        for k, v in rationale.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else k
            items.extend(flatten_rationale(v, new_key, sep=sep))
    elif isinstance(rationale, list):
        for idx, v in enumerate(rationale):
            new_key = f"{parent_key}{sep}{idx}" if parent_key else str(idx)
            items.extend(flatten_rationale(v, new_key, sep=sep))
    else:
        items.append((parent_key, str(rationale)))
    return items

# ========== DATA EXTRACTION ========== #
all_rows = []
for file_path, model_name in FILES:
    with open(file_path, encoding="utf-8") as f:
        data = json.load(f)
    for entry in data:
        question = entry.get("question", "")
        answer = entry.get("ground_truth", entry.get("answer", ""))
        rationale = entry.get("rationale", {})
        rationale_items = flatten_rationale(rationale)
        if not rationale_items:
            rationale_items = [("", "")]  # fallback if rationale is empty
        for rat_key, rat_str in rationale_items:
            all_rows.append({
                "file": model_name,
                "question": question,
                "answer": answer,
                "rationale_key": rat_key,
                "rationale_text": rat_str,
            })

# Build DataFrame
rationale_df = pd.DataFrame(all_rows)

# ========== HINTEVAL INSTANCE CREATION ========== #
instances = []
hint_objs = []  # For readability/familiarity metrics
for i, row in rationale_df.iterrows():
    inst = Instance.from_strings(
        question=str(row["question"]),
        answers=[str(row["answer"])],
        hints=[str(row["rationale_text"])]
    )
    instances.append(inst)
    hint_objs.append(inst.hints[0])  # Each instance has one hint

# ========== METRIC EVALUATION ========== #
# Use the provided TogetherAI API key
TOGETHER_API_KEY = "tgp_v1_FAcHDI21_dSOoWELgVHqBxNAyquQQ7cYiVxA1PQOd4w"

metrics = [
    ("Relevance", Rouge("rougeL", enable_tqdm=True), "instance"),
    ("Readability", MachineLearningBased("random_forest", enable_tqdm=True), "hint"),
    ("Familiarity", Wikipedia(enable_tqdm=True), "hint"),
    # The following metrics are commented out because their relevance to rationale evaluation in forecasting is questionable:
    # ("Convergence", LlmBased("llama-3-70b", together_ai_api_key=TOGETHER_API_KEY, enable_tqdm=True), "instance"),
    # ("AnswerLeakage", ContextualEmbeddings(enable_tqdm=True), "instance"),
]

# Evaluate metrics and collect scores
metric_results = defaultdict(list)
for metric_name, metric, input_type in metrics:
    print(f"Running {metric_name}...")
    if input_type == "instance":
        metric.evaluate(instances)
        for inst in instances:
            hint = inst.hints[0]
            score = None
            for k, v in hint.metrics.items():
                if metric_name.lower() in k.lower():
                    score = v.value
                    break
            metric_results[metric_name].append(score)
    elif input_type == "hint":
        metric.evaluate(hint_objs)
        for hint in hint_objs:
            score = None
            for k, v in hint.metrics.items():
                if metric_name.lower() in k.lower():
                    score = v.value
                    break
            metric_results[metric_name].append(score)

# Add metric results to DataFrame
for metric_name in metric_results:
    rationale_df[metric_name] = metric_results[metric_name]

# ========== OUTPUT FOLDER SETUP ========== #
output_dir = "rationale_analysis_plots"
os.makedirs(output_dir, exist_ok=True)
run_id = datetime.now().strftime("run_%Y%m%d_%H%M%S")
eval_dir = os.path.join(output_dir, run_id)
os.makedirs(eval_dir, exist_ok=True)

# ========== VISUALIZATION ========== #
# 1. Summary bar chart of average scores per file
plt.figure(figsize=(10,6))
for metric_name, _, _ in metrics:
    avg_scores = rationale_df.groupby("file")[metric_name].mean()
    plt.bar(avg_scores.index.tolist(), avg_scores.values.tolist(), label=metric_name)
plt.title("Average Rationale Metric Scores by Model")
plt.ylabel("Average Score")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(eval_dir, "avg_metric_scores_per_file.png"))
plt.show()

# 2. Box/violin plot of score distributions per file and metric
for metric_name, _, _ in metrics:
    plt.figure(figsize=(10,6))
    sns.violinplot(x="file", y=metric_name, data=rationale_df, inner="box", cut=0)
    plt.title(f"Distribution of {metric_name} Scores by Model")
    plt.ylabel(f"{metric_name} Score")
    plt.tight_layout()
    plt.savefig(os.path.join(eval_dir, f"violin_{metric_name.lower()}_by_file.png"))
    plt.show()

# 3. Radar chart for a selected rationale from each file
from math import pi
radar_metrics = ["rationale_length_words", "rationale_length_sentences", "avg_sentence_length", "num_named_entities", "num_conditionals", "num_modal_verbs", "num_hedges", "llm_usefulness", "llm_helpfulness", "llm_correspondence"]
for model_name in rationale_df["file"].unique():
    sample = rationale_df[rationale_df["file"] == model_name].iloc[0]
    values = [sample[m] if pd.notnull(sample[m]) else 0 for m in radar_metrics]
    values += values[:1]  # close the loop
    angles = [n / float(len(radar_metrics)) * 2 * np.pi for n in range(len(radar_metrics))]
    angles += angles[:1]
    plt.figure(figsize=(6,6))
    ax = plt.subplot(111, polar=True)
    plt.xticks(angles[:-1], radar_metrics)
    ax.plot(angles, values, linewidth=2, linestyle='solid', label=model_name)
    ax.fill(angles, values, alpha=0.25)
    plt.title(f"Metric Profile for Sample Rationale ({model_name})")
    plt.tight_layout()
    plt.savefig(os.path.join(eval_dir, f"radar_{model_name}.png"))
    plt.show()

# ========== DETAILED TABLE ========== #
pd.set_option('display.max_colwidth', 120)
detailed_table_path = os.path.join(eval_dir, "detailed_rationale_metric_table.csv")
# Save all columns including new surface and LLM metrics
rationale_df.to_csv(detailed_table_path, index=False)
# Optionally, also save as Excel:
# rationale_df.to_excel(os.path.join(eval_dir, "detailed_rationale_metric_table.xlsx"), index=False)

print(f"\nDetailed rationale metric table saved to: {detailed_table_path}")
print(f"All images and outputs saved in: {eval_dir}")

# ========== END OF SCRIPT ========== #
# This script can be adapted for other fields or files by changing the FILES list and the rationale extraction logic. 