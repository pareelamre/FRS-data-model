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

# 2. Distribution plots with overlapping lines for each model (easier to compare)
for metric_name, _, _ in metrics:
    plt.figure(figsize=(12, 6))
    
    # Create subplot with two charts side by side
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Left plot: Overlapping density curves
    colors = ['red', 'blue', 'green', 'purple', 'orange']
    for i, model in enumerate(rationale_df["file"].unique()):
        model_data = rationale_df[rationale_df["file"] == model][metric_name].dropna()
        if len(model_data) > 0:
            ax1.hist(model_data, bins=20, alpha=0.6, label=model, 
                    color=colors[i % len(colors)], density=True, histtype='stepfilled')
            # Add density line
            ax1.hist(model_data, bins=20, alpha=1.0, label=f'{model} (line)', 
                    color=colors[i % len(colors)], density=True, histtype='step', linewidth=2)
    
    ax1.set_title(f'{metric_name} Score Distribution by Model')
    ax1.set_xlabel(f'{metric_name} Score')
    ax1.set_ylabel('Density')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Right plot: Box plot for clearer comparison
    model_data_list = []
    model_labels = []
    for model in rationale_df["file"].unique():
        data = rationale_df[rationale_df["file"] == model][metric_name].dropna()
        if len(data) > 0:
            model_data_list.append(data)
            model_labels.append(model)
    
    if model_data_list:
        box_plot = ax2.boxplot(model_data_list, labels=model_labels, patch_artist=True)
        for i, patch in enumerate(box_plot['boxes']):
            patch.set_facecolor(colors[i % len(colors)])
            patch.set_alpha(0.6)
    
    ax2.set_title(f'{metric_name} Score Comparison (Box Plot)')
    ax2.set_xlabel('Model')
    ax2.set_ylabel(f'{metric_name} Score')
    ax2.tick_params(axis='x', rotation=45)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(eval_dir, f"distribution_{metric_name.lower()}_by_model.png"), dpi=300, bbox_inches='tight')
    plt.show()

# 2b. Simple bar chart comparing average scores (most intuitive)
for metric_name, _, _ in metrics:
    plt.figure(figsize=(10, 6))
    
    # Calculate statistics for each model
    stats_data = []
    models = []
    for model in rationale_df["file"].unique():
        model_scores = rationale_df[rationale_df["file"] == model][metric_name].dropna()
        if len(model_scores) > 0:
            stats_data.append({
                'mean': model_scores.mean(),
                'std': model_scores.std(),
                'median': model_scores.median()
            })
            models.append(model)
    
    if stats_data:
        means = [d['mean'] for d in stats_data]
        stds = [d['std'] for d in stats_data]
        
        bars = plt.bar(models, means, yerr=stds, capsize=5, 
                      color=['lightcoral', 'lightblue', 'lightgreen', 'lightyellow'][:len(models)],
                      edgecolor='black', alpha=0.8)
        
        # Add value labels on bars
        for bar, mean_val in zip(bars, means):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + bar.get_height()*0.01,
                    f'{mean_val:.3f}', ha='center', va='bottom', fontweight='bold')
    
    plt.title(f'Average {metric_name} Scores by Model (with Standard Deviation)')
    plt.xlabel('Model')
    plt.ylabel(f'Average {metric_name} Score')
    plt.xticks(rotation=45, ha='right')
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(eval_dir, f"bar_{metric_name.lower()}_comparison.png"), dpi=300, bbox_inches='tight')
    plt.show()

# 2c. Comprehensive comparison plot - All metrics in one view
plt.figure(figsize=(15, 10))
n_metrics = len(metrics)
n_models = len(rationale_df["file"].unique())

# Create a summary matrix
metric_names = [metric_name for metric_name, _, _ in metrics]
model_names = sorted(rationale_df["file"].unique())
summary_matrix = np.zeros((n_models, n_metrics))

for i, model in enumerate(model_names):
    for j, (metric_name, _, _) in enumerate(metrics):
        model_data = rationale_df[rationale_df["file"] == model][metric_name].dropna()
        if len(model_data) > 0:
            summary_matrix[i, j] = model_data.mean()

# Create heatmap
im = plt.imshow(summary_matrix, cmap='RdYlBu_r', aspect='auto')
plt.colorbar(im, label='Average Score')

# Add text annotations
for i in range(n_models):
    for j in range(n_metrics):
        text = plt.text(j, i, f'{summary_matrix[i, j]:.3f}',
                       ha="center", va="center", color="black", fontweight='bold')

plt.xticks(range(n_metrics), metric_names, rotation=45, ha='right')
plt.yticks(range(n_models), model_names)
plt.title('Comprehensive Model Performance Heatmap\n(Higher values = Better performance)', 
          fontsize=14, fontweight='bold')
plt.xlabel('Evaluation Metrics')
plt.ylabel('Models')
plt.tight_layout()
plt.savefig(os.path.join(eval_dir, "comprehensive_performance_heatmap.png"), dpi=300, bbox_inches='tight')
plt.show()

# 2d. Side-by-side line plot for trend comparison
plt.figure(figsize=(12, 8))
metric_names_short = [name[:10] + '...' if len(name) > 10 else name for name, _, _ in metrics]
x_pos = np.arange(len(metric_names_short))

colors = ['red', 'blue', 'green', 'purple', 'orange']
markers = ['o', 's', '^', 'D', 'v']

for i, model in enumerate(model_names):
    model_scores = []
    for metric_name, _, _ in metrics:
        model_data = rationale_df[rationale_df["file"] == model][metric_name].dropna()
        avg_score = model_data.mean() if len(model_data) > 0 else 0
        model_scores.append(avg_score)
    
    plt.plot(x_pos, model_scores, marker=markers[i % len(markers)], 
             color=colors[i % len(colors)], linewidth=2, markersize=8, 
             label=model, alpha=0.8)

plt.xlabel('Evaluation Metrics')
plt.ylabel('Average Score')
plt.title('Model Performance Across All Metrics\n(Line Plot for Easy Comparison)')
plt.xticks(x_pos, metric_names_short, rotation=45, ha='right')
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(eval_dir, "model_performance_line_plot.png"), dpi=300, bbox_inches='tight')
plt.show()

# 3. Simplified radar chart comparison (only for available metrics)
from math import pi

# Use only the metrics we actually calculated
available_metrics = [metric_name for metric_name, _, _ in metrics]

if len(available_metrics) >= 3:  # Only create radar if we have enough metrics
    plt.figure(figsize=(12, 8))
    colors = ['red', 'blue', 'green', 'purple', 'orange']
    
    # Create angles for radar chart
    angles = [n / float(len(available_metrics)) * 2 * np.pi for n in range(len(available_metrics))]
    angles += angles[:1]  # Close the circle
    
    ax = plt.subplot(111, polar=True)
    
    for i, model_name in enumerate(rationale_df["file"].unique()):
        # Calculate average scores for this model
        values = []
        for metric_name in available_metrics:
            model_data = rationale_df[rationale_df["file"] == model_name][metric_name].dropna()
            avg_score = model_data.mean() if len(model_data) > 0 else 0
            values.append(avg_score)
        
        values += values[:1]  # Close the loop
        
        ax.plot(angles, values, linewidth=2, linestyle='solid', 
                label=model_name, color=colors[i % len(colors)])
        ax.fill(angles, values, alpha=0.1, color=colors[i % len(colors)])
    
    plt.xticks(angles[:-1], available_metrics)
    plt.title("Model Performance Radar Chart\n(Average Scores Across All Metrics)", 
              fontsize=14, fontweight='bold')
    plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
    plt.tight_layout()
    plt.savefig(os.path.join(eval_dir, "radar_model_comparison.png"), dpi=300, bbox_inches='tight')
    plt.show()
    
    print("\n" + "="*60)
    print("VISUALIZATION EXPLANATION:")
    print("="*60)
    print("1. DISTRIBUTION PLOTS: Show how scores are spread for each model")
    print("   - Left: Overlapping histograms (easy to see differences)")
    print("   - Right: Box plots (show median, quartiles, outliers)")
    
    print("\n2. BAR CHARTS: Show average performance with error bars")
    print("   - Height = average score")
    print("   - Error bars = standard deviation (variability)")
    print("   - Numbers on bars = exact average values")
    
    print("\n3. HEATMAP: Color-coded performance matrix")
    print("   - Red = Lower scores, Blue = Higher scores")
    print("   - Numbers = exact average scores")
    print("   - Easy to spot best/worst combinations")
    
    print("\n4. LINE PLOT: Trend comparison across metrics")
    print("   - Each line = one model")
    print("   - Higher points = better performance")
    print("   - Easy to see which model is consistently better")
    
    print("\n5. RADAR CHART: Multi-dimensional comparison")
    print("   - Each axis = one metric")
    print("   - Larger area = better overall performance")
    print("   - Shape shows strengths/weaknesses")
    print("="*60)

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