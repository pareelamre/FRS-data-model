import json
import re
import pandas as pd
import matplotlib.pyplot as plt
import os
from typing import List, Dict

# -------------------------------
# Input model files
# -------------------------------
MODEL_FILES = {
    "DeepSeek-R1": "Models/DeepSeek-R1/forecasting_qa_deepseek.json",
    "LLaMA-3.3-70B": "Models/Llama-3.3-70B-Instruct/forecasting_qa_llama3.3.json",
    "LLaMA-4-Scout-17B": "Models/Llama-4-Scout-17B-16E-Instruct/forecasting_qa_llama4.json"
}

OUTPUT_CSV = "combined_usefulness_scored.csv"

# -------------------------------
# Heuristic keyword patterns
# -------------------------------
modality_keywords = [
    "will", "likely", "unlikely", "might", "could", "should", "may", "expected", "possibly", "probably"
]
condition_keywords = [
    "if", "provided that", "assuming that", "in case", "unless", "contingent on"
]
impeding_keywords = [
    "unless", "however", "but", "might not", "fail", "delay", "hinder"
]
temporal_patterns = r"(in \d{4}|by \d{4}|after \d{4}|before \d{4}|Q[1-4] \d{4}|[JFMASOND][a-z]+ \d{4})"
causal_keywords = ["because", "therefore", "as a result", "thus", "leads to", "due to"]

# -------------------------------
# Extraction Function
# -------------------------------
def extract_components(entry: Dict, model_name: str) -> Dict:
    rationale_dict = entry.get("rationale", {})
    rationale_text = " ".join(str(v) for v in rationale_dict.values()).lower()

    modality = [word for word in modality_keywords if word in rationale_text]
    conditions = [s.strip() for s in re.split(r"[.]", rationale_text) if any(k in s for k in condition_keywords)]
    impediments = [s.strip() for s in re.split(r"[.]", rationale_text) if any(k in s for k in impeding_keywords)]
    temporal_info = re.findall(temporal_patterns, rationale_text)
    causal_presence = any(k in rationale_text for k in causal_keywords)

    full_text_for_ner = " ".join([str(v) for v in rationale_dict.values()])
    named_entities = re.findall(r'\b[A-Z][a-z]+(?:\s[A-Z][a-z]+)*\b', full_text_for_ner)

    return {
        "model": model_name,
        "question": entry.get("question", ""),
        "prediction": entry.get("answer", ""),
        "confidence": entry.get("confidence", ""),
        "temporal_info": temporal_info,
        "modality_markers": modality,
        "conditions": conditions,
        "impeding_factors": impediments,
        "named_entities": named_entities,
        "rationale_text": rationale_text,
        "causal_present": causal_presence
    }

# -------------------------------
# Usefulness Scoring Function
# -------------------------------
def compute_usefulness_score(entry: Dict) -> float:
    score = 0.0

    # ✅ Key component presence
    if entry['conditions']: score += 1
    if entry['modality_markers']: score += 1
    if entry['temporal_info']: score += 1
    if len(entry['named_entities']) >= 2: score += 1

    # 🔍 Clarity/specificity: named entity density
    question_len = len(entry['question'].split()) + 1
    if len(entry['named_entities']) / question_len > 0.05:
        score += 0.5

    # 🎯 Placeholder for correspondence with question
    score += 0.5  # later replace with ROUGE or cosine sim

    # 📊 Interpretability: causal linkage
    if entry['causal_present']:
        score += 0.5

    return min(round(score, 2), 5.0)

# -------------------------------
# Visualization Function
# -------------------------------
def visualize_usefulness_scores(df: pd.DataFrame, output_dir: str):
    """Generate clean research-grade visualizations for usefulness scores."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Set style for clean, professional plots
    plt.style.use('default')
    plt.rcParams['font.size'] = 12
    plt.rcParams['axes.titlesize'] = 16
    plt.rcParams['axes.labelsize'] = 14
    plt.rcParams['xtick.labelsize'] = 12
    plt.rcParams['ytick.labelsize'] = 12
    plt.rcParams['legend.fontsize'] = 12
    plt.rcParams['figure.titlesize'] = 18

    # 1. Distribution of Usefulness Scores (Histogram)
    plt.figure(figsize=(10, 6))
    plt.hist(df['usefulness_score'], bins=20, color='skyblue', edgecolor='black', alpha=0.7)
    plt.title('Distribution of Usefulness Scores Across All Models')
    plt.xlabel('Usefulness Score')
    plt.ylabel('Frequency')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'usefulness_score_distribution.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # 2. Usefulness Scores by Model (Box Plot)
    plt.figure(figsize=(12, 8))
    models = df['model'].unique()
    data_by_model = [df[df['model'] == model]['usefulness_score'] for model in models]
    
    box_plot = plt.boxplot(data_by_model, labels=models, patch_artist=True,
                          boxprops=dict(facecolor='lightblue', color='black', alpha=0.7),
                          medianprops=dict(color='red', linewidth=2),
                          whiskerprops=dict(color='black'),
                          capprops=dict(color='black'))
    
    plt.title('Usefulness Scores by Model')
    plt.xlabel('Model')
    plt.ylabel('Usefulness Score')
    plt.xticks(rotation=45, ha='right')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'usefulness_scores_by_model.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # 3. Named Entity Density vs. Usefulness Score (Scatter Plot)
    plt.figure(figsize=(10, 6))
    df['named_entity_density'] = df['named_entities'].apply(len) / (df['question'].str.split().apply(len) + 1)
    
    colors = {'DeepSeek-R1': 'red', 'LLaMA-3.3-70B': 'blue', 'LLaMA-4-Scout-17B': 'green'}
    for model in df['model'].unique():
        model_data = df[df['model'] == model]
        plt.scatter(model_data['named_entity_density'], model_data['usefulness_score'], 
                   alpha=0.6, color=colors.get(model, 'purple'), label=model, s=50)
    
    plt.title('Named Entity Density vs. Usefulness Score by Model')
    plt.xlabel('Named Entity Density')
    plt.ylabel('Usefulness Score')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'named_entity_density_vs_usefulness_score.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # 4. Average Usefulness Score by Model (Bar Chart)
    plt.figure(figsize=(10, 6))
    avg_scores = df.groupby('model')['usefulness_score'].mean().sort_values(ascending=False)
    bars = plt.bar(avg_scores.index, avg_scores.values, color=['lightcoral', 'lightblue', 'lightgreen'], 
                   edgecolor='black', alpha=0.7)
    
    # Add value labels on bars
    for bar, value in zip(bars, avg_scores.values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                f'{value:.2f}', ha='center', va='bottom', fontweight='bold')
    
    plt.title('Average Usefulness Score by Model')
    plt.xlabel('Model')
    plt.ylabel('Average Usefulness Score')
    plt.xticks(rotation=45, ha='right')
    plt.ylim(0, max(avg_scores.values) * 1.1)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'average_usefulness_scores_by_model.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # 5. Component Analysis Heatmap
    plt.figure(figsize=(12, 8))
    component_data = []
    for model in df['model'].unique():
        model_df = df[df['model'] == model]
        components = {
            'Conditions': (model_df['conditions'].apply(len) > 0).mean(),
            'Modality Markers': (model_df['modality_markers'].apply(len) > 0).mean(),
            'Temporal Info': (model_df['temporal_info'].apply(len) > 0).mean(),
            'Named Entities (≥2)': (model_df['named_entities'].apply(len) >= 2).mean(),
            'Causal Present': model_df['causal_present'].mean()
        }
        component_data.append(list(components.values()))
    
    import numpy as np
    component_matrix = np.array(component_data)
    
    im = plt.imshow(component_matrix, cmap='YlOrRd', aspect='auto', vmin=0, vmax=1)
    plt.colorbar(im, label='Proportion of Responses')
    plt.xticks(range(len(components)), list(components.keys()), rotation=45, ha='right')
    plt.yticks(range(len(models)), models)
    plt.title('Component Presence by Model')
    
    # Add text annotations
    for i in range(len(models)):
        for j in range(len(components)):
            plt.text(j, i, f'{component_matrix[i, j]:.2f}', ha='center', va='center', 
                    color='white' if component_matrix[i, j] > 0.5 else 'black', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'component_analysis_heatmap.png'), dpi=300, bbox_inches='tight')
    plt.close()

    print(f"📊 Generated 5 research-grade visualizations:")
    print(f"   1. Usefulness Score Distribution")
    print(f"   2. Usefulness Scores by Model (Box Plot)")
    print(f"   3. Named Entity Density vs. Usefulness Score")
    print(f"   4. Average Usefulness Scores by Model")
    print(f"   5. Component Analysis Heatmap")

# -------------------------------
# Main Pipeline
# -------------------------------
def main():
    all_data = []

    for model_name, file_path in MODEL_FILES.items():
        print(f"🔍 Processing {model_name} from {file_path}")
        with open(file_path, "r", encoding="utf-8") as f:
            entries = json.load(f)
            for entry in entries:
                parsed = extract_components(entry, model_name)
                parsed["usefulness_score"] = compute_usefulness_score(parsed)
                all_data.append(parsed)

    df = pd.DataFrame(all_data)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\n✅ Usefulness scores saved to: {OUTPUT_CSV}")

    # Generate visualizations
    output_dir = "Outputs"
    visualize_usefulness_scores(df, output_dir)
    print(f"\n✅ Visualizations saved to: {output_dir}")

if __name__ == "__main__":
    main()
