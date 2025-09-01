"""
Comparative Metric Analysis by Answer Correctness

This script analyzes evaluation metrics split by whether model predictions are correct or incorrect,
helping identify predictive indicators of answer accuracy for forecasting models.

Author: Research Analysis Script
Date: August 2025
"""

import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import mannwhitneyu, ttest_ind
from datetime import datetime
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

# ========== CONFIGURATION ========== #
MODEL_FILES = {
    "DeepSeek-R1": "Models/DeepSeek-R1/forecasting_qa_deepseek.json",
    "LLaMA-3.3-70B": "Models/Llama-3.3-70B-Instruct/forecasting_qa_llama3.3.json", 
    "LLaMA-4-Scout-17B": "Models/Llama-4-Scout-17B-16E-Instruct/forecasting_qa_llama4.json"
}

# Output configuration
OUTPUT_DIR = "Outputs/Correctness_Analysis"
SIGNIFICANCE_THRESHOLD = 0.05

# Visualization settings
plt.style.use('default')
plt.rcParams.update({
    'font.size': 12,
    'axes.titlesize': 16,
    'axes.labelsize': 14,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 12,
    'figure.titlesize': 16,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight'
})

# ========== UTILITY FUNCTIONS ========== #

def extract_ground_truth_and_prediction(entry: Dict) -> Tuple[str, str]:
    """Extract ground truth and model prediction from data entry."""
    # Handle ground truth
    gt = entry.get("ground_truth", entry.get("answer", ""))
    if isinstance(gt, dict):
        gt = str(gt)
    elif gt is None:
        gt = ""
    ground_truth = str(gt).strip().lower()
    
    # Handle prediction - it's nested in a dict with "answer" field
    pred = entry.get("prediction", {})
    if isinstance(pred, dict):
        # Extract the actual answer from the prediction dict
        prediction_text = pred.get("answer", pred.get("response", pred.get("text", "")))
    else:
        prediction_text = pred
    
    if prediction_text is None:
        prediction_text = ""
    
    prediction = str(prediction_text).strip().lower()
    
    return ground_truth, prediction

def determine_correctness(ground_truth: str, prediction: str) -> int:
    """
    Determine if prediction is correct (1) or incorrect (0).
    Uses simple string matching - can be enhanced with semantic similarity.
    """
    if not ground_truth or not prediction:
        return 0
    
    # Simple exact match (case-insensitive)
    if ground_truth == prediction:
        return 1
    
    # Check if key terms match (for forecasting, often yes/no answers)
    gt_words = set(ground_truth.split())
    pred_words = set(prediction.split())
    
    # If ground truth is short (like yes/no), check for key word overlap
    if len(gt_words) <= 3:
        overlap = len(gt_words.intersection(pred_words))
        return 1 if overlap / len(gt_words) >= 0.5 else 0
    
    # For longer answers, require higher similarity
    overlap = len(gt_words.intersection(pred_words))
    jaccard_sim = overlap / len(gt_words.union(pred_words)) if gt_words.union(pred_words) else 0
    return 1 if jaccard_sim >= 0.3 else 0

def extract_component_features(rationale_text: str) -> Dict[str, float]:
    """Extract component features from rationale text."""
    import re
    
    # Keywords for different components
    modality_keywords = ["will", "likely", "unlikely", "might", "could", "should", "may", "expected", "possibly", "probably"]
    condition_keywords = ["if", "provided that", "assuming that", "in case", "unless", "contingent on"]
    temporal_patterns = r"(in \d{4}|by \d{4}|after \d{4}|before \d{4}|Q[1-4] \d{4}|[JFMASOND][a-z]+ \d{4})"
    causal_keywords = ["because", "therefore", "as a result", "thus", "leads to", "due to"]
    
    text_lower = rationale_text.lower()
    
    return {
        'modality_present': int(any(word in text_lower for word in modality_keywords)),
        'conditions_present': int(any(word in text_lower for word in condition_keywords)),
        'temporal_present': int(bool(re.search(temporal_patterns, text_lower))),
        'causal_present': int(any(word in text_lower for word in causal_keywords)),
        'named_entities_count': len(re.findall(r'\b[A-Z][a-z]+(?:\s[A-Z][a-z]+)*\b', rationale_text)),
        'rationale_length': len(rationale_text.split()),
    }

def perform_statistical_test(correct_data: np.ndarray, incorrect_data: np.ndarray) -> Tuple[float, float, str]:
    """
    Perform appropriate statistical test to compare correct vs incorrect groups.
    Returns: (statistic, p_value, test_type)
    """
    # Check for normality (Shapiro-Wilk test)
    if len(correct_data) >= 3 and len(incorrect_data) >= 3:
        _, p_correct = stats.shapiro(correct_data) if len(correct_data) <= 5000 else (0, 0.001)
        _, p_incorrect = stats.shapiro(incorrect_data) if len(incorrect_data) <= 5000 else (0, 0.001)
        
        # If both groups are normally distributed, use t-test
        if p_correct > 0.05 and p_incorrect > 0.05:
            statistic, p_value = ttest_ind(correct_data, incorrect_data)
            return abs(statistic), p_value, "t-test"
    
    # Otherwise, use Mann-Whitney U test (non-parametric)
    try:
        statistic, p_value = mannwhitneyu(correct_data, incorrect_data, alternative='two-sided')
        return statistic, p_value, "Mann-Whitney U"
    except ValueError:
        return 0, 1.0, "insufficient_data"

def load_metric_data() -> pd.DataFrame:
    """Load and merge all metric data from different sources."""
    all_data = []
    
    for model_name, file_path in MODEL_FILES.items():
        print(f"🔍 Loading data for {model_name}")
        
        with open(file_path, "r", encoding="utf-8") as f:
            entries = json.load(f)
        
        for entry in entries:
            # Extract basic information
            question = entry.get("question", "")
            ground_truth, prediction = extract_ground_truth_and_prediction(entry)
            correctness = determine_correctness(ground_truth, prediction)
            
            # Extract rationale
            rationale_dict = entry.get("rationale", {})
            rationale_text = " ".join(str(v) for v in rationale_dict.values())
            
            # Extract component features
            components = extract_component_features(rationale_text)
            
            # Create row
            row = {
                'model': model_name,
                'question': question,
                'ground_truth': ground_truth,
                'prediction': prediction,
                'correctness': correctness,
                'rationale_text': rationale_text,
                **components
            }
            
            all_data.append(row)
    
    return pd.DataFrame(all_data)

def load_existing_metrics() -> pd.DataFrame:
    """Attempt to load existing metric scores if available."""
    try:
        # Try to load usefulness scores
        usefulness_df = pd.read_csv("combined_usefulness_scored.csv")
        print("✅ Loaded existing usefulness scores")
        return usefulness_df
    except FileNotFoundError:
        print("⚠️  No existing metric files found, will use component analysis only")
        return pd.DataFrame()

# ========== MAIN ANALYSIS FUNCTIONS ========== #

def analyze_correctness_metrics(df: pd.DataFrame) -> Dict:
    """Perform comprehensive correctness analysis."""
    results = {}
    
    # Define metrics to analyze
    numeric_metrics = [col for col in df.columns if df[col].dtype in ['int64', 'float64'] 
                      and col not in ['correctness']]
    
    for model in df['model'].unique():
        model_data = df[df['model'] == model].copy()
        
        if len(model_data) == 0:
            continue
            
        results[model] = {
            'total_samples': len(model_data),
            'correct_samples': (model_data['correctness'] == 1).sum(),
            'incorrect_samples': (model_data['correctness'] == 0).sum(),
            'accuracy': model_data['correctness'].mean(),
            'metrics': {}
        }
        
        # Analyze each metric
        for metric in numeric_metrics:
            if metric in model_data.columns:
                correct_vals = model_data[model_data['correctness'] == 1][metric].dropna()
                incorrect_vals = model_data[model_data['correctness'] == 0][metric].dropna()
                
                if len(correct_vals) > 0 and len(incorrect_vals) > 0:
                    # Calculate descriptive statistics
                    correct_mean = correct_vals.mean()
                    incorrect_mean = incorrect_vals.mean()
                    correct_std = correct_vals.std()
                    incorrect_std = incorrect_vals.std()
                    
                    # Perform statistical test
                    stat, p_value, test_type = perform_statistical_test(
                        correct_vals.values, incorrect_vals.values
                    )
                    
                    results[model]['metrics'][metric] = {
                        'correct_mean': correct_mean,
                        'correct_std': correct_std,
                        'incorrect_mean': incorrect_mean,
                        'incorrect_std': incorrect_std,
                        'difference': correct_mean - incorrect_mean,
                        'effect_size': abs(correct_mean - incorrect_mean) / np.sqrt((correct_std**2 + incorrect_std**2) / 2),
                        'statistic': stat,
                        'p_value': p_value,
                        'test_type': test_type,
                        'significant': p_value < SIGNIFICANCE_THRESHOLD
                    }
    
    return results

def create_visualizations(df: pd.DataFrame, results: Dict):
    """Create comprehensive visualizations for correctness analysis."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Get numeric metrics
    numeric_metrics = [col for col in df.columns if df[col].dtype in ['int64', 'float64'] 
                      and col not in ['correctness']]
    
    models = list(results.keys())
    
    # 1. Model Accuracy Overview
    plt.figure(figsize=(10, 6))
    accuracies = [results[model]['accuracy'] for model in models]
    colors = ['skyblue', 'lightcoral', 'lightgreen', 'gold'][:len(models)]
    
    bars = plt.bar(models, accuracies, color=colors, edgecolor='black', alpha=0.7)
    
    # Add value labels
    for bar, acc in zip(bars, accuracies):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{acc:.3f}', ha='center', va='bottom', fontweight='bold')
    
    plt.title('Model Accuracy Comparison')
    plt.ylabel('Accuracy')
    plt.xlabel('Model')
    plt.ylim(0, 1.0)
    plt.xticks(rotation=45, ha='right')
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'model_accuracy_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Individual Metric Comparisons (one plot per metric)
    for metric in numeric_metrics[:6]:  # Limit to top 6 metrics for clarity
        if any(metric in results[model]['metrics'] for model in models):
            plt.figure(figsize=(12, 6))
            
            x_pos = np.arange(len(models))
            width = 0.35
            
            correct_means = []
            incorrect_means = []
            correct_stds = []
            incorrect_stds = []
            
            for model in models:
                if metric in results[model]['metrics']:
                    metric_data = results[model]['metrics'][metric]
                    correct_means.append(metric_data['correct_mean'])
                    incorrect_means.append(metric_data['incorrect_mean'])
                    correct_stds.append(metric_data['correct_std'])
                    incorrect_stds.append(metric_data['incorrect_std'])
                else:
                    correct_means.append(0)
                    incorrect_means.append(0)
                    correct_stds.append(0)
                    incorrect_stds.append(0)
            
            bars1 = plt.bar(x_pos - width/2, correct_means, width, yerr=correct_stds,
                           label='Correct Predictions', color='lightgreen', 
                           edgecolor='black', alpha=0.7, capsize=5)
            bars2 = plt.bar(x_pos + width/2, incorrect_means, width, yerr=incorrect_stds,
                           label='Incorrect Predictions', color='lightcoral', 
                           edgecolor='black', alpha=0.7, capsize=5)
            
            # Add significance indicators
            for i, model in enumerate(models):
                if metric in results[model]['metrics'] and results[model]['metrics'][metric]['significant']:
                    max_height = max(correct_means[i] + correct_stds[i], 
                                   incorrect_means[i] + incorrect_stds[i])
                    plt.text(i, max_height + max_height * 0.05, '*', 
                           ha='center', va='bottom', fontsize=16, color='red', fontweight='bold')
            
            plt.xlabel('Models')
            plt.ylabel('Average Score')
            plt.title(f'{metric.replace("_", " ").title()} - Correct vs Incorrect Predictions')
            plt.xticks(x_pos, models, rotation=45, ha='right')
            plt.legend()
            plt.grid(axis='y', alpha=0.3)
            plt.tight_layout()
            plt.savefig(os.path.join(OUTPUT_DIR, f'correctness_comparison_{metric}.png'), 
                       dpi=300, bbox_inches='tight')
            plt.close()
    
    # 3. Significance Heatmap
    available_metrics = set()
    for model in models:
        available_metrics.update(results[model]['metrics'].keys())
    available_metrics = sorted(list(available_metrics))
    
    if available_metrics:
        plt.figure(figsize=(max(10, len(available_metrics)*0.8), max(6, len(models)*0.8)))
        
        sig_matrix = np.full((len(models), len(available_metrics)), np.nan)
        
        for i, model in enumerate(models):
            for j, metric in enumerate(available_metrics):
                if metric in results[model]['metrics']:
                    sig_matrix[i, j] = results[model]['metrics'][metric]['p_value']
        
        # Create heatmap
        im = plt.imshow(sig_matrix, cmap='RdYlGn_r', aspect='auto', vmin=0, vmax=0.1)
        cbar = plt.colorbar(im, label='p-value')
        
        # Add text annotations
        for i in range(len(models)):
            for j in range(len(available_metrics)):
                if not np.isnan(sig_matrix[i, j]):
                    text_color = 'white' if sig_matrix[i, j] < 0.025 else 'black'
                    plt.text(j, i, f'{sig_matrix[i, j]:.3f}', 
                            ha="center", va="center", color=text_color, fontweight='bold')
        
        plt.xticks(range(len(available_metrics)), 
                   [m.replace('_', ' ').title() for m in available_metrics], 
                   rotation=45, ha='right')
        plt.yticks(range(len(models)), models)
        plt.title('Statistical Significance Heatmap\n(Red = Significant, Green = Non-significant)')
        plt.xlabel('Metrics')
        plt.ylabel('Models')
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, 'significance_heatmap.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    # 4. Effect Size Summary
    plt.figure(figsize=(12, 8))
    
    effect_data = []
    for model in models:
        for metric, data in results[model]['metrics'].items():
            effect_data.append({
                'Model': model,
                'Metric': metric.replace('_', ' ').title()[:15],  # Truncate long names
                'Effect_Size': data['effect_size'],
                'Significant': data['significant']
            })
    
    if effect_data:
        effect_df = pd.DataFrame(effect_data)
        
        # Create pivot table
        pivot_effect = effect_df.pivot(index='Metric', columns='Model', values='Effect_Size')
        
        ax = pivot_effect.plot(kind='bar', figsize=(12, 8), 
                              color=['skyblue', 'lightcoral', 'lightgreen', 'gold'][:len(models)])
        
        plt.title('Effect Sizes: Magnitude of Differences\n(Correct vs Incorrect Predictions)')
        plt.ylabel('Effect Size (Cohen\'s d)')
        plt.xlabel('Metrics')
        plt.xticks(rotation=45, ha='right')
        plt.legend(title='Model', bbox_to_anchor=(1.05, 1), loc='upper left')
        
        # Add reference lines
        plt.axhline(y=0.2, color='orange', linestyle='--', alpha=0.7, label='Small Effect')
        plt.axhline(y=0.5, color='red', linestyle='--', alpha=0.7, label='Medium Effect')
        plt.axhline(y=0.8, color='darkred', linestyle='--', alpha=0.7, label='Large Effect')
        
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, 'effect_sizes_comparison.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    # 5. Summary Dashboard
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
    
    # Top-left: Model accuracies
    ax1.bar(models, accuracies, color=colors[:len(models)], alpha=0.7, edgecolor='black')
    ax1.set_title('Model Accuracy')
    ax1.set_ylabel('Accuracy')
    ax1.set_xticklabels(models, rotation=45, ha='right')
    ax1.grid(axis='y', alpha=0.3)
    
    # Top-right: Number of significant metrics per model
    sig_counts = [len([m for m in results[model]['metrics'].values() if m['significant']]) 
                  for model in models]
    ax2.bar(models, sig_counts, color=colors[:len(models)], alpha=0.7, edgecolor='black')
    ax2.set_title('Significant Metrics Count')
    ax2.set_ylabel('Number of Significant Metrics')
    ax2.set_xticklabels(models, rotation=45, ha='right')
    ax2.grid(axis='y', alpha=0.3)
    
    # Bottom-left: Sample sizes
    total_samples = [results[model]['total_samples'] for model in models]
    correct_samples = [results[model]['correct_samples'] for model in models]
    incorrect_samples = [results[model]['incorrect_samples'] for model in models]
    
    x_pos = np.arange(len(models))
    ax3.bar(x_pos, correct_samples, label='Correct', color='lightgreen', alpha=0.7)
    ax3.bar(x_pos, incorrect_samples, bottom=correct_samples, label='Incorrect', 
            color='lightcoral', alpha=0.7)
    ax3.set_title('Sample Distribution')
    ax3.set_ylabel('Number of Samples')
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(models, rotation=45, ha='right')
    ax3.legend()
    ax3.grid(axis='y', alpha=0.3)
    
    # Bottom-right: Average effect sizes
    if effect_data:
        avg_effects = effect_df.groupby('Model')['Effect_Size'].mean()
        ax4.bar(avg_effects.index, avg_effects.values, 
               color=colors[:len(avg_effects)], alpha=0.7, edgecolor='black')
        ax4.set_title('Average Effect Size')
        ax4.set_ylabel('Average Effect Size')
        ax4.set_xticklabels(avg_effects.index, rotation=45, ha='right')
        ax4.axhline(y=0.2, color='orange', linestyle='--', alpha=0.7)
        ax4.axhline(y=0.5, color='red', linestyle='--', alpha=0.7)
        ax4.grid(axis='y', alpha=0.3)
    
    plt.suptitle('Correctness Analysis Dashboard', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'analysis_dashboard.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"📊 Generated visualizations saved in: {OUTPUT_DIR}")
    print("   • Model accuracy comparison")
    print("   • Individual metric comparisons (with significance indicators)")
    print("   • Statistical significance heatmap")
    print("   • Effect sizes comparison")
    print("   • Summary dashboard")

def generate_summary_report(results: Dict):
    """Generate a comprehensive summary report."""
    report_path = os.path.join(OUTPUT_DIR, 'correctness_analysis_report.txt')
    
    with open(report_path, 'w') as f:
        f.write("CORRECTNESS ANALYSIS REPORT\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Analysis Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Significance Threshold: {SIGNIFICANCE_THRESHOLD}\n\n")
        
        for model in results:
            f.write(f"\nMODEL: {model}\n")
            f.write("-" * 30 + "\n")
            f.write(f"Total Samples: {results[model]['total_samples']}\n")
            f.write(f"Correct Answers: {results[model]['correct_samples']}\n")
            f.write(f"Incorrect Answers: {results[model]['incorrect_samples']}\n")
            f.write(f"Accuracy: {results[model]['accuracy']:.3f}\n\n")
            
            f.write("SIGNIFICANT METRICS (p < 0.05):\n")
            significant_metrics = [
                (metric, data) for metric, data in results[model]['metrics'].items() 
                if data['significant']
            ]
            
            if significant_metrics:
                for metric, data in significant_metrics:
                    direction = "higher" if data['difference'] > 0 else "lower"
                    f.write(f"  • {metric}: Correct answers have {direction} scores ")
                    f.write(f"(p={data['p_value']:.4f}, effect size={data['effect_size']:.3f})\n")
            else:
                f.write("  No statistically significant differences found.\n")
            
            f.write("\n")
    
    print(f"📄 Summary report saved to: {report_path}")

# ========== MAIN EXECUTION ========== #

def main():
    """Main execution function."""
    print("🚀 Starting Correctness Analysis")
    print("=" * 50)
    
    # Load data
    print("\n1. Loading and preparing data...")
    df = load_metric_data()
    
    # Try to merge with existing metrics if available
    existing_metrics = load_existing_metrics()
    if not existing_metrics.empty:
        # Merge on common columns if possible
        common_cols = ['model', 'question']
        if all(col in existing_metrics.columns for col in common_cols):
            df = df.merge(existing_metrics, on=common_cols, how='left', suffixes=('', '_existing'))
    
    print(f"✅ Loaded {len(df)} samples across {df['model'].nunique()} models")
    print(f"📊 Overall accuracy: {df['correctness'].mean():.3f}")
    
    # Perform analysis
    print("\n2. Performing statistical analysis...")
    results = analyze_correctness_metrics(df)
    
    # Create visualizations
    print("\n3. Creating visualizations...")
    create_visualizations(df, results)
    
    # Generate report
    print("\n4. Generating summary report...")
    generate_summary_report(results)
    
    # Save processed data
    output_csv = os.path.join(OUTPUT_DIR, 'correctness_analysis_data.csv')
    df.to_csv(output_csv, index=False)
    print(f"💾 Analysis data saved to: {output_csv}")
    
    print(f"\n✅ Analysis complete! Results saved in: {OUTPUT_DIR}")
    print("\nKEY FINDINGS:")
    for model in results:
        acc = results[model]['accuracy']
        sig_metrics = len([m for m in results[model]['metrics'].values() if m['significant']])
        print(f"  • {model}: {acc:.3f} accuracy, {sig_metrics} significant metrics")

if __name__ == "__main__":
    main()
