"""
Metric Correlation Analysis for Forecasting Model Evaluation

This script performs comprehensive correlation analysis between different evaluation metrics
to identify interdependencies, redundancies, and underlying factor structures in the
evaluation framework for forecasting models.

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
from scipy.stats import pearsonr, spearmanr, kendalltau
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# ========== CONFIGURATION ========== #
MODEL_FILES = {
    "DeepSeek-R1": "Models/DeepSeek-R1/forecasting_qa_deepseek.json",
    "LLaMA-3.3-70B": "Models/Llama-3.3-70B-Instruct/forecasting_qa_llama3.3.json", 
    "LLaMA-4-Scout-17B": "Models/Llama-4-Scout-17B-16E-Instruct/forecasting_qa_llama4.json"
}

# Output configuration
OUTPUT_DIR = "Outputs/Correlation_Analysis"
CORRELATION_THRESHOLD = 0.3  # Minimum correlation to consider significant

# Visualization settings
plt.style.use('default')
plt.rcParams.update({
    'font.size': 12,
    'axes.titlesize': 16,
    'axes.labelsize': 14,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 12,
    'figure.titlesize': 16,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight'
})

# ========== UTILITY FUNCTIONS ========== #

def extract_comprehensive_features(entry: dict, model_name: str) -> dict:
    """Extract comprehensive features for correlation analysis."""
    import re
    
    # Basic information
    question = entry.get("question", "")
    prediction = entry.get("prediction", {})
    rationale = entry.get("rationale", {})
    
    # Extract prediction components
    if isinstance(prediction, dict):
        pred_answer = prediction.get("answer", "")
        pred_confidence = prediction.get("confidence", 0)
        timeframe = prediction.get("timeframe", "")
        uncertainty_sources = prediction.get("uncertainty_sources", [])
    else:
        pred_answer = prediction
        pred_confidence = 0
        timeframe = ""
        uncertainty_sources = []
    
    # Ensure pred_answer is a string
    if pred_answer is None:
        pred_answer = ""
    elif isinstance(pred_answer, bool):
        pred_answer = "yes" if pred_answer else "no"
    else:
        pred_answer = str(pred_answer)
    
    # Extract rationale text
    rationale_text = ""
    if isinstance(rationale, dict):
        def extract_text_recursive(obj):
            text_parts = []
            if isinstance(obj, dict):
                for v in obj.values():
                    text_parts.extend(extract_text_recursive(v))
            elif isinstance(obj, list):
                for item in obj:
                    text_parts.extend(extract_text_recursive(item))
            else:
                text_parts.append(str(obj))
            return text_parts
        
        all_text = extract_text_recursive(rationale)
        rationale_text = " ".join(all_text)
    else:
        rationale_text = str(rationale)
    
    # Text analysis patterns
    modality_keywords = ["will", "likely", "unlikely", "might", "could", "should", "may", 
                        "expected", "possibly", "probably", "certain", "uncertain"]
    condition_keywords = ["if", "provided that", "assuming", "in case", "unless", 
                         "contingent", "depends", "conditional"]
    temporal_patterns = r"(in \d{4}|by \d{4}|after \d{4}|before \d{4}|Q[1-4] \d{4}|[JFMASOND][a-z]+ \d{4})"
    causal_keywords = ["because", "therefore", "as a result", "thus", "leads to", 
                      "due to", "caused by", "resulting from"]
    uncertainty_keywords = ["uncertain", "unclear", "ambiguous", "doubt", "risk", 
                           "volatility", "unpredictable"]
    confidence_keywords = ["confident", "sure", "certain", "definite", "clear", "obvious"]
    
    text_lower = rationale_text.lower()
    pred_lower = pred_answer.lower()
    
    # Linguistic features
    words = rationale_text.split()
    sentences = rationale_text.split('.')
    
    # Named entity extraction (simple approach)
    named_entities = re.findall(r'\b[A-Z][a-z]+(?:\s[A-Z][a-z]+)*\b', rationale_text)
    
    # Numerical expressions
    numbers = re.findall(r'\b\d+\.?\d*\b', rationale_text)
    dates = re.findall(r'\b\d{4}\b', rationale_text)
    
    # Safe length calculations
    words_len = len(words) if words else 0
    sentences_len = len([s for s in sentences if s.strip()]) if sentences else 0
    
    return {
        # Basic identifiers
        'model': model_name,
        'question': question,
        'prediction_answer': pred_answer,
        
        # Confidence and uncertainty metrics
        'prediction_confidence': float(pred_confidence) if pred_confidence else 0,
        'has_timeframe': int(bool(timeframe)),
        'uncertainty_sources_count': len(uncertainty_sources) if uncertainty_sources else 0,
        
        # Rationale length metrics
        'rationale_length_chars': len(rationale_text),
        'rationale_length_words': words_len,
        'rationale_length_sentences': sentences_len,
        'avg_sentence_length': words_len / max(sentences_len, 1),
        'avg_word_length': np.mean([len(w) for w in words]) if words else 0,
        
        # Linguistic complexity
        'unique_words_ratio': len(set(words)) / max(words_len, 1),
        'named_entities_count': len(named_entities),
        'named_entities_density': len(named_entities) / max(words_len, 1),
        'numbers_count': len(numbers),
        'dates_count': len(dates),
        
        # Content analysis (presence indicators)
        'modality_present': int(any(word in text_lower for word in modality_keywords)),
        'conditions_present': int(any(word in text_lower for word in condition_keywords)),
        'temporal_present': int(bool(re.search(temporal_patterns, text_lower))),
        'causal_present': int(any(word in text_lower for word in causal_keywords)),
        'uncertainty_present': int(any(word in text_lower for word in uncertainty_keywords)),
        'confidence_present': int(any(word in text_lower for word in confidence_keywords)),
        
        # Content analysis (frequency counts)
        'modality_frequency': sum(text_lower.count(word) for word in modality_keywords),
        'condition_frequency': sum(text_lower.count(word) for word in condition_keywords),
        'causal_frequency': sum(text_lower.count(word) for word in causal_keywords),
        'uncertainty_frequency': sum(text_lower.count(word) for word in uncertainty_keywords),
        'confidence_frequency': sum(text_lower.count(word) for word in confidence_keywords),
        
        # Prediction characteristics
        'prediction_length_words': len(pred_answer.split()),
        'prediction_has_qualifier': int(any(word in pred_lower for word in 
                                          ["probably", "likely", "possibly", "uncertain"])),
        'prediction_categorical': int(pred_lower in ["yes", "no", "true", "false", 
                                                   "positive", "negative"]),
        
        # Question characteristics
        'question_length_words': len(question.split()),
        'question_has_date': int(bool(re.search(r'\d{4}', question))),
        'question_type_binary': int(question.lower().startswith(('will', 'is', 'are', 'does', 'do'))),
        'question_complexity': len(re.findall(r'[,;]', question)) + 1,  # Number of clauses
    }

def load_correlation_data() -> pd.DataFrame:
    """Load and prepare data for correlation analysis."""
    all_data = []
    
    for model_name, file_path in MODEL_FILES.items():
        print(f"🔍 Loading data for {model_name}")
        
        with open(file_path, "r", encoding="utf-8") as f:
            entries = json.load(f)
        
        for entry in entries:
            features = extract_comprehensive_features(entry, model_name)
            all_data.append(features)
    
    df = pd.DataFrame(all_data)
    
    # Try to merge with existing metric data if available
    try:
        usefulness_df = pd.read_csv("combined_usefulness_scored.csv")
        if not usefulness_df.empty:
            # Merge on common columns
            merge_cols = ['model', 'question']
            if all(col in usefulness_df.columns for col in merge_cols):
                df = df.merge(usefulness_df[merge_cols + ['usefulness_score']], 
                             on=merge_cols, how='left')
                print("✅ Merged with usefulness scores")
    except FileNotFoundError:
        print("⚠️  No usefulness scores found")
    
    # Try to merge with correctness analysis if available
    try:
        correctness_df = pd.read_csv("Outputs/Correctness_Analysis/correctness_analysis_data.csv")
        if not correctness_df.empty:
            merge_cols = ['model', 'question']
            if all(col in correctness_df.columns for col in merge_cols):
                df = df.merge(correctness_df[merge_cols + ['correctness']], 
                             on=merge_cols, how='left')
                print("✅ Merged with correctness data")
    except FileNotFoundError:
        print("⚠️  No correctness data found")
    
    return df

def calculate_correlations(df: pd.DataFrame) -> dict:
    """Calculate different types of correlations between metrics."""
    # Select only numeric columns for correlation analysis
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [col for col in numeric_cols if col not in ['model']]  # Remove non-metric columns
    
    if len(numeric_cols) < 2:
        print("⚠️  Insufficient numeric columns for correlation analysis")
        return {}
    
    numeric_df = df[numeric_cols].dropna()
    
    correlations = {
        'pearson': numeric_df.corr(method='pearson'),
        'spearman': numeric_df.corr(method='spearman'),
        'kendall': numeric_df.corr(method='kendall')
    }
    
    # Calculate correlation significance
    pearson_pvals = pd.DataFrame(index=numeric_cols, columns=numeric_cols, dtype=float)
    spearman_pvals = pd.DataFrame(index=numeric_cols, columns=numeric_cols, dtype=float)
    
    for i, col1 in enumerate(numeric_cols):
        for j, col2 in enumerate(numeric_cols):
            if i != j:
                data1 = numeric_df[col1].dropna()
                data2 = numeric_df[col2].dropna()
                common_idx = data1.index.intersection(data2.index)
                
                if len(common_idx) > 3:
                    try:
                        _, p_pearson = pearsonr(data1[common_idx], data2[common_idx])
                        _, p_spearman = spearmanr(data1[common_idx], data2[common_idx])
                        pearson_pvals.loc[col1, col2] = p_pearson
                        spearman_pvals.loc[col1, col2] = p_spearman
                    except:
                        pearson_pvals.loc[col1, col2] = 1.0
                        spearman_pvals.loc[col1, col2] = 1.0
            else:
                pearson_pvals.loc[col1, col2] = 0.0
                spearman_pvals.loc[col1, col2] = 0.0
    
    correlations['pearson_pvals'] = pearson_pvals
    correlations['spearman_pvals'] = spearman_pvals
    
    return correlations

def perform_pca_analysis(df: pd.DataFrame) -> dict:
    """Perform Principal Component Analysis to identify underlying factors."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [col for col in numeric_cols if col not in ['model']]
    
    if len(numeric_cols) < 3:
        return {}
    
    # Prepare data
    numeric_df = df[numeric_cols].dropna()
    
    if len(numeric_df) < 10:
        return {}
    
    # Standardize the data
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(numeric_df)
    
    # Perform PCA
    pca = PCA()
    pca_result = pca.fit_transform(scaled_data)
    
    # Calculate cumulative variance
    cumulative_variance = np.cumsum(pca.explained_variance_ratio_)
    n_components_95 = np.argmax(cumulative_variance >= 0.95) + 1
    
    # Get component loadings
    loadings = pd.DataFrame(
        pca.components_[:n_components_95].T,
        columns=[f'PC{i+1}' for i in range(n_components_95)],
        index=numeric_cols
    )
    
    return {
        'pca': pca,
        'explained_variance_ratio': pca.explained_variance_ratio_,
        'cumulative_variance': cumulative_variance,
        'n_components_95': n_components_95,
        'loadings': loadings,
        'feature_names': numeric_cols
    }

def create_correlation_visualizations(df: pd.DataFrame, correlations: dict, pca_results: dict):
    """Create comprehensive correlation visualizations."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    if not correlations:
        print("⚠️  No correlation data available for visualization")
        return
    
    # 1. Correlation Matrix Heatmap (Pearson)
    plt.figure(figsize=(14, 12))
    mask = np.triu(np.ones_like(correlations['pearson'], dtype=bool))
    
    # Create heatmap
    sns.heatmap(correlations['pearson'], 
                mask=mask,
                annot=True, 
                cmap='RdBu_r', 
                center=0,
                square=True,
                linewidths=0.5,
                cbar_kws={"shrink": .8},
                fmt='.2f',
                annot_kws={'size': 8})
    
    plt.title('Correlation Matrix (Pearson)', fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'correlation_matrix_pearson.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Strong Correlations Only (|r| > threshold)
    strong_corr = correlations['pearson'].copy()
    strong_corr = strong_corr.where(np.abs(strong_corr) > CORRELATION_THRESHOLD, np.nan)
    
    plt.figure(figsize=(12, 10))
    mask = np.triu(np.ones_like(strong_corr, dtype=bool))
    
    sns.heatmap(strong_corr,
                mask=mask,
                annot=True,
                cmap='RdBu_r',
                center=0,
                square=True,
                linewidths=0.5,
                cbar_kws={"shrink": .8},
                fmt='.2f',
                annot_kws={'size': 10})
    
    plt.title(f'Strong Correlations (|r| > {CORRELATION_THRESHOLD})', fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'strong_correlations.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. Correlation Comparison (Pearson vs Spearman)
    if 'spearman' in correlations:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
        
        # Pearson
        mask = np.triu(np.ones_like(correlations['pearson'], dtype=bool))
        sns.heatmap(correlations['pearson'], mask=mask, annot=True, cmap='RdBu_r', 
                   center=0, square=True, ax=ax1, fmt='.2f', annot_kws={'size': 6})
        ax1.set_title('Pearson Correlations')
        ax1.tick_params(axis='x', rotation=45)
        
        # Spearman
        sns.heatmap(correlations['spearman'], mask=mask, annot=True, cmap='RdBu_r',
                   center=0, square=True, ax=ax2, fmt='.2f', annot_kws={'size': 6})
        ax2.set_title('Spearman Correlations')
        ax2.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, 'correlation_comparison.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    # 4. Correlation Network Graph
    plt.figure(figsize=(12, 10))
    
    # Create network of strong correlations
    strong_pairs = []
    corr_matrix = correlations['pearson']
    
    for i in range(len(corr_matrix.columns)):
        for j in range(i+1, len(corr_matrix.columns)):
            corr_val = corr_matrix.iloc[i, j]
            if abs(corr_val) > CORRELATION_THRESHOLD:
                strong_pairs.append({
                    'var1': corr_matrix.columns[i],
                    'var2': corr_matrix.columns[j],
                    'correlation': corr_val
                })
    
    if strong_pairs:
        # Create a simple visualization of strong correlations
        strong_df = pd.DataFrame(strong_pairs)
        strong_df['abs_corr'] = abs(strong_df['correlation'])
        strong_df = strong_df.sort_values('abs_corr', ascending=False).head(20)
        
        plt.figure(figsize=(12, 8))
        colors = ['red' if x < 0 else 'blue' for x in strong_df['correlation']]
        
        plt.barh(range(len(strong_df)), strong_df['abs_corr'], color=colors, alpha=0.7)
        
        labels = [f"{row['var1'][:15]} - {row['var2'][:15]}" for _, row in strong_df.iterrows()]
        plt.yticks(range(len(strong_df)), labels)
        plt.xlabel('Absolute Correlation')
        plt.title('Top 20 Strongest Correlations\n(Red = Negative, Blue = Positive)')
        plt.grid(axis='x', alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, 'strongest_correlations_bar.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    # 5. PCA Visualization
    if pca_results:
        # Scree plot
        plt.figure(figsize=(12, 5))
        
        plt.subplot(1, 2, 1)
        n_components = min(15, len(pca_results['explained_variance_ratio']))
        plt.plot(range(1, n_components + 1), 
                pca_results['explained_variance_ratio'][:n_components], 
                'bo-', linewidth=2, markersize=8)
        plt.xlabel('Principal Component')
        plt.ylabel('Explained Variance Ratio')
        plt.title('Scree Plot')
        plt.grid(True, alpha=0.3)
        
        plt.subplot(1, 2, 2)
        plt.plot(range(1, n_components + 1), 
                pca_results['cumulative_variance'][:n_components], 
                'ro-', linewidth=2, markersize=8)
        plt.axhline(y=0.95, color='k', linestyle='--', alpha=0.7, label='95% Variance')
        plt.xlabel('Principal Component')
        plt.ylabel('Cumulative Explained Variance')
        plt.title('Cumulative Variance Explained')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, 'pca_scree_plot.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        # Component loadings heatmap
        if 'loadings' in pca_results:
            plt.figure(figsize=(10, 12))
            sns.heatmap(pca_results['loadings'], 
                       annot=True, 
                       cmap='RdBu_r', 
                       center=0,
                       fmt='.2f',
                       cbar_kws={"shrink": .8})
            plt.title('PCA Component Loadings')
            plt.xlabel('Principal Components')
            plt.ylabel('Features')
            plt.tight_layout()
            plt.savefig(os.path.join(OUTPUT_DIR, 'pca_loadings.png'), dpi=300, bbox_inches='tight')
            plt.close()
    
    # 6. Model-specific correlation analysis
    models = df['model'].unique()
    if len(models) > 1:
        fig, axes = plt.subplots(1, len(models), figsize=(6*len(models), 5))
        if len(models) == 1:
            axes = [axes]
        
        for i, model in enumerate(models):
            model_data = df[df['model'] == model]
            numeric_cols = model_data.select_dtypes(include=[np.number]).columns
            
            if len(numeric_cols) > 1:
                model_corr = model_data[numeric_cols].corr()
                
                mask = np.triu(np.ones_like(model_corr, dtype=bool))
                sns.heatmap(model_corr, mask=mask, annot=True, cmap='RdBu_r',
                           center=0, square=True, ax=axes[i], fmt='.2f',
                           annot_kws={'size': 6})
                axes[i].set_title(f'Correlations: {model}')
                axes[i].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, 'model_specific_correlations.png'), dpi=300, bbox_inches='tight')
        plt.close()

def generate_correlation_report(df: pd.DataFrame, correlations: dict, pca_results: dict):
    """Generate comprehensive correlation analysis report."""
    report_path = os.path.join(OUTPUT_DIR, 'correlation_analysis_report.txt')
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("METRIC CORRELATION ANALYSIS REPORT\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Analysis Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Correlation Threshold: {CORRELATION_THRESHOLD}\n\n")
        
        # Dataset summary
        f.write("DATASET SUMMARY\n")
        f.write("-" * 20 + "\n")
        f.write(f"Total samples: {len(df)}\n")
        f.write(f"Models analyzed: {', '.join(df['model'].unique())}\n")
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        f.write(f"Numeric features: {len(numeric_cols)}\n\n")
        
        if correlations:
            # Strong correlations
            f.write("STRONG CORRELATIONS\n")
            f.write("-" * 20 + "\n")
            
            strong_pairs = []
            corr_matrix = correlations['pearson']
            
            for i in range(len(corr_matrix.columns)):
                for j in range(i+1, len(corr_matrix.columns)):
                    corr_val = corr_matrix.iloc[i, j]
                    if abs(corr_val) > CORRELATION_THRESHOLD and not np.isnan(corr_val):
                        strong_pairs.append({
                            'var1': corr_matrix.columns[i],
                            'var2': corr_matrix.columns[j],
                            'correlation': corr_val
                        })
            
            strong_pairs.sort(key=lambda x: abs(x['correlation']), reverse=True)
            
            if strong_pairs:
                for pair in strong_pairs[:10]:  # Top 10
                    direction = "positive" if pair['correlation'] > 0 else "negative"
                    f.write(f"  • {pair['var1']} <-> {pair['var2']}: ")
                    f.write(f"r = {pair['correlation']:.3f} ({direction})\n")
            else:
                f.write("  No strong correlations found above threshold.\n")
            
            f.write("\n")
        
        # PCA results
        if pca_results:
            f.write("PRINCIPAL COMPONENT ANALYSIS\n")
            f.write("-" * 30 + "\n")
            f.write(f"Components needed for 95% variance: {pca_results['n_components_95']}\n")
            f.write(f"First 3 components explain: {pca_results['cumulative_variance'][2]:.1%} of variance\n")
            
            # Top loadings for first 3 components
            for i in range(min(3, pca_results['n_components_95'])):
                f.write(f"\nPC{i+1} (explains {pca_results['explained_variance_ratio'][i]:.1%} variance):\n")
                loadings = pca_results['loadings'][f'PC{i+1}'].abs().sort_values(ascending=False)
                for feature, loading in loadings.head(5).items():
                    f.write(f"  • {feature}: {loading:.3f}\n")
        
        # Interpretation
        f.write("\n" + "INTERPRETATION GUIDELINES\n")
        f.write("-" * 25 + "\n")
        f.write("• Strong positive correlations (r > 0.5): Metrics measure similar constructs\n")
        f.write("• Strong negative correlations (r < -0.5): Metrics are inversely related\n")
        f.write("• Weak correlations (|r| < 0.3): Metrics capture different aspects\n")
        f.write("• High-loading PCA features: Core dimensions of evaluation\n")
        f.write("• Consider removing highly correlated redundant metrics\n")
    
    print(f"📄 Correlation analysis report saved to: {report_path}")

# ========== MAIN EXECUTION ========== #

def main():
    """Main execution function."""
    print("🔍 Starting Metric Correlation Analysis")
    print("=" * 50)
    
    # Load data
    print("\n1. Loading and preparing data...")
    df = load_correlation_data()
    
    if df.empty:
        print("❌ No data loaded. Please check file paths.")
        return
    
    print(f"✅ Loaded {len(df)} samples with {len(df.columns)} features")
    
    # Calculate correlations
    print("\n2. Calculating correlations...")
    correlations = calculate_correlations(df)
    
    if correlations:
        n_strong = sum(1 for i in range(len(correlations['pearson'].columns))
                      for j in range(i+1, len(correlations['pearson'].columns))
                      if abs(correlations['pearson'].iloc[i, j]) > CORRELATION_THRESHOLD)
        print(f"✅ Found {n_strong} strong correlations (|r| > {CORRELATION_THRESHOLD})")
    
    # Perform PCA
    print("\n3. Performing PCA analysis...")
    pca_results = perform_pca_analysis(df)
    
    if pca_results:
        print(f"✅ PCA complete: {pca_results['n_components_95']} components for 95% variance")
    
    # Create visualizations
    print("\n4. Creating visualizations...")
    create_correlation_visualizations(df, correlations, pca_results)
    
    # Generate report
    print("\n5. Generating analysis report...")
    generate_correlation_report(df, correlations, pca_results)
    
    # Save processed data
    output_csv = os.path.join(OUTPUT_DIR, 'correlation_analysis_data.csv')
    df.to_csv(output_csv, index=False)
    print(f"💾 Analysis data saved to: {output_csv}")
    
    print(f"\n✅ Analysis complete! Results saved in: {OUTPUT_DIR}")
    
    # Summary findings
    if correlations:
        print("\nKEY INSIGHTS:")
        strong_pairs = []
        corr_matrix = correlations['pearson']
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                corr_val = corr_matrix.iloc[i, j]
                if abs(corr_val) > CORRELATION_THRESHOLD and not np.isnan(corr_val):
                    strong_pairs.append((corr_matrix.columns[i], corr_matrix.columns[j], corr_val))
        
        if strong_pairs:
            strong_pairs.sort(key=lambda x: abs(x[2]), reverse=True)
            print(f"  • Strongest correlation: {strong_pairs[0][0]} <-> {strong_pairs[0][1]} (r={strong_pairs[0][2]:.3f})")
            print(f"  • Total strong correlations: {len(strong_pairs)}")
        else:
            print("  • No strong correlations detected - metrics are largely independent")
        
        if pca_results:
            print(f"  • Dimensionality: {pca_results['n_components_95']} factors explain 95% variance")

if __name__ == "__main__":
    main()
