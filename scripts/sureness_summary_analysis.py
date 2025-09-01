"""
Comprehensive Sureness Analysis Summary
"""

import pandas as pd
import numpy as np
import json
from collections import Counter

def analyze_sureness_data():
    print("🎯 COMPREHENSIVE SURENESS ANALYSIS SUMMARY")
    print("=" * 60)
    
    # Load data
    df = pd.read_csv('combined_with_sureness.csv')
    print(f"📊 Dataset: {len(df)} samples across {df['model'].nunique()} models")
    print()
    
    # Overall sureness statistics
    print("📈 OVERALL SURENESS STATISTICS")
    print("-" * 35)
    print(f"Mean sureness score: {df['sureness_score'].mean():.3f} ± {df['sureness_score'].std():.3f}")
    print(f"Median sureness score: {df['sureness_score'].median():.3f}")
    print(f"Range: {df['sureness_score'].min():.3f} - {df['sureness_score'].max():.3f}")
    print()
    
    # Label distribution
    print("🏷️  SURENESS LABEL DISTRIBUTION")
    print("-" * 30)
    label_counts = df['sureness_label'].value_counts()
    for label, count in label_counts.items():
        percentage = count / len(df) * 100
        print(f"{label.capitalize()}: {count} samples ({percentage:.1f}%)")
    print()
    
    # Model comparison
    print("🔍 MODEL COMPARISON")
    print("-" * 20)
    model_stats = df.groupby('model')['sureness_score'].agg(['mean', 'std', 'median', 'count'])
    for model, stats in model_stats.iterrows():
        print(f"{model}:")
        print(f"  Mean: {stats['mean']:.3f} ± {stats['std']:.3f}")
        print(f"  Median: {stats['median']:.3f}")
        print(f"  Samples: {int(stats['count'])}")
        print()
    
    # Modal usage analysis
    print("📝 MODAL EXPRESSION ANALYSIS")
    print("-" * 30)
    total_modals = df['modal_low'].sum() + df['modal_mid'].sum() + df['modal_high'].sum()
    print(f"Total modal expressions found: {total_modals}")
    print(f"Low certainty modals: {df['modal_low'].sum()} ({df['modal_low'].sum()/total_modals*100:.1f}%)")
    print(f"Medium certainty modals: {df['modal_mid'].sum()} ({df['modal_mid'].sum()/total_modals*100:.1f}%)")
    print(f"High certainty modals: {df['modal_high'].sum()} ({df['modal_high'].sum()/total_modals*100:.1f}%)")
    print(f"Average modals per sample: {total_modals/len(df):.2f}")
    print()
    
    # Hedge and intensifier analysis
    print("🎭 LINGUISTIC MODIFIER ANALYSIS")
    print("-" * 35)
    hedge_samples = (df['hedge_count'] > 0).sum()
    intensifier_samples = (df['intensifier_count'] > 0).sum()
    negation_samples = (df['negation_count'] > 0).sum()
    conditional_samples = (df['conditional_count'] > 0).sum()
    
    print(f"Samples with hedges: {hedge_samples} ({hedge_samples/len(df)*100:.1f}%)")
    print(f"Samples with intensifiers: {intensifier_samples} ({intensifier_samples/len(df)*100:.1f}%)")
    print(f"Samples with negation: {negation_samples} ({negation_samples/len(df)*100:.1f}%)")
    print(f"Samples with conditionals: {conditional_samples} ({conditional_samples/len(df)*100:.1f}%)")
    print()
    
    # Numerical probability analysis
    numeric_prob_samples = df['numeric_prob'].notna().sum()
    if numeric_prob_samples > 0:
        print("📊 NUMERICAL PROBABILITY ANALYSIS")
        print("-" * 35)
        print(f"Samples with numeric probabilities: {numeric_prob_samples} ({numeric_prob_samples/len(df)*100:.1f}%)")
        numeric_probs = df['numeric_prob'].dropna()
        print(f"Mean numeric probability: {numeric_probs.mean():.3f}")
        print(f"Range: {numeric_probs.min():.3f} - {numeric_probs.max():.3f}")
        print()
    
    # Correlation with usefulness
    if 'usefulness_score' in df.columns:
        correlation = df['sureness_score'].corr(df['usefulness_score'])
        print("🔗 CORRELATION ANALYSIS")
        print("-" * 25)
        print(f"Sureness vs Usefulness: r = {correlation:.3f}")
        
        # Categorize correlations
        if abs(correlation) < 0.1:
            strength = "negligible"
        elif abs(correlation) < 0.3:
            strength = "weak"
        elif abs(correlation) < 0.5:
            strength = "moderate"
        elif abs(correlation) < 0.7:
            strength = "strong"
        else:
            strength = "very strong"
        
        print(f"Correlation strength: {strength}")
        print()
    
    # Component analysis - most common modal/certainty words
    print("🔤 MOST COMMON CERTAINTY EXPRESSIONS")
    print("-" * 40)
    all_components = []
    for components_json in df['sureness_components_json']:
        try:
            components = json.loads(components_json)
            for cue in components.get('cue_matches', []):
                all_components.append(cue['word'])
        except:
            continue
    
    component_counts = Counter(all_components)
    print("Top 10 most frequent certainty expressions:")
    for word, count in component_counts.most_common(10):
        print(f"  {word}: {count} occurrences")
    print()
    
    # Score distribution by quartiles
    print("📊 SURENESS SCORE QUARTILES")
    print("-" * 30)
    quartiles = df['sureness_score'].quantile([0.25, 0.5, 0.75])
    print(f"Q1 (25%): {quartiles[0.25]:.3f}")
    print(f"Q2 (50%): {quartiles[0.5]:.3f}")
    print(f"Q3 (75%): {quartiles[0.75]:.3f}")
    print(f"IQR: {quartiles[0.75] - quartiles[0.25]:.3f}")
    print()
    
    # Model-specific insights
    print("🧠 MODEL-SPECIFIC INSIGHTS")
    print("-" * 30)
    
    for model in df['model'].unique():
        model_data = df[df['model'] == model]
        
        # Most common label for this model
        most_common_label = model_data['sureness_label'].mode().iloc[0]
        
        # Average components
        avg_modals = (model_data['modal_low'] + model_data['modal_mid'] + model_data['modal_high']).mean()
        
        print(f"{model}:")
        print(f"  Most common label: {most_common_label}")
        print(f"  Average modals per sample: {avg_modals:.2f}")
        print(f"  Hedge usage rate: {(model_data['hedge_count'] > 0).mean()*100:.1f}%")
        print(f"  Conditional usage rate: {(model_data['conditional_count'] > 0).mean()*100:.1f}%")
        print()
    
    print("✅ Analysis complete!")
    print(f"📁 Visualizations available in: Outputs/Sureness/")
    print(f"💾 Full data available in: combined_with_sureness.csv")

if __name__ == "__main__":
    analyze_sureness_data()
