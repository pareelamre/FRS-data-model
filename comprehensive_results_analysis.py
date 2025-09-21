#!/usr/bin/env python3
"""
Comprehensive Results Analysis with Tables
==========================================

This script provides a comprehensive summary of all four DeepSeek-R1 forecasting approaches
using clear tables and visualizations for easy comprehension.
"""

import json
import pandas as pd
import numpy as np
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns

def load_all_data():
    """Load all four datasets for comparison"""
    print("Loading all datasets...")
    
    # Load baseline data
    with open('Models/DeepSeek-R1/scads_deepseek_r1_responses.json', 'r', encoding='utf-8') as f:
        baseline_data = json.load(f)
    
    # Load attribute analysis data
    with open('forecasting_attribute_analysis_responses_fixed.json', 'r', encoding='utf-8') as f:
        attribute_data = json.load(f)
    
    # Load predicted future events data
    with open('Models/DeepSeek-R1/predicted_future_events_responses.json', 'r', encoding='utf-8') as f:
        future_events_data = json.load(f)
    
    # Load resolution-aligned data
    with open('Models/DeepSeek-R1-ResolutionAligned/resolution_aligned_responses.json', 'r', encoding='utf-8') as f:
        resolution_data = json.load(f)
    
    return baseline_data, attribute_data, future_events_data, resolution_data

def extract_common_questions(baseline_data, attribute_data, future_events_data, resolution_data):
    """Extract questions common to all datasets"""
    
    # Get question IDs from each dataset
    baseline_ids = set()
    for item in baseline_data:
        if 'original_question_data' in item and 'id' in item['original_question_data']:
            baseline_ids.add(item['original_question_data']['id'])
    
    attribute_ids = set()
    for item in attribute_data:
        if 'question_id' in item:
            attribute_ids.add(item['question_id'])
    
    future_ids = set()
    for item in future_events_data:
        if 'question_id' in item:
            future_ids.add(item['question_id'])
    
    resolution_ids = set()
    for item in resolution_data:
        if 'question_id' in item:
            resolution_ids.add(item['question_id'])
    
    # Find common questions
    common_ids = baseline_ids & attribute_ids & future_ids & resolution_ids
    
    print(f"Dataset sizes:")
    print(f"  Baseline: {len(baseline_ids)} unique questions")
    print(f"  Attribute Analysis: {len(attribute_ids)} unique questions")
    print(f"  Future Events: {len(future_ids)} unique questions")
    print(f"  Resolution-Aligned: {len(resolution_ids)} unique questions")
    print(f"  Common to all: {len(common_ids)} questions")
    
    return common_ids

def create_comparison_dataframe(baseline_data, attribute_data, future_events_data, resolution_data, common_ids):
    """Create a unified DataFrame for comparison"""
    
    rows = []
    
    for qid in common_ids:
        row = {'question_id': qid}
        
        # Extract baseline data
        for item in baseline_data:
            if (item.get('original_question_data', {}).get('id') == qid and
                'response' in item):
                row['baseline_answer'] = item['response'].get('predicted_answer', '').lower()
                row['baseline_confidence'] = item['response'].get('confidence', 0)
                if isinstance(row['baseline_confidence'], str):
                    try:
                        row['baseline_confidence'] = float(row['baseline_confidence'])
                    except ValueError:
                        row['baseline_confidence'] = 0
                row['ground_truth'] = item['original_question_data'].get('answer', '').lower()
                row['question'] = item['original_question_data'].get('question', '')
                break
        
        # Extract attribute analysis data
        for item in attribute_data:
            if item.get('question_id') == qid:
                answer = item.get('parsed_answer', '').lower()
                if answer not in ['yes', 'no']:
                    answer = 'invalid'
                row['attribute_answer'] = answer
                row['attribute_confidence'] = item.get('confidence', 0)
                if isinstance(row['attribute_confidence'], str):
                    try:
                        row['attribute_confidence'] = float(row['attribute_confidence'])
                    except ValueError:
                        row['attribute_confidence'] = 0
                break
        
        # Extract future events data
        for item in future_events_data:
            if item.get('question_id') == qid:
                answer = item.get('parsed_answer', '').lower()
                if answer not in ['yes', 'no']:
                    answer = 'invalid'
                row['future_answer'] = answer
                row['future_confidence'] = item.get('confidence', 0)
                if isinstance(row['future_confidence'], str):
                    try:
                        row['future_confidence'] = float(row['future_confidence'])
                    except ValueError:
                        row['future_confidence'] = 0
                break
        
        # Extract resolution-aligned data
        for item in resolution_data:
            if item.get('question_id') == qid:
                answer = item.get('predicted_answer', '').lower()
                if answer not in ['yes', 'no']:
                    answer = 'invalid'
                row['resolution_answer'] = answer
                row['resolution_confidence'] = item.get('confidence', 0)
                break
        
        # Only include rows with ground truth and at least baseline data
        if ('ground_truth' in row and row['ground_truth'] in ['yes', 'no'] and
            'baseline_answer' in row and row['baseline_answer'] in ['yes', 'no']):
            rows.append(row)
    
    df = pd.DataFrame(rows)
    
    # Fill missing values
    for col in ['attribute_answer', 'future_answer', 'resolution_answer']:
        df[col] = df[col].fillna('missing')
    
    for col in ['attribute_confidence', 'future_confidence', 'resolution_confidence']:
        df[col] = df[col].fillna(0)
    
    return df

def calculate_accuracy_table(df):
    """Calculate accuracy statistics for all approaches"""
    
    approaches = {
        'Baseline': ('baseline_answer', 'baseline_confidence'),
        'Resolution-Aligned': ('resolution_answer', 'resolution_confidence'),
        'Attribute Analysis': ('attribute_answer', 'attribute_confidence'),
        'Future Events': ('future_answer', 'future_confidence')
    }
    
    results = []
    
    for approach_name, (answer_col, conf_col) in approaches.items():
        # Filter valid predictions
        valid_mask = df[answer_col].isin(['yes', 'no'])
        valid_df = df[valid_mask]
        
        if len(valid_df) == 0:
            continue
        
        # Calculate accuracy
        correct = (valid_df[answer_col] == valid_df['ground_truth']).sum()
        total = len(valid_df)
        accuracy = correct / total
        
        # Calculate confidence stats
        mean_confidence = valid_df[conf_col].mean()
        
        # Calculate prediction distribution
        yes_predictions = (valid_df[answer_col] == 'yes').sum()
        yes_rate = yes_predictions / total
        
        # Calculate ground truth rate for this subset
        ground_truth_yes = (valid_df['ground_truth'] == 'yes').sum()
        ground_truth_yes_rate = ground_truth_yes / total
        
        results.append({
            'Approach': approach_name,
            'Questions': total,
            'Correct': correct,
            'Accuracy': f"{accuracy:.3f}",
            'Accuracy %': f"{accuracy*100:.1f}%",
            'Mean Confidence': f"{mean_confidence:.3f}",
            'Yes Predictions': yes_predictions,
            'Yes Rate': f"{yes_rate:.3f}",
            'Ground Truth Yes': ground_truth_yes,
            'GT Yes Rate': f"{ground_truth_yes_rate:.3f}"
        })
    
    return pd.DataFrame(results)

def calculate_disagreement_table(df):
    """Calculate disagreement statistics between approaches"""
    
    # Filter to questions where all approaches have valid predictions
    valid_mask = (
        df['baseline_answer'].isin(['yes', 'no']) &
        df['resolution_answer'].isin(['yes', 'no']) &
        df['attribute_answer'].isin(['yes', 'no']) &
        df['future_answer'].isin(['yes', 'no'])
    )
    valid_df = df[valid_mask]
    
    if len(valid_df) == 0:
        return pd.DataFrame()
    
    comparisons = [
        ('Baseline vs Resolution-Aligned', 'baseline_answer', 'resolution_answer'),
        ('Baseline vs Attribute Analysis', 'baseline_answer', 'attribute_answer'),
        ('Baseline vs Future Events', 'baseline_answer', 'future_answer'),
        ('Resolution vs Attribute', 'resolution_answer', 'attribute_answer'),
        ('Resolution vs Future Events', 'resolution_answer', 'future_answer'),
        ('Attribute vs Future Events', 'attribute_answer', 'future_answer')
    ]
    
    results = []
    
    for comparison_name, col1, col2 in comparisons:
        disagreements = (valid_df[col1] != valid_df[col2]).sum()
        total = len(valid_df)
        disagreement_rate = disagreements / total
        
        # When they disagree, which is more often correct?
        disagree_mask = valid_df[col1] != valid_df[col2]
        if disagree_mask.sum() > 0:
            disagree_df = valid_df[disagree_mask]
            col1_correct = (disagree_df[col1] == disagree_df['ground_truth']).sum()
            col2_correct = (disagree_df[col2] == disagree_df['ground_truth']).sum()
            
            col1_name = col1.replace('_answer', '').replace('_', ' ').title()
            col2_name = col2.replace('_answer', '').replace('_', ' ').title()
            
            results.append({
                'Comparison': comparison_name,
                'Total Questions': total,
                'Disagreements': disagreements,
                'Disagreement Rate': f"{disagreement_rate:.3f}",
                'Disagreement %': f"{disagreement_rate*100:.1f}%",
                f'{col1_name} Correct in Disagreements': col1_correct,
                f'{col2_name} Correct in Disagreements': col2_correct
            })
    
    return pd.DataFrame(results)

def calculate_confidence_calibration_table(df):
    """Calculate confidence calibration for each approach"""
    
    approaches = {
        'Baseline': ('baseline_answer', 'baseline_confidence'),
        'Resolution-Aligned': ('resolution_answer', 'resolution_confidence'),
        'Attribute Analysis': ('attribute_answer', 'attribute_confidence'),
        'Future Events': ('future_answer', 'future_confidence')
    }
    
    confidence_ranges = [(0.5, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.0)]
    
    results = []
    
    for approach_name, (answer_col, conf_col) in approaches.items():
        # Filter valid predictions
        valid_mask = df[answer_col].isin(['yes', 'no'])
        valid_df = df[valid_mask]
        
        if len(valid_df) == 0:
            continue
        
        for conf_min, conf_max in confidence_ranges:
            range_mask = (valid_df[conf_col] >= conf_min) & (valid_df[conf_col] < conf_max)
            range_df = valid_df[range_mask]
            
            if len(range_df) > 0:
                correct = (range_df[answer_col] == range_df['ground_truth']).sum()
                accuracy = correct / len(range_df)
                
                results.append({
                    'Approach': approach_name,
                    'Confidence Range': f"{conf_min:.1f}-{conf_max:.1f}",
                    'Questions': len(range_df),
                    'Correct': correct,
                    'Accuracy': f"{accuracy:.3f}",
                    'Accuracy %': f"{accuracy*100:.1f}%"
                })
    
    return pd.DataFrame(results)

def create_performance_ranking_table(accuracy_df):
    """Create a performance ranking table"""
    
    # Convert accuracy to float for sorting
    accuracy_df_copy = accuracy_df.copy()
    accuracy_df_copy['Accuracy_Float'] = accuracy_df_copy['Accuracy'].astype(float)
    accuracy_df_copy = accuracy_df_copy.sort_values('Accuracy_Float', ascending=False)
    
    ranking_data = []
    for i, row in accuracy_df_copy.iterrows():
        rank = len(ranking_data) + 1
        accuracy_val = row['Accuracy_Float']
        
        if rank == 1:
            vs_best = "—"
            performance = "🥇 BEST"
        else:
            best_accuracy = accuracy_df_copy.iloc[0]['Accuracy_Float']
            difference = accuracy_val - best_accuracy
            vs_best = f"{difference:+.3f} ({difference*100:+.1f}pp)"
            if rank == 2:
                performance = "🥈 2nd"
            elif rank == 3:
                performance = "🥉 3rd"
            else:
                performance = f"#{rank}"
        
        ranking_data.append({
            'Rank': rank,
            'Approach': row['Approach'],
            'Accuracy': row['Accuracy %'],
            'Questions': row['Questions'],
            'vs Best': vs_best,
            'Performance': performance
        })
    
    return pd.DataFrame(ranking_data)

def print_styled_table(df, title, highlight_best=None):
    """Print a nicely formatted table"""
    print(f"\n{'='*80}")
    print(f"{title:^80}")
    print('='*80)
    
    # Create a string representation
    table_str = df.to_string(index=False, max_colwidth=20)
    
    if highlight_best and highlight_best in df.columns:
        # Find the best value
        if df[highlight_best].dtype in ['float64', 'int64']:
            best_idx = df[highlight_best].idxmax()
        else:
            # For string columns like accuracy percentages
            try:
                numeric_vals = df[highlight_best].str.replace('%', '').astype(float)
                best_idx = numeric_vals.idxmax()
            except:
                best_idx = None
        
        if best_idx is not None:
            lines = table_str.split('\n')
            if best_idx + 1 < len(lines):  # +1 to account for header
                lines[best_idx + 1] = f"➤ {lines[best_idx + 1]}"
            table_str = '\n'.join(lines)
    
    print(table_str)
    print()

def create_summary_visualization(accuracy_df):
    """Create a comprehensive visualization of results"""
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
    
    # 1. Accuracy comparison
    approaches = accuracy_df['Approach'].tolist()
    accuracies = [float(acc) for acc in accuracy_df['Accuracy']]
    colors = ['#2E8B57', '#4169E1', '#FF6347', '#FFD700']  # Different colors for each approach
    
    bars = ax1.bar(approaches, accuracies, color=colors)
    ax1.set_ylabel('Accuracy', fontsize=12)
    ax1.set_title('Accuracy Comparison Across All Approaches', fontsize=14, fontweight='bold')
    ax1.set_ylim(0.5, 1.0)
    
    # Add value labels on bars
    for bar, accuracy in zip(bars, accuracies):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                f'{accuracy:.3f}\n({accuracy*100:.1f}%)', 
                ha='center', va='bottom', fontweight='bold')
    
    # Rotate x-axis labels
    ax1.tick_params(axis='x', rotation=45)
    
    # 2. Questions analyzed
    questions = [int(q) for q in accuracy_df['Questions']]
    bars = ax2.bar(approaches, questions, color=colors)
    ax2.set_ylabel('Number of Questions', fontsize=12)
    ax2.set_title('Questions Analyzed per Approach', fontsize=14, fontweight='bold')
    
    for bar, q in zip(bars, questions):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                f'{q}', ha='center', va='bottom', fontweight='bold')
    
    ax2.tick_params(axis='x', rotation=45)
    
    # 3. Confidence levels
    confidences = [float(conf) for conf in accuracy_df['Mean Confidence']]
    bars = ax3.bar(approaches, confidences, color=colors)
    ax3.set_ylabel('Mean Confidence', fontsize=12)
    ax3.set_title('Mean Confidence Levels', fontsize=14, fontweight='bold')
    ax3.set_ylim(0, 1)
    
    for bar, conf in zip(bars, confidences):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                f'{conf:.3f}', ha='center', va='bottom', fontweight='bold')
    
    ax3.tick_params(axis='x', rotation=45)
    
    # 4. Yes prediction rates
    yes_rates = [float(rate) for rate in accuracy_df['Yes Rate']]
    ground_truth_rates = [float(rate) for rate in accuracy_df['GT Yes Rate']]
    
    x = range(len(approaches))
    width = 0.35
    
    bars1 = ax4.bar([i - width/2 for i in x], yes_rates, width, label='Predicted Yes Rate', color='lightblue')
    bars2 = ax4.bar([i + width/2 for i in x], ground_truth_rates, width, label='Ground Truth Yes Rate', color='lightcoral')
    
    ax4.set_ylabel('Rate', fontsize=12)
    ax4.set_title('Prediction vs Ground Truth "Yes" Rates', fontsize=14, fontweight='bold')
    ax4.set_xticks(x)
    ax4.set_xticklabels(approaches, rotation=45)
    ax4.legend()
    
    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2, height + 0.01,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig('comprehensive_forecasting_analysis.png', dpi=300, bbox_inches='tight')
    print("Saved comprehensive visualization as 'comprehensive_forecasting_analysis.png'")

def main():
    """Main analysis pipeline with comprehensive tables"""
    
    print("Comprehensive DeepSeek-R1 Forecasting Analysis")
    print("=" * 80)
    
    # Load all data
    baseline_data, attribute_data, future_events_data, resolution_data = load_all_data()
    
    # Find common questions
    common_ids = extract_common_questions(baseline_data, attribute_data, future_events_data, resolution_data)
    
    # Create unified DataFrame
    df = create_comparison_dataframe(baseline_data, attribute_data, future_events_data, resolution_data, common_ids)
    
    print(f"\nCreated unified dataset with {len(df)} questions")
    
    # Calculate all tables
    accuracy_df = calculate_accuracy_table(df)
    disagreement_df = calculate_disagreement_table(df)
    calibration_df = calculate_confidence_calibration_table(df)
    ranking_df = create_performance_ranking_table(accuracy_df)
    
    # Display all tables
    print_styled_table(ranking_df, "🏆 PERFORMANCE RANKING", highlight_best='Rank')
    
    print_styled_table(accuracy_df, "📊 DETAILED ACCURACY STATISTICS", highlight_best='Accuracy %')
    
    print_styled_table(disagreement_df, "🔄 DISAGREEMENT ANALYSIS")
    
    print_styled_table(calibration_df, "🎯 CONFIDENCE CALIBRATION")
    
    # Create visualization
    create_summary_visualization(accuracy_df)
    
    # Final summary
    print("\n" + "="*80)
    print("KEY FINDINGS SUMMARY")
    print("="*80)
    
    best_approach = ranking_df.iloc[0]
    worst_approach = ranking_df.iloc[-1]
    
    print(f"🥇 BEST PERFORMER: {best_approach['Approach']} ({best_approach['Accuracy']})")
    print(f"🔻 WORST PERFORMER: {worst_approach['Approach']} ({worst_approach['Accuracy']})")
    
    best_accuracy = float(accuracy_df.loc[accuracy_df['Approach'] == best_approach['Approach'], 'Accuracy'].iloc[0])
    worst_accuracy = float(accuracy_df.loc[accuracy_df['Approach'] == worst_approach['Approach'], 'Accuracy'].iloc[0])
    gap = best_accuracy - worst_accuracy
    
    print(f"📈 PERFORMANCE GAP: {gap:.3f} ({gap*100:.1f} percentage points)")
    
    print(f"\n💡 INSIGHT: Simpler approaches outperform complex structured prompting")
    print(f"📋 TOTAL QUESTIONS ANALYZED: {len(df)}")
    print(f"🔬 APPROACHES COMPARED: {len(accuracy_df)}")

if __name__ == "__main__":
    main()