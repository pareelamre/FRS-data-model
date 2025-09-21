#!/usr/bin/env python3
"""
Compare Resolution-Aligned vs Baseline DeepSeek-R1 Forecasting Approaches
======================================================================

This script provides comprehensive analysis comparing the resolution-aligned prompt 
approach with the baseline approach for DeepSeek-R1 forecasting performance.

Key Metrics:
- Overall accuracy comparison
- Confidence calibration analysis  
- Prediction distribution patterns
- Disagreement analysis between approaches
- Rationale length and complexity comparison
"""

import json
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter, defaultdict
import re

def load_data():
    """Load both datasets and align them by question_id"""
    print("Loading data...")
    
    # Load resolution-aligned responses
    with open('Models/DeepSeek-R1-ResolutionAligned/resolution_aligned_responses.json', 'r', encoding='utf-8') as f:
        resolution_data = json.load(f)
    
    # Load baseline responses
    with open('Models/DeepSeek-R1/scads_deepseek_r1_responses.json', 'r', encoding='utf-8') as f:
        baseline_data = json.load(f)
    
    print(f"Loaded {len(resolution_data)} resolution-aligned responses")
    print(f"Loaded {len(baseline_data)} baseline responses")
    
    return resolution_data, baseline_data

def align_datasets(resolution_data, baseline_data):
    """Align datasets by question_id for direct comparison"""
    print("\nAligning datasets...")
    
    # Create lookup dictionaries
    resolution_dict = {}
    for item in resolution_data:
        if 'question_id' in item and 'ground_truth' in item:
            resolution_dict[item['question_id']] = item
    
    baseline_dict = {}
    for item in baseline_data:
        if 'original_question_data' in item and 'id' in item['original_question_data']:
            qid = item['original_question_data']['id']
            if 'answer' in item['original_question_data']:
                baseline_dict[qid] = item
    
    # Find common question IDs
    common_ids = set(resolution_dict.keys()) & set(baseline_dict.keys())
    print(f"Found {len(common_ids)} questions in both datasets")
    print(f"Note: Both datasets have {len(common_ids)} unique question IDs from 206 total entries (4 duplicates each)")
    
    aligned_pairs = []
    skipped_uncertain = 0
    skipped_mismatch = 0
    for qid in common_ids:
        resolution_item = resolution_dict[qid]
        baseline_item = baseline_dict[qid]
        
        # Extract resolution-aligned data
        res_answer = resolution_item.get('predicted_answer', '').lower()
        res_confidence = resolution_item.get('confidence', 0)
        res_ground_truth = resolution_item.get('ground_truth', '').lower()
        res_rationale = resolution_item.get('rationale', '')
        
        # Extract baseline data
        base_answer = baseline_item.get('response', {}).get('predicted_answer', '').lower()
        base_confidence = baseline_item.get('response', {}).get('confidence', 0)
        # Convert confidence to float if it's a string
        if isinstance(base_confidence, str):
            try:
                base_confidence = float(base_confidence)
            except ValueError:
                base_confidence = 0
        base_ground_truth = baseline_item.get('original_question_data', {}).get('answer', '').lower()
        base_rationale = baseline_item.get('response', {}).get('reasoning', '')
        if not base_rationale:  # Try rationale field if reasoning is empty
            base_rationale = baseline_item.get('response', {}).get('rationale', '')
        
        # Verify ground truth matches
        if res_ground_truth != base_ground_truth:
            print(f"Warning: Ground truth mismatch for question {qid}: {res_ground_truth} vs {base_ground_truth}")
            skipped_mismatch += 1
            continue
        
        # Only include valid predictions (excluding "uncertain" answers)
        if (res_answer in ['yes', 'no'] and base_answer in ['yes', 'no'] and 
            res_ground_truth in ['yes', 'no'] and base_ground_truth in ['yes', 'no']):
            aligned_pairs.append({
                'question_id': qid,
                'resolution_answer': res_answer,
                'baseline_answer': base_answer,
                'resolution_confidence': res_confidence,
                'baseline_confidence': base_confidence,
                'ground_truth': res_ground_truth,
                'resolution_rationale': res_rationale,
                'baseline_rationale': base_rationale,
                'original_question': resolution_item.get('original_question', ''),
                'resolution_criteria': resolution_item.get('resolution_criteria', '')
            })
        else:
            if res_answer not in ['yes', 'no'] or base_answer not in ['yes', 'no']:
                skipped_uncertain += 1
    
    print(f"Successfully aligned {len(aligned_pairs)} question pairs")
    print(f"Skipped {skipped_uncertain} pairs due to uncertain/invalid answers")
    print(f"Skipped {skipped_mismatch} pairs due to ground truth mismatches")
    return aligned_pairs

def calculate_accuracy(aligned_pairs):
    """Calculate accuracy for both approaches"""
    print("\n=== ACCURACY ANALYSIS ===")
    
    resolution_correct = 0
    baseline_correct = 0
    total = len(aligned_pairs)
    
    for pair in aligned_pairs:
        if pair['resolution_answer'] == pair['ground_truth']:
            resolution_correct += 1
        if pair['baseline_answer'] == pair['ground_truth']:
            baseline_correct += 1
    
    resolution_accuracy = resolution_correct / total
    baseline_accuracy = baseline_correct / total
    
    print(f"Resolution-Aligned Accuracy: {resolution_correct}/{total} = {resolution_accuracy:.3f} ({resolution_accuracy*100:.1f}%)")
    print(f"Baseline Accuracy: {baseline_correct}/{total} = {baseline_accuracy:.3f} ({baseline_accuracy*100:.1f}%)")
    print(f"Accuracy Difference: {resolution_accuracy - baseline_accuracy:.3f} ({(resolution_accuracy - baseline_accuracy)*100:.1f} percentage points)")
    
    return resolution_accuracy, baseline_accuracy

def analyze_prediction_patterns(aligned_pairs):
    """Analyze prediction distribution patterns"""
    print("\n=== PREDICTION DISTRIBUTION ===")
    
    # Count predictions
    resolution_yes = sum(1 for p in aligned_pairs if p['resolution_answer'] == 'yes')
    baseline_yes = sum(1 for p in aligned_pairs if p['baseline_answer'] == 'yes')
    total = len(aligned_pairs)
    
    print(f"Resolution-Aligned 'Yes' predictions: {resolution_yes}/{total} = {resolution_yes/total:.3f} ({resolution_yes/total*100:.1f}%)")
    print(f"Baseline 'Yes' predictions: {baseline_yes}/{total} = {baseline_yes/total*100:.1f}%)")
    
    # Ground truth distribution
    ground_truth_yes = sum(1 for p in aligned_pairs if p['ground_truth'] == 'yes')
    print(f"Actual 'Yes' outcomes: {ground_truth_yes}/{total} = {ground_truth_yes/total*100:.1f}%)")

def analyze_confidence_patterns(aligned_pairs):
    """Analyze confidence distributions and calibration"""
    print("\n=== CONFIDENCE ANALYSIS ===")
    
    resolution_confidences = [p['resolution_confidence'] for p in aligned_pairs]
    baseline_confidences = [p['baseline_confidence'] for p in aligned_pairs]
    
    print(f"Resolution-Aligned Confidence - Mean: {np.mean(resolution_confidences):.3f}, Std: {np.std(resolution_confidences):.3f}")
    print(f"Baseline Confidence - Mean: {np.mean(baseline_confidences):.3f}, Std: {np.std(baseline_confidences):.3f}")
    
    # Confidence calibration analysis
    for approach_name, confidences, answers, ground_truths in [
        ("Resolution-Aligned", [p['resolution_confidence'] for p in aligned_pairs], 
         [p['resolution_answer'] for p in aligned_pairs], [p['ground_truth'] for p in aligned_pairs]),
        ("Baseline", [p['baseline_confidence'] for p in aligned_pairs], 
         [p['baseline_answer'] for p in aligned_pairs], [p['ground_truth'] for p in aligned_pairs])
    ]:
        print(f"\n{approach_name} Confidence Calibration:")
        for conf_range in [(0.5, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.0)]:
            mask = [(c >= conf_range[0] and c < conf_range[1]) for c in confidences]
            if any(mask):
                range_answers = [answers[i] for i, m in enumerate(mask) if m]
                range_truths = [ground_truths[i] for i, m in enumerate(mask) if m]
                accuracy = sum(1 for a, t in zip(range_answers, range_truths) if a == t) / len(range_answers)
                print(f"  Confidence {conf_range[0]:.1f}-{conf_range[1]:.1f}: {len(range_answers)} predictions, {accuracy:.3f} accuracy")

def analyze_disagreements(aligned_pairs):
    """Analyze cases where the two approaches disagree"""
    print("\n=== DISAGREEMENT ANALYSIS ===")
    
    disagreements = [p for p in aligned_pairs if p['resolution_answer'] != p['baseline_answer']]
    total = len(aligned_pairs)
    
    print(f"Disagreements: {len(disagreements)}/{total} = {len(disagreements)/total:.3f} ({len(disagreements)/total*100:.1f}%)")
    
    if disagreements:
        # Analyze which approach is more often correct in disagreements
        resolution_correct_in_disagreement = sum(1 for p in disagreements if p['resolution_answer'] == p['ground_truth'])
        baseline_correct_in_disagreement = sum(1 for p in disagreements if p['baseline_answer'] == p['ground_truth'])
        
        print(f"In disagreements, Resolution-Aligned correct: {resolution_correct_in_disagreement}/{len(disagreements)} = {resolution_correct_in_disagreement/len(disagreements):.3f}")
        print(f"In disagreements, Baseline correct: {baseline_correct_in_disagreement}/{len(disagreements)} = {baseline_correct_in_disagreement/len(disagreements):.3f}")
        
        # Show pattern of disagreements
        disagreement_patterns = Counter()
        for p in disagreements:
            pattern = f"Resolution: {p['resolution_answer']}, Baseline: {p['baseline_answer']}, Truth: {p['ground_truth']}"
            disagreement_patterns[pattern] += 1
        
        print(f"\nDisagreement Patterns:")
        for pattern, count in disagreement_patterns.most_common():
            print(f"  {pattern}: {count} cases")

def analyze_rationale_complexity(aligned_pairs):
    """Analyze rationale length and complexity"""
    print("\n=== RATIONALE ANALYSIS ===")
    
    resolution_lengths = [len(p['resolution_rationale'].split()) for p in aligned_pairs if p['resolution_rationale']]
    baseline_lengths = [len(p['baseline_rationale'].split()) for p in aligned_pairs if p['baseline_rationale']]
    
    print(f"Resolution-Aligned Rationale Length - Mean: {np.mean(resolution_lengths):.1f} words, Std: {np.std(resolution_lengths):.1f}")
    print(f"Baseline Rationale Length - Mean: {np.mean(baseline_lengths):.1f} words, Std: {np.std(baseline_lengths):.1f}")

def show_sample_disagreements(aligned_pairs, n=5):
    """Show sample cases where approaches disagree"""
    print(f"\n=== SAMPLE DISAGREEMENTS (showing {n}) ===")
    
    disagreements = [p for p in aligned_pairs if p['resolution_answer'] != p['baseline_answer']]
    
    for i, p in enumerate(disagreements[:n]):
        print(f"\n--- Disagreement {i+1} ---")
        print(f"Question: {p['original_question']}")
        print(f"Ground Truth: {p['ground_truth']}")
        print(f"Resolution-Aligned: {p['resolution_answer']} (conf: {p['resolution_confidence']:.2f})")
        print(f"Baseline: {p['baseline_answer']} (conf: {p['baseline_confidence']:.2f})")
        print(f"Resolution-Aligned Rationale: {p['resolution_rationale'][:200]}...")
        print(f"Baseline Rationale: {p['baseline_rationale'][:200]}...")

def create_comparison_plots(aligned_pairs):
    """Create visualization plots comparing the approaches"""
    print("\n=== CREATING VISUALIZATION PLOTS ===")
    
    # Accuracy comparison
    resolution_correct = sum(1 for p in aligned_pairs if p['resolution_answer'] == p['ground_truth'])
    baseline_correct = sum(1 for p in aligned_pairs if p['baseline_answer'] == p['ground_truth'])
    total = len(aligned_pairs)
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. Accuracy comparison
    approaches = ['Resolution-Aligned', 'Baseline']
    accuracies = [resolution_correct/total, baseline_correct/total]
    colors = ['lightblue', 'lightcoral']
    
    bars = ax1.bar(approaches, accuracies, color=colors)
    ax1.set_ylabel('Accuracy')
    ax1.set_title('Accuracy Comparison: Resolution-Aligned vs Baseline')
    ax1.set_ylim(0, 1)
    
    # Add value labels on bars
    for bar, accuracy in zip(bars, accuracies):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                f'{accuracy:.3f}\n({accuracy*100:.1f}%)', 
                ha='center', va='bottom')
    
    # 2. Confidence distribution
    resolution_confidences = [p['resolution_confidence'] for p in aligned_pairs]
    baseline_confidences = [p['baseline_confidence'] for p in aligned_pairs]
    
    ax2.hist([resolution_confidences, baseline_confidences], bins=20, alpha=0.7, 
             label=['Resolution-Aligned', 'Baseline'], color=['lightblue', 'lightcoral'])
    ax2.set_xlabel('Confidence')
    ax2.set_ylabel('Frequency')
    ax2.set_title('Confidence Distribution Comparison')
    ax2.legend()
    
    # 3. Prediction distribution
    resolution_yes = sum(1 for p in aligned_pairs if p['resolution_answer'] == 'yes') / total
    baseline_yes = sum(1 for p in aligned_pairs if p['baseline_answer'] == 'yes') / total
    ground_truth_yes = sum(1 for p in aligned_pairs if p['ground_truth'] == 'yes') / total
    
    categories = ['Resolution-Aligned', 'Baseline', 'Ground Truth']
    yes_rates = [resolution_yes, baseline_yes, ground_truth_yes]
    colors = ['lightblue', 'lightcoral', 'lightgreen']
    
    bars = ax3.bar(categories, yes_rates, color=colors)
    ax3.set_ylabel('Proportion of "Yes" Predictions')
    ax3.set_title('Prediction Distribution: "Yes" Rate Comparison')
    ax3.set_ylim(0, 1)
    
    for bar, rate in zip(bars, yes_rates):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                f'{rate:.3f}\n({rate*100:.1f}%)', 
                ha='center', va='bottom')
    
    # 4. Agreement analysis
    agreements = sum(1 for p in aligned_pairs if p['resolution_answer'] == p['baseline_answer'])
    disagreements = total - agreements
    
    agreement_data = [agreements/total, disagreements/total]
    agreement_labels = ['Agreement', 'Disagreement']
    colors = ['lightgreen', 'lightyellow']
    
    wedges, texts, autotexts = ax4.pie(agreement_data, labels=agreement_labels, colors=colors, autopct='%1.1f%%')
    ax4.set_title('Agreement Between Approaches')
    
    plt.tight_layout()
    plt.savefig('resolution_aligned_vs_baseline_comparison.png', dpi=300, bbox_inches='tight')
    print("Saved visualization as 'resolution_aligned_vs_baseline_comparison.png'")

def main():
    """Main analysis pipeline"""
    print("Resolution-Aligned vs Baseline DeepSeek-R1 Comparison Analysis")
    print("=" * 65)
    
    # Load and align data
    resolution_data, baseline_data = load_data()
    aligned_pairs = align_datasets(resolution_data, baseline_data)
    
    if not aligned_pairs:
        print("No aligned data found! Cannot proceed with comparison.")
        return
    
    # Perform comprehensive analysis
    calculate_accuracy(aligned_pairs)
    analyze_prediction_patterns(aligned_pairs)
    analyze_confidence_patterns(aligned_pairs)
    analyze_disagreements(aligned_pairs)
    analyze_rationale_complexity(aligned_pairs)
    show_sample_disagreements(aligned_pairs)
    create_comparison_plots(aligned_pairs)
    
    print(f"\n=== SUMMARY ===")
    print(f"Total questions compared: {len(aligned_pairs)}")
    
    resolution_accuracy = sum(1 for p in aligned_pairs if p['resolution_answer'] == p['ground_truth']) / len(aligned_pairs)
    baseline_accuracy = sum(1 for p in aligned_pairs if p['baseline_answer'] == p['ground_truth']) / len(aligned_pairs)
    
    print(f"Resolution-Aligned approach: {resolution_accuracy:.3f} accuracy ({resolution_accuracy*100:.1f}%)")
    print(f"Baseline approach: {baseline_accuracy:.3f} accuracy ({baseline_accuracy*100:.1f}%)")
    print(f"Performance difference: {resolution_accuracy - baseline_accuracy:.3f} ({(resolution_accuracy - baseline_accuracy)*100:.1f} percentage points)")
    
    if resolution_accuracy > baseline_accuracy:
        print("✓ Resolution-Aligned approach performs better")
    elif baseline_accuracy > resolution_accuracy:
        print("✓ Baseline approach performs better")
    else:
        print("✓ Both approaches perform equally")

if __name__ == "__main__":
    main()