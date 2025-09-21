#!/usr/bin/env python3
"""
Comprehensive Analysis of Prediction and Rationale Data
Analyzes both credibility_evaluation_responses.json and scads_deepseek_r1_responses.json
"""

import json
import pandas as pd
from collections import Counter, defaultdict
import re
import numpy as np

def load_json_file(filepath):
    """Load JSON file with error handling"""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"Error loading {filepath}: {e}")
        return []

def analyze_prediction_accuracy(data, file_type):
    """Analyze prediction accuracy compared to ground truth"""
    results = {
        'total_entries': len(data),
        'entries_with_ground_truth': 0,
        'correct_predictions': 0,
        'incorrect_predictions': 0,
        'accuracy_rate': 0.0,
        'prediction_distribution': Counter(),
        'ground_truth_distribution': Counter()
    }
    
    for entry in data:
        # Check different ground truth locations based on file type
        if file_type == 'credibility':
            ground_truth = entry.get('ground_truth_answer') or entry.get('original_question_data', {}).get('ground_truth_answer')
            predicted = entry.get('response', {}).get('answer', '').lower()
        else:  # scads
            ground_truth = entry.get('response', {}).get('actual_answer') or entry.get('actual_answer')
            predicted = entry.get('response', {}).get('predicted_answer', '').lower()
        
        # Count all predictions regardless of ground truth
        if predicted:
            results['prediction_distribution'][predicted] += 1
        
        if ground_truth:
            results['entries_with_ground_truth'] += 1
            results['ground_truth_distribution'][ground_truth] += 1
            
            if predicted == ground_truth.lower():
                results['correct_predictions'] += 1
            else:
                results['incorrect_predictions'] += 1
    
    if results['entries_with_ground_truth'] > 0:
        results['accuracy_rate'] = results['correct_predictions'] / results['entries_with_ground_truth']
    
    return results

def analyze_confidence_scores(data, file_type):
    """Analyze confidence score distribution"""
    confidence_scores = []
    confidence_by_accuracy = {'correct': [], 'incorrect': []}
    
    for entry in data:
        # Check different ground truth locations based on file type
        if file_type == 'credibility':
            ground_truth = entry.get('ground_truth_answer') or entry.get('original_question_data', {}).get('ground_truth_answer')
            confidence = entry.get('response', {}).get('confidence')
            predicted = entry.get('response', {}).get('answer', '').lower()
        else:  # scads
            ground_truth = entry.get('response', {}).get('actual_answer') or entry.get('actual_answer')
            confidence = entry.get('response', {}).get('confidence')
            predicted = entry.get('response', {}).get('predicted_answer', '').lower()
        
        if confidence is not None:
            try:
                conf_val = float(confidence)
                confidence_scores.append(conf_val)
                
                if ground_truth:
                    if predicted == ground_truth.lower():
                        confidence_by_accuracy['correct'].append(conf_val)
                    else:
                        confidence_by_accuracy['incorrect'].append(conf_val)
            except (ValueError, TypeError):
                continue
    
    results = {
        'total_confidence_scores': len(confidence_scores),
        'mean_confidence': np.mean(confidence_scores) if confidence_scores else 0,
        'std_confidence': np.std(confidence_scores) if confidence_scores else 0,
        'min_confidence': min(confidence_scores) if confidence_scores else 0,
        'max_confidence': max(confidence_scores) if confidence_scores else 0,
        'median_confidence': np.median(confidence_scores) if confidence_scores else 0,
        'confidence_ranges': {
            '0.0-0.2': sum(1 for c in confidence_scores if 0.0 <= c <= 0.2),
            '0.2-0.4': sum(1 for c in confidence_scores if 0.2 < c <= 0.4),
            '0.4-0.6': sum(1 for c in confidence_scores if 0.4 < c <= 0.6),
            '0.6-0.8': sum(1 for c in confidence_scores if 0.6 < c <= 0.8),
            '0.8-1.0': sum(1 for c in confidence_scores if 0.8 < c <= 1.0)
        },
        'correct_predictions_confidence': {
            'mean': np.mean(confidence_by_accuracy['correct']) if confidence_by_accuracy['correct'] else 0,
            'count': len(confidence_by_accuracy['correct'])
        },
        'incorrect_predictions_confidence': {
            'mean': np.mean(confidence_by_accuracy['incorrect']) if confidence_by_accuracy['incorrect'] else 0,
            'count': len(confidence_by_accuracy['incorrect'])
        }
    }
    
    return results

def analyze_rationale_quality(data, file_type):
    """Analyze rationale text quality and characteristics"""
    rationales = []
    word_counts = []
    sentence_counts = []
    
    for entry in data:
        if file_type == 'credibility':
            rationale = entry.get('response', {}).get('rationale', '')
        else:  # scads
            # SCADS has multiple rationale-like fields
            reasoning = entry.get('response', {}).get('reasoning', '')
            analysis = entry.get('response', {}).get('analysis', '')
            rationale = reasoning if reasoning else analysis
        
        if rationale and rationale.strip():
            rationales.append(rationale)
            
            # Count words and sentences
            words = len(rationale.split())
            sentences = len([s for s in rationale.split('.') if s.strip()])
            
            word_counts.append(words)
            sentence_counts.append(sentences)
    
    # Analyze key terms and themes
    all_text = ' '.join(rationales).lower()
    
    # Common forecasting/analysis terms
    key_terms = {
        'uncertainty': len(re.findall(r'\b(uncertain|uncertainty|unclear|ambiguous)\b', all_text)),
        'historical': len(re.findall(r'\b(historical|history|historically|past|previous)\b', all_text)),
        'trend': len(re.findall(r'\b(trend|trends|trending|pattern|patterns)\b', all_text)),
        'likely': len(re.findall(r'\b(likely|unlikely|probable|probability)\b', all_text)),
        'risk': len(re.findall(r'\b(risk|risks|risky|danger|threat)\b', all_text)),
        'factor': len(re.findall(r'\b(factor|factors|consideration|considerations)\b', all_text)),
        'evidence': len(re.findall(r'\b(evidence|data|information|source|sources)\b', all_text)),
        'political': len(re.findall(r'\b(political|politics|government|policy|policies)\b', all_text)),
        'economic': len(re.findall(r'\b(economic|economy|financial|market|markets)\b', all_text)),
        'international': len(re.findall(r'\b(international|global|worldwide|foreign)\b', all_text))
    }
    
    results = {
        'total_rationales': len(rationales),
        'rationales_with_content': len([r for r in rationales if r.strip()]),
        'avg_word_count': np.mean(word_counts) if word_counts else 0,
        'avg_sentence_count': np.mean(sentence_counts) if sentence_counts else 0,
        'word_count_stats': {
            'min': min(word_counts) if word_counts else 0,
            'max': max(word_counts) if word_counts else 0,
            'median': np.median(word_counts) if word_counts else 0,
            'std': np.std(word_counts) if word_counts else 0
        },
        'key_terms_frequency': key_terms,
        'rationale_length_distribution': {
            'very_short (1-50 words)': sum(1 for w in word_counts if 1 <= w <= 50),
            'short (51-100 words)': sum(1 for w in word_counts if 51 <= w <= 100),
            'medium (101-200 words)': sum(1 for w in word_counts if 101 <= w <= 200),
            'long (201-300 words)': sum(1 for w in word_counts if 201 <= w <= 300),
            'very_long (300+ words)': sum(1 for w in word_counts if w > 300)
        }
    }
    
    return results

def analyze_question_topics(data):
    """Analyze the topics/domains of questions"""
    topics = []
    
    for entry in data:
        question_data = entry.get('original_question_data', {})
        title = question_data.get('title', '').lower()
        question = question_data.get('question', '').lower()
        
        combined_text = f"{title} {question}"
        
        # Categorize by domain
        domain = 'other'
        if any(term in combined_text for term in ['election', 'vote', 'candidate', 'political', 'party', 'congress', 'senate']):
            domain = 'politics'
        elif any(term in combined_text for term in ['economic', 'market', 'price', 'inflation', 'gdp', 'stock', 'financial']):
            domain = 'economics'
        elif any(term in combined_text for term in ['war', 'military', 'conflict', 'attack', 'security', 'defense']):
            domain = 'security/conflict'
        elif any(term in combined_text for term in ['climate', 'weather', 'temperature', 'environment', 'emission']):
            domain = 'climate/environment'
        elif any(term in combined_text for term in ['technology', 'ai', 'tech', 'innovation', 'digital']):
            domain = 'technology'
        elif any(term in combined_text for term in ['health', 'medical', 'disease', 'pandemic', 'vaccine']):
            domain = 'health'
        elif any(term in combined_text for term in ['international', 'foreign', 'treaty', 'diplomatic', 'global']):
            domain = 'international affairs'
        
        topics.append(domain)
    
    return Counter(topics)

def create_comparative_analysis(cred_data, scads_data):
    """Compare key metrics between both datasets"""
    comparison = {}
    
    # Accuracy comparison
    cred_accuracy = analyze_prediction_accuracy(cred_data, 'credibility')
    scads_accuracy = analyze_prediction_accuracy(scads_data, 'scads')
    
    comparison['accuracy'] = {
        'credibility_file': {
            'accuracy_rate': cred_accuracy['accuracy_rate'],
            'correct_predictions': cred_accuracy['correct_predictions'],
            'entries_with_ground_truth': cred_accuracy['entries_with_ground_truth']
        },
        'scads_file': {
            'accuracy_rate': scads_accuracy['accuracy_rate'],
            'correct_predictions': scads_accuracy['correct_predictions'],
            'entries_with_ground_truth': scads_accuracy['entries_with_ground_truth']
        }
    }
    
    # Confidence comparison
    cred_confidence = analyze_confidence_scores(cred_data, 'credibility')
    scads_confidence = analyze_confidence_scores(scads_data, 'scads')
    
    comparison['confidence'] = {
        'credibility_file': {
            'mean_confidence': cred_confidence['mean_confidence'],
            'total_scores': cred_confidence['total_confidence_scores']
        },
        'scads_file': {
            'mean_confidence': scads_confidence['mean_confidence'],
            'total_scores': scads_confidence['total_confidence_scores']
        }
    }
    
    # Rationale comparison
    cred_rationale = analyze_rationale_quality(cred_data, 'credibility')
    scads_rationale = analyze_rationale_quality(scads_data, 'scads')
    
    comparison['rationale'] = {
        'credibility_file': {
            'avg_word_count': cred_rationale['avg_word_count'],
            'total_rationales': cred_rationale['total_rationales']
        },
        'scads_file': {
            'avg_word_count': scads_rationale['avg_word_count'],
            'total_rationales': scads_rationale['total_rationales']
        }
    }
    
    return comparison

def print_analysis_tables():
    """Main function to run analysis and print formatted tables"""
    print("="*80)
    print("COMPREHENSIVE PREDICTION AND RATIONALE ANALYSIS")
    print("="*80)
    
    # Load data
    print("\nLoading data files...")
    cred_data = load_json_file('Models/DeepSeek-R1/credibility_evaluation_responses.json')
    scads_data = load_json_file('Models/DeepSeek-R1/scads_deepseek_r1_responses.json')
    
    print(f"Credibility file: {len(cred_data)} entries")
    print(f"SCADS file: {len(scads_data)} entries")
    
    # 1. PREDICTION ACCURACY ANALYSIS
    print("\n" + "="*60)
    print("1. PREDICTION ACCURACY ANALYSIS")
    print("="*60)
    
    cred_accuracy = analyze_prediction_accuracy(cred_data, 'credibility')
    scads_accuracy = analyze_prediction_accuracy(scads_data, 'scads')
    
    accuracy_df = pd.DataFrame({
        'Metric': ['Total Entries', 'Entries with Ground Truth', 'Correct Predictions', 
                  'Incorrect Predictions', 'Accuracy Rate'],
        'Credibility File': [
            cred_accuracy['total_entries'],
            cred_accuracy['entries_with_ground_truth'],
            cred_accuracy['correct_predictions'],
            cred_accuracy['incorrect_predictions'],
            f"{cred_accuracy['accuracy_rate']:.3f}"
        ],
        'SCADS File': [
            scads_accuracy['total_entries'],
            scads_accuracy['entries_with_ground_truth'],
            scads_accuracy['correct_predictions'],
            scads_accuracy['incorrect_predictions'],
            f"{scads_accuracy['accuracy_rate']:.3f}"
        ]
    })
    
    print("\nTable 1.1: Prediction Accuracy Summary")
    print(accuracy_df.to_string(index=False))
    
    # Prediction distribution
    print(f"\nTable 1.2: Prediction Distribution - Credibility File")
    cred_pred_df = pd.DataFrame(list(cred_accuracy['prediction_distribution'].items()), 
                               columns=['Prediction', 'Count'])
    print(cred_pred_df.to_string(index=False))
    
    print(f"\nTable 1.3: Prediction Distribution - SCADS File")
    scads_pred_df = pd.DataFrame(list(scads_accuracy['prediction_distribution'].items()), 
                                columns=['Prediction', 'Count'])
    print(scads_pred_df.to_string(index=False))
    
    # 2. CONFIDENCE SCORE ANALYSIS
    print("\n" + "="*60)
    print("2. CONFIDENCE SCORE ANALYSIS")
    print("="*60)
    
    cred_confidence = analyze_confidence_scores(cred_data, 'credibility')
    scads_confidence = analyze_confidence_scores(scads_data, 'scads')
    
    confidence_summary_df = pd.DataFrame({
        'Metric': ['Total Confidence Scores', 'Mean Confidence', 'Median Confidence', 
                  'Std Deviation', 'Min Confidence', 'Max Confidence'],
        'Credibility File': [
            cred_confidence['total_confidence_scores'],
            f"{cred_confidence['mean_confidence']:.3f}",
            f"{cred_confidence['median_confidence']:.3f}",
            f"{cred_confidence['std_confidence']:.3f}",
            f"{cred_confidence['min_confidence']:.3f}",
            f"{cred_confidence['max_confidence']:.3f}"
        ],
        'SCADS File': [
            scads_confidence['total_confidence_scores'],
            f"{scads_confidence['mean_confidence']:.3f}",
            f"{scads_confidence['median_confidence']:.3f}",
            f"{scads_confidence['std_confidence']:.3f}",
            f"{scads_confidence['min_confidence']:.3f}",
            f"{scads_confidence['max_confidence']:.3f}"
        ]
    })
    
    print("\nTable 2.1: Confidence Score Summary")
    print(confidence_summary_df.to_string(index=False))
    
    # Confidence ranges
    print(f"\nTable 2.2: Confidence Range Distribution - Credibility File")
    cred_conf_range_df = pd.DataFrame(list(cred_confidence['confidence_ranges'].items()), 
                                     columns=['Confidence Range', 'Count'])
    print(cred_conf_range_df.to_string(index=False))
    
    print(f"\nTable 2.3: Confidence Range Distribution - SCADS File")
    scads_conf_range_df = pd.DataFrame(list(scads_confidence['confidence_ranges'].items()), 
                                      columns=['Confidence Range', 'Count'])
    print(scads_conf_range_df.to_string(index=False))
    
    # Confidence by accuracy
    confidence_accuracy_df = pd.DataFrame({
        'File Type': ['Credibility File', 'Credibility File', 'SCADS File', 'SCADS File'],
        'Prediction Type': ['Correct', 'Incorrect', 'Correct', 'Incorrect'],
        'Mean Confidence': [
            f"{cred_confidence['correct_predictions_confidence']['mean']:.3f}",
            f"{cred_confidence['incorrect_predictions_confidence']['mean']:.3f}",
            f"{scads_confidence['correct_predictions_confidence']['mean']:.3f}",
            f"{scads_confidence['incorrect_predictions_confidence']['mean']:.3f}"
        ],
        'Count': [
            cred_confidence['correct_predictions_confidence']['count'],
            cred_confidence['incorrect_predictions_confidence']['count'],
            scads_confidence['correct_predictions_confidence']['count'],
            scads_confidence['incorrect_predictions_confidence']['count']
        ]
    })
    
    print(f"\nTable 2.4: Confidence by Prediction Accuracy")
    print(confidence_accuracy_df.to_string(index=False))
    
    # 3. RATIONALE QUALITY ANALYSIS
    print("\n" + "="*60)
    print("3. RATIONALE QUALITY ANALYSIS")
    print("="*60)
    
    cred_rationale = analyze_rationale_quality(cred_data, 'credibility')
    scads_rationale = analyze_rationale_quality(scads_data, 'scads')
    
    rationale_summary_df = pd.DataFrame({
        'Metric': ['Total Rationales', 'Rationales with Content', 'Avg Word Count', 
                  'Avg Sentence Count', 'Min Words', 'Max Words', 'Median Words'],
        'Credibility File': [
            cred_rationale['total_rationales'],
            cred_rationale['rationales_with_content'],
            f"{cred_rationale['avg_word_count']:.1f}",
            f"{cred_rationale['avg_sentence_count']:.1f}",
            cred_rationale['word_count_stats']['min'],
            cred_rationale['word_count_stats']['max'],
            f"{cred_rationale['word_count_stats']['median']:.1f}"
        ],
        'SCADS File': [
            scads_rationale['total_rationales'],
            scads_rationale['rationales_with_content'],
            f"{scads_rationale['avg_word_count']:.1f}",
            f"{scads_rationale['avg_sentence_count']:.1f}",
            scads_rationale['word_count_stats']['min'],
            scads_rationale['word_count_stats']['max'],
            f"{scads_rationale['word_count_stats']['median']:.1f}"
        ]
    })
    
    print("\nTable 3.1: Rationale Quality Summary")
    print(rationale_summary_df.to_string(index=False))
    
    # Rationale length distribution
    print(f"\nTable 3.2: Rationale Length Distribution - Credibility File")
    cred_length_df = pd.DataFrame(list(cred_rationale['rationale_length_distribution'].items()), 
                                 columns=['Length Category', 'Count'])
    print(cred_length_df.to_string(index=False))
    
    print(f"\nTable 3.3: Rationale Length Distribution - SCADS File")
    scads_length_df = pd.DataFrame(list(scads_rationale['rationale_length_distribution'].items()), 
                                  columns=['Length Category', 'Count'])
    print(scads_length_df.to_string(index=False))
    
    # Key terms analysis
    print(f"\nTable 3.4: Key Terms Frequency - Credibility File")
    cred_terms_df = pd.DataFrame(list(cred_rationale['key_terms_frequency'].items()), 
                                columns=['Term Category', 'Frequency'])
    cred_terms_df = cred_terms_df.sort_values('Frequency', ascending=False)
    print(cred_terms_df.to_string(index=False))
    
    print(f"\nTable 3.5: Key Terms Frequency - SCADS File")
    scads_terms_df = pd.DataFrame(list(scads_rationale['key_terms_frequency'].items()), 
                                 columns=['Term Category', 'Frequency'])
    scads_terms_df = scads_terms_df.sort_values('Frequency', ascending=False)
    print(scads_terms_df.to_string(index=False))
    
    # 4. QUESTION TOPIC ANALYSIS
    print("\n" + "="*60)
    print("4. QUESTION TOPIC ANALYSIS")
    print("="*60)
    
    cred_topics = analyze_question_topics(cred_data)
    scads_topics = analyze_question_topics(scads_data)
    
    print(f"\nTable 4.1: Question Topics Distribution - Credibility File")
    cred_topics_df = pd.DataFrame(list(cred_topics.items()), 
                                 columns=['Topic Domain', 'Count'])
    cred_topics_df = cred_topics_df.sort_values('Count', ascending=False)
    print(cred_topics_df.to_string(index=False))
    
    print(f"\nTable 4.2: Question Topics Distribution - SCADS File")
    scads_topics_df = pd.DataFrame(list(scads_topics.items()), 
                                  columns=['Topic Domain', 'Count'])
    scads_topics_df = scads_topics_df.sort_values('Count', ascending=False)
    print(scads_topics_df.to_string(index=False))
    
    # 5. COMPARATIVE SUMMARY
    print("\n" + "="*60)
    print("5. COMPARATIVE SUMMARY")
    print("="*60)
    
    comparison = create_comparative_analysis(cred_data, scads_data)
    
    comparison_df = pd.DataFrame({
        'Metric': ['Accuracy Rate', 'Mean Confidence', 'Avg Rationale Length (words)', 
                  'Total Analyzed Entries'],
        'Credibility File': [
            f"{comparison['accuracy']['credibility_file']['accuracy_rate']:.3f}",
            f"{comparison['confidence']['credibility_file']['mean_confidence']:.3f}",
            f"{comparison['rationale']['credibility_file']['avg_word_count']:.1f}",
            len(cred_data)
        ],
        'SCADS File': [
            f"{comparison['accuracy']['scads_file']['accuracy_rate']:.3f}",
            f"{comparison['confidence']['scads_file']['mean_confidence']:.3f}",
            f"{comparison['rationale']['scads_file']['avg_word_count']:.1f}",
            len(scads_data)
        ]
    })
    
    print("\nTable 5.1: Key Metrics Comparison")
    print(comparison_df.to_string(index=False))
    
    print(f"\n" + "="*80)
    print("ANALYSIS COMPLETE")
    print("="*80)

if __name__ == "__main__":
    print_analysis_tables()