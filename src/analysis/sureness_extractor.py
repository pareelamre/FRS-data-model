"""
Sureness Score Extractor

Extracts continuous sureness scores (0-1) from model rationales by analyzing:
- Modal verbs with epistemic weighting
- Certainty verbs and adjectives  
- Intensifiers and hedges
- Numerical probabilities
- Negation and conditionals
- Sentence-level weighting

Author: Research Analysis Script
Date: August 2025
"""

import os
import re
import json
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional, Any
from collections import defaultdict, Counter
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# ========== LEXICONS & CONFIGURATION ========== #

# Modal verbs with epistemic certainty weights (0-1 scale)
MODAL_LEXICON = {
    # High certainty modals (0.8-0.95)
    'will': 0.95,
    'must': 0.9,
    'cannot': 0.9,
    'shall': 0.9,
    'definitely': 0.95,
    'certainly': 0.95,
    'undoubtedly': 0.9,
    'surely': 0.85,
    'clearly': 0.8,
    
    # Medium certainty modals (0.6-0.8)  
    'should': 0.7,
    'would': 0.65,
    'likely': 0.7,
    'probably': 0.75,
    'expected': 0.65,
    'anticipated': 0.7,
    'presumably': 0.65,
    
    # Low certainty modals (0.3-0.5)
    'may': 0.45,
    'might': 0.4,
    'could': 0.45,
    'possibly': 0.35,
    'perhaps': 0.4,
    'maybe': 0.4,
    'potentially': 0.45,
}

# Certainty verbs and adjectives
CERTAINTY_LEXICON = {
    # High certainty (0.8-0.9)
    'confirm': 0.9,
    'confirmed': 0.9,
    'definite': 0.9,
    'definitive': 0.9,
    'clear': 0.8,
    'obvious': 0.85,
    'evident': 0.8,
    'certain': 0.9,
    'guarantee': 0.95,
    'guaranteed': 0.95,
    'ensure': 0.85,
    'established': 0.8,
    
    # Medium certainty (0.6-0.8)
    'probable': 0.7,
    'confident': 0.75,
    'expected': 0.65,
    'believe': 0.6,
    'think': 0.55,
    'assume': 0.6,
    'suggest': 0.65,
    'indicate': 0.7,
    
    # Low certainty (0.2-0.4)
    'uncertain': 0.3,
    'speculative': 0.25,
    'doubtful': 0.2,
    'questionable': 0.25,
    'unclear': 0.3,
    'ambiguous': 0.2,
    'tentative': 0.35,
    'provisional': 0.4,
}

# Intensifiers (positive values boost certainty)
INTENSIFIERS = {
    'highly': 0.08,
    'very': 0.06,
    'strongly': 0.06,
    'extremely': 0.1,
    'completely': 0.08,
    'absolutely': 0.1,
    'quite': 0.04,
    'rather': 0.03,
    'fairly': 0.03,
}

# Downtoners (negative values reduce certainty)
DOWNTONERS = {
    'somewhat': -0.04,
    'slightly': -0.05,
    'barely': -0.08,
    'hardly': -0.07,
    'scarcely': -0.06,
    'marginally': -0.05,
    'minimally': -0.06,
}

# Hedges (general uncertainty markers)
HEDGES = [
    'appears', 'seems', 'suggests', 'reportedly', 'allegedly',
    'supposedly', 'apparently', 'ostensibly', 'purportedly',
    'around', 'approximately', 'roughly', 'about', 'nearly',
    'sort of', 'kind of', 'more or less', 'to some extent'
]

# Negation patterns
NEGATION_PATTERNS = [
    r'\b(not|n\'t|never|no|none|neither|nor)\b',
    r'\b(unlikely|impossible|improbable)\b',
    r'\b(fail|failed|fails|failing)\s+to\b',
    r'\b(without|lacking|absent)\b',
    r'\b(deny|denies|denied|reject|rejects|rejected)\b'
]

# Conditional patterns
CONDITIONAL_PATTERNS = [
    r'\bif\b', r'\bunless\b', r'\bprovided\s+that\b',
    r'\bcontingent\s+on\b', r'\bdepending\s+on\b',
    r'\bassuming\b', r'\bsuppose\b', r'\bwere\s+to\b',
    r'\bshould\s+\w+\s+occur\b', r'\bin\s+the\s+event\b'
]

# Numerical probability pattern
NUMERIC_PROB_PATTERN = r'(\d{1,3})(?:\.\d+)?\s*%'

# ========== CORE ANALYSIS FUNCTIONS ========== #

class SurenessExtractor:
    """Main class for extracting sureness scores from text."""
    
    def __init__(self, sentence_weight: bool = False, debug: bool = False):
        self.sentence_weight = sentence_weight
        self.debug = debug
        
        # Compile regex patterns for efficiency
        self.negation_regex = [re.compile(pattern, re.IGNORECASE) for pattern in NEGATION_PATTERNS]
        self.conditional_regex = [re.compile(pattern, re.IGNORECASE) for pattern in CONDITIONAL_PATTERNS]
        self.numeric_prob_regex = re.compile(NUMERIC_PROB_PATTERN, re.IGNORECASE)
    
    def tokenize_with_positions(self, text: str) -> List[Tuple[str, int, int]]:
        """Tokenize text while preserving word positions."""
        tokens = []
        for match in re.finditer(r'\b\w+\b', text.lower()):
            tokens.append((match.group(), match.start(), match.end()))
        return tokens
    
    def find_numeric_probabilities(self, text: str) -> List[float]:
        """Extract numerical probabilities from text."""
        probs = []
        for match in self.numeric_prob_regex.finditer(text):
            prob_value = float(match.group(1))
            # Clip to reasonable range and convert to 0-1 scale
            prob_value = max(5, min(99, prob_value)) / 100.0
            probs.append(prob_value)
        return probs
    
    def find_modals_and_certainty(self, tokens: List[Tuple[str, int, int]]) -> List[Dict]:
        """Find modal verbs and certainty expressions in tokenized text."""
        matches = []
        
        for i, (token, start, end) in enumerate(tokens):
            # Check modal lexicon
            if token in MODAL_LEXICON:
                matches.append({
                    'type': 'modal',
                    'word': token,
                    'weight': MODAL_LEXICON[token],
                    'position': i,
                    'start': start,
                    'end': end
                })
            
            # Check certainty lexicon
            elif token in CERTAINTY_LEXICON:
                matches.append({
                    'type': 'certainty',
                    'word': token,
                    'weight': CERTAINTY_LEXICON[token],
                    'position': i,
                    'start': start,
                    'end': end
                })
        
        return matches
    
    def find_intensifiers_and_hedges(self, tokens: List[Tuple[str, int, int]], 
                                   cue_matches: List[Dict]) -> Tuple[List[Dict], List[Dict]]:
        """Find intensifiers and hedges near certainty cues."""
        intensifier_matches = []
        hedge_matches = []
        
        for i, (token, start, end) in enumerate(tokens):
            # Check for intensifiers/downtoners
            if token in INTENSIFIERS or token in DOWNTONERS:
                weight = INTENSIFIERS.get(token, DOWNTONERS.get(token, 0))
                
                # Check if near any certainty cue (within 3 tokens)
                near_cue = False
                for cue in cue_matches:
                    if abs(i - cue['position']) <= 3:
                        near_cue = True
                        break
                
                intensifier_matches.append({
                    'word': token,
                    'weight': weight,
                    'position': i,
                    'near_cue': near_cue
                })
            
            # Check for hedges
            elif token in HEDGES:
                hedge_matches.append({
                    'word': token,
                    'position': i
                })
        
        # Also check multi-word hedges
        text_lower = ' '.join([token for token, _, _ in tokens])
        for hedge in HEDGES:
            if ' ' in hedge and hedge in text_lower:
                hedge_matches.append({
                    'word': hedge,
                    'position': -1,  # Multi-word, position not precise
                })
        
        return intensifier_matches, hedge_matches
    
    def detect_negation_context(self, text: str, cue_matches: List[Dict]) -> List[bool]:
        """Detect if certainty cues are negated."""
        negated = []
        
        for cue in cue_matches:
            is_negated = False
            
            # Check for negation within ±20 characters of the cue
            start_check = max(0, cue['start'] - 20)
            end_check = min(len(text), cue['end'] + 20)
            context = text[start_check:end_check].lower()
            
            for neg_regex in self.negation_regex:
                if neg_regex.search(context):
                    is_negated = True
                    break
            
            negated.append(is_negated)
        
        return negated
    
    def count_conditionals(self, text: str) -> int:
        """Count conditional expressions in text."""
        count = 0
        for cond_regex in self.conditional_regex:
            count += len(cond_regex.findall(text))
        return count
    
    def extract_sentence_weights(self, text: str) -> Dict[int, float]:
        """Extract sentence-level weights (emphasis on conclusion)."""
        sentences = re.split(r'[.!?]+', text)
        weights = {}
        
        if not self.sentence_weight or len(sentences) <= 1:
            return {0: 1.0}  # Default weight
        
        for i, sentence in enumerate(sentences):
            if i == len(sentences) - 1:  # Last sentence
                weights[i] = 1.5
            elif any(word in sentence.lower() for word in ['therefore', 'thus', 'conclusion', 'answer']):
                weights[i] = 1.3
            else:
                weights[i] = 1.0
        
        return weights
    
    def calculate_sureness_score(self, text: str) -> Dict[str, Any]:
        """Main function to calculate sureness score and components."""
        if not text or not text.strip():
            return self._empty_result()
        
        # Initialize
        tokens = self.tokenize_with_positions(text)
        if not tokens:
            return self._empty_result()
        
        # Extract components
        numeric_probs = self.find_numeric_probabilities(text)
        cue_matches = self.find_modals_and_certainty(tokens)
        intensifier_matches, hedge_matches = self.find_intensifiers_and_hedges(tokens, cue_matches)
        negated_flags = self.detect_negation_context(text, cue_matches)
        conditional_count = self.count_conditionals(text)
        sentence_weights = self.extract_sentence_weights(text)
        
        # Calculate base score
        if numeric_probs:
            base_score = np.mean(numeric_probs)
        else:
            base_score = 0.5  # Neutral starting point
        
        # Apply certainty cues
        score = base_score
        unique_cues = len(set([cue['word'] for cue in cue_matches]))
        alpha = 0.8 / max(1, unique_cues)  # Convergence factor
        
        for i, cue in enumerate(cue_matches):
            contribution = (cue['weight'] - 0.5) * alpha
            
            # Apply negation
            if i < len(negated_flags) and negated_flags[i]:
                contribution = -contribution
            
            # Apply sentence weighting (simplified)
            if self.sentence_weight:
                # Use average sentence weight as approximation
                avg_weight = np.mean(list(sentence_weights.values()))
                contribution *= avg_weight
            
            score += contribution
        
        # Apply intensifiers near cues
        for intensifier in intensifier_matches:
            if intensifier['near_cue']:
                score += intensifier['weight']
        
        # Apply hedge penalty
        hedge_penalty = min(0.15, len(hedge_matches) * 0.04)
        score -= hedge_penalty
        
        # Apply conditional penalty
        conditional_penalty = min(0.15, conditional_count * 0.05)
        score -= conditional_penalty
        
        # Clamp to [0, 1]
        score = max(0.0, min(1.0, score))
        
        # Determine label
        if score < 0.4:
            label = 'low'
        elif score <= 0.7:
            label = 'medium'
        else:
            label = 'high'
        
        # Count components by certainty level
        modal_low = sum(1 for cue in cue_matches if cue['type'] == 'modal' and cue['weight'] < 0.5)
        modal_mid = sum(1 for cue in cue_matches if cue['type'] == 'modal' and 0.5 <= cue['weight'] < 0.8)
        modal_high = sum(1 for cue in cue_matches if cue['type'] == 'modal' and cue['weight'] >= 0.8)
        
        # Prepare components JSON
        components = {
            'numeric_probs': numeric_probs,
            'cue_matches': [{'word': cue['word'], 'type': cue['type'], 'weight': cue['weight']} 
                           for cue in cue_matches],
            'intensifiers': [{'word': inten['word'], 'weight': inten['weight']} 
                           for inten in intensifier_matches if inten['near_cue']],
            'hedges': [hedge['word'] for hedge in hedge_matches],
            'negated_cues': sum(negated_flags),
            'conditional_count': conditional_count,
            'base_score': base_score,
            'final_score': score
        }
        
        return {
            'sureness_score': score,
            'sureness_label': label,
            'modal_low': modal_low,
            'modal_mid': modal_mid,
            'modal_high': modal_high,
            'hedge_count': len(hedge_matches),
            'intensifier_count': sum(1 for inten in intensifier_matches if inten['near_cue']),
            'negation_count': sum(negated_flags),
            'conditional_count': conditional_count,
            'numeric_prob': np.mean(numeric_probs) if numeric_probs else np.nan,
            'sureness_components_json': json.dumps(components)
        }
    
    def _empty_result(self) -> Dict[str, Any]:
        """Return empty result for invalid input."""
        return {
            'sureness_score': 0.5,
            'sureness_label': 'medium',
            'modal_low': 0,
            'modal_mid': 0,
            'modal_high': 0,
            'hedge_count': 0,
            'intensifier_count': 0,
            'negation_count': 0,
            'conditional_count': 0,
            'numeric_prob': np.nan,
            'sureness_components_json': json.dumps({})
        }

# ========== DATA PROCESSING FUNCTIONS ========== #

def extract_rationale_text(rationale_data) -> str:
    """Extract text from various rationale formats."""
    if pd.isna(rationale_data) or rationale_data is None:
        return ""
    
    if isinstance(rationale_data, str):
        return rationale_data
    
    if isinstance(rationale_data, dict):
        # Recursively extract text from nested dictionaries
        text_parts = []
        for value in rationale_data.values():
            text_parts.append(extract_rationale_text(value))
        return " ".join(filter(None, text_parts))
    
    if isinstance(rationale_data, list):
        text_parts = []
        for item in rationale_data:
            text_parts.append(extract_rationale_text(item))
        return " ".join(filter(None, text_parts))
    
    return str(rationale_data)

def process_csv_data(input_csv: str, sentence_weight: bool = False) -> pd.DataFrame:
    """Process CSV data and add sureness scores."""
    print(f"📊 Loading data from {input_csv}")
    
    # Load data
    df = pd.read_csv(input_csv)
    print(f"✅ Loaded {len(df)} rows")
    
    # Initialize extractor
    extractor = SurenessExtractor(sentence_weight=sentence_weight)
    
    # Process each row
    results = []
    for idx, row in df.iterrows():
        if idx % 100 == 0:
            print(f"   Processing row {idx+1}/{len(df)}")
        
        # Extract rationale text
        rationale_text = ""
        
        # Try different possible column names for rationale
        rationale_columns = ['rationale', 'rationale_text', 'text', 'response']
        for col in rationale_columns:
            if col in df.columns:
                rationale_text = extract_rationale_text(row[col])
                break
        
        if not rationale_text:
            # Try to find any text column
            for col in df.columns:
                if 'text' in col.lower() or 'rationale' in col.lower():
                    rationale_text = extract_rationale_text(row[col])
                    break
        
        # Calculate sureness score
        sureness_result = extractor.calculate_sureness_score(rationale_text)
        results.append(sureness_result)
    
    # Add results to dataframe
    for key in results[0].keys():
        df[key] = [result[key] for result in results]
    
    print(f"✅ Added sureness scores to all rows")
    return df

# ========== VISUALIZATION FUNCTIONS ========== #

def create_sureness_visualizations(df: pd.DataFrame, output_dir: str):
    """Create comprehensive sureness analysis visualizations."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Set up plotting style
    plt.style.use('default')
    plt.rcParams.update({
        'font.size': 12,
        'axes.titlesize': 16,
        'axes.labelsize': 14,
        'xtick.labelsize': 12,
        'ytick.labelsize': 12,
        'legend.fontsize': 12,
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight'
    })
    
    # 1. KDE overlays of sureness_score by model
    plt.figure(figsize=(12, 8))
    
    if 'model' in df.columns:
        models = df['model'].unique()
        colors = plt.cm.Set1(np.linspace(0, 1, len(models)))
        
        for model, color in zip(models, colors):
            model_data = df[df['model'] == model]['sureness_score']
            plt.hist(model_data, bins=30, alpha=0.3, color=color, density=True, label=f'{model} (n={len(model_data)})')
            
            # Add KDE
            if len(model_data) > 1:
                from scipy import stats
                kde = stats.gaussian_kde(model_data.dropna())
                x_range = np.linspace(0, 1, 100)
                plt.plot(x_range, kde(x_range), color=color, linewidth=2)
    else:
        plt.hist(df['sureness_score'], bins=30, alpha=0.7, color='skyblue', density=True)
    
    plt.xlabel('Sureness Score')
    plt.ylabel('Density')
    plt.title('Distribution of Sureness Scores by Model')
    plt.xlim(0, 1)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'sureness_kde_by_model.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Bar chart (mean ± sd) sureness by model
    if 'model' in df.columns:
        plt.figure(figsize=(10, 6))
        
        model_stats = df.groupby('model')['sureness_score'].agg(['mean', 'std', 'count'])
        models = model_stats.index
        means = model_stats['mean']
        stds = model_stats['std']
        
        bars = plt.bar(models, means, yerr=stds, capsize=5, 
                      color=['skyblue', 'lightcoral', 'lightgreen'], 
                      edgecolor='black', alpha=0.8)
        
        # Add value labels
        for bar, mean_val, count in zip(bars, means, model_stats['count']):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{mean_val:.3f}\n(n={count})', ha='center', va='bottom', fontweight='bold')
        
        plt.ylabel('Sureness Score')
        plt.title('Average Sureness Score by Model (Mean ± SD)')
        plt.ylim(0, 1)
        plt.xticks(rotation=45)
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'sureness_means_by_model.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    # 3. Correct vs Incorrect sureness (if correctness data available)
    correctness_cols = ['is_correct', 'correct', 'correctness', 'accuracy']
    correctness_col = None
    
    for col in correctness_cols:
        if col in df.columns:
            correctness_col = col
            break
    
    if correctness_col:
        plt.figure(figsize=(12, 8))
        
        correct_data = df[df[correctness_col] == True]['sureness_score']
        incorrect_data = df[df[correctness_col] == False]['sureness_score']
        
        # Box plots
        plt.subplot(2, 2, 1)
        data_to_plot = [correct_data.dropna(), incorrect_data.dropna()]
        labels = ['Correct', 'Incorrect']
        box_plot = plt.boxplot(data_to_plot, labels=labels, patch_artist=True)
        box_plot['boxes'][0].set_facecolor('lightgreen')
        box_plot['boxes'][1].set_facecolor('lightcoral')
        plt.ylabel('Sureness Score')
        plt.title('Sureness Score by Correctness')
        plt.grid(axis='y', alpha=0.3)
        
        # Histograms
        plt.subplot(2, 2, 2)
        plt.hist(correct_data, bins=20, alpha=0.6, color='green', density=True, label=f'Correct (n={len(correct_data)})')
        plt.hist(incorrect_data, bins=20, alpha=0.6, color='red', density=True, label=f'Incorrect (n={len(incorrect_data)})')
        plt.xlabel('Sureness Score')
        plt.ylabel('Density')
        plt.title('Distribution by Correctness')
        plt.legend()
        plt.grid(alpha=0.3)
        
        # Statistical test
        from scipy import stats
        if len(correct_data) > 0 and len(incorrect_data) > 0:
            t_stat, p_value = stats.ttest_ind(correct_data.dropna(), incorrect_data.dropna())
            
            # Cohen's d effect size
            pooled_std = np.sqrt(((len(correct_data)-1)*correct_data.var() + (len(incorrect_data)-1)*incorrect_data.var()) / 
                               (len(correct_data) + len(incorrect_data) - 2))
            cohens_d = (correct_data.mean() - incorrect_data.mean()) / pooled_std
            
            plt.subplot(2, 2, 3)
            means = [correct_data.mean(), incorrect_data.mean()]
            stds = [correct_data.std(), incorrect_data.std()]
            bars = plt.bar(['Correct', 'Incorrect'], means, yerr=stds, capsize=5,
                          color=['green', 'red'], alpha=0.7, edgecolor='black')
            
            for bar, mean_val in zip(bars, means):
                plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f'{mean_val:.3f}', ha='center', va='bottom', fontweight='bold')
            
            plt.ylabel('Mean Sureness Score')
            plt.title(f'Statistical Comparison\np-value: {p_value:.4f}, Cohen\'s d: {cohens_d:.3f}')
            plt.grid(axis='y', alpha=0.3)
            
            # Effect size interpretation
            plt.subplot(2, 2, 4)
            plt.text(0.1, 0.8, f'Statistical Test Results:', fontsize=14, fontweight='bold')
            plt.text(0.1, 0.7, f'T-statistic: {t_stat:.3f}', fontsize=12)
            plt.text(0.1, 0.6, f'P-value: {p_value:.4f}', fontsize=12)
            plt.text(0.1, 0.5, f'Cohen\'s d: {cohens_d:.3f}', fontsize=12)
            
            if abs(cohens_d) < 0.2:
                effect_size = 'Small'
            elif abs(cohens_d) < 0.5:
                effect_size = 'Small'
            elif abs(cohens_d) < 0.8:
                effect_size = 'Medium'
            else:
                effect_size = 'Large'
            
            plt.text(0.1, 0.4, f'Effect size: {effect_size}', fontsize=12)
            plt.text(0.1, 0.2, f'Correct mean: {correct_data.mean():.3f}', fontsize=12)
            plt.text(0.1, 0.1, f'Incorrect mean: {incorrect_data.mean():.3f}', fontsize=12)
            plt.xlim(0, 1)
            plt.ylim(0, 1)
            plt.axis('off')
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'sureness_correctness_analysis.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    # 4. Calibration curve (reliability plot)
    if correctness_col:
        plt.figure(figsize=(10, 8))
        
        # Create bins for sureness scores
        n_bins = 10
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        bin_centers = (bin_boundaries[:-1] + bin_boundaries[1:]) / 2
        
        # Calculate empirical accuracy for each bin
        empirical_accuracy = []
        bin_counts = []
        
        for i in range(n_bins):
            bin_mask = (df['sureness_score'] >= bin_boundaries[i]) & (df['sureness_score'] < bin_boundaries[i+1])
            if i == n_bins - 1:  # Include upper boundary for last bin
                bin_mask = (df['sureness_score'] >= bin_boundaries[i]) & (df['sureness_score'] <= bin_boundaries[i+1])
            
            bin_data = df[bin_mask]
            if len(bin_data) > 0:
                accuracy = bin_data[correctness_col].mean()
                empirical_accuracy.append(accuracy)
                bin_counts.append(len(bin_data))
            else:
                empirical_accuracy.append(np.nan)
                bin_counts.append(0)
        
        # Plot calibration curve
        plt.subplot(2, 1, 1)
        valid_indices = ~np.isnan(empirical_accuracy)
        plt.plot([0, 1], [0, 1], 'k--', alpha=0.7, label='Perfect Calibration')
        plt.scatter(bin_centers[valid_indices], np.array(empirical_accuracy)[valid_indices], 
                   s=100, alpha=0.8, color='red', label='Observed')
        plt.plot(bin_centers[valid_indices], np.array(empirical_accuracy)[valid_indices], 
                'r-', alpha=0.7)
        
        plt.xlabel('Predicted Sureness Score')
        plt.ylabel('Empirical Accuracy')
        plt.title('Calibration Plot (Reliability Diagram)')
        plt.xlim(0, 1)
        plt.ylim(0, 1)
        plt.legend()
        plt.grid(alpha=0.3)
        
        # Calculate Brier score
        brier_score = np.mean((df['sureness_score'] - df[correctness_col].astype(float))**2)
        plt.text(0.05, 0.95, f'Brier Score: {brier_score:.4f}', 
                transform=plt.gca().transAxes, 
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        # Histogram of bin counts
        plt.subplot(2, 1, 2)
        plt.bar(bin_centers, bin_counts, width=0.08, alpha=0.7, color='skyblue', edgecolor='black')
        plt.xlabel('Sureness Score Bins')
        plt.ylabel('Number of Samples')
        plt.title('Sample Distribution Across Bins')
        plt.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'sureness_calibration_plot.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    print(f"✅ Generated visualizations in {output_dir}")

# ========== UNIT TESTS ========== #

def run_unit_tests():
    """Run unit tests on example strings."""
    print("\n🧪 Running Unit Tests")
    print("=" * 40)
    
    extractor = SurenessExtractor()
    
    test_cases = [
        ("It will likely pass", "> 0.7", "high_certainty"),
        ("It might possibly fail", "< 0.45", "low_certainty"),
        ("There is a 70% chance", "≈ 0.70 ± 0.03", "numeric_probability"),
        ("It will not pass", "< 0.4", "negation"),
        ("If X, then Y will happen", "baseline - conditional penalty", "conditional")
    ]
    
    for i, (test_text, expected, test_type) in enumerate(test_cases, 1):
        result = extractor.calculate_sureness_score(test_text)
        score = result['sureness_score']
        
        print(f"{i}. Test: '{test_text}'")
        print(f"   Score: {score:.3f} | Expected: {expected}")
        print(f"   Label: {result['sureness_label']} | Components: {result['modal_high'] + result['modal_mid'] + result['modal_low']} modals")
        
        # Validate expectations
        if test_type == "high_certainty" and score > 0.7:
            print("   ✅ PASS")
        elif test_type == "low_certainty" and score < 0.45:
            print("   ✅ PASS")
        elif test_type == "numeric_probability" and abs(score - 0.70) < 0.03:
            print("   ✅ PASS")
        elif test_type == "negation" and score < 0.4:
            print("   ✅ PASS")
        elif test_type == "conditional" and score < 0.6:  # Should be reduced from baseline
            print("   ✅ PASS")
        else:
            print("   ❌ FAIL")
        print()

# ========== MAIN CLI FUNCTION ========== #

def main():
    """Main CLI function."""
    parser = argparse.ArgumentParser(description='Extract sureness scores from rationale text')
    parser.add_argument('--in', dest='input_csv', required=True,
                       help='Input CSV file path')
    parser.add_argument('--out', dest='output_csv', required=True,
                       help='Output CSV file path')
    parser.add_argument('--sentence-weight', action='store_true',
                       help='Enable sentence-level weighting (emphasis on conclusions)')
    parser.add_argument('--output-dir', default='Outputs/Sureness',
                       help='Directory for output visualizations')
    parser.add_argument('--test', action='store_true',
                       help='Run unit tests only')
    
    args = parser.parse_args()
    
    # Run unit tests if requested
    if args.test:
        run_unit_tests()
        return
    
    print("🎯 Sureness Score Extractor")
    print("=" * 50)
    
    # Process data
    df = process_csv_data(args.input_csv, sentence_weight=args.sentence_weight)
    
    # Generate summary statistics
    print(f"\n📊 SURENESS ANALYSIS SUMMARY")
    print(f"Total samples: {len(df)}")
    print(f"Mean sureness score: {df['sureness_score'].mean():.3f} ± {df['sureness_score'].std():.3f}")
    
    # Label distribution
    label_counts = df['sureness_label'].value_counts()
    print(f"Label distribution:")
    for label, count in label_counts.items():
        print(f"  {label}: {count} ({count/len(df)*100:.1f}%)")
    
    # Model comparison if available
    if 'model' in df.columns:
        print(f"\nMean sureness by model:")
        model_stats = df.groupby('model')['sureness_score'].agg(['mean', 'std', 'count'])
        for model, stats in model_stats.iterrows():
            print(f"  {model}: {stats['mean']:.3f} ± {stats['std']:.3f} (n={stats['count']})")
    
    # Correlation with correctness if available
    correctness_cols = ['is_correct', 'correct', 'correctness', 'accuracy']
    correctness_col = None
    for col in correctness_cols:
        if col in df.columns:
            correctness_col = col
            break
    
    if correctness_col:
        correlation = df['sureness_score'].corr(df[correctness_col].astype(float))
        print(f"\nCorrelation with correctness: r = {correlation:.3f}")
        
        # Brier score
        brier_score = np.mean((df['sureness_score'] - df[correctness_col].astype(float))**2)
        print(f"Brier score (calibration): {brier_score:.4f}")
    
    # Save results
    df.to_csv(args.output_csv, index=False)
    print(f"\n💾 Results saved to: {args.output_csv}")
    
    # Create visualizations
    print(f"\n📈 Creating visualizations...")
    create_sureness_visualizations(df, args.output_dir)
    
    print(f"\n✅ Sureness analysis complete!")
    print(f"📁 Outputs saved in: {args.output_dir}")

if __name__ == "__main__":
    main()
