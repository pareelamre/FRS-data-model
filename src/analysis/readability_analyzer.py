"""
Rationale Readability Analyzer

Task 4.2: Measure readability (Flesch score, avg. length, entity counts).

This module provides comprehensive readability analysis of forecasting rationales.
"""

import os
import re
import json
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from collections import defaultdict, Counter
from datetime import datetime
import warnings
from dataclasses import dataclass
import math

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Try to import optional dependencies
try:
    import spacy
    SPACY_AVAILABLE = True
    
    # Load spacy model if available
    try:
        nlp = spacy.load("en_core_web_sm")
    except OSError:
        try:
            nlp = spacy.load("en_core_web_md")
        except OSError:
            SPACY_AVAILABLE = False
            nlp = None
except ImportError:
    SPACY_AVAILABLE = False
    nlp = None

try:
    import textstat
    TEXTSTAT_AVAILABLE = True
except ImportError:
    TEXTSTAT_AVAILABLE = False


@dataclass 
class ReadabilityMetrics:
    """Data class for storing readability metrics."""
    
    # Basic metrics
    text_length: int
    word_count: int
    sentence_count: int
    paragraph_count: int
    avg_word_length: float
    avg_sentence_length: float
    
    # Readability scores
    flesch_reading_ease: float
    flesch_kincaid_grade: float
    automated_readability_index: float
    gunning_fog_index: float
    
    # Linguistic complexity
    syllable_count: int
    avg_syllables_per_word: float
    complex_word_count: int
    complex_word_ratio: float
    
    # Entity and structure metrics
    named_entity_count: int
    named_entity_density: float
    unique_word_count: int
    lexical_diversity: float
    
    # Punctuation and formatting
    punctuation_count: int
    punctuation_density: float
    capitalized_word_count: int
    number_count: int
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for DataFrame storage."""
        return {
            'text_length': self.text_length,
            'word_count': self.word_count,
            'sentence_count': self.sentence_count,
            'paragraph_count': self.paragraph_count,
            'avg_word_length': self.avg_word_length,
            'avg_sentence_length': self.avg_sentence_length,
            'flesch_reading_ease': self.flesch_reading_ease,
            'flesch_kincaid_grade': self.flesch_kincaid_grade,
            'automated_readability_index': self.automated_readability_index,
            'gunning_fog_index': self.gunning_fog_index,
            'syllable_count': self.syllable_count,
            'avg_syllables_per_word': self.avg_syllables_per_word,
            'complex_word_count': self.complex_word_count,
            'complex_word_ratio': self.complex_word_ratio,
            'named_entity_count': self.named_entity_count,
            'named_entity_density': self.named_entity_density,
            'unique_word_count': self.unique_word_count,
            'lexical_diversity': self.lexical_diversity,
            'punctuation_count': self.punctuation_count,
            'punctuation_density': self.punctuation_density,
            'capitalized_word_count': self.capitalized_word_count,
            'number_count': self.number_count
        }


class ReadabilityAnalyzer:
    """
    Comprehensive readability analyzer for forecasting rationales.
    
    Analyzes multiple dimensions of text readability:
    - Traditional readability scores (Flesch, Gunning Fog, etc.)
    - Linguistic complexity (syllables, complex words, lexical diversity)
    - Structural features (entities, punctuation, formatting)
    """
    
    def __init__(self, use_spacy: bool = True, use_textstat: bool = True):
        """Initialize the analyzer with optional dependencies."""
        self.use_spacy = use_spacy and SPACY_AVAILABLE
        self.use_textstat = use_textstat and TEXTSTAT_AVAILABLE
        
        if not self.use_textstat:
            print("⚠️  textstat not available. Using fallback readability calculations.")
        if not self.use_spacy:
            print("⚠️  spaCy not available. Using fallback entity detection.")
    
    def analyze_readability(self, text: str) -> ReadabilityMetrics:
        """
        Perform comprehensive readability analysis.
        
        Args:
            text: Text to analyze
            
        Returns:
            ReadabilityMetrics object with all measurements
        """
        
        if not text or not isinstance(text, str):
            return self._empty_metrics()
        
        text = text.strip()
        if not text:
            return self._empty_metrics()
        
        # Basic text metrics
        text_length = len(text)
        words = self._extract_words(text)
        word_count = len(words)
        sentences = self._extract_sentences(text)
        sentence_count = len(sentences)
        paragraphs = self._extract_paragraphs(text)
        paragraph_count = len(paragraphs)
        
        # Avoid division by zero
        word_count = max(1, word_count)
        sentence_count = max(1, sentence_count)
        
        # Basic averages
        avg_word_length = sum(len(word) for word in words) / word_count
        avg_sentence_length = word_count / sentence_count
        
        # Syllable analysis
        syllable_count = self._count_syllables(words)
        avg_syllables_per_word = syllable_count / word_count
        
        # Complex words (3+ syllables)
        complex_words = [word for word in words if self._count_word_syllables(word) >= 3]
        complex_word_count = len(complex_words)
        complex_word_ratio = complex_word_count / word_count
        
        # Readability scores
        if self.use_textstat:
            flesch_reading_ease = textstat.flesch_reading_ease(text)
            flesch_kincaid_grade = textstat.flesch_kincaid_grade(text)
            automated_readability_index = textstat.automated_readability_index(text)
            gunning_fog_index = textstat.gunning_fog(text)
        else:
            # Fallback calculations
            flesch_reading_ease = self._calculate_flesch_reading_ease(
                avg_sentence_length, avg_syllables_per_word
            )
            flesch_kincaid_grade = self._calculate_flesch_kincaid_grade(
                avg_sentence_length, avg_syllables_per_word
            )
            automated_readability_index = self._calculate_ari(
                avg_sentence_length, avg_word_length
            )
            gunning_fog_index = self._calculate_gunning_fog(
                avg_sentence_length, complex_word_ratio
            )
        
        # Entity analysis
        if self.use_spacy and nlp:
            named_entity_count = self._count_named_entities_spacy(text)
        else:
            named_entity_count = self._count_named_entities_fallback(text)
        
        named_entity_density = named_entity_count / word_count * 100
        
        # Lexical diversity
        unique_words = set(word.lower() for word in words)
        unique_word_count = len(unique_words)
        lexical_diversity = unique_word_count / word_count
        
        # Punctuation and formatting
        punctuation_count = self._count_punctuation(text)
        punctuation_density = punctuation_count / text_length * 100
        capitalized_word_count = sum(1 for word in words if word[0].isupper())
        number_count = len(re.findall(r'\b\d+(?:\.\d+)?\b', text))
        
        return ReadabilityMetrics(
            text_length=text_length,
            word_count=word_count,
            sentence_count=sentence_count,
            paragraph_count=paragraph_count,
            avg_word_length=avg_word_length,
            avg_sentence_length=avg_sentence_length,
            flesch_reading_ease=flesch_reading_ease,
            flesch_kincaid_grade=flesch_kincaid_grade,
            automated_readability_index=automated_readability_index,
            gunning_fog_index=gunning_fog_index,
            syllable_count=syllable_count,
            avg_syllables_per_word=avg_syllables_per_word,
            complex_word_count=complex_word_count,
            complex_word_ratio=complex_word_ratio,
            named_entity_count=named_entity_count,
            named_entity_density=named_entity_density,
            unique_word_count=unique_word_count,
            lexical_diversity=lexical_diversity,
            punctuation_count=punctuation_count,
            punctuation_density=punctuation_density,
            capitalized_word_count=capitalized_word_count,
            number_count=number_count
        )
    
    def _extract_words(self, text: str) -> List[str]:
        """Extract words from text."""
        # Remove punctuation but keep apostrophes
        text = re.sub(r'[^\w\s\']', ' ', text)
        words = text.split()
        return [word for word in words if word.strip()]
    
    def _extract_sentences(self, text: str) -> List[str]:
        """Extract sentences from text."""
        # Split on sentence-ending punctuation
        sentences = re.split(r'[.!?]+', text)
        return [sent.strip() for sent in sentences if sent.strip()]
    
    def _extract_paragraphs(self, text: str) -> List[str]:
        """Extract paragraphs from text."""
        paragraphs = text.split('\n\n')
        return [para.strip() for para in paragraphs if para.strip()]
    
    def _count_syllables(self, words: List[str]) -> int:
        """Count total syllables in words."""
        return sum(self._count_word_syllables(word) for word in words)
    
    def _count_word_syllables(self, word: str) -> int:
        """
        Count syllables in a single word using a simple heuristic.
        
        This is a simplified syllable counter that works reasonably well
        for English text without requiring additional dependencies.
        """
        word = word.lower().strip()
        if not word:
            return 0
        
        # Remove non-alphabetic characters
        word = re.sub(r'[^a-z]', '', word)
        
        if not word:
            return 0
        
        # Basic syllable counting heuristic
        vowels = 'aeiouy'
        syllable_count = 0
        prev_was_vowel = False
        
        for i, char in enumerate(word):
            is_vowel = char in vowels
            
            if is_vowel and not prev_was_vowel:
                syllable_count += 1
            
            prev_was_vowel = is_vowel
        
        # Handle silent 'e'
        if word.endswith('e') and syllable_count > 1:
            syllable_count -= 1
        
        # Every word has at least one syllable
        return max(1, syllable_count)
    
    def _calculate_flesch_reading_ease(self, avg_sentence_length: float, 
                                     avg_syllables_per_word: float) -> float:
        """Calculate Flesch Reading Ease score."""
        return 206.835 - (1.015 * avg_sentence_length) - (84.6 * avg_syllables_per_word)
    
    def _calculate_flesch_kincaid_grade(self, avg_sentence_length: float,
                                      avg_syllables_per_word: float) -> float:
        """Calculate Flesch-Kincaid Grade Level."""
        return (0.39 * avg_sentence_length) + (11.8 * avg_syllables_per_word) - 15.59
    
    def _calculate_ari(self, avg_sentence_length: float, avg_word_length: float) -> float:
        """Calculate Automated Readability Index."""
        return (4.71 * avg_word_length) + (0.5 * avg_sentence_length) - 21.43
    
    def _calculate_gunning_fog(self, avg_sentence_length: float, 
                             complex_word_ratio: float) -> float:
        """Calculate Gunning Fog Index."""
        return 0.4 * (avg_sentence_length + (100 * complex_word_ratio))
    
    def _count_named_entities_spacy(self, text: str) -> int:
        """Count named entities using spaCy."""
        try:
            doc = nlp(text)
            return len(doc.ents)
        except Exception:
            return self._count_named_entities_fallback(text)
    
    def _count_named_entities_fallback(self, text: str) -> int:
        """Count named entities using simple heuristics."""
        # Simple heuristic: count capitalized words that aren't at sentence start
        sentences = self._extract_sentences(text)
        entity_count = 0
        
        for sentence in sentences:
            words = sentence.split()
            if not words:
                continue
            
            # Skip first word (sentence start)
            for word in words[1:]:
                # Check if word is capitalized and not all caps
                if (word and word[0].isupper() and 
                    not word.isupper() and 
                    word.isalpha() and 
                    len(word) > 2):
                    entity_count += 1
        
        return entity_count
    
    def _count_punctuation(self, text: str) -> int:
        """Count punctuation marks in text."""
        punctuation_marks = '.,;:!?-()[]{}"\''
        return sum(1 for char in text if char in punctuation_marks)
    
    def _empty_metrics(self) -> ReadabilityMetrics:
        """Return empty metrics for invalid input."""
        return ReadabilityMetrics(
            text_length=0, word_count=0, sentence_count=0, paragraph_count=0,
            avg_word_length=0.0, avg_sentence_length=0.0,
            flesch_reading_ease=0.0, flesch_kincaid_grade=0.0,
            automated_readability_index=0.0, gunning_fog_index=0.0,
            syllable_count=0, avg_syllables_per_word=0.0,
            complex_word_count=0, complex_word_ratio=0.0,
            named_entity_count=0, named_entity_density=0.0,
            unique_word_count=0, lexical_diversity=0.0,
            punctuation_count=0, punctuation_density=0.0,
            capitalized_word_count=0, number_count=0
        )
    
    def process_dataset(self, df: pd.DataFrame, 
                       rationale_column: str = 'rationale') -> pd.DataFrame:
        """
        Process entire dataset for readability analysis.
        
        Args:
            df: DataFrame with rationale data
            rationale_column: Name of column containing rationale text
            
        Returns:
            DataFrame with readability metrics
        """
        
        if rationale_column not in df.columns:
            raise ValueError(f"Column '{rationale_column}' not found in DataFrame")
        
        results = []
        
        print(f"Processing {len(df)} rationales for readability analysis...")
        
        for idx, row in df.iterrows():
            if idx % 100 == 0:
                print(f"Processed {idx}/{len(df)} rationales...")
            
            # Extract rationale text
            rationale_text = row[rationale_column]
            if pd.isna(rationale_text):
                rationale_text = ""
            
            # Handle nested rationale structures
            if isinstance(rationale_text, dict):
                rationale_text = self._extract_text_from_dict(rationale_text)
            elif not isinstance(rationale_text, str):
                rationale_text = str(rationale_text)
            
            # Analyze readability
            metrics = self.analyze_readability(rationale_text)
            
            # Create result record
            result = row.to_dict()
            result.update(metrics.to_dict())
            result['rationale_processed'] = rationale_text
            
            results.append(result)
        
        result_df = pd.DataFrame(results)
        print(f"Readability analysis completed for {len(result_df)} rationales")
        
        return result_df
    
    def _extract_text_from_dict(self, rationale_dict: dict) -> str:
        """Extract text from nested rationale dictionary."""
        if not isinstance(rationale_dict, dict):
            return str(rationale_dict)
        
        text_parts = []
        
        # Common rationale fields
        for field in ['reasoning', 'rationale', 'explanation', 'text', 'content']:
            if field in rationale_dict:
                value = rationale_dict[field]
                if isinstance(value, str) and value.strip():
                    text_parts.append(value.strip())
                elif isinstance(value, dict):
                    nested_text = self._extract_text_from_dict(value)
                    if nested_text.strip():
                        text_parts.append(nested_text.strip())
        
        # If no specific fields found, concatenate all string values
        if not text_parts:
            for key, value in rationale_dict.items():
                if isinstance(value, str) and len(value.strip()) > 10:
                    text_parts.append(value.strip())
        
        return ' '.join(text_parts)


def interpret_readability_scores(metrics: ReadabilityMetrics) -> Dict[str, str]:
    """
    Interpret readability scores with human-readable descriptions.
    
    Args:
        metrics: ReadabilityMetrics object
        
    Returns:
        Dictionary with score interpretations
    """
    
    interpretations = {}
    
    # Flesch Reading Ease interpretation
    fre = metrics.flesch_reading_ease
    if fre >= 90:
        interpretations['flesch_reading_ease'] = "Very Easy (5th grade)"
    elif fre >= 80:
        interpretations['flesch_reading_ease'] = "Easy (6th grade)"
    elif fre >= 70:
        interpretations['flesch_reading_ease'] = "Fairly Easy (7th grade)"
    elif fre >= 60:
        interpretations['flesch_reading_ease'] = "Standard (8th-9th grade)"
    elif fre >= 50:
        interpretations['flesch_reading_ease'] = "Fairly Difficult (10th-12th grade)"
    elif fre >= 30:
        interpretations['flesch_reading_ease'] = "Difficult (College level)"
    else:
        interpretations['flesch_reading_ease'] = "Very Difficult (Graduate level)"
    
    # Flesch-Kincaid Grade Level
    fkg = metrics.flesch_kincaid_grade
    if fkg <= 6:
        interpretations['flesch_kincaid_grade'] = "Elementary school"
    elif fkg <= 8:
        interpretations['flesch_kincaid_grade'] = "Middle school"
    elif fkg <= 12:
        interpretations['flesch_kincaid_grade'] = "High school"
    elif fkg <= 16:
        interpretations['flesch_kincaid_grade'] = "College"
    else:
        interpretations['flesch_kincaid_grade'] = "Graduate level"
    
    # Lexical diversity
    ld = metrics.lexical_diversity
    if ld >= 0.8:
        interpretations['lexical_diversity'] = "Very high diversity"
    elif ld >= 0.6:
        interpretations['lexical_diversity'] = "High diversity"
    elif ld >= 0.4:
        interpretations['lexical_diversity'] = "Moderate diversity"
    elif ld >= 0.2:
        interpretations['lexical_diversity'] = "Low diversity"
    else:
        interpretations['lexical_diversity'] = "Very low diversity"
    
    return interpretations


def analyze_readability_patterns(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Analyze patterns in readability metrics across the dataset.
    
    Args:
        df: DataFrame with readability metrics
        
    Returns:
        Dictionary with pattern analysis results
    """
    
    analysis = {
        'descriptive_stats': {},
        'readability_categories': {},
        'correlations': {}
    }
    
    # Key readability metrics to analyze
    readability_cols = [
        'flesch_reading_ease', 'flesch_kincaid_grade', 'automated_readability_index',
        'gunning_fog_index', 'avg_word_length', 'avg_sentence_length',
        'lexical_diversity', 'complex_word_ratio', 'named_entity_density'
    ]
    
    # Descriptive statistics
    for col in readability_cols:
        if col in df.columns:
            analysis['descriptive_stats'][col] = {
                'mean': df[col].mean(),
                'median': df[col].median(),
                'std': df[col].std(),
                'min': df[col].min(),
                'max': df[col].max(),
                'q25': df[col].quantile(0.25),
                'q75': df[col].quantile(0.75)
            }
    
    # Readability categories based on Flesch Reading Ease
    if 'flesch_reading_ease' in df.columns:
        def categorize_readability(score):
            if score >= 70:
                return "Easy"
            elif score >= 50:
                return "Standard"
            elif score >= 30:
                return "Difficult"
            else:
                return "Very Difficult"
        
        df['readability_category'] = df['flesch_reading_ease'].apply(categorize_readability)
        analysis['readability_categories'] = df['readability_category'].value_counts().to_dict()
    
    # Correlations between readability metrics
    available_cols = [col for col in readability_cols if col in df.columns]
    if len(available_cols) > 1:
        corr_matrix = df[available_cols].corr()
        analysis['correlations'] = corr_matrix.to_dict()
    
    return analysis


def main():
    """Main function for testing readability analysis."""
    
    # Test with sample rationales
    sample_rationales = [
        "If the current economic trends continue, then I expect the market to grow by 15% next year. This is because consumer confidence is high and unemployment is decreasing. The Federal Reserve's monetary policy will also play a crucial role.",
        
        "I think it will happen. It's good.",
        
        "The implementation of this comprehensive policy framework will necessitate substantial organizational restructuring and technological modernization initiatives across multiple governmental departments, potentially requiring extensive collaboration between federal agencies and private sector stakeholders.",
        
        "Based on historical precedents and contemporary macroeconomic indicators, including the Consumer Price Index fluctuations and the persistent geopolitical uncertainties affecting international trade relationships, I believe there's approximately a 65% probability that the proposed economic stimulus package will be enacted by Q2 2024."
    ]
    
    analyzer = ReadabilityAnalyzer()
    
    print("📊 Testing Readability Analysis")
    print("=" * 50)
    
    for i, rationale in enumerate(sample_rationales, 1):
        print(f"\nRationale {i}:")
        print(f"Text: {rationale}")
        print("-" * 30)
        
        metrics = analyzer.analyze_readability(rationale)
        interpretations = interpret_readability_scores(metrics)
        
        print(f"Word count: {metrics.word_count}")
        print(f"Avg word length: {metrics.avg_word_length:.1f}")
        print(f"Avg sentence length: {metrics.avg_sentence_length:.1f}")
        print(f"Flesch Reading Ease: {metrics.flesch_reading_ease:.1f} ({interpretations['flesch_reading_ease']})")
        print(f"Grade Level: {metrics.flesch_kincaid_grade:.1f} ({interpretations['flesch_kincaid_grade']})")
        print(f"Named entities: {metrics.named_entity_count}")
        print(f"Lexical diversity: {metrics.lexical_diversity:.3f} ({interpretations['lexical_diversity']})")
    
    print("\n✅ Readability analysis test completed!")


if __name__ == "__main__":
    main()
