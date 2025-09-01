"""
Rationale Components Extractor

Task 4.1: Extract rationale components (conditions, temporal cues, assumptions, causal links, confidence).

This module provides comprehensive analysis of rationale components in forecasting explanations.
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

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')


@dataclass
class RationaleComponents:
    """Data class for storing extracted rationale components."""
    
    # Core components
    conditions: List[str]
    temporal_cues: List[str] 
    assumptions: List[str]
    causal_links: List[str]
    confidence_markers: List[str]
    
    # Metadata
    text_length: int
    sentence_count: int
    component_density: float
    
    # Component scores (0-1)
    condition_score: float
    temporal_score: float
    assumption_score: float
    causal_score: float
    confidence_score: float
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for DataFrame storage."""
        return {
            'conditions_count': len(self.conditions),
            'temporal_cues_count': len(self.temporal_cues),
            'assumptions_count': len(self.assumptions),
            'causal_links_count': len(self.causal_links),
            'confidence_markers_count': len(self.confidence_markers),
            'text_length': self.text_length,
            'sentence_count': self.sentence_count,
            'component_density': self.component_density,
            'condition_score': self.condition_score,
            'temporal_score': self.temporal_score,
            'assumption_score': self.assumption_score,
            'causal_score': self.causal_score,
            'confidence_score': self.confidence_score,
            'conditions_text': '; '.join(self.conditions),
            'temporal_cues_text': '; '.join(self.temporal_cues),
            'assumptions_text': '; '.join(self.assumptions),
            'causal_links_text': '; '.join(self.causal_links),
            'confidence_markers_text': '; '.join(self.confidence_markers)
        }


class RationaleComponentsExtractor:
    """
    Advanced extractor for rationale components in forecasting explanations.
    
    Identifies and analyzes:
    - Conditional statements (if/then, unless, provided that)
    - Temporal cues (dates, time expressions, sequences)
    - Assumptions (believe, assume, expect, likely)
    - Causal links (because, due to, leads to, results in)
    - Confidence markers (certain, probable, might, definitely)
    """
    
    def __init__(self, debug: bool = False):
        """Initialize the extractor with linguistic patterns."""
        self.debug = debug
        self._initialize_patterns()
    
    def _initialize_patterns(self):
        """Initialize regex patterns for component extraction."""
        
        # Conditional patterns
        self.conditional_patterns = [
            r'\bif\s+.*?(?:then|,|\.|$)',
            r'\bunless\s+.*?(?:,|\.|$)',
            r'\bprovided\s+that\s+.*?(?:,|\.|$)',
            r'\bgiven\s+that\s+.*?(?:,|\.|$)',
            r'\bshould\s+.*?(?:then|,|\.|$)',
            r'\bwhen\s+.*?(?:then|,|\.|$)',
            r'\bwhenever\s+.*?(?:,|\.|$)',
            r'\bas\s+long\s+as\s+.*?(?:,|\.|$)',
            r'\bin\s+case\s+.*?(?:,|\.|$)',
            r'\bassuming\s+.*?(?:,|\.|$)'
        ]
        
        # Temporal cue patterns
        self.temporal_patterns = [
            r'\b\d{4}\b',  # Years
            r'\b(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{1,2},?\s+\d{4}\b',
            r'\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\s+\d{1,2},?\s+\d{4}\b',
            r'\bnext\s+(?:year|month|week|decade|quarter)\b',
            r'\blast\s+(?:year|month|week|decade|quarter)\b',
            r'\bwithin\s+(?:the\s+)?(?:next\s+)?\d+\s+(?:years?|months?|weeks?|days?)\b',
            r'\bby\s+(?:the\s+)?(?:end\s+of\s+)?\d{4}\b',
            r'\bby\s+(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{4}\b',
            r'\bin\s+the\s+(?:near|distant|foreseeable)\s+future\b',
            r'\bover\s+the\s+(?:next\s+)?\d+\s+(?:years?|months?)\b',
            r'\beventually\b',
            r'\bsoon\b',
            r'\bshortly\b',
            r'\blong[- ]?term\b',
            r'\bshort[- ]?term\b',
            r'\bmedium[- ]?term\b'
        ]
        
        # Assumption patterns
        self.assumption_patterns = [
            r'\bi\s+(?:believe|think|assume|expect|suspect|presume)\s+.*?(?:,|\.|$)',
            r'\bit\s+(?:seems|appears|looks)\s+(?:like|that)\s+.*?(?:,|\.|$)',
            r'\bpresumably\s+.*?(?:,|\.|$)',
            r'\bmost\s+likely\s+.*?(?:,|\.|$)',
            r'\bprobably\s+.*?(?:,|\.|$)',
            r'\blikely\s+.*?(?:,|\.|$)',
            r'\bi\s+would\s+(?:guess|estimate|expect)\s+.*?(?:,|\.|$)',
            r'\bmy\s+(?:guess|assumption|expectation)\s+is\s+.*?(?:,|\.|$)',
            r'\bit\'s\s+(?:reasonable|safe)\s+to\s+(?:assume|expect)\s+.*?(?:,|\.|$)',
            r'\bone\s+(?:might|could|would)\s+(?:expect|assume)\s+.*?(?:,|\.|$)'
        ]
        
        # Causal link patterns
        self.causal_patterns = [
            r'\bbecause\s+.*?(?:,|\.|$)',
            r'\bdue\s+to\s+.*?(?:,|\.|$)',
            r'\bas\s+a\s+result\s+of\s+.*?(?:,|\.|$)',
            r'\bleads?\s+to\s+.*?(?:,|\.|$)',
            r'\bresults?\s+in\s+.*?(?:,|\.|$)',
            r'\bcauses?\s+.*?(?:,|\.|$)',
            r'\btherefore\s+.*?(?:,|\.|$)',
            r'\bthus\s+.*?(?:,|\.|$)',
            r'\bhence\s+.*?(?:,|\.|$)',
            r'\bconsequently\s+.*?(?:,|\.|$)',
            r'\bthis\s+(?:means|implies|suggests)\s+.*?(?:,|\.|$)',
            r'\bif\s+.*?\s+then\s+.*?(?:,|\.|$)'
        ]
        
        # Confidence marker patterns
        self.confidence_patterns = [
            r'\b(?:definitely|certainly|absolutely|surely|clearly|obviously|undoubtedly)\b',
            r'\b(?:probably|likely|presumably|apparently|seemingly)\b',
            r'\b(?:possibly|perhaps|maybe|might|could|may)\b',
            r'\b(?:unlikely|doubtful|uncertain|unsure)\b',
            r'\bi\s+(?:am\s+)?(?:confident|certain|sure|convinced)\s+that\b',
            r'\bthere\s+is\s+a\s+(?:high|low|good|strong|weak)\s+(?:chance|probability|likelihood)\b',
            r'\bit\s+is\s+(?:very\s+)?(?:likely|unlikely|probable|improbable|certain|uncertain)\b',
            r'\b\d+%\s+(?:chance|probability|confident|certain)\b',
            r'\b(?:high|low|medium)\s+confidence\b',
            r'\bvirtually\s+(?:certain|impossible|guaranteed)\b'
        ]
    
    def extract_components(self, text: str) -> RationaleComponents:
        """
        Extract all rationale components from text.
        
        Args:
            text: Rationale text to analyze
            
        Returns:
            RationaleComponents object with extracted components
        """
        
        if not text or not isinstance(text, str):
            return self._empty_components()
        
        text = text.strip()
        if not text:
            return self._empty_components()
        
        # Extract components
        conditions = self._extract_conditions(text)
        temporal_cues = self._extract_temporal_cues(text)
        assumptions = self._extract_assumptions(text)
        causal_links = self._extract_causal_links(text)
        confidence_markers = self._extract_confidence_markers(text)
        
        # Calculate basic metrics
        text_length = len(text)
        sentence_count = len(re.findall(r'[.!?]+', text))
        sentence_count = max(1, sentence_count)  # Avoid division by zero
        
        # Calculate component density (components per 100 words)
        word_count = len(text.split())
        total_components = (len(conditions) + len(temporal_cues) + len(assumptions) + 
                          len(causal_links) + len(confidence_markers))
        component_density = (total_components / max(1, word_count)) * 100
        
        # Calculate component scores (normalized by text length)
        condition_score = min(1.0, len(conditions) / max(1, sentence_count))
        temporal_score = min(1.0, len(temporal_cues) / max(1, sentence_count))
        assumption_score = min(1.0, len(assumptions) / max(1, sentence_count))
        causal_score = min(1.0, len(causal_links) / max(1, sentence_count))
        confidence_score = min(1.0, len(confidence_markers) / max(1, sentence_count))
        
        return RationaleComponents(
            conditions=conditions,
            temporal_cues=temporal_cues,
            assumptions=assumptions,
            causal_links=causal_links,
            confidence_markers=confidence_markers,
            text_length=text_length,
            sentence_count=sentence_count,
            component_density=component_density,
            condition_score=condition_score,
            temporal_score=temporal_score,
            assumption_score=assumption_score,
            causal_score=causal_score,
            confidence_score=confidence_score
        )
    
    def _extract_conditions(self, text: str) -> List[str]:
        """Extract conditional statements."""
        conditions = []
        text_lower = text.lower()
        
        for pattern in self.conditional_patterns:
            matches = re.finditer(pattern, text_lower, re.IGNORECASE | re.MULTILINE)
            for match in matches:
                condition = match.group().strip()
                if len(condition) > 10:  # Filter out very short matches
                    conditions.append(condition)
        
        return list(set(conditions))  # Remove duplicates
    
    def _extract_temporal_cues(self, text: str) -> List[str]:
        """Extract temporal expressions."""
        temporal_cues = []
        
        for pattern in self.temporal_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE | re.MULTILINE)
            for match in matches:
                cue = match.group().strip()
                temporal_cues.append(cue)
        
        return list(set(temporal_cues))  # Remove duplicates
    
    def _extract_assumptions(self, text: str) -> List[str]:
        """Extract assumption statements."""
        assumptions = []
        text_lower = text.lower()
        
        for pattern in self.assumption_patterns:
            matches = re.finditer(pattern, text_lower, re.IGNORECASE | re.MULTILINE)
            for match in matches:
                assumption = match.group().strip()
                if len(assumption) > 10:  # Filter out very short matches
                    assumptions.append(assumption)
        
        return list(set(assumptions))  # Remove duplicates
    
    def _extract_causal_links(self, text: str) -> List[str]:
        """Extract causal relationship statements."""
        causal_links = []
        text_lower = text.lower()
        
        for pattern in self.causal_patterns:
            matches = re.finditer(pattern, text_lower, re.IGNORECASE | re.MULTILINE)
            for match in matches:
                link = match.group().strip()
                if len(link) > 10:  # Filter out very short matches
                    causal_links.append(link)
        
        return list(set(causal_links))  # Remove duplicates
    
    def _extract_confidence_markers(self, text: str) -> List[str]:
        """Extract confidence markers."""
        confidence_markers = []
        
        for pattern in self.confidence_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE | re.MULTILINE)
            for match in matches:
                marker = match.group().strip()
                confidence_markers.append(marker)
        
        return list(set(confidence_markers))  # Remove duplicates
    
    def _empty_components(self) -> RationaleComponents:
        """Return empty components for invalid input."""
        return RationaleComponents(
            conditions=[],
            temporal_cues=[],
            assumptions=[],
            causal_links=[],
            confidence_markers=[],
            text_length=0,
            sentence_count=0,
            component_density=0.0,
            condition_score=0.0,
            temporal_score=0.0,
            assumption_score=0.0,
            causal_score=0.0,
            confidence_score=0.0
        )
    
    def process_dataset(self, df: pd.DataFrame, 
                       rationale_column: str = 'rationale') -> pd.DataFrame:
        """
        Process entire dataset to extract rationale components.
        
        Args:
            df: DataFrame with rationale data
            rationale_column: Name of column containing rationale text
            
        Returns:
            DataFrame with extracted component features
        """
        
        if rationale_column not in df.columns:
            raise ValueError(f"Column '{rationale_column}' not found in DataFrame")
        
        results = []
        
        print(f"Processing {len(df)} rationales for component extraction...")
        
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
            
            # Extract components
            components = self.extract_components(rationale_text)
            
            # Create result record
            result = row.to_dict()
            result.update(components.to_dict())
            result['rationale_processed'] = rationale_text
            
            results.append(result)
        
        result_df = pd.DataFrame(results)
        print(f"Component extraction completed for {len(result_df)} rationales")
        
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


def analyze_component_patterns(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Analyze patterns in extracted rationale components.
    
    Args:
        df: DataFrame with extracted components
        
    Returns:
        Dictionary with pattern analysis results
    """
    
    analysis = {
        'overall_stats': {},
        'component_correlations': {},
        'distribution_stats': {}
    }
    
    # Overall statistics
    component_cols = [
        'conditions_count', 'temporal_cues_count', 'assumptions_count',
        'causal_links_count', 'confidence_markers_count'
    ]
    
    score_cols = [
        'condition_score', 'temporal_score', 'assumption_score',
        'causal_score', 'confidence_score'
    ]
    
    for col in component_cols:
        if col in df.columns:
            analysis['overall_stats'][col] = {
                'mean': df[col].mean(),
                'median': df[col].median(),
                'std': df[col].std(),
                'min': df[col].min(),
                'max': df[col].max(),
                'zero_count': (df[col] == 0).sum(),
                'zero_percentage': (df[col] == 0).mean() * 100
            }
    
    # Component correlations
    if all(col in df.columns for col in score_cols):
        corr_matrix = df[score_cols].corr()
        analysis['component_correlations'] = corr_matrix.to_dict()
    
    # Distribution analysis
    for col in component_cols:
        if col in df.columns:
            value_counts = df[col].value_counts().head(10)
            analysis['distribution_stats'][col] = value_counts.to_dict()
    
    return analysis


def main():
    """Main function for testing component extraction."""
    
    # Test with sample rationales
    sample_rationales = [
        "If the current economic trends continue, then I expect the market to grow by 15% next year. This is because consumer confidence is high and unemployment is decreasing.",
        
        "I believe there's a 70% chance that the new policy will be implemented by December 2024. However, this assumes that the political climate remains stable.",
        
        "Given that climate change is accelerating, it's very likely that we'll see more extreme weather events in the next decade. This could lead to significant economic disruption.",
        
        "Unless there's a major technological breakthrough, the timeline seems unrealistic. I'm not very confident about this prediction."
    ]
    
    extractor = RationaleComponentsExtractor(debug=True)
    
    print("🔬 Testing Rationale Component Extraction")
    print("=" * 50)
    
    for i, rationale in enumerate(sample_rationales, 1):
        print(f"\nRationale {i}:")
        print(f"Text: {rationale}")
        print("-" * 30)
        
        components = extractor.extract_components(rationale)
        
        print(f"Conditions: {components.conditions}")
        print(f"Temporal cues: {components.temporal_cues}")
        print(f"Assumptions: {components.assumptions}")
        print(f"Causal links: {components.causal_links}")
        print(f"Confidence markers: {components.confidence_markers}")
        print(f"Component density: {components.component_density:.2f}")
    
    print("\n✅ Component extraction test completed!")


if __name__ == "__main__":
    main()
