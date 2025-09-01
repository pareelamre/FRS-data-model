"""
Advanced Dataset Filters and Format Alignment

Implements specific filtering logic for forecasting datasets:
- Drop outdated/resolved events
- Mark forecast horizon calculations
- Detect conditionals, confidence markers, temporal expressions
- Advanced linguistic feature extraction

Author: Research Analysis Script
Date: September 2025
"""

import os
import json
import pandas as pd
import numpy as np
import re
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional, Any, Union
import warnings
from pathlib import Path
import logging
from collections import Counter

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AdvancedDatasetFilters:
    """Advanced filtering and feature extraction for forecasting datasets."""
    
    def __init__(self, cutoff_date: Optional[str] = None):
        """
        Initialize filters with cutoff date.
        
        Args:
            cutoff_date: String date in 'YYYY-MM-DD' format or None for current date
        """
        if cutoff_date:
            self.cutoff_date = pd.to_datetime(cutoff_date)
        else:
            self.cutoff_date = pd.Timestamp.now()
        
        # Enhanced linguistic patterns
        self.conditional_patterns = {
            'basic_conditionals': [
                r'\bif\s+\w+', r'\bunless\s+\w+', r'\bprovided\s+that\b',
                r'\bassuming\s+\w+', r'\bcontingent\s+on\b', r'\bdepending\s+on\b',
                r'\bin\s+case\s+\w+', r'\bshould\s+\w+\s+occur\b', r'\bwere\s+\w+\s+to\b'
            ],
            'complex_conditionals': [
                r'\bif\s+and\s+only\s+if\b', r'\biff\b', r'\bgiven\s+that\b',
                r'\bunder\s+the\s+condition\b', r'\bprovided\s+\w+\s+happens\b',
                r'\bin\s+the\s+event\s+that\b', r'\bwhereas\s+if\b'
            ],
            'probability_conditionals': [
                r'\blikely\s+if\b', r'\bunlikely\s+unless\b', r'\bprobable\s+given\b',
                r'\bimprobable\s+without\b', r'\bchances\s+are.*if\b'
            ]
        }
        
        self.confidence_patterns = {
            'high_confidence': [
                r'\bcertainly\b', r'\bdefinitely\b', r'\bsurely\b', r'\bclearly\b',
                r'\bobviously\b', r'\bundoubtedly\b', r'\bwithout\s+doubt\b',
                r'\bguaranteed\b', r'\binevitably\b', r'\bwill\s+definitely\b'
            ],
            'medium_confidence': [
                r'\blikely\b', r'\bprobably\b', r'\bexpected\b', r'\banticipated\b',
                r'\bmost\s+likely\b', r'\bvery\s+likely\b', r'\blikely\s+to\b',
                r'\bshould\s+\w+', r'\bwould\s+probably\b'
            ],
            'low_confidence': [
                r'\bpossibly\b', r'\bmaybe\b', r'\bperhaps\b', r'\bpotentially\b',
                r'\bmight\b', r'\bcould\b', r'\bmay\b', r'\bunlikely\b',
                r'\bdoubtful\b', r'\buncertain\b', r'\bquestionable\b'
            ],
            'epistemic_markers': [
                r'\bappears\s+to\b', r'\bseems\s+to\b', r'\bsuggests\s+that\b',
                r'\bindicates\s+that\b', r'\breportedly\b', r'\ballegedly\b',
                r'\bpresumably\b', r'\bostensibly\b'
            ]
        }
        
        self.temporal_patterns = {
            'absolute_dates': [
                r'\b\d{1,2}[/-]\d{1,2}[/-]\d{4}\b',  # MM/DD/YYYY or MM-DD-YYYY
                r'\b\d{4}[/-]\d{1,2}[/-]\d{1,2}\b',  # YYYY/MM/DD or YYYY-MM-DD
                r'\b\d{1,2}\s+(january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{4}\b',
                r'\b(january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{1,2},?\s+\d{4}\b'
            ],
            'relative_dates': [
                r'\b(next|this|last)\s+(year|month|week|quarter|decade)\b',
                r'\bin\s+\d+\s+(days?|weeks?|months?|years?)\b',
                r'\bwithin\s+\d+\s+(days?|weeks?|months?|years?)\b',
                r'\bafter\s+\d+\s+(days?|weeks?|months?|years?)\b',
                r'\bbefore\s+\d+\s+(days?|weeks?|months?|years?)\b'
            ],
            'fuzzy_temporal': [
                r'\b(early|mid|late)\s+\d{4}\b',
                r'\bQ[1-4]\s+\d{4}\b',  # Quarters
                r'\b(spring|summer|fall|autumn|winter)\s+\d{4}\b',
                r'\b(soon|shortly|eventually|ultimately)\b',
                r'\b(by\s+the\s+end\s+of)\s+\d{4}\b'
            ]
        }
        
        self.numerical_probability_patterns = [
            r'(\d{1,3})(?:\.\d+)?\s*%',  # 45%, 23.5%
            r'(\d{1,3})(?:\.\d+)?\s*percent',  # 45 percent
            r'(\d\.\d+)\s*(?:probability|chance)',  # 0.75 probability
            r'(\d+)\s*(?:in|\s*/\s*)\s*(\d+)(?:\s*chance)?',  # 3 in 5 chance
            r'(\d+:\d+)\s*(?:odds|ratio)',  # 3:1 odds
        ]
    
    def apply_all_filters(self, df: pd.DataFrame, 
                         drop_outdated: bool = True,
                         mark_horizons: bool = True,
                         extract_features: bool = True) -> pd.DataFrame:
        """Apply all filtering and feature extraction steps."""
        
        logger.info(f"Starting with {len(df)} records")
        
        # 1. Drop outdated/resolved events
        if drop_outdated:
            df = self.filter_outdated_events(df)
        
        # 2. Mark forecast horizons
        if mark_horizons:
            df = self.calculate_forecast_horizons(df)
        
        # 3. Extract linguistic features
        if extract_features:
            df = self.extract_linguistic_features(df)
        
        logger.info(f"Final dataset: {len(df)} records")
        return df
    
    def filter_outdated_events(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Drop outdated/resolved events based on multiple criteria.
        
        Filters out:
        - Events with resolution dates before cutoff
        - Events explicitly marked as resolved
        - Events with ground truth values (if not for training)
        """
        initial_count = len(df)
        
        # Filter by resolution date
        if 'resolution_date' in df.columns:
            df['resolution_date'] = pd.to_datetime(df['resolution_date'], errors='coerce')
            df = df[
                (df['resolution_date'].isna()) | 
                (df['resolution_date'] >= self.cutoff_date)
            ]
        
        # Filter by explicit resolution status
        resolution_columns = ['resolution', 'resolved', 'status', 'outcome']
        for col in resolution_columns:
            if col in df.columns:
                resolved_values = ['resolved', 'closed', 'finished', 'completed', 'true', 'yes', '1']
                mask = df[col].astype(str).str.lower().isin(resolved_values)
                df = df[~mask]
        
        # Filter events that are clearly in the past
        text_columns = ['question', 'background', 'rationale_text']
        past_indicators = [
            r'\bhas\s+happened\b', r'\bhas\s+occurred\b', r'\balready\s+took\s+place\b',
            r'\bwas\s+completed\b', r'\bhas\s+been\s+resolved\b', r'\bfinished\s+in\b'
        ]
        
        for col in text_columns:
            if col in df.columns:
                for pattern in past_indicators:
                    mask = df[col].astype(str).str.contains(pattern, case=False, na=False)
                    df = df[~mask]
        
        filtered_count = initial_count - len(df)
        logger.info(f"Filtered out {filtered_count} outdated/resolved events")
        
        return df.reset_index(drop=True)
    
    def calculate_forecast_horizons(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate and categorize forecast horizons.
        
        Adds columns:
        - forecast_horizon_days: Days from creation to resolution
        - horizon_category: Short/Medium/Long/Very Long term
        - time_to_resolution: Human readable time difference
        """
        
        # Extract dates from various columns
        date_columns = ['created_date', 'forecast_date', 'start_date', 'published_date']
        resolution_columns = ['resolution_date', 'end_date', 'target_date', 'deadline']
        
        # Try to find creation date
        df['creation_date_parsed'] = None
        for col in date_columns:
            if col in df.columns:
                parsed_dates = pd.to_datetime(df[col], errors='coerce')
                df['creation_date_parsed'] = df['creation_date_parsed'].fillna(parsed_dates)
        
        # Try to find resolution/target date
        df['resolution_date_parsed'] = None
        for col in resolution_columns:
            if col in df.columns:
                parsed_dates = pd.to_datetime(df[col], errors='coerce')
                df['resolution_date_parsed'] = df['resolution_date_parsed'].fillna(parsed_dates)
        
        # Extract dates from text if not available in structured fields
        if df['resolution_date_parsed'].isna().all():
            df['resolution_date_parsed'] = self._extract_dates_from_text(df)
        
        # Calculate forecast horizon
        df['forecast_horizon_days'] = pd.Series(dtype='float64')
        
        # For records with both dates
        mask_both_valid = (
            df['creation_date_parsed'].notna() & 
            df['resolution_date_parsed'].notna()
        )
        
        if mask_both_valid.any():
            horizon_values = (
                df.loc[mask_both_valid, 'resolution_date_parsed'] - 
                df.loc[mask_both_valid, 'creation_date_parsed']
            ).dt.days
            df.loc[mask_both_valid, 'forecast_horizon_days'] = horizon_values
        
        # If no creation date, use cutoff date as reference
        mask_resolution_only = (
            df['creation_date_parsed'].isna() & 
            df['resolution_date_parsed'].notna()
        )
        
        if mask_resolution_only.any():
            horizon_values = (
                df.loc[mask_resolution_only, 'resolution_date_parsed'] - self.cutoff_date
            ).dt.days
            df.loc[mask_resolution_only, 'forecast_horizon_days'] = horizon_values
        
        # Categorize forecast horizons
        df['horizon_category'] = pd.cut(
            df['forecast_horizon_days'], 
            bins=[-float('inf'), 30, 90, 365, 1825, float('inf')], 
            labels=['immediate', 'short_term', 'medium_term', 'long_term', 'very_long_term']
        )
        
        # Create human-readable time difference
        df['time_to_resolution'] = df['forecast_horizon_days'].apply(self._format_time_diff)
        
        logger.info("Calculated forecast horizons")
        return df
    
    def extract_linguistic_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract comprehensive linguistic features."""
        
        # Combine relevant text columns (check which ones exist)
        text_columns = ['question', 'background', 'rationale', 'news']
        available_columns = [col for col in text_columns if col in df.columns]
        
        # Create or update combined_text column
        if 'combined_text' not in df.columns:
            if available_columns:
                df['combined_text'] = df[available_columns].fillna('').agg(' '.join, axis=1)
            else:
                df['combined_text'] = ''
        
        # Extract conditional patterns
        df = self._extract_conditionals(df)
        
        # Extract confidence markers
        df = self._extract_confidence_markers(df)
        
        # Extract temporal expressions
        df = self._extract_temporal_expressions(df)
        
        # Extract numerical probabilities
        df = self._extract_numerical_probabilities(df)
        
        # Calculate feature densities
        df = self._calculate_feature_densities(df)
        
        # Extract advanced linguistic features
        df = self._extract_advanced_features(df)
        
        logger.info("Extracted linguistic features")
        return df
    
    def _extract_conditionals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract conditional expressions and categorize them."""
        
        for category, patterns in self.conditional_patterns.items():
            df[f'has_{category}'] = False
            df[f'count_{category}'] = 0
            df[f'{category}_matches'] = ''
            
            for pattern in patterns:
                matches = df['combined_text'].str.findall(pattern, flags=re.IGNORECASE)
                
                # Update boolean flags
                has_matches = matches.apply(len) > 0
                df[f'has_{category}'] |= has_matches
                
                # Update counts
                df[f'count_{category}'] += matches.apply(len)
                
                # Store actual matches
                match_strings = matches.apply(lambda x: ','.join(x) if x else '')
                df[f'{category}_matches'] = df[f'{category}_matches'] + ',' + match_strings
        
        # Clean up match strings
        for category in self.conditional_patterns.keys():
            df[f'{category}_matches'] = df[f'{category}_matches'].str.strip(',')
        
        # Overall conditional flag
        conditional_cols = [f'has_{cat}' for cat in self.conditional_patterns.keys()]
        df['has_conditionals'] = df[conditional_cols].any(axis=1)
        df['total_conditionals'] = df[[f'count_{cat}' for cat in self.conditional_patterns.keys()]].sum(axis=1)
        
        return df
    
    def _extract_confidence_markers(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract confidence markers and categorize by certainty level."""
        
        for category, patterns in self.confidence_patterns.items():
            df[f'has_{category}'] = False
            df[f'count_{category}'] = 0
            df[f'{category}_matches'] = ''
            
            for pattern in patterns:
                matches = df['combined_text'].str.findall(pattern, flags=re.IGNORECASE)
                
                has_matches = matches.apply(len) > 0
                df[f'has_{category}'] |= has_matches
                df[f'count_{category}'] += matches.apply(len)
                
                match_strings = matches.apply(lambda x: ','.join(x) if x else '')
                df[f'{category}_matches'] = df[f'{category}_matches'] + ',' + match_strings
        
        # Clean up match strings
        for category in self.confidence_patterns.keys():
            df[f'{category}_matches'] = df[f'{category}_matches'].str.strip(',')
        
        # Calculate confidence score (-1 to 1, where 1 is high confidence, -1 is low confidence)
        df['confidence_score'] = (
            df['count_high_confidence'] * 1.0 +
            df['count_medium_confidence'] * 0.5 +
            df['count_low_confidence'] * -0.5 +
            df['count_epistemic_markers'] * -0.3
        )
        
        # Overall confidence markers
        confidence_cols = [f'has_{cat}' for cat in self.confidence_patterns.keys()]
        df['has_confidence_markers'] = df[confidence_cols].any(axis=1)
        df['total_confidence_markers'] = df[[f'count_{cat}' for cat in self.confidence_patterns.keys()]].sum(axis=1)
        
        return df
    
    def _extract_temporal_expressions(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract temporal expressions and categorize by specificity."""
        
        for category, patterns in self.temporal_patterns.items():
            df[f'has_{category}'] = False
            df[f'count_{category}'] = 0
            df[f'{category}_matches'] = ''
            
            for pattern in patterns:
                matches = df['combined_text'].str.findall(pattern, flags=re.IGNORECASE)
                
                has_matches = matches.apply(len) > 0
                df[f'has_{category}'] |= has_matches
                df[f'count_{category}'] += matches.apply(len)
                
                match_strings = matches.apply(lambda x: ','.join(x) if x else '')
                df[f'{category}_matches'] = df[f'{category}_matches'] + ',' + match_strings
        
        # Clean up match strings
        for category in self.temporal_patterns.keys():
            df[f'{category}_matches'] = df[f'{category}_matches'].str.strip(',')
        
        # Calculate temporal specificity score (higher = more specific)
        df['temporal_specificity'] = (
            df['count_absolute_dates'] * 1.0 +
            df['count_relative_dates'] * 0.7 +
            df['count_fuzzy_temporal'] * 0.3
        )
        
        # Overall temporal expressions
        temporal_cols = [f'has_{cat}' for cat in self.temporal_patterns.keys()]
        df['has_temporal_expressions'] = df[temporal_cols].any(axis=1)
        df['total_temporal_expressions'] = df[[f'count_{cat}' for cat in self.temporal_patterns.keys()]].sum(axis=1)
        
        return df
    
    def _extract_numerical_probabilities(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract numerical probability expressions."""
        
        df['numerical_probabilities'] = ''
        df['probability_values'] = ''
        df['count_numerical_probabilities'] = 0
        
        all_probabilities = []
        
        for idx, text in df['combined_text'].items():
            probabilities = []
            
            for pattern in self.numerical_probability_patterns:
                matches = re.findall(pattern, text, re.IGNORECASE)
                
                for match in matches:
                    if isinstance(match, tuple):
                        # Handle complex patterns like "3 in 5"
                        if len(match) == 2 and match[1]:  # "X in Y" format
                            try:
                                prob = float(match[0]) / float(match[1])
                                if 0 <= prob <= 1:
                                    probabilities.append(prob)
                            except ValueError:
                                continue
                        else:
                            # Handle percentage patterns
                            try:
                                prob = float(match[0])
                                if prob > 1:  # Assume percentage
                                    prob = prob / 100
                                if 0 <= prob <= 1:
                                    probabilities.append(prob)
                            except ValueError:
                                continue
                    else:
                        # Simple numeric match
                        try:
                            prob = float(match)
                            if prob > 1:  # Assume percentage
                                prob = prob / 100
                            if 0 <= prob <= 1:
                                probabilities.append(prob)
                        except ValueError:
                            continue
            
            if probabilities:
                df.at[idx, 'numerical_probabilities'] = ','.join([str(p) for p in probabilities])
                df.at[idx, 'probability_values'] = probabilities
                df.at[idx, 'count_numerical_probabilities'] = len(probabilities)
            
            all_probabilities.extend(probabilities)
        
        # Calculate probability statistics
        if all_probabilities:
            df['avg_probability'] = df['probability_values'].apply(
                lambda x: np.mean(x) if x else None
            )
            df['max_probability'] = df['probability_values'].apply(
                lambda x: max(x) if x else None
            )
            df['min_probability'] = df['probability_values'].apply(
                lambda x: min(x) if x else None
            )
        
        df['has_numerical_probabilities'] = df['count_numerical_probabilities'] > 0
        
        return df
    
    def _calculate_feature_densities(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate feature densities per 100 words."""
        
        # Estimate word count (rough approximation: 5 characters per word)
        df['estimated_word_count'] = df['combined_text'].str.len() / 5
        df['estimated_word_count'] = df['estimated_word_count'].replace(0, 1)  # Avoid division by zero
        
        # Calculate densities
        feature_columns = [
            'total_conditionals', 'total_confidence_markers', 
            'total_temporal_expressions', 'count_numerical_probabilities'
        ]
        
        for col in feature_columns:
            if col in df.columns:
                density_col = col.replace('total_', '').replace('count_', '') + '_density'
                df[density_col] = (df[col] / df['estimated_word_count']) * 100
        
        return df
    
    def _extract_advanced_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract advanced linguistic features."""
        
        # Question marks and uncertainty indicators
        df['question_marks'] = df['combined_text'].str.count(r'\?')
        df['exclamation_marks'] = df['combined_text'].str.count(r'\!')
        
        # Hedge words
        hedge_words = ['somewhat', 'rather', 'quite', 'fairly', 'pretty', 'relatively', 'moderately']
        df['hedge_count'] = 0
        for word in hedge_words:
            df['hedge_count'] += df['combined_text'].str.count(r'\b' + word + r'\b', case=False)
        
        # Intensifiers
        intensifiers = ['very', 'extremely', 'highly', 'particularly', 'especially', 'remarkably']
        df['intensifier_count'] = 0
        for word in intensifiers:
            df['intensifier_count'] += df['combined_text'].str.count(r'\b' + word + r'\b', case=False)
        
        # Negation patterns
        negation_patterns = [r'\bnot\b', r'\bno\b', r'\bnever\b', r'\bneither\b', r'\bnor\b', r"n't\b"]
        df['negation_count'] = 0
        for pattern in negation_patterns:
            df['negation_count'] += df['combined_text'].str.count(pattern, case=False)
        
        # Comparative language
        comparatives = ['more', 'less', 'better', 'worse', 'higher', 'lower', 'greater', 'smaller']
        df['comparative_count'] = 0
        for word in comparatives:
            df['comparative_count'] += df['combined_text'].str.count(r'\b' + word + r'\b', case=False)
        
        return df
    
    def _extract_dates_from_text(self, df: pd.DataFrame) -> pd.Series:
        """Extract dates from text when not available in structured fields."""
        
        date_series = pd.Series(index=df.index, dtype='datetime64[ns]')
        
        # Check if combined_text exists, if not create it
        if 'combined_text' not in df.columns:
            text_columns = ['question', 'background', 'rationale', 'news']
            available_columns = [col for col in text_columns if col in df.columns]
            if available_columns:
                df['combined_text'] = df[available_columns].fillna('').agg(' '.join, axis=1)
            else:
                return date_series  # Return empty series if no text columns
        
        # Simple date patterns
        date_patterns = [
            r'\b\d{1,2}[/-]\d{1,2}[/-]\d{4}\b',
            r'\b\d{4}[/-]\d{1,2}[/-]\d{1,2}\b',
            r'\b(january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{1,2},?\s+\d{4}\b'
        ]
        
        for idx, text in df['combined_text'].items():
            for pattern in date_patterns:
                matches = re.findall(pattern, str(text), re.IGNORECASE)
                if matches:
                    try:
                        # Try to parse the first match
                        parsed_date = pd.to_datetime(matches[0], errors='coerce')
                        if not pd.isna(parsed_date):
                            date_series.iloc[idx] = parsed_date
                            break
                    except:
                        continue
        
        return date_series
    
    def _format_time_diff(self, days: float) -> str:
        """Format time difference in human-readable format."""
        if pd.isna(days):
            return "Unknown"
        
        days = int(days)
        
        if days < 0:
            return f"{abs(days)} days ago"
        elif days == 0:
            return "Today"
        elif days == 1:
            return "Tomorrow"
        elif days < 7:
            return f"{days} days"
        elif days < 30:
            weeks = days // 7
            return f"{weeks} week{'s' if weeks > 1 else ''}"
        elif days < 365:
            months = days // 30
            return f"{months} month{'s' if months > 1 else ''}"
        else:
            years = days // 365
            return f"{years} year{'s' if years > 1 else ''}"
    
    def generate_filter_report(self, original_df: pd.DataFrame, 
                             filtered_df: pd.DataFrame, 
                             output_path: str = "datasets/filter_report.txt") -> str:
        """Generate comprehensive filtering report."""
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("DATASET FILTERING AND FEATURE EXTRACTION REPORT\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Cutoff Date: {self.cutoff_date.strftime('%Y-%m-%d')}\n\n")
            
            # Filtering statistics
            f.write("FILTERING STATISTICS:\n")
            f.write("-" * 25 + "\n")
            f.write(f"Original records: {len(original_df)}\n")
            f.write(f"Filtered records: {len(filtered_df)}\n")
            f.write(f"Records removed: {len(original_df) - len(filtered_df)}\n")
            f.write(f"Retention rate: {len(filtered_df)/len(original_df)*100:.1f}%\n\n")
            
            # Feature extraction statistics
            f.write("FEATURE EXTRACTION RESULTS:\n")
            f.write("-" * 35 + "\n")
            
            # Conditional features
            if 'has_conditionals' in filtered_df.columns:
                cond_pct = filtered_df['has_conditionals'].mean() * 100
                f.write(f"Records with conditionals: {filtered_df['has_conditionals'].sum()} ({cond_pct:.1f}%)\n")
            
            # Confidence markers
            if 'has_confidence_markers' in filtered_df.columns:
                conf_pct = filtered_df['has_confidence_markers'].mean() * 100
                f.write(f"Records with confidence markers: {filtered_df['has_confidence_markers'].sum()} ({conf_pct:.1f}%)\n")
            
            # Temporal expressions
            if 'has_temporal_expressions' in filtered_df.columns:
                temp_pct = filtered_df['has_temporal_expressions'].mean() * 100
                f.write(f"Records with temporal expressions: {filtered_df['has_temporal_expressions'].sum()} ({temp_pct:.1f}%)\n")
            
            # Numerical probabilities
            if 'has_numerical_probabilities' in filtered_df.columns:
                prob_pct = filtered_df['has_numerical_probabilities'].mean() * 100
                f.write(f"Records with numerical probabilities: {filtered_df['has_numerical_probabilities'].sum()} ({prob_pct:.1f}%)\n")
            
            # Forecast horizons
            if 'forecast_horizon_days' in filtered_df.columns:
                valid_horizons = filtered_df['forecast_horizon_days'].dropna()
                if len(valid_horizons) > 0:
                    f.write(f"\nFORECAST HORIZON STATISTICS:\n")
                    f.write("-" * 30 + "\n")
                    f.write(f"Records with valid horizons: {len(valid_horizons)}\n")
                    f.write(f"Average horizon: {valid_horizons.mean():.1f} days\n")
                    f.write(f"Median horizon: {valid_horizons.median():.1f} days\n")
                    f.write(f"Min horizon: {valid_horizons.min():.1f} days\n")
                    f.write(f"Max horizon: {valid_horizons.max():.1f} days\n")
                    
                    if 'horizon_category' in filtered_df.columns:
                        f.write(f"\nHORIZON CATEGORIES:\n")
                        horizon_counts = filtered_df['horizon_category'].value_counts()
                        for category, count in horizon_counts.items():
                            f.write(f"  {category}: {count}\n")
            
            # Advanced features summary
            advanced_features = ['hedge_count', 'intensifier_count', 'negation_count', 'comparative_count']
            f.write(f"\nADVANCED LINGUISTIC FEATURES:\n")
            f.write("-" * 35 + "\n")
            for feature in advanced_features:
                if feature in filtered_df.columns:
                    avg_val = filtered_df[feature].mean()
                    f.write(f"Average {feature.replace('_', ' ')}: {avg_val:.2f}\n")
        
        logger.info(f"Filter report saved to: {output_path}")
        return output_path

def main():
    """Main execution function for dataset filtering."""
    print("🔍 Advanced Dataset Filtering and Feature Extraction")
    print("=" * 65)
    
    # Check for existing dataset
    if os.path.exists('combined_with_sureness.csv'):
        print("📊 Loading existing dataset: combined_with_sureness.csv")
        df = pd.read_csv('combined_with_sureness.csv')
        print(f"   Loaded {len(df)} records")
        
        # Initialize filters
        filters = AdvancedDatasetFilters(cutoff_date='2024-01-01')  # Example cutoff
        
        # Apply filters and extract features
        print("\n🔄 Applying filters and extracting features...")
        original_df = df.copy()
        filtered_df = filters.apply_all_filters(df)
        
        # Save filtered dataset
        output_dir = "datasets"
        os.makedirs(output_dir, exist_ok=True)
        
        output_path = os.path.join(output_dir, "filtered_dataset_with_features.csv")
        filtered_df.to_csv(output_path, index=False)
        
        # Generate report
        report_path = filters.generate_filter_report(original_df, filtered_df)
        
        print(f"\n✅ Processing complete!")
        print(f"   📁 Filtered dataset: {output_path}")
        print(f"   📋 Filter report: {report_path}")
        print(f"   📊 Records: {len(original_df)} → {len(filtered_df)} (retained {len(filtered_df)/len(original_df)*100:.1f}%)")
        
        # Display sample features
        print(f"\n📈 SAMPLE FEATURE STATISTICS:")
        if 'has_conditionals' in filtered_df.columns:
            print(f"   Conditionals: {filtered_df['has_conditionals'].sum()} records ({filtered_df['has_conditionals'].mean()*100:.1f}%)")
        if 'has_confidence_markers' in filtered_df.columns:
            print(f"   Confidence markers: {filtered_df['has_confidence_markers'].sum()} records")
        if 'has_temporal_expressions' in filtered_df.columns:
            print(f"   Temporal expressions: {filtered_df['has_temporal_expressions'].sum()} records")
        if 'forecast_horizon_days' in filtered_df.columns:
            valid_horizons = filtered_df['forecast_horizon_days'].dropna()
            if len(valid_horizons) > 0:
                print(f"   Average forecast horizon: {valid_horizons.mean():.1f} days")
    
    else:
        print("❌ No dataset found. Please ensure 'combined_with_sureness.csv' exists.")
        print("   This script is designed to work with your existing forecasting dataset.")

if __name__ == "__main__":
    main()
