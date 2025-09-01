"""
Dataset Preparation for Forecasting Analysis

Parses and unifies multiple forecasting datasets (Metaculus, Autocast, ForecastQA, Future Timelines)
into a standardized format with comprehensive filtering and feature extraction.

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
from dataclasses import dataclass
from pathlib import Path
import logging

warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

@dataclass
class ForecastRecord:
    """Standardized forecasting record structure."""
    question: str
    background: str
    news: str
    resolution: Optional[str]
    answer: Optional[Union[str, bool, float]]
    rationale: str
    source_dataset: str
    original_id: Optional[str]
    created_date: Optional[datetime]
    resolution_date: Optional[datetime]
    forecast_horizon_days: Optional[int]
    
    # Extracted features
    has_conditionals: bool = False
    confidence_markers: List[str] = None
    temporal_expressions: List[str] = None
    numerical_probabilities: List[float] = None
    
    def __post_init__(self):
        if self.confidence_markers is None:
            self.confidence_markers = []
        if self.temporal_expressions is None:
            self.temporal_expressions = []
        if self.numerical_probabilities is None:
            self.numerical_probabilities = []

class DatasetParser:
    """Main parser for multiple forecasting datasets."""
    
    def __init__(self, output_dir: str = "datasets"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        # Regex patterns for feature extraction
        self.conditional_patterns = [
            r'\bif\b', r'\bunless\b', r'\bprovided\s+that\b', r'\bassuming\b',
            r'\bcontingent\s+on\b', r'\bdepending\s+on\b', r'\bin\s+case\b',
            r'\bshould\s+\w+\s+occur\b', r'\bwere\s+\w+\s+to\b'
        ]
        
        self.confidence_patterns = [
            r'\b(certainly|definitely|surely|clearly|obviously|undoubtedly)\b',
            r'\b(likely|probably|possibly|maybe|perhaps|potentially)\b',
            r'\b(unlikely|doubtful|uncertain|unclear|questionable)\b',
            r'\b(confident|sure|certain|convinced)\b',
            r'\b(appears|seems|suggests|indicates|reportedly)\b'
        ]
        
        self.temporal_patterns = [
            r'\b\d{4}\b',  # Years
            r'\b(january|february|march|april|may|june|july|august|september|october|november|december)\b',
            r'\b(before|after|by|until|within|during|throughout)\s+\d{4}\b',
            r'\b(next|this|last)\s+(year|month|week|quarter)\b',
            r'\b(early|mid|late)\s+\d{4}\b',
            r'\bQ[1-4]\s+\d{4}\b'  # Quarters
        ]
        
        self.numerical_prob_pattern = r'(\d{1,3})(?:\.\d+)?\s*%'
        
    def extract_features(self, text: str) -> Dict[str, Any]:
        """Extract linguistic and temporal features from text."""
        if not text or pd.isna(text):
            text = ""
        
        text_lower = text.lower()
        
        # Extract conditionals
        has_conditionals = any(re.search(pattern, text_lower) for pattern in self.conditional_patterns)
        
        # Extract confidence markers
        confidence_markers = []
        for pattern in self.confidence_patterns:
            matches = re.findall(pattern, text_lower)
            confidence_markers.extend(matches)
        
        # Extract temporal expressions
        temporal_expressions = []
        for pattern in self.temporal_patterns:
            matches = re.findall(pattern, text_lower)
            temporal_expressions.extend(matches)
        
        # Extract numerical probabilities
        numerical_probabilities = []
        prob_matches = re.findall(self.numerical_prob_pattern, text)
        for match in prob_matches:
            try:
                prob = float(match) / 100.0
                if 0 <= prob <= 1:
                    numerical_probabilities.append(prob)
            except ValueError:
                continue
        
        return {
            'has_conditionals': has_conditionals,
            'confidence_markers': list(set(confidence_markers)),
            'temporal_expressions': list(set(temporal_expressions)),
            'numerical_probabilities': numerical_probabilities
        }
    
    def calculate_forecast_horizon(self, created_date: Optional[datetime], 
                                 resolution_date: Optional[datetime]) -> Optional[int]:
        """Calculate forecast horizon in days."""
        if created_date and resolution_date:
            try:
                delta = resolution_date - created_date
                return max(0, delta.days)
            except:
                return None
        return None
    
    def parse_metaculus(self, file_path: str) -> List[ForecastRecord]:
        """Parse Metaculus dataset."""
        logger.info(f"Parsing Metaculus dataset: {file_path}")
        records = []
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            if isinstance(data, dict):
                data = [data]
            elif not isinstance(data, list):
                logger.warning(f"Unexpected data format in {file_path}")
                return records
            
            for item in data:
                try:
                    # Extract basic fields
                    question = item.get('title', item.get('question', ''))
                    background = item.get('description', item.get('background', ''))
                    resolution = item.get('resolution', item.get('actual_resolution'))
                    
                    # Handle different answer formats
                    answer = None
                    if 'answer' in item:
                        answer = item['answer']
                    elif 'resolution' in item and item['resolution'] is not None:
                        answer = item['resolution']
                    elif 'resolved' in item:
                        answer = item['resolved']
                    
                    # Extract rationale/reasoning
                    rationale = ""
                    for key in ['rationale', 'reasoning', 'explanation', 'comment']:
                        if key in item and item[key]:
                            rationale = str(item[key])
                            break
                    
                    # Parse dates
                    created_date = None
                    resolution_date = None
                    
                    for date_key in ['created_time', 'publish_time', 'created']:
                        if date_key in item and item[date_key]:
                            try:
                                created_date = pd.to_datetime(item[date_key])
                                break
                            except:
                                continue
                    
                    for date_key in ['resolve_time', 'close_time', 'resolution_date']:
                        if date_key in item and item[date_key]:
                            try:
                                resolution_date = pd.to_datetime(item[date_key])
                                break
                            except:
                                continue
                    
                    # Extract features
                    full_text = f"{question} {background} {rationale}"
                    features = self.extract_features(full_text)
                    
                    record = ForecastRecord(
                        question=question,
                        background=background,
                        news="",  # Metaculus typically doesn't have separate news field
                        resolution=str(resolution) if resolution is not None else None,
                        answer=answer,
                        rationale=rationale,
                        source_dataset="Metaculus",
                        original_id=str(item.get('id', item.get('question_id', ''))),
                        created_date=created_date,
                        resolution_date=resolution_date,
                        forecast_horizon_days=self.calculate_forecast_horizon(created_date, resolution_date),
                        **features
                    )
                    
                    records.append(record)
                    
                except Exception as e:
                    logger.warning(f"Error parsing Metaculus record: {e}")
                    continue
        
        except Exception as e:
            logger.error(f"Error reading Metaculus file {file_path}: {e}")
        
        logger.info(f"Parsed {len(records)} Metaculus records")
        return records
    
    def parse_autocast(self, file_path: str) -> List[ForecastRecord]:
        """Parse Autocast dataset."""
        logger.info(f"Parsing Autocast dataset: {file_path}")
        records = []
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            if isinstance(data, dict):
                data = [data]
            
            for item in data:
                try:
                    question = item.get('question', item.get('title', ''))
                    background = item.get('background', item.get('description', ''))
                    news = item.get('news', item.get('articles', ''))
                    
                    # Handle news as list
                    if isinstance(news, list):
                        news = ' '.join([str(article) for article in news if article])
                    
                    resolution = item.get('resolution', item.get('outcome'))
                    answer = item.get('answer', item.get('ground_truth'))
                    rationale = item.get('rationale', item.get('explanation', ''))
                    
                    # Parse dates
                    created_date = None
                    resolution_date = None
                    
                    for date_key in ['created', 'start_date', 'forecast_date']:
                        if date_key in item and item[date_key]:
                            try:
                                created_date = pd.to_datetime(item[date_key])
                                break
                            except:
                                continue
                    
                    for date_key in ['end_date', 'resolution_date', 'close_date']:
                        if date_key in item and item[date_key]:
                            try:
                                resolution_date = pd.to_datetime(item[date_key])
                                break
                            except:
                                continue
                    
                    # Extract features
                    full_text = f"{question} {background} {news} {rationale}"
                    features = self.extract_features(full_text)
                    
                    record = ForecastRecord(
                        question=question,
                        background=background,
                        news=str(news) if news else "",
                        resolution=str(resolution) if resolution is not None else None,
                        answer=answer,
                        rationale=str(rationale),
                        source_dataset="Autocast",
                        original_id=str(item.get('id', item.get('forecast_id', ''))),
                        created_date=created_date,
                        resolution_date=resolution_date,
                        forecast_horizon_days=self.calculate_forecast_horizon(created_date, resolution_date),
                        **features
                    )
                    
                    records.append(record)
                    
                except Exception as e:
                    logger.warning(f"Error parsing Autocast record: {e}")
                    continue
        
        except Exception as e:
            logger.error(f"Error reading Autocast file {file_path}: {e}")
        
        logger.info(f"Parsed {len(records)} Autocast records")
        return records
    
    def parse_forecastqa(self, file_path: str) -> List[ForecastRecord]:
        """Parse ForecastQA dataset."""
        logger.info(f"Parsing ForecastQA dataset: {file_path}")
        records = []
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            if isinstance(data, dict):
                data = [data]
            
            for item in data:
                try:
                    question = item.get('question', '')
                    background = item.get('background', item.get('context', ''))
                    news = item.get('news', item.get('relevant_articles', ''))
                    
                    # Handle different answer formats in ForecastQA
                    answer = item.get('answer')
                    if answer is None:
                        answer = item.get('label')
                    if answer is None:
                        answer = item.get('ground_truth')
                    
                    resolution = item.get('resolution', item.get('outcome'))
                    rationale = item.get('rationale', item.get('reasoning', ''))
                    
                    # ForecastQA often has model predictions
                    if 'prediction' in item:
                        pred = item['prediction']
                        if isinstance(pred, dict):
                            rationale = pred.get('reasoning', pred.get('rationale', rationale))
                            if not answer and 'answer' in pred:
                                answer = pred['answer']
                    
                    # Extract features
                    full_text = f"{question} {background} {news} {rationale}"
                    features = self.extract_features(full_text)
                    
                    record = ForecastRecord(
                        question=question,
                        background=str(background),
                        news=str(news) if news else "",
                        resolution=str(resolution) if resolution is not None else None,
                        answer=answer,
                        rationale=str(rationale),
                        source_dataset="ForecastQA",
                        original_id=str(item.get('id', item.get('qid', ''))),
                        created_date=None,  # ForecastQA might not have explicit dates
                        resolution_date=None,
                        forecast_horizon_days=None,
                        **features
                    )
                    
                    records.append(record)
                    
                except Exception as e:
                    logger.warning(f"Error parsing ForecastQA record: {e}")
                    continue
        
        except Exception as e:
            logger.error(f"Error reading ForecastQA file {file_path}: {e}")
        
        logger.info(f"Parsed {len(records)} ForecastQA records")
        return records
    
    def parse_future_timelines(self, file_path: str) -> List[ForecastRecord]:
        """Parse Future Timelines dataset."""
        logger.info(f"Parsing Future Timelines dataset: {file_path}")
        records = []
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            if isinstance(data, dict):
                data = [data]
            
            for item in data:
                try:
                    question = item.get('event', item.get('question', ''))
                    background = item.get('description', item.get('context', ''))
                    news = item.get('news_articles', item.get('sources', ''))
                    
                    # Handle timeline-specific fields
                    timeline_date = item.get('predicted_date', item.get('timeline_date'))
                    resolution = item.get('actual_date', item.get('resolution'))
                    answer = item.get('occurred', item.get('happened'))
                    
                    rationale = item.get('rationale', item.get('evidence', ''))
                    
                    # Parse timeline dates
                    created_date = None
                    resolution_date = None
                    
                    if 'creation_date' in item:
                        try:
                            created_date = pd.to_datetime(item['creation_date'])
                        except:
                            pass
                    
                    if timeline_date:
                        try:
                            resolution_date = pd.to_datetime(timeline_date)
                        except:
                            pass
                    
                    # Extract features
                    full_text = f"{question} {background} {news} {rationale}"
                    features = self.extract_features(full_text)
                    
                    record = ForecastRecord(
                        question=question,
                        background=str(background),
                        news=str(news) if news else "",
                        resolution=str(resolution) if resolution is not None else None,
                        answer=answer,
                        rationale=str(rationale),
                        source_dataset="Future_Timelines",
                        original_id=str(item.get('id', item.get('event_id', ''))),
                        created_date=created_date,
                        resolution_date=resolution_date,
                        forecast_horizon_days=self.calculate_forecast_horizon(created_date, resolution_date),
                        **features
                    )
                    
                    records.append(record)
                    
                except Exception as e:
                    logger.warning(f"Error parsing Future Timelines record: {e}")
                    continue
        
        except Exception as e:
            logger.error(f"Error reading Future Timelines file {file_path}: {e}")
        
        logger.info(f"Parsed {len(records)} Future Timelines records")
        return records
    
    def parse_custom_format(self, file_path: str) -> List[ForecastRecord]:
        """Parse custom/unknown format with intelligent field detection."""
        logger.info(f"Parsing custom format dataset: {file_path}")
        records = []
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            if isinstance(data, dict):
                data = [data]
            
            for item in data:
                try:
                    # Smart field detection
                    question = ""
                    for q_key in ['question', 'title', 'query', 'forecast_question', 'event']:
                        if q_key in item and item[q_key]:
                            question = str(item[q_key])
                            break
                    
                    background = ""
                    for b_key in ['background', 'description', 'context', 'details']:
                        if b_key in item and item[b_key]:
                            background = str(item[b_key])
                            break
                    
                    news = ""
                    for n_key in ['news', 'articles', 'sources', 'relevant_info']:
                        if n_key in item and item[n_key]:
                            news = str(item[n_key])
                            break
                    
                    resolution = None
                    for r_key in ['resolution', 'outcome', 'result', 'actual']:
                        if r_key in item and item[r_key] is not None:
                            resolution = str(item[r_key])
                            break
                    
                    answer = None
                    for a_key in ['answer', 'ground_truth', 'label', 'prediction']:
                        if a_key in item and item[a_key] is not None:
                            answer = item[a_key]
                            break
                    
                    rationale = ""
                    for rat_key in ['rationale', 'reasoning', 'explanation', 'justification']:
                        if rat_key in item and item[rat_key]:
                            rationale = str(item[rat_key])
                            break
                    
                    # Extract features
                    full_text = f"{question} {background} {news} {rationale}"
                    features = self.extract_features(full_text)
                    
                    record = ForecastRecord(
                        question=question,
                        background=background,
                        news=news,
                        resolution=resolution,
                        answer=answer,
                        rationale=rationale,
                        source_dataset="Custom",
                        original_id=str(item.get('id', '')),
                        created_date=None,
                        resolution_date=None,
                        forecast_horizon_days=None,
                        **features
                    )
                    
                    records.append(record)
                    
                except Exception as e:
                    logger.warning(f"Error parsing custom record: {e}")
                    continue
        
        except Exception as e:
            logger.error(f"Error reading custom file {file_path}: {e}")
        
        logger.info(f"Parsed {len(records)} custom format records")
        return records

class DatasetFilter:
    """Filtering and validation for parsed datasets."""
    
    def __init__(self, cutoff_date: Optional[datetime] = None):
        self.cutoff_date = cutoff_date or datetime.now()
        
    def filter_outdated_events(self, records: List[ForecastRecord]) -> List[ForecastRecord]:
        """Remove events that have already been resolved before cutoff date."""
        filtered = []
        outdated_count = 0
        
        for record in records:
            is_outdated = False
            
            # Check if resolution date is before cutoff
            if record.resolution_date and record.resolution_date < self.cutoff_date:
                is_outdated = True
                outdated_count += 1
            
            # Check if event is explicitly resolved
            elif record.resolution and record.resolution.lower() not in ['none', 'null', '', 'pending']:
                is_outdated = True
                outdated_count += 1
            
            if not is_outdated:
                filtered.append(record)
        
        logger.info(f"Filtered out {outdated_count} outdated/resolved events")
        return filtered
    
    def validate_records(self, records: List[ForecastRecord]) -> List[ForecastRecord]:
        """Validate and clean records."""
        valid_records = []
        
        for record in records:
            # Skip records with empty questions
            if not record.question or record.question.strip() == "":
                continue
            
            # Clean text fields
            record.question = self._clean_text(record.question)
            record.background = self._clean_text(record.background)
            record.news = self._clean_text(record.news)
            record.rationale = self._clean_text(record.rationale)
            
            valid_records.append(record)
        
        logger.info(f"Validated {len(valid_records)} records")
        return valid_records
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize text."""
        if not text or pd.isna(text):
            return ""
        
        text = str(text)
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        # Remove special characters that might cause issues
        text = re.sub(r'[^\w\s\.\,\!\?\;\:\-\(\)\[\]\"\'%]', '', text)
        
        return text

class DatasetUnifier:
    """Unify multiple datasets into standardized format."""
    
    def __init__(self, output_dir: str = "datasets"):
        self.output_dir = output_dir
        self.parser = DatasetParser(output_dir)
        self.filter = DatasetFilter()
        
    def process_datasets(self, dataset_paths: Dict[str, str], 
                        apply_filters: bool = True) -> pd.DataFrame:
        """Process multiple datasets and return unified DataFrame."""
        all_records = []
        
        for dataset_name, file_path in dataset_paths.items():
            if not os.path.exists(file_path):
                logger.warning(f"File not found: {file_path}")
                continue
            
            # Parse based on dataset type
            if 'metaculus' in dataset_name.lower():
                records = self.parser.parse_metaculus(file_path)
            elif 'autocast' in dataset_name.lower():
                records = self.parser.parse_autocast(file_path)
            elif 'forecastqa' in dataset_name.lower():
                records = self.parser.parse_forecastqa(file_path)
            elif 'future_timelines' in dataset_name.lower() or 'timeline' in dataset_name.lower():
                records = self.parser.parse_future_timelines(file_path)
            else:
                # Try custom format parser
                records = self.parser.parse_custom_format(file_path)
            
            all_records.extend(records)
        
        logger.info(f"Total parsed records: {len(all_records)}")
        
        # Apply filters
        if apply_filters:
            all_records = self.filter.filter_outdated_events(all_records)
            all_records = self.filter.validate_records(all_records)
        
        # Convert to DataFrame
        df = self._records_to_dataframe(all_records)
        
        # Add computed features
        df = self._add_computed_features(df)
        
        logger.info(f"Final unified dataset: {len(df)} records")
        return df
    
    def _records_to_dataframe(self, records: List[ForecastRecord]) -> pd.DataFrame:
        """Convert records to pandas DataFrame."""
        data = []
        
        for record in records:
            data.append({
                'question': record.question,
                'background': record.background,
                'news': record.news,
                'resolution': record.resolution,
                'answer': record.answer,
                'rationale': record.rationale,
                'source_dataset': record.source_dataset,
                'original_id': record.original_id,
                'created_date': record.created_date,
                'resolution_date': record.resolution_date,
                'forecast_horizon_days': record.forecast_horizon_days,
                'has_conditionals': record.has_conditionals,
                'confidence_markers': ','.join(record.confidence_markers) if record.confidence_markers else '',
                'temporal_expressions': ','.join(record.temporal_expressions) if record.temporal_expressions else '',
                'numerical_probabilities': ','.join([str(p) for p in record.numerical_probabilities]) if record.numerical_probabilities else '',
                'num_confidence_markers': len(record.confidence_markers),
                'num_temporal_expressions': len(record.temporal_expressions),
                'num_numerical_probabilities': len(record.numerical_probabilities)
            })
        
        return pd.DataFrame(data)
    
    def _add_computed_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add computed features to the dataset."""
        
        # Text length features
        df['question_length'] = df['question'].str.len()
        df['background_length'] = df['background'].str.len()
        df['news_length'] = df['news'].str.len()
        df['rationale_length'] = df['rationale'].str.len()
        df['total_text_length'] = df['question_length'] + df['background_length'] + df['news_length'] + df['rationale_length']
        
        # Forecast horizon categories (only if column exists)
        if 'forecast_horizon_days' in df.columns:
            df['horizon_category'] = pd.cut(
                df['forecast_horizon_days'], 
                bins=[-1, 30, 90, 365, float('inf')], 
                labels=['short_term', 'medium_term', 'long_term', 'very_long_term']
            )
        
        # Time features (only if date columns exist)
        if 'created_date' in df.columns:
            df['created_year'] = pd.to_datetime(df['created_date'], errors='coerce').dt.year
            df['created_month'] = pd.to_datetime(df['created_date'], errors='coerce').dt.month
        if 'resolution_date' in df.columns:
            df['resolution_year'] = pd.to_datetime(df['resolution_date'], errors='coerce').dt.year
        
        # Feature density (only if feature columns exist)
        total_words = (df['total_text_length'] / 5).replace(0, 1)  # Approx 5 chars per word
        
        if 'has_conditionals' in df.columns:
            df['conditional_density'] = df['has_conditionals'].astype(int) / total_words * 100
        if 'num_confidence_markers' in df.columns:
            df['confidence_density'] = df['num_confidence_markers'] / total_words * 100
        if 'num_temporal_expressions' in df.columns:
            df['temporal_density'] = df['num_temporal_expressions'] / total_words * 100
        
        return df
    
    def save_unified_dataset(self, df: pd.DataFrame, filename: str = "unified_forecasting_dataset.csv"):
        """Save the unified dataset."""
        output_path = os.path.join(self.output_dir, filename)
        df.to_csv(output_path, index=False)
        
        # Save summary statistics
        summary_path = os.path.join(self.output_dir, "dataset_summary.txt")
        with open(summary_path, 'w', encoding='utf-8') as f:
            f.write("UNIFIED FORECASTING DATASET SUMMARY\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Total records: {len(df)}\n\n")
            
            f.write("DATASET SOURCES:\n")
            f.write("-" * 20 + "\n")
            source_counts = df['source_dataset'].value_counts()
            for source, count in source_counts.items():
                f.write(f"{source}: {count} records\n")
            f.write("\n")
            
            f.write("FEATURE STATISTICS:\n")
            f.write("-" * 20 + "\n")
            f.write(f"Records with conditionals: {df['has_conditionals'].sum()} ({df['has_conditionals'].mean()*100:.1f}%)\n")
            f.write(f"Average confidence markers per record: {df['num_confidence_markers'].mean():.2f}\n")
            f.write(f"Average temporal expressions per record: {df['num_temporal_expressions'].mean():.2f}\n")
            f.write(f"Records with numerical probabilities: {(df['num_numerical_probabilities'] > 0).sum()}\n")
            f.write(f"Average forecast horizon: {df['forecast_horizon_days'].mean():.1f} days\n\n")
            
            f.write("TEXT LENGTH STATISTICS:\n")
            f.write("-" * 25 + "\n")
            f.write(f"Average question length: {df['question_length'].mean():.1f} characters\n")
            f.write(f"Average background length: {df['background_length'].mean():.1f} characters\n")
            f.write(f"Average rationale length: {df['rationale_length'].mean():.1f} characters\n")
            f.write(f"Average total text length: {df['total_text_length'].mean():.1f} characters\n")
        
        logger.info(f"Unified dataset saved to: {output_path}")
        logger.info(f"Summary saved to: {summary_path}")
        
        return output_path

def main():
    """Main execution function for dataset preparation."""
    print("🔄 Dataset Preparation for Forecasting Analysis")
    print("=" * 60)
    
    # Initialize unifier
    unifier = DatasetUnifier()
    
    # Example dataset paths - update these to point to your actual files
    dataset_paths = {
        'metaculus': 'data/metaculus_questions.json',
        'autocast': 'data/autocast_forecasts.json',
        'forecastqa': 'data/forecastqa_dataset.json',
        'future_timelines': 'data/future_timelines.json',
        # Add your actual file paths here
    }
    
    # Check for existing datasets in current directory
    current_dir_files = {
        'current_dataset': 'combined_with_sureness.csv'  # Use existing data as example
    }
    
    # If CSV file exists, try to process it
    if os.path.exists('combined_with_sureness.csv'):
        print("📊 Found existing dataset: combined_with_sureness.csv")
        print("Converting to standardized format...")
        
        # Load existing CSV and convert to standard format
        existing_df = pd.read_csv('combined_with_sureness.csv')
        
        # Map existing columns to standard format
        standard_df = pd.DataFrame()
        standard_df['question'] = existing_df.get('question', '')
        standard_df['background'] = existing_df.get('background', existing_df.get('rationale_text', ''))
        standard_df['news'] = existing_df.get('news', '')
        standard_df['resolution'] = existing_df.get('ground_truth', existing_df.get('resolution', ''))
        standard_df['answer'] = existing_df.get('prediction', existing_df.get('answer', ''))
        standard_df['rationale'] = existing_df.get('rationale_text', existing_df.get('rationale', ''))
        standard_df['source_dataset'] = existing_df.get('model', 'Unknown')
        standard_df['original_id'] = existing_df.index.astype(str)
        
        # Add feature extraction
        parser = DatasetParser()
        for idx, row in standard_df.iterrows():
            full_text = f"{row['question']} {row['background']} {row['rationale']}"
            features = parser.extract_features(full_text)
            
            for key, value in features.items():
                if key not in standard_df.columns:
                    standard_df[key] = None
                standard_df.at[idx, key] = value
        
        # Add computed features
        standard_df = unifier._add_computed_features(standard_df)
        
        # Save processed dataset
        output_path = unifier.save_unified_dataset(standard_df, "processed_existing_dataset.csv")
        
        print(f"✅ Processed {len(standard_df)} records from existing dataset")
        print(f"💾 Saved to: {output_path}")
        
        # Print quick statistics
        print(f"\n📈 QUICK STATISTICS:")
        print(f"   Total records: {len(standard_df)}")
        print(f"   Unique sources: {standard_df['source_dataset'].nunique()}")
        print(f"   Records with conditionals: {standard_df['has_conditionals'].sum()}")
        print(f"   Average confidence markers: {standard_df['num_confidence_markers'].mean():.2f}")
        print(f"   Records with numerical probabilities: {(standard_df['num_numerical_probabilities'] > 0).sum()}")
        
    else:
        print("📁 No existing datasets found in current directory")
        print("To use this script with your datasets:")
        print("1. Update the 'dataset_paths' dictionary with your file paths")
        print("2. Ensure your JSON files follow one of the supported formats:")
        print("   - Metaculus: {title, description, resolution, ...}")
        print("   - Autocast: {question, background, news, answer, ...}")
        print("   - ForecastQA: {question, context, answer, rationale, ...}")
        print("   - Future Timelines: {event, description, predicted_date, ...}")
        print("3. Run the script again")
    
    print(f"\n✅ Dataset preparation complete!")

if __name__ == "__main__":
    main()
