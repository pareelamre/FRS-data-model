"""
Future Forecast Summaries

Task 6.2: Extend to "Future Forecast Summaries":
- Cluster rationales into timeline events
- Generate structured summaries with conditions/confidence

This module extends the Future Timeline extraction for forecasting analysis.
"""

import os
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any, Union, Set
from collections import defaultdict, Counter
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import json
import re

# Core analysis imports
from .future_timeline_extractor import (
    FutureTimelineExtractor, 
    TimelineEvent, 
    FutureSentence, 
    TemporalExpression
)

@dataclass
class ForecastCondition:
    """Represents a condition in a forecast."""
    condition_text: str
    condition_type: str  # "if", "unless", "when", "provided", etc.
    confidence_impact: float = 0.0  # How condition affects confidence
    probability: float = 0.0  # Probability of condition being met

@dataclass
class ForecastEvent:
    """Represents a forecast event with conditions and confidence."""
    prediction_text: str
    timestamp: Optional[datetime] = None
    base_confidence: float = 0.0
    conditions: List[ForecastCondition] = field(default_factory=list)
    conditional_confidence: float = 0.0  # Confidence considering conditions
    rationale_cluster_id: Optional[int] = None
    supporting_rationales: List[str] = field(default_factory=list)
    forecast_type: str = "prediction"  # prediction, trend, event, etc.
    source_model: str = ""
    question_id: str = ""

@dataclass
class ForecastSummary:
    """Structured summary of forecast events."""
    question_id: str
    main_prediction: str
    confidence_level: str  # "high", "medium", "low"
    timeline_events: List[ForecastEvent] = field(default_factory=list)
    key_conditions: List[ForecastCondition] = field(default_factory=list)
    uncertainty_factors: List[str] = field(default_factory=list)
    rationale_clusters: Dict[int, List[str]] = field(default_factory=dict)
    summary_text: str = ""
    generated_timestamp: datetime = field(default_factory=datetime.now)

class ForecastSummarizer:
    """
    Extends Future Timeline extraction for forecast summarization.
    
    Task 6.2: Cluster rationales into timeline events and generate structured summaries.
    """
    
    def __init__(self, timeline_extractor: Optional[FutureTimelineExtractor] = None):
        """
        Initialize the Forecast Summarizer.
        
        Args:
            timeline_extractor: Optional pre-initialized timeline extractor
        """
        
        self.timeline_extractor = timeline_extractor or FutureTimelineExtractor(use_bertopic=False)
        
        # Setup condition patterns
        self._setup_condition_patterns()
        
        # Setup confidence patterns  
        self._setup_confidence_patterns()
        
    def _setup_condition_patterns(self):
        """Setup patterns for detecting forecast conditions."""
        
        self.condition_patterns = {
            'if': [
                r'\bif\s+.*?(?=,|\.|;|$)',
                r'\bprovided\s+that\s+.*?(?=,|\.|;|$)',
                r'\bassuming\s+.*?(?=,|\.|;|$)',
                r'\bgiven\s+that\s+.*?(?=,|\.|;|$)'
            ],
            'unless': [
                r'\bunless\s+.*?(?=,|\.|;|$)',
                r'\bexcept\s+if\s+.*?(?=,|\.|;|$)',
                r'\bbarring\s+.*?(?=,|\.|;|$)'
            ],
            'when': [
                r'\bwhen\s+.*?(?=,|\.|;|$)',
                r'\bonce\s+.*?(?=,|\.|;|$)',
                r'\bas\s+soon\s+as\s+.*?(?=,|\.|;|$)'
            ],
            'depends': [
                r'\bdepends\s+on\s+.*?(?=,|\.|;|$)',
                r'\bcontingent\s+on\s+.*?(?=,|\.|;|$)',
                r'\bsubject\s+to\s+.*?(?=,|\.|;|$)'
            ]
        }
        
        # Compile patterns
        self.compiled_condition_patterns = {}
        for condition_type, patterns in self.condition_patterns.items():
            self.compiled_condition_patterns[condition_type] = [
                re.compile(pattern, re.IGNORECASE) for pattern in patterns
            ]
    
    def _setup_confidence_patterns(self):
        """Setup patterns for detecting confidence indicators."""
        
        self.confidence_indicators = {
            'high': {
                'keywords': ['certain', 'definitely', 'surely', 'undoubtedly', 'clearly', 'obviously', 'confident'],
                'phrases': ['very likely', 'highly probable', 'almost certain', 'no doubt'],
                'score': 0.8
            },
            'medium': {
                'keywords': ['likely', 'probably', 'expect', 'anticipate', 'believe', 'estimate'],
                'phrases': ['good chance', 'reasonable to expect', 'fairly likely'],
                'score': 0.6
            },
            'low': {
                'keywords': ['might', 'could', 'possibly', 'perhaps', 'maybe', 'uncertain'],
                'phrases': ['some chance', 'it is possible', 'may occur', 'potential for'],
                'score': 0.4
            },
            'very_low': {
                'keywords': ['unlikely', 'doubtful', 'questionable', 'improbable'],
                'phrases': ['low probability', 'slim chance', 'highly unlikely'],
                'score': 0.2
            }
        }
    
    def extract_forecast_conditions(self, text: str) -> List[ForecastCondition]:
        """Extract conditions from forecast text."""
        
        conditions = []
        
        for condition_type, patterns in self.compiled_condition_patterns.items():
            for pattern in patterns:
                for match in pattern.finditer(text):
                    condition = ForecastCondition(
                        condition_text=match.group().strip(),
                        condition_type=condition_type,
                        probability=self._estimate_condition_probability(match.group())
                    )
                    conditions.append(condition)
        
        return conditions
    
    def _estimate_condition_probability(self, condition_text: str) -> float:
        """Estimate probability of a condition being met."""
        
        # Simple heuristic based on keywords
        text_lower = condition_text.lower()
        
        # High probability conditions
        if any(word in text_lower for word in ['when', 'as expected', 'continues', 'maintained']):
            return 0.7
        
        # Medium probability conditions  
        elif any(word in text_lower for word in ['if', 'provided', 'assuming']):
            return 0.5
        
        # Low probability conditions
        elif any(word in text_lower for word in ['unless', 'major change', 'unexpected']):
            return 0.3
        
        return 0.5  # Default
    
    def calculate_confidence_score(self, text: str) -> Tuple[float, str]:
        """Calculate confidence score and level from text."""
        
        text_lower = text.lower()
        max_score = 0.0
        confidence_level = "medium"
        
        for level, indicators in self.confidence_indicators.items():
            score = 0.0
            
            # Check keywords
            for keyword in indicators['keywords']:
                if keyword in text_lower:
                    score += 0.1
            
            # Check phrases
            for phrase in indicators['phrases']:
                if phrase in text_lower:
                    score += 0.15
            
            # Apply base score
            final_score = min(score + indicators['score'], 1.0)
            
            if final_score > max_score:
                max_score = final_score
                confidence_level = level.replace('_', ' ')
        
        return max_score, confidence_level
    
    def cluster_rationales(self, rationales: List[str], n_clusters: int = 5) -> Dict[int, List[str]]:
        """
        Cluster rationales into thematic groups.
        
        Args:
            rationales: List of rationale texts
            n_clusters: Number of clusters to create
            
        Returns:
            Dictionary mapping cluster IDs to rationale lists
        """
        
        if len(rationales) < 2:
            return {0: rationales}
        
        try:
            # Simple clustering based on keyword similarity
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.cluster import KMeans
            
            # Vectorize rationales
            vectorizer = TfidfVectorizer(max_features=100, stop_words='english')
            tfidf_matrix = vectorizer.fit_transform(rationales)
            
            # Cluster
            n_clusters = min(n_clusters, len(rationales))
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            cluster_labels = kmeans.fit_predict(tfidf_matrix)
            
            # Group rationales by cluster
            clusters = defaultdict(list)
            for i, label in enumerate(cluster_labels):
                clusters[label].append(rationales[i])
            
            return dict(clusters)
            
        except ImportError:
            # Fallback: Simple keyword-based clustering
            return self._simple_keyword_clustering(rationales, n_clusters)
    
    def _simple_keyword_clustering(self, rationales: List[str], n_clusters: int) -> Dict[int, List[str]]:
        """Simple keyword-based clustering fallback."""
        
        # Define keyword themes
        themes = {
            0: ['economic', 'market', 'financial', 'price', 'cost'],
            1: ['political', 'government', 'policy', 'regulation', 'law'],
            2: ['technology', 'innovation', 'digital', 'AI', 'tech'],
            3: ['social', 'society', 'people', 'demographic', 'cultural'],
            4: ['environmental', 'climate', 'weather', 'nature', 'green']
        }
        
        clusters = defaultdict(list)
        
        for rationale in rationales:
            rationale_lower = rationale.lower()
            best_cluster = 0
            max_score = 0
            
            for cluster_id, keywords in themes.items():
                score = sum(1 for keyword in keywords if keyword in rationale_lower)
                if score > max_score:
                    max_score = score
                    best_cluster = cluster_id
            
            clusters[best_cluster].append(rationale)
        
        return dict(clusters)
    
    def create_forecast_events(self, 
                             future_sentences: List[FutureSentence],
                             rationale_clusters: Dict[int, List[str]]) -> List[ForecastEvent]:
        """Create forecast events from future sentences and rationale clusters."""
        
        forecast_events = []
        
        for future_sent in future_sentences:
            # Extract conditions
            conditions = self.extract_forecast_conditions(future_sent.text)
            
            # Calculate confidence
            base_confidence, _ = self.calculate_confidence_score(future_sent.text)
            
            # Adjust confidence based on conditions
            conditional_confidence = self._adjust_confidence_for_conditions(
                base_confidence, conditions
            )
            
            # Determine forecast type
            forecast_type = self._classify_forecast_type(future_sent.text)
            
            # Find matching rationale cluster
            cluster_id = self._find_matching_cluster(future_sent.text, rationale_clusters)
            supporting_rationales = rationale_clusters.get(cluster_id, [])
            
            # Extract timestamp from temporal expressions
            timestamp = None
            if future_sent.temporal_expressions:
                timestamp = future_sent.temporal_expressions[0].normalized_date
            
            forecast_event = ForecastEvent(
                prediction_text=future_sent.text,
                timestamp=timestamp,
                base_confidence=base_confidence,
                conditions=conditions,
                conditional_confidence=conditional_confidence,
                rationale_cluster_id=cluster_id,
                supporting_rationales=supporting_rationales[:3],  # Limit to top 3
                forecast_type=forecast_type,
                source_model=future_sent.source_document
            )
            
            forecast_events.append(forecast_event)
        
        return forecast_events
    
    def _adjust_confidence_for_conditions(self, 
                                        base_confidence: float, 
                                        conditions: List[ForecastCondition]) -> float:
        """Adjust confidence based on forecast conditions."""
        
        if not conditions:
            return base_confidence
        
        # Calculate condition impact
        condition_impact = 1.0
        for condition in conditions:
            if condition.condition_type in ['if', 'provided', 'assuming']:
                condition_impact *= condition.probability
            elif condition.condition_type in ['unless', 'except']:
                condition_impact *= (1.0 - condition.probability)
        
        # Adjust confidence
        adjusted_confidence = base_confidence * condition_impact
        
        return min(max(adjusted_confidence, 0.1), 1.0)  # Clamp between 0.1 and 1.0
    
    def _classify_forecast_type(self, text: str) -> str:
        """Classify the type of forecast."""
        
        text_lower = text.lower()
        
        if any(word in text_lower for word in ['trend', 'growth', 'increase', 'decrease', 'change']):
            return "trend"
        elif any(word in text_lower for word in ['event', 'happen', 'occur', 'take place']):
            return "event"
        elif any(word in text_lower for word in ['decision', 'choose', 'select', 'decide']):
            return "decision"
        elif any(word in text_lower for word in ['value', 'price', 'number', 'amount']):
            return "quantitative"
        else:
            return "prediction"
    
    def _find_matching_cluster(self, text: str, clusters: Dict[int, List[str]]) -> Optional[int]:
        """Find the best matching rationale cluster for a text."""
        
        if not clusters:
            return None
        
        # Simple keyword matching approach
        text_words = set(text.lower().split())
        
        best_cluster = None
        max_overlap = 0
        
        for cluster_id, rationales in clusters.items():
            total_overlap = 0
            for rationale in rationales:
                rationale_words = set(rationale.lower().split())
                overlap = len(text_words.intersection(rationale_words))
                total_overlap += overlap
            
            avg_overlap = total_overlap / len(rationales) if rationales else 0
            
            if avg_overlap > max_overlap:
                max_overlap = avg_overlap
                best_cluster = cluster_id
        
        return best_cluster if max_overlap > 2 else None  # Minimum overlap threshold
    
    def generate_structured_summary(self, 
                                   forecast_events: List[ForecastEvent],
                                   question_id: str = "",
                                   rationale_clusters: Optional[Dict[int, List[str]]] = None) -> ForecastSummary:
        """Generate a structured summary of forecast events."""
        
        if not forecast_events:
            return ForecastSummary(
                question_id=question_id,
                main_prediction="No forecast events found",
                confidence_level="low"
            )
        
        # Find main prediction (highest confidence)
        main_event = max(forecast_events, key=lambda x: x.conditional_confidence)
        
        # Calculate overall confidence level
        avg_confidence = np.mean([event.conditional_confidence for event in forecast_events])
        if avg_confidence > 0.7:
            confidence_level = "high"
        elif avg_confidence > 0.5:
            confidence_level = "medium"
        else:
            confidence_level = "low"
        
        # Extract key conditions
        all_conditions = []
        for event in forecast_events:
            all_conditions.extend(event.conditions)
        
        # Group similar conditions
        key_conditions = self._extract_key_conditions(all_conditions)
        
        # Extract uncertainty factors
        uncertainty_factors = self._extract_uncertainty_factors(forecast_events)
        
        # Sort timeline events by timestamp
        timeline_events = sorted(
            [event for event in forecast_events if event.timestamp],
            key=lambda x: x.timestamp
        )
        
        # Add events without timestamps
        timeline_events.extend([event for event in forecast_events if not event.timestamp])
        
        # Generate summary text
        summary_text = self._generate_summary_text(
            main_event, timeline_events, key_conditions, confidence_level
        )
        
        return ForecastSummary(
            question_id=question_id,
            main_prediction=main_event.prediction_text,
            confidence_level=confidence_level,
            timeline_events=timeline_events,
            key_conditions=key_conditions,
            uncertainty_factors=uncertainty_factors,
            rationale_clusters=rationale_clusters or {},
            summary_text=summary_text
        )
    
    def _extract_key_conditions(self, all_conditions: List[ForecastCondition]) -> List[ForecastCondition]:
        """Extract and deduplicate key conditions."""
        
        if not all_conditions:
            return []
        
        # Group by condition type and sort by probability
        condition_groups = defaultdict(list)
        for condition in all_conditions:
            condition_groups[condition.condition_type].append(condition)
        
        key_conditions = []
        for condition_type, conditions in condition_groups.items():
            # Take the condition with highest probability for each type
            best_condition = max(conditions, key=lambda x: x.probability)
            key_conditions.append(best_condition)
        
        return key_conditions
    
    def _extract_uncertainty_factors(self, forecast_events: List[ForecastEvent]) -> List[str]:
        """Extract factors that contribute to forecast uncertainty."""
        
        uncertainty_factors = []
        
        # Check for conflicting predictions
        predictions = [event.prediction_text.lower() for event in forecast_events]
        if len(set(predictions)) > len(predictions) * 0.7:  # High diversity
            uncertainty_factors.append("Multiple conflicting predictions")
        
        # Check for low confidence events
        low_conf_events = [e for e in forecast_events if e.conditional_confidence < 0.4]
        if len(low_conf_events) > len(forecast_events) * 0.3:
            uncertainty_factors.append("High uncertainty in key predictions")
        
        # Check for many conditional statements
        total_conditions = sum(len(event.conditions) for event in forecast_events)
        if total_conditions > len(forecast_events):
            uncertainty_factors.append("Many conditional dependencies")
        
        # Check for temporal uncertainty
        undated_events = [e for e in forecast_events if not e.timestamp]
        if len(undated_events) > len(forecast_events) * 0.5:
            uncertainty_factors.append("Unclear timeline for key events")
        
        return uncertainty_factors
    
    def _generate_summary_text(self, 
                             main_event: ForecastEvent,
                             timeline_events: List[ForecastEvent],
                             key_conditions: List[ForecastCondition],
                             confidence_level: str) -> str:
        """Generate human-readable summary text."""
        
        summary_parts = []
        
        # Main prediction
        summary_parts.append(f"Main prediction: {main_event.prediction_text}")
        
        # Confidence assessment
        summary_parts.append(f"Overall confidence: {confidence_level}")
        
        # Timeline information
        dated_events = [e for e in timeline_events if e.timestamp]
        if dated_events:
            earliest = min(dated_events, key=lambda x: x.timestamp)
            latest = max(dated_events, key=lambda x: x.timestamp)
            summary_parts.append(
                f"Timeline: Events predicted from {earliest.timestamp.strftime('%Y-%m-%d')} "
                f"to {latest.timestamp.strftime('%Y-%m-%d')}"
            )
        
        # Key conditions
        if key_conditions:
            conditions_text = ", ".join([
                f"{cond.condition_type}: {cond.condition_text[:50]}..."
                for cond in key_conditions[:3]
            ])
            summary_parts.append(f"Key conditions: {conditions_text}")
        
        return " | ".join(summary_parts)
    
    def process_forecast_rationales(self, 
                                  rationales_df: pd.DataFrame,
                                  question_id_col: str = 'question_id',
                                  rationale_col: str = 'rationale',
                                  model_col: str = 'model') -> Dict[str, ForecastSummary]:
        """
        Process a DataFrame of forecast rationales and generate summaries.
        
        Args:
            rationales_df: DataFrame with forecast rationales
            question_id_col: Column name for question IDs
            rationale_col: Column name for rationales
            model_col: Column name for model names
            
        Returns:
            Dictionary mapping question IDs to forecast summaries
        """
        
        print("🔍 Processing forecast rationales for timeline summarization...")
        
        summaries = {}
        
        # Group by question ID
        for question_id, group in rationales_df.groupby(question_id_col):
            
            print(f"   Processing question: {question_id}")
            
            # Combine all rationales for this question
            combined_text = " ".join(group[rationale_col].astype(str))
            
            # Extract future timeline
            timeline_results = self.timeline_extractor.process_text(
                combined_text, 
                document_id=str(question_id)
            )
            
            # Cluster rationales
            rationales_list = group[rationale_col].astype(str).tolist()
            rationale_clusters = self.cluster_rationales(rationales_list)
            
            # Create forecast events
            forecast_events = self.create_forecast_events(
                timeline_results['future_sentences'],
                rationale_clusters
            )
            
            # Set model information
            for i, event in enumerate(forecast_events):
                if i < len(group):
                    event.source_model = group.iloc[i][model_col] if model_col in group.columns else "unknown"
                    event.question_id = str(question_id)
            
            # Generate structured summary
            summary = self.generate_structured_summary(
                forecast_events,
                question_id=str(question_id),
                rationale_clusters=rationale_clusters
            )
            
            summaries[str(question_id)] = summary
        
        print(f"✅ Generated summaries for {len(summaries)} questions")
        
        return summaries
    
    def export_summaries(self, 
                        summaries: Dict[str, ForecastSummary], 
                        output_path: str):
        """Export forecast summaries to JSON file."""
        
        summaries_data = {}
        
        for question_id, summary in summaries.items():
            summary_dict = {
                'question_id': summary.question_id,
                'main_prediction': summary.main_prediction,
                'confidence_level': summary.confidence_level,
                'timeline_events': [
                    {
                        'prediction_text': event.prediction_text,
                        'timestamp': event.timestamp.isoformat() if event.timestamp else None,
                        'base_confidence': event.base_confidence,
                        'conditional_confidence': event.conditional_confidence,
                        'conditions': [
                            {
                                'text': cond.condition_text,
                                'type': cond.condition_type,
                                'probability': cond.probability
                            }
                            for cond in event.conditions
                        ],
                        'forecast_type': event.forecast_type,
                        'source_model': event.source_model
                    }
                    for event in summary.timeline_events
                ],
                'key_conditions': [
                    {
                        'text': cond.condition_text,
                        'type': cond.condition_type,
                        'probability': cond.probability
                    }
                    for cond in summary.key_conditions
                ],
                'uncertainty_factors': summary.uncertainty_factors,
                'rationale_clusters': summary.rationale_clusters,
                'summary_text': summary.summary_text,
                'generated_timestamp': summary.generated_timestamp.isoformat()
            }
            
            summaries_data[question_id] = summary_dict
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(summaries_data, f, indent=2, ensure_ascii=False)
        
        print(f"📄 Forecast summaries exported to {output_path}")

def demo_forecast_summarization():
    """Demonstration of forecast summarization."""
    
    print("🚀 FORECAST SUMMARIZATION DEMO")
    print("=" * 50)
    
    # Sample forecast rationales
    sample_data = {
        'question_id': ['Q001', 'Q001', 'Q001', 'Q002', 'Q002'],
        'model': ['Model_A', 'Model_B', 'Model_C', 'Model_A', 'Model_B'],
        'rationale': [
            "The market will likely grow by 15% next year if economic conditions remain stable. This prediction is based on current trends.",
            "Economic growth depends on several factors. Unless there is a major recession, we expect continued expansion through 2025.",
            "Market analysis suggests strong performance. When consumer confidence returns, we'll see significant growth in Q2 2025.",
            "Technology adoption will accelerate rapidly. AI integration is expected to double by 2026, provided regulatory approval.",
            "Innovation cycles indicate major breakthroughs. Assuming current research continues, new technologies will emerge in 2027."
        ]
    }
    
    # Create DataFrame
    df = pd.DataFrame(sample_data)
    
    # Initialize summarizer
    summarizer = ForecastSummarizer()
    
    # Process rationales
    summaries = summarizer.process_forecast_rationales(df)
    
    # Display results
    print(f"\n📊 SUMMARIZATION RESULTS:")
    print(f"   Questions processed: {len(summaries)}")
    
    for question_id, summary in summaries.items():
        print(f"\n🔮 QUESTION {question_id}:")
        print(f"   Main prediction: {summary.main_prediction[:100]}...")
        print(f"   Confidence level: {summary.confidence_level}")
        print(f"   Timeline events: {len(summary.timeline_events)}")
        print(f"   Key conditions: {len(summary.key_conditions)}")
        print(f"   Uncertainty factors: {len(summary.uncertainty_factors)}")
        print(f"   Summary: {summary.summary_text}")
        
        if summary.timeline_events:
            print(f"   📅 Timeline events:")
            for i, event in enumerate(summary.timeline_events[:3]):
                timestamp_str = event.timestamp.strftime("%Y-%m-%d") if event.timestamp else "No date"
                print(f"      {i+1}. [{timestamp_str}] {event.prediction_text[:60]}...")
    
    return summaries

if __name__ == "__main__":
    demo_forecast_summarization()
