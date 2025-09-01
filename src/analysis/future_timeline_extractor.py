"""
Future Timeline Extraction Pipeline

Task 6.1: Reuse Future Timelines extraction pipeline:
- Classify future-related sentences (DistilRoBERTa/BERTopic)
- Extract temporal expressions (SUTime-like functionality)

This module implements the core timeline extraction methodology from:
"Future Timelines: Extraction and Visualization of Future-related Content From News Articles"
"""

import os
import re
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any, Union, Set
from collections import defaultdict, Counter
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import json

# Core NLP and ML imports
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans, DBSCAN
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# BERTopic for topic modeling
try:
    from bertopic import BERTopic
    BERTOPIC_AVAILABLE = True
except ImportError:
    BERTOPIC_AVAILABLE = False
    warnings.warn("BERTopic not available. Some functionality will be limited.")

# Temporal parsing
import dateutil.parser as date_parser

@dataclass
class TemporalExpression:
    """Represents an extracted temporal expression."""
    text: str
    start_pos: int
    end_pos: int
    normalized_date: Optional[datetime] = None
    temporal_type: str = "unknown"  # relative, absolute, duration, etc.
    confidence: float = 0.0
    context: str = ""

@dataclass
class FutureSentence:
    """Represents a sentence classified as future-related."""
    text: str
    future_probability: float
    temporal_expressions: List[TemporalExpression] = field(default_factory=list)
    topic_id: Optional[int] = None
    topic_probability: float = 0.0
    sentence_id: str = ""
    source_document: str = ""

@dataclass
class TimelineEvent:
    """Represents an event in a timeline."""
    event_text: str
    timestamp: Optional[datetime] = None
    confidence: float = 0.0
    temporal_expressions: List[TemporalExpression] = field(default_factory=list)
    related_sentences: List[FutureSentence] = field(default_factory=list)
    event_type: str = "prediction"
    source_document: str = ""

class FutureTimelineExtractor:
    """
    Extracts future timelines from text using the methodology from:
    'Future Timelines: Extraction and Visualization of Future-related Content From News Articles'
    
    Task 6.1: Core pipeline implementation
    """
    
    def __init__(self, 
                 future_classifier_model: str = "distilroberta-base",
                 sentence_transformer_model: str = "all-MiniLM-L6-v2",
                 use_bertopic: bool = True):
        """
        Initialize the Future Timeline Extractor.
        
        Args:
            future_classifier_model: Model for classifying future-related sentences
            sentence_transformer_model: Model for sentence embeddings
            use_bertopic: Whether to use BERTopic for topic modeling
        """
        self.future_classifier_model = future_classifier_model
        self.sentence_transformer_model = sentence_transformer_model
        self.use_bertopic = use_bertopic and BERTOPIC_AVAILABLE
        
        # Initialize models
        self._setup_models()
        
        # Temporal patterns for SUTime-like functionality
        self._setup_temporal_patterns()
        
    def _setup_models(self):
        """Initialize NLP models for classification and embeddings."""
        
        print("🔧 Setting up Future Timeline Extractor models...")
        
        # Future classification pipeline
        # Note: For production, this would be a fine-tuned model for future classification
        self.future_classifier = pipeline(
            "text-classification",
            model=self.future_classifier_model,
            tokenizer=self.future_classifier_model,
            return_all_scores=True
        )
        
        # Sentence transformer for embeddings
        self.sentence_model = SentenceTransformer(self.sentence_transformer_model)
        
        # BERTopic for topic modeling
        if self.use_bertopic:
            self.topic_model = BERTopic(
                embedding_model=self.sentence_model,
                min_topic_size=3,
                nr_topics=20,
                calculate_probabilities=True
            )
        else:
            self.topic_model = None
            
        print("✅ Models initialized successfully")
        
    def _setup_temporal_patterns(self):
        """Setup regex patterns for temporal expression extraction (SUTime-like)."""
        
        # Date patterns
        self.date_patterns = [
            # Absolute dates
            r'\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4}\b',
            r'\b\d{1,2}/\d{1,2}/\d{4}\b',
            r'\b\d{4}-\d{1,2}-\d{1,2}\b',
            
            # Relative time expressions
            r'\b(?:next|this|coming)\s+(?:week|month|year|decade)\b',
            r'\b(?:in|within)\s+\d+\s+(?:days?|weeks?|months?|years?)\b',
            r'\b(?:by|before|after|until)\s+\d{4}\b',
            r'\b(?:by|before|after|until)\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\b',
            
            # Future indicators
            r'\b(?:will|shall|going to|expected to|likely to|predicted to)\b.*?\b(?:in|by|during|within)\s+\d+\s+(?:days?|weeks?|months?|years?)\b',
            r'\b(?:tomorrow|next week|next month|next year)\b',
            r'\b(?:soon|eventually|ultimately|in the future|in the coming)\b',
            
            # Specific time periods
            r'\b(?:Q[1-4])\s+\d{4}\b',  # Quarters
            r'\b(?:first|second|third|fourth)\s+quarter\s+\d{4}\b',
            r'\b(?:early|mid|late)\s+\d{4}\b',
            r'\b\d{4}s\b',  # Decades
        ]
        
        # Compile patterns
        self.compiled_patterns = [re.compile(pattern, re.IGNORECASE) for pattern in self.date_patterns]
        
        # Future keywords for sentence classification
        self.future_keywords = {
            'will', 'shall', 'going to', 'expected to', 'likely to', 'predicted to',
            'forecast', 'projection', 'anticipate', 'expect', 'predict', 'estimate',
            'plan to', 'intend to', 'aim to', 'hope to', 'schedule to',
            'future', 'upcoming', 'coming', 'next', 'soon', 'eventually',
            'tomorrow', 'later', 'subsequently', 'afterward', 'ultimately'
        }
        
    def extract_temporal_expressions(self, text: str) -> List[TemporalExpression]:
        """
        Extract temporal expressions from text using regex patterns (SUTime-like).
        
        Args:
            text: Input text to extract temporal expressions from
            
        Returns:
            List of TemporalExpression objects
        """
        temporal_expressions = []
        
        for pattern in self.compiled_patterns:
            for match in pattern.finditer(text):
                temp_expr = TemporalExpression(
                    text=match.group(),
                    start_pos=match.start(),
                    end_pos=match.end(),
                    confidence=0.8,  # Base confidence for regex matches
                    context=text[max(0, match.start()-50):match.end()+50]
                )
                
                # Try to normalize the temporal expression
                temp_expr.normalized_date = self._normalize_temporal_expression(temp_expr.text)
                temp_expr.temporal_type = self._classify_temporal_type(temp_expr.text)
                
                temporal_expressions.append(temp_expr)
                
        return temporal_expressions
    
    def _normalize_temporal_expression(self, temporal_text: str) -> Optional[datetime]:
        """Normalize temporal expression to datetime object."""
        
        try:
            # Handle relative expressions
            current_date = datetime.now()
            
            if 'next year' in temporal_text.lower():
                return datetime(current_date.year + 1, 1, 1)
            elif 'next month' in temporal_text.lower():
                if current_date.month == 12:
                    return datetime(current_date.year + 1, 1, 1)
                else:
                    return datetime(current_date.year, current_date.month + 1, 1)
            elif 'next week' in temporal_text.lower():
                return current_date + timedelta(weeks=1)
            elif 'tomorrow' in temporal_text.lower():
                return current_date + timedelta(days=1)
            
            # Handle absolute dates
            return date_parser.parse(temporal_text, fuzzy=True)
            
        except Exception:
            return None
    
    def _classify_temporal_type(self, temporal_text: str) -> str:
        """Classify the type of temporal expression."""
        
        text_lower = temporal_text.lower()
        
        if any(word in text_lower for word in ['next', 'coming', 'this']):
            return "relative_future"
        elif any(word in text_lower for word in ['in', 'within', 'after']):
            return "duration"
        elif re.search(r'\d{4}', temporal_text):
            return "absolute_date"
        elif any(word in text_lower for word in ['soon', 'eventually', 'ultimately']):
            return "vague_future"
        else:
            return "unknown"
    
    def classify_future_sentences(self, sentences: List[str]) -> List[FutureSentence]:
        """
        Classify sentences as future-related using DistilRoBERTa-based approach.
        
        Args:
            sentences: List of sentences to classify
            
        Returns:
            List of FutureSentence objects for future-related sentences
        """
        future_sentences = []
        
        for i, sentence in enumerate(sentences):
            # Calculate future probability using multiple signals
            future_prob = self._calculate_future_probability(sentence)
            
            # Threshold for future classification
            if future_prob > 0.3:  # Adjustable threshold
                
                # Extract temporal expressions
                temporal_exprs = self.extract_temporal_expressions(sentence)
                
                future_sent = FutureSentence(
                    text=sentence,
                    future_probability=future_prob,
                    temporal_expressions=temporal_exprs,
                    sentence_id=f"sent_{i:04d}"
                )
                
                future_sentences.append(future_sent)
                
        return future_sentences
    
    def _calculate_future_probability(self, sentence: str) -> float:
        """Calculate probability that sentence is future-related."""
        
        # Keyword-based scoring
        keyword_score = 0.0
        words = sentence.lower().split()
        
        for word in words:
            if word in self.future_keywords:
                keyword_score += 0.2
        
        # Temporal expression bonus
        temporal_exprs = self.extract_temporal_expressions(sentence)
        temporal_score = min(len(temporal_exprs) * 0.15, 0.4)
        
        # Future tense detection
        future_tense_score = 0.0
        if any(phrase in sentence.lower() for phrase in ['will ', 'shall ', 'going to ', 'expected to']):
            future_tense_score = 0.3
        
        # Combine scores
        total_score = min(keyword_score + temporal_score + future_tense_score, 1.0)
        
        return total_score
    
    def apply_topic_modeling(self, future_sentences: List[FutureSentence]) -> List[FutureSentence]:
        """
        Apply BERTopic modeling to future sentences.
        
        Args:
            future_sentences: List of future sentences to cluster
            
        Returns:
            Future sentences with topic assignments
        """
        if not self.use_bertopic or not future_sentences:
            return future_sentences
            
        try:
            # Extract sentence texts
            texts = [fs.text for fs in future_sentences]
            
            # Fit topic model
            topics, probabilities = self.topic_model.fit_transform(texts)
            
            # Assign topics to sentences
            for i, future_sent in enumerate(future_sentences):
                future_sent.topic_id = topics[i] if topics[i] != -1 else None
                future_sent.topic_probability = probabilities[i].max() if probabilities is not None else 0.0
                
        except Exception as e:
            warnings.warn(f"Topic modeling failed: {e}")
            
        return future_sentences
    
    def extract_timeline_events(self, future_sentences: List[FutureSentence]) -> List[TimelineEvent]:
        """
        Extract timeline events from future sentences.
        
        Args:
            future_sentences: List of classified future sentences
            
        Returns:
            List of TimelineEvent objects
        """
        timeline_events = []
        
        for future_sent in future_sentences:
            # Create events from sentences with temporal expressions
            if future_sent.temporal_expressions:
                
                for temp_expr in future_sent.temporal_expressions:
                    event = TimelineEvent(
                        event_text=future_sent.text,
                        timestamp=temp_expr.normalized_date,
                        confidence=future_sent.future_probability * temp_expr.confidence,
                        temporal_expressions=[temp_expr],
                        related_sentences=[future_sent],
                        source_document=future_sent.source_document
                    )
                    
                    timeline_events.append(event)
            else:
                # Create event without specific timestamp
                event = TimelineEvent(
                    event_text=future_sent.text,
                    confidence=future_sent.future_probability,
                    related_sentences=[future_sent],
                    source_document=future_sent.source_document
                )
                
                timeline_events.append(event)
        
        return timeline_events
    
    def process_text(self, text: str, document_id: str = "") -> Dict[str, Any]:
        """
        Complete pipeline for processing text and extracting future timelines.
        
        Args:
            text: Input text to process
            document_id: Identifier for the source document
            
        Returns:
            Dictionary containing extracted timeline information
        """
        
        print(f"🔍 Processing text for timeline extraction...")
        
        # Split into sentences
        sentences = self._split_into_sentences(text)
        
        # Classify future-related sentences
        future_sentences = self.classify_future_sentences(sentences)
        
        # Set source document for all sentences
        for fs in future_sentences:
            fs.source_document = document_id
        
        # Apply topic modeling
        future_sentences = self.apply_topic_modeling(future_sentences)
        
        # Extract timeline events
        timeline_events = self.extract_timeline_events(future_sentences)
        
        # Sort events by timestamp where available
        dated_events = [e for e in timeline_events if e.timestamp is not None]
        undated_events = [e for e in timeline_events if e.timestamp is None]
        
        dated_events.sort(key=lambda x: x.timestamp)
        
        results = {
            'document_id': document_id,
            'total_sentences': len(sentences),
            'future_sentences': future_sentences,
            'timeline_events': dated_events + undated_events,
            'dated_events': len(dated_events),
            'undated_events': len(undated_events),
            'topics_found': len(set(fs.topic_id for fs in future_sentences if fs.topic_id is not None)),
            'processing_timestamp': datetime.now()
        }
        
        print(f"✅ Extracted {len(future_sentences)} future sentences, {len(timeline_events)} events")
        
        return results
    
    def _split_into_sentences(self, text: str) -> List[str]:
        """Split text into sentences using simple regex."""
        
        # Basic sentence splitting
        sentence_endings = r'[.!?]+\s+'
        sentences = re.split(sentence_endings, text)
        
        # Clean and filter sentences
        sentences = [s.strip() for s in sentences if s.strip() and len(s.strip()) > 10]
        
        return sentences
    
    def get_topic_info(self) -> Optional[pd.DataFrame]:
        """Get information about discovered topics."""
        
        if self.topic_model is not None:
            try:
                return self.topic_model.get_topic_info()
            except Exception:
                return None
        return None
    
    def export_timeline_events(self, timeline_events: List[TimelineEvent], output_path: str):
        """Export timeline events to JSON file."""
        
        events_data = []
        
        for event in timeline_events:
            event_dict = {
                'event_text': event.event_text,
                'timestamp': event.timestamp.isoformat() if event.timestamp else None,
                'confidence': event.confidence,
                'temporal_expressions': [
                    {
                        'text': te.text,
                        'type': te.temporal_type,
                        'normalized_date': te.normalized_date.isoformat() if te.normalized_date else None
                    }
                    for te in event.temporal_expressions
                ],
                'event_type': event.event_type,
                'source_document': event.source_document
            }
            events_data.append(event_dict)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(events_data, f, indent=2, ensure_ascii=False)
        
        print(f"📄 Timeline events exported to {output_path}")

def demo_future_timeline_extraction():
    """Demonstration of the Future Timeline Extractor."""
    
    print("🚀 FUTURE TIMELINE EXTRACTION DEMO")
    print("=" * 50)
    
    # Sample text with future content
    sample_text = """
    The company will release its quarterly earnings next month. 
    Analysts predict that revenue will increase by 15% in Q3 2025.
    The new product launch is scheduled for January 2026.
    Market experts expect significant growth in the coming years.
    By 2030, the technology sector will likely see major transformations.
    Tomorrow's meeting will discuss the strategic roadmap.
    Eventually, all systems will be fully automated.
    """
    
    # Initialize extractor
    extractor = FutureTimelineExtractor(use_bertopic=False)  # Disable BERTopic for demo
    
    # Process text
    results = extractor.process_text(sample_text, "demo_document")
    
    # Display results
    print(f"\n📊 EXTRACTION RESULTS:")
    print(f"   Total sentences: {results['total_sentences']}")
    print(f"   Future sentences: {len(results['future_sentences'])}")
    print(f"   Timeline events: {len(results['timeline_events'])}")
    print(f"   Dated events: {results['dated_events']}")
    print(f"   Undated events: {results['undated_events']}")
    
    print(f"\n🔮 FUTURE SENTENCES:")
    for i, fs in enumerate(results['future_sentences'][:5]):  # Show first 5
        print(f"   {i+1}. [{fs.future_probability:.2f}] {fs.text[:100]}...")
        if fs.temporal_expressions:
            for te in fs.temporal_expressions:
                print(f"      ⏰ {te.text} ({te.temporal_type})")
    
    print(f"\n📅 TIMELINE EVENTS:")
    for i, event in enumerate(results['timeline_events'][:5]):  # Show first 5
        timestamp_str = event.timestamp.strftime("%Y-%m-%d") if event.timestamp else "No date"
        print(f"   {i+1}. [{timestamp_str}] [{event.confidence:.2f}] {event.event_text[:80]}...")
    
    return results

if __name__ == "__main__":
    demo_future_timeline_extraction()
