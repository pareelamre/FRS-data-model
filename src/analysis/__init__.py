"""
Analysis Module

Contains classes and functions for analyzing results and generating insights.
Includes Task 4: Comprehensive Rationale Analysis components.
Includes Task 5: Crowd Intelligence Analysis components.
"""

from .sureness_extractor import SurenessExtractor
from .usefulness_extractor import extract_components, compute_usefulness_score
from .correctness_analysis import determine_correctness, analyze_correctness_metrics
from .metric_correlation_analysis import extract_comprehensive_features, calculate_correlations
from .pearson_analysis_report import calculate_pearson_matrix_with_significance
from .interesting_cases_extractor import InterestingCasesExtractor

# Task 4: Rationale Analysis modules
try:
    from .rationale_components_extractor import RationaleComponentsExtractor
    from .readability_analyzer import ReadabilityAnalyzer, interpret_readability_scores
    from .cross_categorical_analyzer import CrossCategoricalAnalyzer, generate_comprehensive_report
    from .task_4_complete import ComprehensiveRationaleAnalyzer
    
    TASK_4_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Task 4 modules not available: {e}")
    TASK_4_AVAILABLE = False

# Task 5: Crowd Intelligence modules  
try:
    from .wisdom_of_crowds import WisdomOfCrowdsAggregator, calculate_ensemble_diversity
    from .individual_vs_crowd import IndividualVsCrowdAnalyzer
    from .task_5_complete import ComprehensiveCrowdAnalyzer
    
    TASK_5_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Task 5 modules not available: {e}")
    TASK_5_AVAILABLE = False

# Task 6: Timeline Summarization modules
try:
    from .future_timeline_extractor import FutureTimelineExtractor, TimelineEvent, FutureSentence, TemporalExpression
    from .forecast_summarizer import ForecastSummarizer, ForecastEvent, ForecastCondition, ForecastSummary
    from .task_6_complete import ComprehensiveTimelineSummarizer
    
    TASK_6_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Task 6 modules not available: {e}")
    TASK_6_AVAILABLE = False

__all__ = [
    # Core analysis components
    "SurenessExtractor",
    "extract_components",
    "compute_usefulness_score", 
    "determine_correctness",
    "analyze_correctness_metrics",
    "extract_comprehensive_features",
    "calculate_correlations",
    "calculate_pearson_matrix_with_significance",
    "InterestingCasesExtractor"
]

# Add Task 4 components if available
if TASK_4_AVAILABLE:
    __all__.extend([
        "RationaleComponentsExtractor",
        "ReadabilityAnalyzer",
        "interpret_readability_scores",
        "CrossCategoricalAnalyzer", 
        "generate_comprehensive_report",
        "ComprehensiveRationaleAnalyzer"
    ])

# Add Task 5 components if available
if TASK_5_AVAILABLE:
    __all__.extend([
        "WisdomOfCrowdsAggregator",
        "calculate_ensemble_diversity",
        "IndividualVsCrowdAnalyzer",
        "ComprehensiveCrowdAnalyzer"
    ])

# Add Task 6 components if available
if TASK_6_AVAILABLE:
    __all__.extend([
        "FutureTimelineExtractor",
        "TimelineEvent", 
        "FutureSentence",
        "TemporalExpression",
        "ForecastSummarizer",
        "ForecastEvent",
        "ForecastCondition", 
        "ForecastSummary",
        "ComprehensiveTimelineSummarizer"
    ])
