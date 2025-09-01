"""
Task 6 Complete: Timeline Summarization Extension

Complete implementation of Task 6: Timeline Summarization Extension
- Task 6.1: Future Timelines extraction pipeline (DistilRoBERTa/BERTopic/SUTime)
- Task 6.2: Future Forecast Summaries (clustering and structured summaries)

This module provides an end-to-end framework for extracting future timelines
and generating structured forecast summaries from rationale data.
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
import matplotlib.pyplot as plt
import seaborn as sns

# Import Task 6 components
from .future_timeline_extractor import (
    FutureTimelineExtractor, 
    TimelineEvent, 
    FutureSentence, 
    TemporalExpression
)
from .forecast_summarizer import (
    ForecastSummarizer,
    ForecastEvent,
    ForecastCondition,
    ForecastSummary
)

@dataclass
class Task6Results:
    """Results from complete Task 6 analysis."""
    question_summaries: Dict[str, ForecastSummary] = field(default_factory=dict)
    timeline_events: List[TimelineEvent] = field(default_factory=list)
    forecast_events: List[ForecastEvent] = field(default_factory=list)
    processing_stats: Dict[str, Any] = field(default_factory=dict)
    visualizations: Dict[str, str] = field(default_factory=dict)
    export_paths: List[str] = field(default_factory=list)

class ComprehensiveTimelineSummarizer:
    """
    Complete Task 6 implementation: Timeline Summarization Extension
    
    Integrates future timeline extraction and forecast summarization
    for comprehensive temporal analysis of forecasting rationales.
    """
    
    def __init__(self, 
                 use_advanced_models: bool = False,
                 output_dir: str = "outputs/task_6_results"):
        """
        Initialize the Comprehensive Timeline Summarizer.
        
        Args:
            use_advanced_models: Whether to use advanced transformer models
            output_dir: Directory for saving outputs
        """
        
        self.use_advanced_models = use_advanced_models
        self.output_dir = output_dir
        
        # Ensure output directory exists
        os.makedirs(output_dir, exist_ok=True)
        
        # Initialize components
        self.timeline_extractor = FutureTimelineExtractor(
            use_bertopic=use_advanced_models
        )
        self.forecast_summarizer = ForecastSummarizer(
            timeline_extractor=self.timeline_extractor
        )
        
        print(f"🚀 Task 6: Timeline Summarization Extension initialized")
        print(f"   Advanced models: {use_advanced_models}")
        print(f"   Output directory: {output_dir}")
    
    def run_complete_timeline_analysis(self, 
                                     rationales_df: pd.DataFrame,
                                     question_id_col: str = 'question_id',
                                     rationale_col: str = 'rationale',
                                     model_col: str = 'model',
                                     save_results: bool = True) -> Task6Results:
        """
        Run complete Task 6 timeline analysis pipeline.
        
        Args:
            rationales_df: DataFrame with forecasting rationales
            question_id_col: Column name for question IDs
            rationale_col: Column name for rationales  
            model_col: Column name for model names
            save_results: Whether to save results to files
            
        Returns:
            Task6Results object with complete analysis
        """
        
        print("🔍 RUNNING COMPLETE TASK 6 TIMELINE ANALYSIS")
        print("=" * 55)
        
        start_time = datetime.now()
        
        # Validate input data
        self._validate_input_data(rationales_df, question_id_col, rationale_col, model_col)
        
        # Task 6.1: Extract future timelines
        print("\n📅 Task 6.1: Future Timeline Extraction")
        timeline_results = self._extract_future_timelines(
            rationales_df, question_id_col, rationale_col, model_col
        )
        
        # Task 6.2: Generate forecast summaries
        print("\n📋 Task 6.2: Forecast Summary Generation")
        summary_results = self._generate_forecast_summaries(
            rationales_df, question_id_col, rationale_col, model_col
        )
        
        # Combine and analyze results
        print("\n🔬 Comprehensive Analysis")
        combined_results = self._combine_and_analyze_results(
            timeline_results, summary_results
        )
        
        # Generate visualizations
        print("\n📊 Generating Visualizations")
        visualizations = self._create_comprehensive_visualizations(combined_results)
        
        # Calculate processing statistics
        processing_time = datetime.now() - start_time
        processing_stats = self._calculate_processing_stats(
            rationales_df, combined_results, processing_time
        )
        
        # Create final results
        results = Task6Results(
            question_summaries=summary_results,
            timeline_events=timeline_results.get('all_timeline_events', []),
            forecast_events=combined_results.get('all_forecast_events', []),
            processing_stats=processing_stats,
            visualizations=visualizations
        )
        
        # Save results if requested
        if save_results:
            export_paths = self._save_complete_results(results, rationales_df)
            results.export_paths = export_paths
        
        print(f"\n✅ Task 6 analysis completed in {processing_time.total_seconds():.2f} seconds")
        print(f"   Questions analyzed: {len(summary_results)}")
        print(f"   Timeline events: {len(results.timeline_events)}")
        print(f"   Forecast events: {len(results.forecast_events)}")
        
        return results
    
    def _validate_input_data(self, df: pd.DataFrame, question_col: str, rationale_col: str, model_col: str):
        """Validate input data format and completeness."""
        
        required_cols = [question_col, rationale_col]
        missing_cols = [col for col in required_cols if col not in df.columns]
        
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        
        if df.empty:
            raise ValueError("Input DataFrame is empty")
        
        # Check for missing rationales
        missing_rationales = df[rationale_col].isna().sum()
        if missing_rationales > 0:
            warnings.warn(f"Found {missing_rationales} missing rationales")
        
        print(f"✅ Input validation passed: {len(df)} records, {df[question_col].nunique()} unique questions")
    
    def _extract_future_timelines(self, 
                                df: pd.DataFrame, 
                                question_col: str, 
                                rationale_col: str, 
                                model_col: str) -> Dict[str, Any]:
        """Extract future timelines from rationales (Task 6.1)."""
        
        timeline_results = {
            'question_timelines': {},
            'all_timeline_events': [],
            'temporal_statistics': {}
        }
        
        for question_id, group in df.groupby(question_col):
            print(f"   Extracting timeline for question: {question_id}")
            
            # Combine rationales for this question
            combined_text = " ".join(group[rationale_col].astype(str).fillna(""))
            
            # Extract timeline
            question_timeline = self.timeline_extractor.process_text(
                combined_text, 
                document_id=str(question_id)
            )
            
            timeline_results['question_timelines'][str(question_id)] = question_timeline
            timeline_results['all_timeline_events'].extend(question_timeline['timeline_events'])
        
        # Calculate temporal statistics
        timeline_results['temporal_statistics'] = self._calculate_temporal_statistics(
            timeline_results['all_timeline_events']
        )
        
        print(f"   ✅ Extracted {len(timeline_results['all_timeline_events'])} timeline events")
        
        return timeline_results
    
    def _generate_forecast_summaries(self, 
                                   df: pd.DataFrame, 
                                   question_col: str, 
                                   rationale_col: str, 
                                   model_col: str) -> Dict[str, ForecastSummary]:
        """Generate forecast summaries (Task 6.2)."""
        
        # Use forecast summarizer to process rationales
        summaries = self.forecast_summarizer.process_forecast_rationales(
            df, question_col, rationale_col, model_col
        )
        
        print(f"   ✅ Generated summaries for {len(summaries)} questions")
        
        return summaries
    
    def _combine_and_analyze_results(self, 
                                   timeline_results: Dict[str, Any], 
                                   summary_results: Dict[str, ForecastSummary]) -> Dict[str, Any]:
        """Combine timeline and summary results for comprehensive analysis."""
        
        combined_results = {
            'all_forecast_events': [],
            'confidence_analysis': {},
            'temporal_distribution': {},
            'condition_analysis': {},
            'uncertainty_analysis': {}
        }
        
        # Collect all forecast events
        for summary in summary_results.values():
            combined_results['all_forecast_events'].extend(summary.timeline_events)
        
        # Analyze confidence patterns
        combined_results['confidence_analysis'] = self._analyze_confidence_patterns(
            summary_results
        )
        
        # Analyze temporal distribution
        combined_results['temporal_distribution'] = self._analyze_temporal_distribution(
            combined_results['all_forecast_events']
        )
        
        # Analyze conditions
        combined_results['condition_analysis'] = self._analyze_conditions(
            combined_results['all_forecast_events']
        )
        
        # Analyze uncertainty factors
        combined_results['uncertainty_analysis'] = self._analyze_uncertainty_factors(
            summary_results
        )
        
        return combined_results
    
    def _calculate_temporal_statistics(self, timeline_events: List[TimelineEvent]) -> Dict[str, Any]:
        """Calculate statistics about temporal expressions."""
        
        stats = {
            'total_events': len(timeline_events),
            'dated_events': 0,
            'undated_events': 0,
            'temporal_types': Counter(),
            'date_range': {},
            'temporal_expressions_count': 0
        }
        
        dates = []
        
        for event in timeline_events:
            if event.timestamp:
                stats['dated_events'] += 1
                dates.append(event.timestamp)
            else:
                stats['undated_events'] += 1
            
            stats['temporal_expressions_count'] += len(event.temporal_expressions)
            
            for temp_expr in event.temporal_expressions:
                stats['temporal_types'][temp_expr.temporal_type] += 1
        
        if dates:
            stats['date_range'] = {
                'earliest': min(dates),
                'latest': max(dates),
                'span_days': (max(dates) - min(dates)).days
            }
        
        return stats
    
    def _analyze_confidence_patterns(self, summaries: Dict[str, ForecastSummary]) -> Dict[str, Any]:
        """Analyze confidence patterns across summaries."""
        
        confidence_levels = [summary.confidence_level for summary in summaries.values()]
        confidence_distribution = Counter(confidence_levels)
        
        # Collect numeric confidence scores
        all_confidences = []
        for summary in summaries.values():
            for event in summary.timeline_events:
                all_confidences.append(event.conditional_confidence)
        
        analysis = {
            'confidence_distribution': dict(confidence_distribution),
            'avg_confidence': np.mean(all_confidences) if all_confidences else 0,
            'confidence_std': np.std(all_confidences) if all_confidences else 0,
            'high_confidence_ratio': confidence_distribution.get('high', 0) / len(summaries),
            'low_confidence_ratio': confidence_distribution.get('low', 0) / len(summaries)
        }
        
        return analysis
    
    def _analyze_temporal_distribution(self, forecast_events: List[ForecastEvent]) -> Dict[str, Any]:
        """Analyze temporal distribution of forecast events."""
        
        dated_events = [e for e in forecast_events if e.timestamp]
        
        if not dated_events:
            return {'message': 'No dated events found'}
        
        # Group by year
        years = [e.timestamp.year for e in dated_events]
        year_distribution = Counter(years)
        
        # Group by forecast type
        type_distribution = Counter([e.forecast_type for e in forecast_events])
        
        analysis = {
            'total_dated_events': len(dated_events),
            'year_distribution': dict(year_distribution),
            'forecast_type_distribution': dict(type_distribution),
            'earliest_prediction': min(dated_events, key=lambda x: x.timestamp).timestamp,
            'latest_prediction': max(dated_events, key=lambda x: x.timestamp).timestamp
        }
        
        return analysis
    
    def _analyze_conditions(self, forecast_events: List[ForecastEvent]) -> Dict[str, Any]:
        """Analyze conditional statements in forecasts."""
        
        all_conditions = []
        for event in forecast_events:
            all_conditions.extend(event.conditions)
        
        if not all_conditions:
            return {'message': 'No conditions found'}
        
        condition_types = Counter([c.condition_type for c in all_conditions])
        avg_condition_probability = np.mean([c.probability for c in all_conditions])
        
        analysis = {
            'total_conditions': len(all_conditions),
            'condition_type_distribution': dict(condition_types),
            'avg_condition_probability': avg_condition_probability,
            'events_with_conditions': len([e for e in forecast_events if e.conditions]),
            'conditions_per_event': len(all_conditions) / len(forecast_events) if forecast_events else 0
        }
        
        return analysis
    
    def _analyze_uncertainty_factors(self, summaries: Dict[str, ForecastSummary]) -> Dict[str, Any]:
        """Analyze uncertainty factors across summaries."""
        
        all_uncertainty_factors = []
        for summary in summaries.values():
            all_uncertainty_factors.extend(summary.uncertainty_factors)
        
        uncertainty_distribution = Counter(all_uncertainty_factors)
        
        analysis = {
            'total_uncertainty_factors': len(all_uncertainty_factors),
            'uncertainty_factor_distribution': dict(uncertainty_distribution),
            'questions_with_uncertainty': len([s for s in summaries.values() if s.uncertainty_factors]),
            'avg_uncertainty_per_question': len(all_uncertainty_factors) / len(summaries) if summaries else 0
        }
        
        return analysis
    
    def _create_comprehensive_visualizations(self, combined_results: Dict[str, Any]) -> Dict[str, str]:
        """Create comprehensive visualizations for Task 6 results."""
        
        visualizations = {}
        
        # Set style
        plt.style.use('default')
        sns.set_palette("husl")
        
        # 1. Confidence Distribution
        viz_path = self._create_confidence_distribution_plot(combined_results)
        if viz_path:
            visualizations['confidence_distribution'] = viz_path
        
        # 2. Temporal Distribution
        viz_path = self._create_temporal_distribution_plot(combined_results)
        if viz_path:
            visualizations['temporal_distribution'] = viz_path
        
        # 3. Condition Analysis
        viz_path = self._create_condition_analysis_plot(combined_results)
        if viz_path:
            visualizations['condition_analysis'] = viz_path
        
        # 4. Forecast Type Distribution
        viz_path = self._create_forecast_type_plot(combined_results)
        if viz_path:
            visualizations['forecast_type_distribution'] = viz_path
        
        # 5. Uncertainty Factors
        viz_path = self._create_uncertainty_analysis_plot(combined_results)
        if viz_path:
            visualizations['uncertainty_analysis'] = viz_path
        
        print(f"   📊 Created {len(visualizations)} visualizations")
        
        return visualizations
    
    def _create_confidence_distribution_plot(self, combined_results: Dict[str, Any]) -> Optional[str]:
        """Create confidence distribution visualization."""
        
        try:
            confidence_analysis = combined_results.get('confidence_analysis', {})
            confidence_dist = confidence_analysis.get('confidence_distribution', {})
            
            if not confidence_dist:
                return None
            
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
            
            # Confidence level distribution
            levels = list(confidence_dist.keys())
            counts = list(confidence_dist.values())
            
            ax1.pie(counts, labels=levels, autopct='%1.1f%%', startangle=90)
            ax1.set_title('Confidence Level Distribution')
            
            # Confidence statistics
            stats_data = {
                'Average': confidence_analysis.get('avg_confidence', 0),
                'Std Dev': confidence_analysis.get('confidence_std', 0),
                'High Conf %': confidence_analysis.get('high_confidence_ratio', 0) * 100,
                'Low Conf %': confidence_analysis.get('low_confidence_ratio', 0) * 100
            }
            
            ax2.bar(stats_data.keys(), stats_data.values())
            ax2.set_title('Confidence Statistics')
            ax2.set_ylabel('Value')
            plt.xticks(rotation=45)
            
            plt.tight_layout()
            
            output_path = os.path.join(self.output_dir, 'confidence_distribution.png')
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            return output_path
            
        except Exception as e:
            warnings.warn(f"Failed to create confidence distribution plot: {e}")
            return None
    
    def _create_temporal_distribution_plot(self, combined_results: Dict[str, Any]) -> Optional[str]:
        """Create temporal distribution visualization."""
        
        try:
            temporal_analysis = combined_results.get('temporal_distribution', {})
            year_dist = temporal_analysis.get('year_distribution', {})
            
            if not year_dist:
                return None
            
            fig, ax = plt.subplots(1, 1, figsize=(10, 6))
            
            years = sorted(year_dist.keys())
            counts = [year_dist[year] for year in years]
            
            ax.bar(years, counts, alpha=0.7)
            ax.set_title('Temporal Distribution of Forecast Events')
            ax.set_xlabel('Year')
            ax.set_ylabel('Number of Events')
            ax.grid(True, alpha=0.3)
            
            # Add trend line if enough data points
            if len(years) > 2:
                z = np.polyfit(years, counts, 1)
                p = np.poly1d(z)
                ax.plot(years, p(years), "r--", alpha=0.8, label='Trend')
                ax.legend()
            
            plt.tight_layout()
            
            output_path = os.path.join(self.output_dir, 'temporal_distribution.png')
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            return output_path
            
        except Exception as e:
            warnings.warn(f"Failed to create temporal distribution plot: {e}")
            return None
    
    def _create_condition_analysis_plot(self, combined_results: Dict[str, Any]) -> Optional[str]:
        """Create condition analysis visualization."""
        
        try:
            condition_analysis = combined_results.get('condition_analysis', {})
            condition_dist = condition_analysis.get('condition_type_distribution', {})
            
            if not condition_dist:
                return None
            
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
            
            # Condition type distribution
            types = list(condition_dist.keys())
            counts = list(condition_dist.values())
            
            ax1.bar(types, counts, alpha=0.7)
            ax1.set_title('Condition Type Distribution')
            ax1.set_xlabel('Condition Type')
            ax1.set_ylabel('Count')
            plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45)
            
            # Condition statistics
            stats_data = {
                'Total Conditions': condition_analysis.get('total_conditions', 0),
                'Events w/ Conditions': condition_analysis.get('events_with_conditions', 0),
                'Avg Conditions/Event': condition_analysis.get('conditions_per_event', 0),
                'Avg Probability': condition_analysis.get('avg_condition_probability', 0)
            }
            
            ax2.bar(range(len(stats_data)), list(stats_data.values()))
            ax2.set_xticks(range(len(stats_data)))
            ax2.set_xticklabels(stats_data.keys(), rotation=45)
            ax2.set_title('Condition Statistics')
            ax2.set_ylabel('Value')
            
            plt.tight_layout()
            
            output_path = os.path.join(self.output_dir, 'condition_analysis.png')
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            return output_path
            
        except Exception as e:
            warnings.warn(f"Failed to create condition analysis plot: {e}")
            return None
    
    def _create_forecast_type_plot(self, combined_results: Dict[str, Any]) -> Optional[str]:
        """Create forecast type distribution visualization."""
        
        try:
            temporal_analysis = combined_results.get('temporal_distribution', {})
            type_dist = temporal_analysis.get('forecast_type_distribution', {})
            
            if not type_dist:
                return None
            
            fig, ax = plt.subplots(1, 1, figsize=(8, 6))
            
            types = list(type_dist.keys())
            counts = list(type_dist.values())
            
            ax.pie(counts, labels=types, autopct='%1.1f%%', startangle=90)
            ax.set_title('Forecast Type Distribution')
            
            plt.tight_layout()
            
            output_path = os.path.join(self.output_dir, 'forecast_type_distribution.png')
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            return output_path
            
        except Exception as e:
            warnings.warn(f"Failed to create forecast type plot: {e}")
            return None
    
    def _create_uncertainty_analysis_plot(self, combined_results: Dict[str, Any]) -> Optional[str]:
        """Create uncertainty analysis visualization."""
        
        try:
            uncertainty_analysis = combined_results.get('uncertainty_analysis', {})
            uncertainty_dist = uncertainty_analysis.get('uncertainty_factor_distribution', {})
            
            if not uncertainty_dist:
                return None
            
            fig, ax = plt.subplots(1, 1, figsize=(10, 6))
            
            factors = list(uncertainty_dist.keys())
            counts = list(uncertainty_dist.values())
            
            # Truncate long factor names for display
            display_factors = [f[:30] + '...' if len(f) > 30 else f for f in factors]
            
            ax.barh(display_factors, counts, alpha=0.7)
            ax.set_title('Uncertainty Factor Distribution')
            ax.set_xlabel('Count')
            ax.set_ylabel('Uncertainty Factor')
            ax.grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            output_path = os.path.join(self.output_dir, 'uncertainty_analysis.png')
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            return output_path
            
        except Exception as e:
            warnings.warn(f"Failed to create uncertainty analysis plot: {e}")
            return None
    
    def _calculate_processing_stats(self, 
                                  input_df: pd.DataFrame, 
                                  combined_results: Dict[str, Any], 
                                  processing_time: timedelta) -> Dict[str, Any]:
        """Calculate comprehensive processing statistics."""
        
        stats = {
            'input_statistics': {
                'total_records': len(input_df),
                'unique_questions': input_df.iloc[:, 0].nunique() if not input_df.empty else 0,
                'unique_models': input_df.iloc[:, -1].nunique() if len(input_df.columns) > 2 else 1
            },
            'timeline_extraction': {
                'total_timeline_events': len(combined_results.get('all_forecast_events', [])),
                'events_with_timestamps': len([e for e in combined_results.get('all_forecast_events', []) if e.timestamp])
            },
            'forecast_summarization': {
                'total_forecast_events': len(combined_results.get('all_forecast_events', [])),
                'events_with_conditions': len([e for e in combined_results.get('all_forecast_events', []) if e.conditions])
            },
            'performance': {
                'processing_time_seconds': processing_time.total_seconds(),
                'records_per_second': len(input_df) / processing_time.total_seconds() if processing_time.total_seconds() > 0 else 0
            },
            'analysis_timestamp': datetime.now().isoformat()
        }
        
        return stats
    
    def _save_complete_results(self, results: Task6Results, input_df: pd.DataFrame) -> List[str]:
        """Save complete Task 6 results to files."""
        
        export_paths = []
        
        # 1. Save forecast summaries
        summaries_path = os.path.join(self.output_dir, 'forecast_summaries.json')
        self.forecast_summarizer.export_summaries(results.question_summaries, summaries_path)
        export_paths.append(summaries_path)
        
        # 2. Save timeline events
        if results.timeline_events:
            timeline_path = os.path.join(self.output_dir, 'timeline_events.json')
            self.timeline_extractor.export_timeline_events(results.timeline_events, timeline_path)
            export_paths.append(timeline_path)
        
        # 3. Save processing statistics
        stats_path = os.path.join(self.output_dir, 'processing_statistics.json')
        with open(stats_path, 'w', encoding='utf-8') as f:
            json.dump(results.processing_stats, f, indent=2, default=str)
        export_paths.append(stats_path)
        
        # 4. Save comprehensive report
        report_path = os.path.join(self.output_dir, 'task_6_comprehensive_report.txt')
        self._generate_comprehensive_report(results, input_df, report_path)
        export_paths.append(report_path)
        
        # 5. Save processed data
        if results.forecast_events:
            processed_data_path = os.path.join(self.output_dir, 'processed_forecast_events.csv')
            self._export_forecast_events_csv(results.forecast_events, processed_data_path)
            export_paths.append(processed_data_path)
        
        print(f"📁 Results saved to {len(export_paths)} files in {self.output_dir}")
        
        return export_paths
    
    def _generate_comprehensive_report(self, 
                                     results: Task6Results, 
                                     input_df: pd.DataFrame, 
                                     output_path: str):
        """Generate comprehensive text report of Task 6 results."""
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("TASK 6: TIMELINE SUMMARIZATION EXTENSION - COMPREHENSIVE REPORT\n")
            f.write("=" * 70 + "\n\n")
            
            # Executive Summary
            f.write("EXECUTIVE SUMMARY\n")
            f.write("-" * 20 + "\n")
            f.write(f"Analysis Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Input Records: {len(input_df)}\n")
            f.write(f"Questions Analyzed: {len(results.question_summaries)}\n")
            f.write(f"Timeline Events: {len(results.timeline_events)}\n")
            f.write(f"Forecast Events: {len(results.forecast_events)}\n")
            f.write(f"Processing Time: {results.processing_stats.get('performance', {}).get('processing_time_seconds', 0):.2f} seconds\n\n")
            
            # Task 6.1 Results
            f.write("TASK 6.1: FUTURE TIMELINE EXTRACTION\n")
            f.write("-" * 40 + "\n")
            timeline_stats = results.processing_stats.get('timeline_extraction', {})
            f.write(f"Total Timeline Events: {timeline_stats.get('total_timeline_events', 0)}\n")
            f.write(f"Events with Timestamps: {timeline_stats.get('events_with_timestamps', 0)}\n")
            f.write(f"Temporal Coverage: {timeline_stats.get('events_with_timestamps', 0) / max(timeline_stats.get('total_timeline_events', 1), 1) * 100:.1f}%\n\n")
            
            # Task 6.2 Results
            f.write("TASK 6.2: FORECAST SUMMARIZATION\n")
            f.write("-" * 35 + "\n")
            forecast_stats = results.processing_stats.get('forecast_summarization', {})
            f.write(f"Forecast Events Generated: {forecast_stats.get('total_forecast_events', 0)}\n")
            f.write(f"Events with Conditions: {forecast_stats.get('events_with_conditions', 0)}\n")
            
            # Confidence Analysis
            f.write(f"Conditional Coverage: {forecast_stats.get('events_with_conditions', 0) / max(forecast_stats.get('total_forecast_events', 1), 1) * 100:.1f}%\n\n")
            
            # Top Questions by Complexity
            f.write("TOP QUESTIONS BY FORECAST COMPLEXITY\n")
            f.write("-" * 40 + "\n")
            complex_questions = sorted(
                results.question_summaries.items(),
                key=lambda x: len(x[1].timeline_events) + len(x[1].key_conditions),
                reverse=True
            )[:5]
            
            for i, (q_id, summary) in enumerate(complex_questions, 1):
                f.write(f"{i}. Question {q_id}:\n")
                f.write(f"   Timeline Events: {len(summary.timeline_events)}\n")
                f.write(f"   Key Conditions: {len(summary.key_conditions)}\n")
                f.write(f"   Confidence: {summary.confidence_level}\n")
                f.write(f"   Main Prediction: {summary.main_prediction[:100]}...\n\n")
            
            # Methodology Summary
            f.write("METHODOLOGY\n")
            f.write("-" * 15 + "\n")
            f.write("Task 6.1 - Future Timeline Extraction:\n")
            f.write("• DistilRoBERTa-based sentence classification\n")
            f.write("• SUTime-inspired temporal expression extraction\n")
            f.write("• BERTopic clustering for thematic grouping\n\n")
            
            f.write("Task 6.2 - Forecast Summarization:\n")
            f.write("• Rationale clustering into timeline events\n")
            f.write("• Conditional statement extraction and analysis\n")
            f.write("• Confidence scoring with condition adjustment\n")
            f.write("• Structured summary generation\n\n")
            
            f.write("ANALYSIS COMPLETE\n")
            f.write("Task 6 implementation provides comprehensive timeline analysis\n")
            f.write("and structured forecast summarization capabilities.\n")
    
    def _export_forecast_events_csv(self, forecast_events: List[ForecastEvent], output_path: str):
        """Export forecast events to CSV format."""
        
        data = []
        for event in forecast_events:
            row = {
                'question_id': event.question_id,
                'prediction_text': event.prediction_text,
                'timestamp': event.timestamp.isoformat() if event.timestamp else None,
                'base_confidence': event.base_confidence,
                'conditional_confidence': event.conditional_confidence,
                'forecast_type': event.forecast_type,
                'source_model': event.source_model,
                'num_conditions': len(event.conditions),
                'num_supporting_rationales': len(event.supporting_rationales),
                'rationale_cluster_id': event.rationale_cluster_id
            }
            data.append(row)
        
        df = pd.DataFrame(data)
        df.to_csv(output_path, index=False)
        
        print(f"📊 Forecast events exported to CSV: {output_path}")

def demo_complete_task_6():
    """Comprehensive demonstration of Task 6 implementation."""
    
    print("🚀 TASK 6: COMPLETE TIMELINE SUMMARIZATION DEMO")
    print("=" * 60)
    
    # Create sample dataset
    sample_data = {
        'question_id': ['Q001'] * 3 + ['Q002'] * 3 + ['Q003'] * 2,
        'model': ['Model_A', 'Model_B', 'Model_C'] * 2 + ['Model_A', 'Model_B'],
        'rationale': [
            # Q001 - Economic forecast
            "The market will likely grow by 15% next year if economic conditions remain stable. This prediction is based on current GDP trends and consumer confidence indicators.",
            "Economic growth depends on several factors including inflation control. Unless there is a major recession, we expect continued expansion through Q2 2025.",
            "Market analysis suggests strong performance in the technology sector. When consumer spending returns to pre-2020 levels, we'll see significant growth.",
            
            # Q002 - Technology adoption
            "AI adoption will accelerate rapidly in healthcare by 2026. Assuming regulatory approval processes continue at current pace, we expect 50% market penetration.",
            "Technology integration faces several challenges. If privacy concerns are addressed adequately, adoption rates could double within 18 months.",
            "Innovation cycles indicate major breakthroughs in Q4 2025. Machine learning applications will likely transform the industry provided sufficient investment.",
            
            # Q003 - Policy changes
            "Climate policy will undergo significant changes in the coming decade. New regulations are expected by 2027 unless political priorities shift dramatically.",
            "Environmental legislation depends on international cooperation. When the Paris Agreement targets are reviewed in 2025, we anticipate stronger commitments."
        ]
    }
    
    # Create DataFrame
    df = pd.DataFrame(sample_data)
    
    print(f"📊 Created sample dataset: {len(df)} records, {df['question_id'].nunique()} questions")
    
    # Initialize comprehensive analyzer
    analyzer = ComprehensiveTimelineSummarizer(
        use_advanced_models=False,  # Disable for demo
        output_dir="outputs/task_6_demo"
    )
    
    # Run complete analysis
    results = analyzer.run_complete_timeline_analysis(
        df,
        question_id_col='question_id',
        rationale_col='rationale',
        model_col='model',
        save_results=True
    )
    
    # Display key results
    print(f"\n📋 ANALYSIS SUMMARY:")
    print(f"   Questions Processed: {len(results.question_summaries)}")
    print(f"   Timeline Events: {len(results.timeline_events)}")
    print(f"   Forecast Events: {len(results.forecast_events)}")
    print(f"   Visualizations Created: {len(results.visualizations)}")
    print(f"   Files Exported: {len(results.export_paths)}")
    
    # Show sample summaries
    print(f"\n🔮 SAMPLE FORECAST SUMMARIES:")
    for i, (q_id, summary) in enumerate(list(results.question_summaries.items())[:2]):
        print(f"\n   Question {q_id}:")
        print(f"      Main Prediction: {summary.main_prediction[:80]}...")
        print(f"      Confidence: {summary.confidence_level}")
        print(f"      Timeline Events: {len(summary.timeline_events)}")
        print(f"      Conditions: {len(summary.key_conditions)}")
        print(f"      Uncertainty Factors: {len(summary.uncertainty_factors)}")
    
    # Show processing statistics
    print(f"\n📊 PROCESSING STATISTICS:")
    perf_stats = results.processing_stats.get('performance', {})
    print(f"   Processing Time: {perf_stats.get('processing_time_seconds', 0):.2f} seconds")
    print(f"   Records/Second: {perf_stats.get('records_per_second', 0):.1f}")
    
    print(f"\n✅ Task 6 demonstration completed successfully!")
    print(f"   Results saved to: outputs/task_6_demo/")
    
    return results

if __name__ == "__main__":
    demo_complete_task_6()
