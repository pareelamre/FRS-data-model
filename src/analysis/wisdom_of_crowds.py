"""
Wisdom of Crowds Aggregation Strategies

Task 5.1: Implement aggregation strategies:
- Majority voting
- Probability averaging  
- Confidence-weighted aggregation

This module provides comprehensive crowd aggregation methods for forecasting analysis.
"""

import os
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any, Union
from collections import defaultdict, Counter
import warnings
from dataclasses import dataclass, field
from scipy import stats
import json
from datetime import datetime

warnings.filterwarnings('ignore')


@dataclass
class AggregationResult:
    """Data class for storing aggregation results."""
    
    method: str
    aggregated_prediction: float
    individual_predictions: List[float]
    weights: Optional[List[float]] = None
    confidence_scores: Optional[List[float]] = None
    model_names: Optional[List[str]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            'method': self.method,
            'aggregated_prediction': self.aggregated_prediction,
            'individual_predictions': self.individual_predictions,
            'weights': self.weights,
            'confidence_scores': self.confidence_scores,
            'model_names': self.model_names,
            'metadata': self.metadata
        }


class WisdomOfCrowdsAggregator:
    """
    Comprehensive wisdom of crowds aggregation for forecasting models.
    
    Implements multiple aggregation strategies:
    - Majority voting for binary/categorical predictions
    - Probability averaging for continuous predictions
    - Confidence-weighted aggregation
    - Advanced ensemble methods
    """
    
    def __init__(self):
        """Initialize the aggregator."""
        self.aggregation_methods = {
            'majority_voting': self.majority_voting,
            'simple_average': self.simple_average,
            'probability_averaging': self.probability_averaging,
            'confidence_weighted': self.confidence_weighted_aggregation,
            'variance_weighted': self.variance_weighted_aggregation,
            'performance_weighted': self.performance_weighted_aggregation,
            'trimmed_mean': self.trimmed_mean_aggregation,
            'median_aggregation': self.median_aggregation
        }
    
    def majority_voting(self, predictions: List[Union[float, int]], 
                       threshold: float = 0.5, **kwargs) -> AggregationResult:
        """
        Majority voting aggregation for binary predictions.
        
        Args:
            predictions: List of predictions (0/1 or probabilities)
            threshold: Threshold for converting probabilities to binary
            
        Returns:
            AggregationResult with majority decision
        """
        
        if not predictions:
            raise ValueError("No predictions provided")
        
        # Convert to binary if needed
        binary_predictions = []
        for pred in predictions:
            if isinstance(pred, (int, float)):
                if 0 <= pred <= 1:
                    # Probability - convert to binary
                    binary_predictions.append(1 if pred >= threshold else 0)
                else:
                    # Already binary or invalid
                    binary_predictions.append(int(pred > 0))
            else:
                binary_predictions.append(int(pred))
        
        # Count votes
        vote_counts = Counter(binary_predictions)
        majority_vote = vote_counts.most_common(1)[0][0]
        
        # Calculate confidence as proportion of majority
        confidence = vote_counts[majority_vote] / len(binary_predictions)
        
        return AggregationResult(
            method='majority_voting',
            aggregated_prediction=float(majority_vote),
            individual_predictions=predictions,
            metadata={
                'threshold': threshold,
                'vote_counts': dict(vote_counts),
                'confidence': confidence,
                'consensus_strength': confidence
            }
        )
    
    def simple_average(self, predictions: List[float], **kwargs) -> AggregationResult:
        """
        Simple arithmetic mean of predictions.
        
        Args:
            predictions: List of numerical predictions
            
        Returns:
            AggregationResult with averaged prediction
        """
        
        if not predictions:
            raise ValueError("No predictions provided")
        
        # Filter out invalid predictions
        valid_predictions = [p for p in predictions if isinstance(p, (int, float)) and not np.isnan(p)]
        
        if not valid_predictions:
            raise ValueError("No valid predictions found")
        
        avg_prediction = np.mean(valid_predictions)
        prediction_std = np.std(valid_predictions)
        
        return AggregationResult(
            method='simple_average',
            aggregated_prediction=avg_prediction,
            individual_predictions=predictions,
            metadata={
                'std_deviation': prediction_std,
                'valid_count': len(valid_predictions),
                'total_count': len(predictions)
            }
        )
    
    def probability_averaging(self, predictions: List[float], 
                            log_odds: bool = False, **kwargs) -> AggregationResult:
        """
        Probability averaging with optional log-odds transformation.
        
        Args:
            predictions: List of probability predictions [0, 1]
            log_odds: Whether to use log-odds averaging
            
        Returns:
            AggregationResult with averaged probability
        """
        
        if not predictions:
            raise ValueError("No predictions provided")
        
        # Filter valid probabilities
        valid_predictions = []
        for p in predictions:
            if isinstance(p, (int, float)) and 0 <= p <= 1 and not np.isnan(p):
                valid_predictions.append(p)
        
        if not valid_predictions:
            raise ValueError("No valid probability predictions found")
        
        if log_odds:
            # Log-odds averaging
            log_odds_values = []
            for p in valid_predictions:
                # Avoid log(0) and log(inf)
                p_clamped = np.clip(p, 1e-10, 1 - 1e-10)
                log_odds_values.append(np.log(p_clamped / (1 - p_clamped)))
            
            avg_log_odds = np.mean(log_odds_values)
            # Convert back to probability
            avg_probability = 1 / (1 + np.exp(-avg_log_odds))
            
            method_name = 'probability_averaging_log_odds'
        else:
            # Simple probability averaging
            avg_probability = np.mean(valid_predictions)
            method_name = 'probability_averaging'
        
        return AggregationResult(
            method=method_name,
            aggregated_prediction=avg_probability,
            individual_predictions=predictions,
            metadata={
                'log_odds_used': log_odds,
                'prediction_variance': np.var(valid_predictions),
                'valid_count': len(valid_predictions)
            }
        )
    
    def confidence_weighted_aggregation(self, predictions: List[float],
                                      confidence_scores: List[float],
                                      **kwargs) -> AggregationResult:
        """
        Confidence-weighted aggregation.
        
        Args:
            predictions: List of predictions
            confidence_scores: List of confidence scores for each prediction
            
        Returns:
            AggregationResult with confidence-weighted prediction
        """
        
        if not predictions or not confidence_scores:
            raise ValueError("Predictions and confidence scores required")
        
        if len(predictions) != len(confidence_scores):
            raise ValueError("Predictions and confidence scores must have same length")
        
        # Filter valid pairs
        valid_pairs = []
        for pred, conf in zip(predictions, confidence_scores):
            if (isinstance(pred, (int, float)) and isinstance(conf, (int, float)) and
                not np.isnan(pred) and not np.isnan(conf) and conf > 0):
                valid_pairs.append((pred, conf))
        
        if not valid_pairs:
            raise ValueError("No valid prediction-confidence pairs found")
        
        predictions_valid = [pair[0] for pair in valid_pairs]
        confidences_valid = [pair[1] for pair in valid_pairs]
        
        # Normalize confidence scores to weights
        total_confidence = sum(confidences_valid)
        weights = [conf / total_confidence for conf in confidences_valid]
        
        # Weighted average
        weighted_prediction = sum(pred * weight for pred, weight in zip(predictions_valid, weights))
        
        return AggregationResult(
            method='confidence_weighted',
            aggregated_prediction=weighted_prediction,
            individual_predictions=predictions,
            weights=weights,
            confidence_scores=confidence_scores,
            metadata={
                'total_confidence': total_confidence,
                'effective_sample_size': 1 / sum(w**2 for w in weights),
                'weight_distribution': {
                    'min': min(weights),
                    'max': max(weights),
                    'std': np.std(weights)
                }
            }
        )
    
    def variance_weighted_aggregation(self, predictions: List[float],
                                    prediction_variances: List[float],
                                    **kwargs) -> AggregationResult:
        """
        Inverse variance weighted aggregation.
        
        Args:
            predictions: List of predictions
            prediction_variances: List of prediction variances
            
        Returns:
            AggregationResult with variance-weighted prediction
        """
        
        if not predictions or not prediction_variances:
            raise ValueError("Predictions and variances required")
        
        # Filter valid pairs
        valid_pairs = []
        for pred, var in zip(predictions, prediction_variances):
            if (isinstance(pred, (int, float)) and isinstance(var, (int, float)) and
                not np.isnan(pred) and not np.isnan(var) and var > 0):
                valid_pairs.append((pred, var))
        
        if not valid_pairs:
            raise ValueError("No valid prediction-variance pairs found")
        
        predictions_valid = [pair[0] for pair in valid_pairs]
        variances_valid = [pair[1] for pair in valid_pairs]
        
        # Inverse variance weights
        inv_variances = [1 / var for var in variances_valid]
        total_inv_var = sum(inv_variances)
        weights = [inv_var / total_inv_var for inv_var in inv_variances]
        
        # Weighted average
        weighted_prediction = sum(pred * weight for pred, weight in zip(predictions_valid, weights))
        
        # Aggregated variance
        aggregated_variance = 1 / total_inv_var
        
        return AggregationResult(
            method='variance_weighted',
            aggregated_prediction=weighted_prediction,
            individual_predictions=predictions,
            weights=weights,
            metadata={
                'aggregated_variance': aggregated_variance,
                'aggregated_std': np.sqrt(aggregated_variance),
                'individual_variances': prediction_variances
            }
        )
    
    def performance_weighted_aggregation(self, predictions: List[float],
                                       historical_performance: List[float],
                                       **kwargs) -> AggregationResult:
        """
        Performance-weighted aggregation based on historical accuracy.
        
        Args:
            predictions: List of predictions
            historical_performance: List of historical accuracy scores
            
        Returns:
            AggregationResult with performance-weighted prediction
        """
        
        if not predictions or not historical_performance:
            raise ValueError("Predictions and performance scores required")
        
        # Filter valid pairs
        valid_pairs = []
        for pred, perf in zip(predictions, historical_performance):
            if (isinstance(pred, (int, float)) and isinstance(perf, (int, float)) and
                not np.isnan(pred) and not np.isnan(perf) and perf >= 0):
                valid_pairs.append((pred, perf))
        
        if not valid_pairs:
            raise ValueError("No valid prediction-performance pairs found")
        
        predictions_valid = [pair[0] for pair in valid_pairs]
        performance_valid = [pair[1] for pair in valid_pairs]
        
        # Performance-based weights
        total_performance = sum(performance_valid)
        if total_performance > 0:
            weights = [perf / total_performance for perf in performance_valid]
        else:
            # Equal weights if no performance differences
            weights = [1 / len(performance_valid)] * len(performance_valid)
        
        # Weighted average
        weighted_prediction = sum(pred * weight for pred, weight in zip(predictions_valid, weights))
        
        return AggregationResult(
            method='performance_weighted',
            aggregated_prediction=weighted_prediction,
            individual_predictions=predictions,
            weights=weights,
            metadata={
                'historical_performance': historical_performance,
                'performance_range': {
                    'min': min(performance_valid),
                    'max': max(performance_valid),
                    'mean': np.mean(performance_valid)
                }
            }
        )
    
    def trimmed_mean_aggregation(self, predictions: List[float],
                               trim_fraction: float = 0.1,
                               **kwargs) -> AggregationResult:
        """
        Trimmed mean aggregation (removes extreme values).
        
        Args:
            predictions: List of predictions
            trim_fraction: Fraction to trim from each end
            
        Returns:
            AggregationResult with trimmed mean
        """
        
        if not predictions:
            raise ValueError("No predictions provided")
        
        valid_predictions = [p for p in predictions if isinstance(p, (int, float)) and not np.isnan(p)]
        
        if len(valid_predictions) < 3:
            # Fall back to simple mean for small samples
            return self.simple_average(predictions)
        
        trimmed_mean = stats.trim_mean(valid_predictions, trim_fraction)
        
        # Calculate what was trimmed
        n_trimmed = int(len(valid_predictions) * trim_fraction)
        sorted_preds = sorted(valid_predictions)
        trimmed_values = sorted_preds[:n_trimmed] + sorted_preds[-n_trimmed:] if n_trimmed > 0 else []
        
        return AggregationResult(
            method='trimmed_mean',
            aggregated_prediction=trimmed_mean,
            individual_predictions=predictions,
            metadata={
                'trim_fraction': trim_fraction,
                'n_trimmed': n_trimmed * 2,
                'trimmed_values': trimmed_values,
                'original_range': (min(valid_predictions), max(valid_predictions))
            }
        )
    
    def median_aggregation(self, predictions: List[float], **kwargs) -> AggregationResult:
        """
        Median aggregation (robust to outliers).
        
        Args:
            predictions: List of predictions
            
        Returns:
            AggregationResult with median prediction
        """
        
        if not predictions:
            raise ValueError("No predictions provided")
        
        valid_predictions = [p for p in predictions if isinstance(p, (int, float)) and not np.isnan(p)]
        
        if not valid_predictions:
            raise ValueError("No valid predictions found")
        
        median_prediction = np.median(valid_predictions)
        mad = np.median(np.abs(np.array(valid_predictions) - median_prediction))  # Median absolute deviation
        
        return AggregationResult(
            method='median',
            aggregated_prediction=median_prediction,
            individual_predictions=predictions,
            metadata={
                'median_absolute_deviation': mad,
                'quartile_1': np.percentile(valid_predictions, 25),
                'quartile_3': np.percentile(valid_predictions, 75),
                'interquartile_range': np.percentile(valid_predictions, 75) - np.percentile(valid_predictions, 25)
            }
        )
    
    def aggregate_predictions(self, df: pd.DataFrame, 
                            prediction_column: str = 'prediction',
                            confidence_column: str = None,
                            model_column: str = 'model',
                            group_column: str = 'question_id',
                            methods: List[str] = None) -> pd.DataFrame:
        """
        Aggregate predictions across multiple models using various methods.
        
        Args:
            df: DataFrame with predictions
            prediction_column: Column containing predictions
            confidence_column: Column containing confidence scores (optional)
            model_column: Column identifying models
            group_column: Column to group by (e.g., question_id)
            methods: List of aggregation methods to use
            
        Returns:
            DataFrame with aggregated predictions
        """
        
        if methods is None:
            methods = ['simple_average', 'majority_voting', 'probability_averaging', 'median']
            if confidence_column:
                methods.append('confidence_weighted')
        
        # Validate columns
        required_cols = [prediction_column, model_column, group_column]
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing columns: {missing_cols}")
        
        results = []
        
        print(f"🔄 Aggregating predictions for {df[group_column].nunique()} groups...")
        
        # Process each group
        for group_id, group_df in df.groupby(group_column):
            
            # Extract predictions and metadata
            predictions = group_df[prediction_column].tolist()
            model_names = group_df[model_column].tolist()
            
            confidence_scores = None
            if confidence_column and confidence_column in df.columns:
                confidence_scores = group_df[confidence_column].tolist()
            
            # Apply each aggregation method
            group_results = {'group_id': group_id}
            
            for method in methods:
                if method in self.aggregation_methods:
                    try:
                        # Prepare arguments
                        agg_kwargs = {}
                        if method == 'confidence_weighted' and confidence_scores:
                            agg_kwargs['confidence_scores'] = confidence_scores
                        
                        # Apply aggregation
                        agg_result = self.aggregation_methods[method](predictions, **agg_kwargs)
                        
                        # Store results
                        group_results[f'{method}_prediction'] = agg_result.aggregated_prediction
                        group_results[f'{method}_metadata'] = agg_result.metadata
                        
                        if agg_result.weights:
                            group_results[f'{method}_weights'] = agg_result.weights
                        
                    except Exception as e:
                        print(f"⚠️  Method {method} failed for group {group_id}: {e}")
                        group_results[f'{method}_prediction'] = np.nan
                        group_results[f'{method}_metadata'] = {'error': str(e)}
            
            # Add individual model info
            group_results['individual_predictions'] = predictions
            group_results['model_names'] = model_names
            group_results['n_models'] = len(predictions)
            
            if confidence_scores:
                group_results['confidence_scores'] = confidence_scores
            
            results.append(group_results)
        
        result_df = pd.DataFrame(results)
        
        print(f"✅ Aggregation completed for {len(result_df)} groups using {len(methods)} methods")
        
        return result_df


def calculate_ensemble_diversity(predictions_matrix: np.ndarray) -> Dict[str, float]:
    """
    Calculate diversity metrics for ensemble predictions.
    
    Args:
        predictions_matrix: Matrix of predictions (questions x models)
        
    Returns:
        Dictionary with diversity metrics
    """
    
    diversity_metrics = {}
    
    # Pairwise correlation-based diversity
    correlations = np.corrcoef(predictions_matrix.T)  # Model correlations
    mean_correlation = np.mean(correlations[np.triu_indices_from(correlations, k=1)])
    diversity_metrics['mean_pairwise_correlation'] = mean_correlation
    diversity_metrics['correlation_diversity'] = 1 - mean_correlation
    
    # Disagreement-based diversity
    disagreements = []
    n_models = predictions_matrix.shape[1]
    
    for i in range(predictions_matrix.shape[0]):  # For each question
        preds = predictions_matrix[i, :]
        # Calculate variance as disagreement measure
        disagreements.append(np.var(preds))
    
    diversity_metrics['mean_disagreement'] = np.mean(disagreements)
    diversity_metrics['disagreement_std'] = np.std(disagreements)
    
    # Range-based diversity
    ranges = []
    for i in range(predictions_matrix.shape[0]):
        preds = predictions_matrix[i, :]
        ranges.append(np.max(preds) - np.min(preds))
    
    diversity_metrics['mean_prediction_range'] = np.mean(ranges)
    
    # Entropy-based diversity (for discrete predictions)
    entropies = []
    for i in range(predictions_matrix.shape[0]):
        preds = predictions_matrix[i, :]
        # Discretize predictions for entropy calculation
        hist, _ = np.histogram(preds, bins=10)
        hist = hist + 1e-10  # Avoid log(0)
        prob = hist / np.sum(hist)
        entropy = -np.sum(prob * np.log(prob))
        entropies.append(entropy)
    
    diversity_metrics['mean_prediction_entropy'] = np.mean(entropies)
    
    return diversity_metrics


def main():
    """Main function for testing wisdom of crowds aggregation."""
    
    # Create sample data
    np.random.seed(42)
    
    # Simulate predictions from different models
    n_questions = 50
    models = ['DeepSeek-R1', 'Llama-3.3-70B', 'Llama-4-Scout-17B', 'GPT-4']
    
    sample_data = []
    
    for q_id in range(n_questions):
        # True probability for this question (unknown in practice)
        true_prob = np.random.beta(2, 2)  # Beta distribution for realistic probabilities
        
        for model in models:
            # Each model has some bias and noise
            model_bias = np.random.normal(0, 0.1)
            model_noise = np.random.normal(0, 0.15)
            
            # Model prediction with bias and noise
            raw_pred = true_prob + model_bias + model_noise
            prediction = np.clip(raw_pred, 0.01, 0.99)  # Keep in valid probability range
            
            # Confidence score (higher for better models, varies by question)
            base_confidence = 0.7 + np.random.normal(0, 0.1)
            if model in ['GPT-4', 'Llama-3.3-70B']:
                base_confidence += 0.1  # Better models are more confident
            
            confidence = np.clip(base_confidence, 0.1, 1.0)
            
            sample_data.append({
                'question_id': f'Q{q_id:03d}',
                'model': model,
                'prediction': prediction,
                'confidence': confidence,
                'true_probability': true_prob  # For evaluation
            })
    
    df = pd.DataFrame(sample_data)
    
    print("🧪 Testing Wisdom of Crowds Aggregation")
    print("=" * 50)
    print(f"Sample data: {len(df)} predictions from {len(models)} models")
    print(f"Questions: {df['question_id'].nunique()}")
    
    # Test aggregation
    aggregator = WisdomOfCrowdsAggregator()
    
    # Run aggregation
    aggregated_df = aggregator.aggregate_predictions(
        df, 
        prediction_column='prediction',
        confidence_column='confidence',
        methods=['simple_average', 'probability_averaging', 'confidence_weighted', 
                'median', 'majority_voting']
    )
    
    print(f"\n📊 Aggregation Results:")
    print(f"Groups processed: {len(aggregated_df)}")
    
    # Show sample results
    for i, row in aggregated_df.head(3).iterrows():
        print(f"\nQuestion {row['group_id']}:")
        print(f"  Individual predictions: {[f'{p:.3f}' for p in row['individual_predictions']]}")
        print(f"  Simple average: {row['simple_average_prediction']:.3f}")
        print(f"  Confidence weighted: {row['confidence_weighted_prediction']:.3f}")
        print(f"  Median: {row['median_prediction']:.3f}")
    
    # Calculate diversity
    pred_matrix = df.pivot(index='question_id', columns='model', values='prediction').values
    diversity = calculate_ensemble_diversity(pred_matrix)
    
    print(f"\n🌐 Ensemble Diversity Metrics:")
    for metric, value in diversity.items():
        print(f"  {metric.replace('_', ' ').title()}: {value:.4f}")
    
    print("\n✅ Wisdom of crowds aggregation test completed!")


if __name__ == "__main__":
    main()
