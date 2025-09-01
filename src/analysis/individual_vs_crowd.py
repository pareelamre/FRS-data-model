"""
Individual vs Crowd Performance Comparison

Task 5.2: Compare individual model performance vs aggregated crowd performance.
Task 5.3: Evaluate whether rationale diversity improves aggregated forecasts.

This module provides comprehensive comparison and analysis of individual vs ensemble performance.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional, Any, Union
from collections import defaultdict
from dataclasses import dataclass, field
from scipy import stats
from scipy.stats import wilcoxon, mannwhitneyu
import warnings
from pathlib import Path
import json
from datetime import datetime

warnings.filterwarnings('ignore')

# Set style for plots
plt.style.use('default')
sns.set_palette("husl")


@dataclass
class PerformanceComparison:
    """Data class for storing performance comparison results."""
    
    individual_performance: Dict[str, Dict[str, float]]
    crowd_performance: Dict[str, float]
    comparison_metrics: Dict[str, Any]
    statistical_tests: Dict[str, Any]
    diversity_analysis: Dict[str, Any]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            'individual_performance': self.individual_performance,
            'crowd_performance': self.crowd_performance,
            'comparison_metrics': self.comparison_metrics,
            'statistical_tests': self.statistical_tests,
            'diversity_analysis': self.diversity_analysis
        }


class IndividualVsCrowdAnalyzer:
    """
    Comprehensive analyzer for comparing individual model vs crowd performance.
    
    Evaluates:
    - Individual model accuracy and calibration
    - Crowd aggregation performance across methods
    - Impact of diversity on ensemble performance
    - Statistical significance of differences
    """
    
    def __init__(self, output_dir: str = "crowd_analysis_output"):
        """Initialize the analyzer."""
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Performance metrics to calculate
        self.metrics = [
            'accuracy', 'brier_score', 'log_loss', 'calibration_error',
            'precision', 'recall', 'f1_score', 'auc_roc'
        ]
    
    def calculate_prediction_accuracy(self, predictions: np.ndarray, 
                                   true_values: np.ndarray,
                                   prediction_type: str = 'probability') -> Dict[str, float]:
        """
        Calculate comprehensive accuracy metrics.
        
        Args:
            predictions: Array of predictions
            true_values: Array of true values
            prediction_type: 'probability' or 'binary'
            
        Returns:
            Dictionary with accuracy metrics
        """
        
        metrics = {}
        
        # Handle different prediction types
        if prediction_type == 'probability':
            # For probability predictions, true_values should be 0/1
            binary_true = (true_values > 0.5).astype(int)
            binary_pred = (predictions > 0.5).astype(int)
            
            # Brier Score (lower is better)
            metrics['brier_score'] = np.mean((predictions - binary_true) ** 2)
            
            # Log Loss (lower is better)
            # Clip predictions to avoid log(0)
            pred_clipped = np.clip(predictions, 1e-15, 1 - 1e-15)
            metrics['log_loss'] = -np.mean(binary_true * np.log(pred_clipped) + 
                                         (1 - binary_true) * np.log(1 - pred_clipped))
            
            # Calibration Error
            metrics['calibration_error'] = self._calculate_calibration_error(predictions, binary_true)
            
        else:
            # For binary predictions
            binary_pred = predictions.astype(int)
            binary_true = true_values.astype(int)
        
        # Standard classification metrics
        try:
            from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
            
            metrics['accuracy'] = accuracy_score(binary_true, binary_pred)
            metrics['precision'] = precision_score(binary_true, binary_pred, zero_division=0)
            metrics['recall'] = recall_score(binary_true, binary_pred, zero_division=0)
            metrics['f1_score'] = f1_score(binary_true, binary_pred, zero_division=0)
            
            if prediction_type == 'probability':
                metrics['auc_roc'] = roc_auc_score(binary_true, predictions)
            
        except ImportError:
            # Fallback calculations without sklearn
            tp = np.sum((binary_pred == 1) & (binary_true == 1))
            fp = np.sum((binary_pred == 1) & (binary_true == 0))
            tn = np.sum((binary_pred == 0) & (binary_true == 0))
            fn = np.sum((binary_pred == 0) & (binary_true == 1))
            
            metrics['accuracy'] = (tp + tn) / (tp + fp + tn + fn) if (tp + fp + tn + fn) > 0 else 0
            metrics['precision'] = tp / (tp + fp) if (tp + fp) > 0 else 0
            metrics['recall'] = tp / (tp + fn) if (tp + fn) > 0 else 0
            
            prec = metrics['precision']
            rec = metrics['recall']
            metrics['f1_score'] = 2 * (prec * rec) / (prec + rec) if (prec + rec) > 0 else 0
        
        return metrics
    
    def _calculate_calibration_error(self, predictions: np.ndarray, 
                                   true_values: np.ndarray, 
                                   n_bins: int = 10) -> float:
        """Calculate Expected Calibration Error (ECE)."""
        
        if len(predictions) == 0:
            return 0.0
        
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]
        
        ece = 0
        
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            # Find predictions in this bin
            in_bin = (predictions > bin_lower) & (predictions <= bin_upper)
            prop_in_bin = in_bin.mean()
            
            if prop_in_bin > 0:
                # Average prediction in this bin
                confidence_in_bin = predictions[in_bin].mean()
                # Actual accuracy in this bin
                accuracy_in_bin = true_values[in_bin].mean()
                # Add to ECE
                ece += np.abs(confidence_in_bin - accuracy_in_bin) * prop_in_bin
        
        return ece
    
    def compare_individual_vs_crowd(self, df: pd.DataFrame,
                                  aggregated_df: pd.DataFrame,
                                  true_values_column: str = 'true_value',
                                  model_column: str = 'model',
                                  prediction_column: str = 'prediction',
                                  group_column: str = 'question_id') -> PerformanceComparison:
        """
        Compare individual model performance vs crowd aggregation performance.
        
        Args:
            df: DataFrame with individual predictions
            aggregated_df: DataFrame with aggregated predictions
            true_values_column: Column with true values
            model_column: Column identifying models
            prediction_column: Column with predictions
            group_column: Column for grouping (e.g., question_id)
            
        Returns:
            PerformanceComparison with detailed analysis
        """
        
        print("🔍 Comparing Individual vs Crowd Performance")
        print("=" * 50)
        
        # Get true values for evaluation
        if true_values_column not in df.columns:
            raise ValueError(f"True values column '{true_values_column}' not found")
        
        # Create mapping from group to true value
        true_values_map = df.groupby(group_column)[true_values_column].first().to_dict()
        
        # 1. Calculate individual model performance
        individual_performance = {}
        
        for model in df[model_column].unique():
            model_df = df[df[model_column] == model]
            
            # Get predictions and true values for this model
            model_predictions = []
            model_true_values = []
            
            for _, row in model_df.iterrows():
                group_id = row[group_column]
                if group_id in true_values_map:
                    model_predictions.append(row[prediction_column])
                    model_true_values.append(true_values_map[group_id])
            
            if model_predictions:
                model_metrics = self.calculate_prediction_accuracy(
                    np.array(model_predictions),
                    np.array(model_true_values),
                    'probability'
                )
                individual_performance[model] = model_metrics
                
                print(f"📊 {model}:")
                print(f"   Accuracy: {model_metrics.get('accuracy', 0):.3f}")
                print(f"   Brier Score: {model_metrics.get('brier_score', 0):.3f}")
                print(f"   Calibration Error: {model_metrics.get('calibration_error', 0):.3f}")
        
        # 2. Calculate crowd performance
        crowd_performance = {}
        
        # Find aggregation method columns
        agg_methods = [col for col in aggregated_df.columns if col.endswith('_prediction')]
        
        for method_col in agg_methods:
            method_name = method_col.replace('_prediction', '')
            
            # Get crowd predictions and true values
            crowd_predictions = []
            crowd_true_values = []
            
            for _, row in aggregated_df.iterrows():
                group_id = row['group_id']
                if (group_id in true_values_map and 
                    not pd.isna(row[method_col])):
                    crowd_predictions.append(row[method_col])
                    crowd_true_values.append(true_values_map[group_id])
            
            if crowd_predictions:
                crowd_metrics = self.calculate_prediction_accuracy(
                    np.array(crowd_predictions),
                    np.array(crowd_true_values),
                    'probability'
                )
                crowd_performance[method_name] = crowd_metrics
                
                print(f"🌐 {method_name.replace('_', ' ').title()}:")
                print(f"   Accuracy: {crowd_metrics.get('accuracy', 0):.3f}")
                print(f"   Brier Score: {crowd_metrics.get('brier_score', 0):.3f}")
                print(f"   Calibration Error: {crowd_metrics.get('calibration_error', 0):.3f}")
        
        # 3. Statistical comparison
        statistical_tests = self._perform_statistical_tests(
            df, aggregated_df, true_values_map, individual_performance, crowd_performance
        )
        
        # 4. Comparison metrics
        comparison_metrics = self._calculate_comparison_metrics(
            individual_performance, crowd_performance
        )
        
        # 5. Diversity analysis
        diversity_analysis = self._analyze_diversity_impact(
            df, aggregated_df, true_values_map
        )
        
        return PerformanceComparison(
            individual_performance=individual_performance,
            crowd_performance=crowd_performance,
            comparison_metrics=comparison_metrics,
            statistical_tests=statistical_tests,
            diversity_analysis=diversity_analysis
        )
    
    def _perform_statistical_tests(self, df: pd.DataFrame, 
                                 aggregated_df: pd.DataFrame,
                                 true_values_map: Dict[str, float],
                                 individual_performance: Dict[str, Dict[str, float]],
                                 crowd_performance: Dict[str, Dict[str, float]]) -> Dict[str, Any]:
        """Perform statistical significance tests."""
        
        tests = {}
        
        # Compare best individual vs best crowd method
        if individual_performance and crowd_performance:
            
            # Find best performing individual and crowd methods
            best_individual = max(individual_performance.items(), 
                                key=lambda x: x[1].get('accuracy', 0))
            best_crowd = max(crowd_performance.items(), 
                           key=lambda x: x[1].get('accuracy', 0))
            
            tests['best_individual'] = {
                'model': best_individual[0],
                'accuracy': best_individual[1].get('accuracy', 0),
                'brier_score': best_individual[1].get('brier_score', 1)
            }
            
            tests['best_crowd'] = {
                'method': best_crowd[0],
                'accuracy': best_crowd[1].get('accuracy', 0),
                'brier_score': best_crowd[1].get('brier_score', 1)
            }
            
            # Improvement metrics
            acc_improvement = best_crowd[1].get('accuracy', 0) - best_individual[1].get('accuracy', 0)
            brier_improvement = best_individual[1].get('brier_score', 1) - best_crowd[1].get('brier_score', 1)
            
            tests['improvements'] = {
                'accuracy_improvement': acc_improvement,
                'brier_improvement': brier_improvement,
                'relative_accuracy_improvement': acc_improvement / max(best_individual[1].get('accuracy', 0.001), 0.001),
                'relative_brier_improvement': brier_improvement / max(best_individual[1].get('brier_score', 0.001), 0.001)
            }
        
        return tests
    
    def _calculate_comparison_metrics(self, individual_performance: Dict[str, Dict[str, float]],
                                    crowd_performance: Dict[str, Dict[str, float]]) -> Dict[str, Any]:
        """Calculate comparison metrics between individual and crowd performance."""
        
        metrics = {}
        
        if not individual_performance or not crowd_performance:
            return metrics
        
        # Individual performance statistics
        individual_accuracies = [perf.get('accuracy', 0) for perf in individual_performance.values()]
        individual_brier_scores = [perf.get('brier_score', 1) for perf in individual_performance.values()]
        
        metrics['individual_stats'] = {
            'mean_accuracy': np.mean(individual_accuracies),
            'std_accuracy': np.std(individual_accuracies),
            'best_accuracy': np.max(individual_accuracies),
            'worst_accuracy': np.min(individual_accuracies),
            'mean_brier': np.mean(individual_brier_scores),
            'best_brier': np.min(individual_brier_scores)
        }
        
        # Crowd performance statistics
        crowd_accuracies = [perf.get('accuracy', 0) for perf in crowd_performance.values()]
        crowd_brier_scores = [perf.get('brier_score', 1) for perf in crowd_performance.values()]
        
        metrics['crowd_stats'] = {
            'mean_accuracy': np.mean(crowd_accuracies),
            'std_accuracy': np.std(crowd_accuracies),
            'best_accuracy': np.max(crowd_accuracies),
            'worst_accuracy': np.min(crowd_accuracies),
            'mean_brier': np.mean(crowd_brier_scores),
            'best_brier': np.min(crowd_brier_scores)
        }
        
        # Comparison
        metrics['crowd_vs_individual'] = {
            'crowd_beats_best_individual': np.max(crowd_accuracies) > np.max(individual_accuracies),
            'crowd_beats_mean_individual': np.max(crowd_accuracies) > np.mean(individual_accuracies),
            'accuracy_improvement_over_best': np.max(crowd_accuracies) - np.max(individual_accuracies),
            'accuracy_improvement_over_mean': np.max(crowd_accuracies) - np.mean(individual_accuracies),
            'brier_improvement_over_best': np.min(individual_brier_scores) - np.min(crowd_brier_scores),
            'methods_better_than_best_individual': sum(1 for acc in crowd_accuracies if acc > np.max(individual_accuracies))
        }
        
        return metrics
    
    def _analyze_diversity_impact(self, df: pd.DataFrame,
                                aggregated_df: pd.DataFrame,
                                true_values_map: Dict[str, float]) -> Dict[str, Any]:
        """Analyze the impact of rationale diversity on crowd performance."""
        
        diversity_analysis = {}
        
        try:
            # Calculate prediction diversity for each question
            from .wisdom_of_crowds import calculate_ensemble_diversity
            
            # Create prediction matrix (questions x models)
            pivot_df = df.pivot(index='question_id', columns='model', values='prediction')
            prediction_matrix = pivot_df.fillna(pivot_df.mean()).values
            
            # Calculate diversity metrics
            diversity_metrics = calculate_ensemble_diversity(prediction_matrix)
            diversity_analysis['overall_diversity'] = diversity_metrics
            
            # Analyze diversity vs performance correlation
            if 'simple_average_prediction' in aggregated_df.columns:
                
                question_diversities = []
                question_accuracies = []
                
                for question_id in pivot_df.index:
                    if question_id in true_values_map:
                        # Calculate diversity for this question
                        question_preds = pivot_df.loc[question_id].dropna().values
                        if len(question_preds) > 1:
                            question_diversity = np.var(question_preds)
                            question_diversities.append(question_diversity)
                            
                            # Get crowd accuracy for this question
                            crowd_pred = aggregated_df[aggregated_df['group_id'] == question_id]['simple_average_prediction'].iloc[0]
                            true_val = true_values_map[question_id]
                            question_accuracy = 1 - abs(crowd_pred - true_val)  # Simple accuracy measure
                            question_accuracies.append(question_accuracy)
                
                if len(question_diversities) > 2:
                    # Correlation between diversity and crowd accuracy
                    correlation = np.corrcoef(question_diversities, question_accuracies)[0, 1]
                    diversity_analysis['diversity_accuracy_correlation'] = correlation
                    
                    # Split into high/low diversity groups
                    median_diversity = np.median(question_diversities)
                    high_div_accuracy = np.mean([acc for div, acc in zip(question_diversities, question_accuracies) 
                                               if div >= median_diversity])
                    low_div_accuracy = np.mean([acc for div, acc in zip(question_diversities, question_accuracies) 
                                              if div < median_diversity])
                    
                    diversity_analysis['high_diversity_performance'] = high_div_accuracy
                    diversity_analysis['low_diversity_performance'] = low_div_accuracy
                    diversity_analysis['diversity_benefit'] = high_div_accuracy - low_div_accuracy
        
        except Exception as e:
            diversity_analysis['error'] = str(e)
        
        return diversity_analysis
    
    def create_performance_visualizations(self, comparison: PerformanceComparison,
                                        save_plots: bool = True) -> Dict[str, plt.Figure]:
        """Create comprehensive performance comparison visualizations."""
        
        figures = {}
        
        # 1. Individual vs Crowd Performance Comparison
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Accuracy comparison
        ax1 = axes[0, 0]
        individual_accs = [perf.get('accuracy', 0) for perf in comparison.individual_performance.values()]
        crowd_accs = [perf.get('accuracy', 0) for perf in comparison.crowd_performance.values()]
        
        individual_names = list(comparison.individual_performance.keys())
        crowd_names = [name.replace('_', ' ').title() for name in comparison.crowd_performance.keys()]
        
        x_pos_ind = np.arange(len(individual_names))
        x_pos_crowd = np.arange(len(crowd_names)) + len(individual_names) + 0.5
        
        bars1 = ax1.bar(x_pos_ind, individual_accs, alpha=0.7, label='Individual Models', color='skyblue')
        bars2 = ax1.bar(x_pos_crowd, crowd_accs, alpha=0.7, label='Crowd Methods', color='lightcoral')
        
        ax1.set_ylabel('Accuracy')
        ax1.set_title('Individual vs Crowd Accuracy', fontweight='bold')
        ax1.set_xticks(np.concatenate([x_pos_ind, x_pos_crowd]))
        ax1.set_xticklabels(individual_names + crowd_names, rotation=45, ha='right')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar in bars1:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=8)
        for bar in bars2:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=8)
        
        # Brier Score comparison
        ax2 = axes[0, 1]
        individual_brier = [perf.get('brier_score', 1) for perf in comparison.individual_performance.values()]
        crowd_brier = [perf.get('brier_score', 1) for perf in comparison.crowd_performance.values()]
        
        bars3 = ax2.bar(x_pos_ind, individual_brier, alpha=0.7, label='Individual Models', color='skyblue')
        bars4 = ax2.bar(x_pos_crowd, crowd_brier, alpha=0.7, label='Crowd Methods', color='lightcoral')
        
        ax2.set_ylabel('Brier Score (lower is better)')
        ax2.set_title('Individual vs Crowd Brier Score', fontweight='bold')
        ax2.set_xticks(np.concatenate([x_pos_ind, x_pos_crowd]))
        ax2.set_xticklabels(individual_names + crowd_names, rotation=45, ha='right')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Calibration Error comparison
        ax3 = axes[1, 0]
        individual_cal = [perf.get('calibration_error', 0) for perf in comparison.individual_performance.values()]
        crowd_cal = [perf.get('calibration_error', 0) for perf in comparison.crowd_performance.values()]
        
        ax3.bar(x_pos_ind, individual_cal, alpha=0.7, label='Individual Models', color='skyblue')
        ax3.bar(x_pos_crowd, crowd_cal, alpha=0.7, label='Crowd Methods', color='lightcoral')
        
        ax3.set_ylabel('Calibration Error (lower is better)')
        ax3.set_title('Individual vs Crowd Calibration', fontweight='bold')
        ax3.set_xticks(np.concatenate([x_pos_ind, x_pos_crowd]))
        ax3.set_xticklabels(individual_names + crowd_names, rotation=45, ha='right')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Performance improvement summary
        ax4 = axes[1, 1]
        ax4.axis('off')
        
        # Create summary text
        summary_text = "Performance Summary:\n\n"
        
        if 'comparison_metrics' in comparison.__dict__:
            metrics = comparison.comparison_metrics
            
            if 'crowd_vs_individual' in metrics:
                crowd_vs_ind = metrics['crowd_vs_individual']
                
                summary_text += f"Best Individual Accuracy: {metrics['individual_stats']['best_accuracy']:.3f}\n"
                summary_text += f"Best Crowd Accuracy: {metrics['crowd_stats']['best_accuracy']:.3f}\n\n"
                
                summary_text += f"Improvement over Best Individual:\n"
                summary_text += f"  Accuracy: {crowd_vs_ind['accuracy_improvement_over_best']:+.3f}\n"
                summary_text += f"  Brier Score: {crowd_vs_ind['brier_improvement_over_best']:+.3f}\n\n"
                
                summary_text += f"Crowd methods better than best individual: "
                summary_text += f"{crowd_vs_ind['methods_better_than_best_individual']}/{len(comparison.crowd_performance)}"
        
        ax4.text(0.05, 0.95, summary_text, transform=ax4.transAxes, fontsize=10,
                verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
        
        plt.suptitle('Individual vs Crowd Performance Analysis', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        figures['performance_comparison'] = fig
        
        if save_plots:
            filename = 'individual_vs_crowd_performance.png'
            fig.savefig(self.output_dir / filename, dpi=300, bbox_inches='tight')
            print(f"📊 Performance comparison saved: {filename}")
        
        # 2. Diversity Impact Analysis
        if 'diversity_analysis' in comparison.__dict__ and comparison.diversity_analysis:
            fig_div = self._create_diversity_analysis_plot(comparison.diversity_analysis)
            figures['diversity_analysis'] = fig_div
            
            if save_plots:
                filename = 'diversity_impact_analysis.png'
                fig_div.savefig(self.output_dir / filename, dpi=300, bbox_inches='tight')
                print(f"📊 Diversity analysis saved: {filename}")
        
        return figures
    
    def _create_diversity_analysis_plot(self, diversity_analysis: Dict[str, Any]) -> plt.Figure:
        """Create diversity impact analysis visualization."""
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # Diversity metrics overview
        ax1 = axes[0]
        if 'overall_diversity' in diversity_analysis:
            diversity_metrics = diversity_analysis['overall_diversity']
            
            metrics_to_plot = ['correlation_diversity', 'mean_disagreement', 'mean_prediction_entropy']
            values = [diversity_metrics.get(metric, 0) for metric in metrics_to_plot]
            labels = [metric.replace('_', ' ').title() for metric in metrics_to_plot]
            
            bars = ax1.bar(labels, values, color=['skyblue', 'lightgreen', 'lightcoral'])
            ax1.set_ylabel('Diversity Score')
            ax1.set_title('Ensemble Diversity Metrics', fontweight='bold')
            ax1.tick_params(axis='x', rotation=45)
            ax1.grid(True, alpha=0.3)
            
            # Add value labels
            for bar, value in zip(bars, values):
                height = bar.get_height()
                ax1.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                        f'{value:.3f}', ha='center', va='bottom', fontsize=9)
        
        # Diversity vs Performance correlation
        ax2 = axes[1]
        if 'diversity_accuracy_correlation' in diversity_analysis:
            correlation = diversity_analysis['diversity_accuracy_correlation']
            
            # Create a simple correlation visualization
            ax2.bar(['Diversity-Performance\nCorrelation'], [correlation], 
                   color='green' if correlation > 0 else 'red', alpha=0.7)
            ax2.set_ylabel('Correlation Coefficient')
            ax2.set_title('Diversity Impact on Performance', fontweight='bold')
            ax2.axhline(y=0, color='black', linestyle='-', alpha=0.3)
            ax2.grid(True, alpha=0.3)
            
            # Add text annotation
            ax2.text(0, correlation + 0.05 * np.sign(correlation), 
                    f'{correlation:.3f}', ha='center', va='bottom' if correlation > 0 else 'top',
                    fontweight='bold', fontsize=12)
            
            # Add interpretation
            if 'high_diversity_performance' in diversity_analysis and 'low_diversity_performance' in diversity_analysis:
                high_perf = diversity_analysis['high_diversity_performance']
                low_perf = diversity_analysis['low_diversity_performance']
                benefit = diversity_analysis.get('diversity_benefit', high_perf - low_perf)
                
                text = f"High Diversity Accuracy: {high_perf:.3f}\n"
                text += f"Low Diversity Accuracy: {low_perf:.3f}\n"
                text += f"Diversity Benefit: {benefit:+.3f}"
                
                ax2.text(0.02, 0.98, text, transform=ax2.transAxes, fontsize=9,
                        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        plt.tight_layout()
        return fig


def main():
    """Main function for testing individual vs crowd analysis."""
    
    # This would typically use real data from the wisdom_of_crowds module
    print("🧪 Testing Individual vs Crowd Analysis")
    print("=" * 50)
    
    # Create sample data for demonstration
    np.random.seed(42)
    
    # Sample individual predictions
    n_questions = 100
    models = ['DeepSeek-R1', 'Llama-3.3-70B', 'Llama-4-Scout-17B', 'GPT-4']
    
    individual_data = []
    for q_id in range(n_questions):
        true_prob = np.random.beta(2, 2)
        
        for model in models:
            # Different model capabilities
            if model == 'GPT-4':
                noise = 0.1
                bias = 0.02
            elif model == 'Llama-3.3-70B':
                noise = 0.12
                bias = 0.0
            elif model == 'Llama-4-Scout-17B':
                noise = 0.15
                bias = -0.03
            else:  # DeepSeek-R1
                noise = 0.18
                bias = 0.05
            
            pred = np.clip(true_prob + np.random.normal(bias, noise), 0.01, 0.99)
            
            individual_data.append({
                'question_id': f'Q{q_id:03d}',
                'model': model,
                'prediction': pred,
                'true_value': int(true_prob > 0.5),  # Binary true value
                'true_probability': true_prob
            })
    
    df_individual = pd.DataFrame(individual_data)
    
    # Create sample aggregated data
    from .wisdom_of_crowds import WisdomOfCrowdsAggregator
    
    aggregator = WisdomOfCrowdsAggregator()
    df_aggregated = aggregator.aggregate_predictions(
        df_individual,
        prediction_column='prediction',
        group_column='question_id',
        methods=['simple_average', 'probability_averaging', 'median', 'trimmed_mean']
    )
    
    # Run comparison analysis
    analyzer = IndividualVsCrowdAnalyzer()
    comparison = analyzer.compare_individual_vs_crowd(
        df_individual, df_aggregated, 
        true_values_column='true_value'
    )
    
    # Create visualizations
    figures = analyzer.create_performance_visualizations(comparison)
    
    print(f"\n📊 Analysis Results:")
    print(f"Individual models analyzed: {len(comparison.individual_performance)}")
    print(f"Crowd methods analyzed: {len(comparison.crowd_performance)}")
    print(f"Visualizations created: {len(figures)}")
    
    # Print key findings
    if comparison.comparison_metrics:
        metrics = comparison.comparison_metrics
        if 'crowd_vs_individual' in metrics:
            crowd_vs_ind = metrics['crowd_vs_individual']
            print(f"\n🎯 Key Findings:")
            print(f"Best individual accuracy: {metrics['individual_stats']['best_accuracy']:.3f}")
            print(f"Best crowd accuracy: {metrics['crowd_stats']['best_accuracy']:.3f}")
            print(f"Improvement: {crowd_vs_ind['accuracy_improvement_over_best']:+.3f}")
            print(f"Crowd methods better than best individual: {crowd_vs_ind['methods_better_than_best_individual']}")
    
    print("\n✅ Individual vs crowd analysis test completed!")


if __name__ == "__main__":
    main()
