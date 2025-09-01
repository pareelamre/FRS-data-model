"""
Task 5: Complete Crowds vs Individual Models Analysis

This script integrates all Task 5 components:
- Task 5.1: Wisdom of Crowds aggregation strategies
- Task 5.2: Individual vs aggregated crowd performance comparison  
- Task 5.3: Rationale diversity impact on aggregated forecasts

Provides comprehensive analysis of crowd intelligence in forecasting.
"""

import os
import sys
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Any
from datetime import datetime
from pathlib import Path
import warnings

# Add src directory to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

# Import our analysis modules
from analysis.wisdom_of_crowds import WisdomOfCrowdsAggregator, calculate_ensemble_diversity
from analysis.individual_vs_crowd import IndividualVsCrowdAnalyzer

warnings.filterwarnings('ignore')


class ComprehensiveCrowdAnalyzer:
    """
    Complete crowd intelligence analysis framework for Task 5.
    
    Integrates aggregation strategies, performance comparison, and diversity analysis
    to provide comprehensive insights into wisdom of crowds in forecasting.
    """
    
    def __init__(self, output_dir: str = "crowd_analysis_output"):
        """
        Initialize the comprehensive crowd analyzer.
        
        Args:
            output_dir: Directory for saving outputs
        """
        
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Initialize component analyzers
        self.crowd_aggregator = WisdomOfCrowdsAggregator()
        self.performance_analyzer = IndividualVsCrowdAnalyzer(
            output_dir=str(self.output_dir / "visualizations")
        )
        
        print(f"🚀 Comprehensive Crowd Analyzer initialized")
        print(f"Output directory: {self.output_dir}")
    
    def analyze_complete_dataset(self, df: pd.DataFrame,
                               prediction_column: str = 'prediction',
                               confidence_column: str = 'confidence',
                               model_column: str = 'model',
                               group_column: str = 'question_id',
                               true_values_column: str = 'true_value') -> Dict[str, Any]:
        """
        Run complete crowd intelligence analysis on dataset.
        
        Args:
            df: DataFrame with prediction data
            prediction_column: Column containing predictions
            confidence_column: Column containing confidence scores (optional)
            model_column: Column identifying models
            group_column: Column to group by (e.g., question_id)
            true_values_column: Column with true values for evaluation
            
        Returns:
            Dictionary with all analysis results
        """
        
        print("🔬 Starting Complete Crowd Intelligence Analysis")
        print("=" * 60)
        print(f"Dataset size: {len(df)} predictions")
        print(f"Models: {df[model_column].nunique()}")
        print(f"Questions: {df[group_column].nunique()}")
        
        results = {}
        
        # Task 5.1: Implement aggregation strategies
        print("\n📊 Task 5.1: Implementing Wisdom of Crowds Aggregation...")
        
        aggregation_methods = ['majority_voting', 'simple_average', 'probability_averaging', 
                             'median_aggregation', 'trimmed_mean']
        
        if confidence_column and confidence_column in df.columns:
            aggregation_methods.append('confidence_weighted')
        
        aggregated_df = self.crowd_aggregator.aggregate_predictions(
            df,
            prediction_column=prediction_column,
            confidence_column=confidence_column,
            model_column=model_column,
            group_column=group_column,
            methods=aggregation_methods
        )
        
        results['aggregated_predictions'] = aggregated_df
        results['aggregation_methods'] = aggregation_methods
        
        # Task 5.2: Compare individual vs crowd performance
        print("\n🏆 Task 5.2: Comparing Individual vs Crowd Performance...")
        
        performance_comparison = self.performance_analyzer.compare_individual_vs_crowd(
            df, aggregated_df,
            true_values_column=true_values_column,
            model_column=model_column,
            prediction_column=prediction_column,
            group_column=group_column
        )
        
        results['performance_comparison'] = performance_comparison
        
        # Task 5.3: Evaluate rationale diversity impact
        print("\n🌐 Task 5.3: Analyzing Rationale Diversity Impact...")
        
        diversity_analysis = self._analyze_rationale_diversity_impact(df, aggregated_df)
        results['diversity_analysis'] = diversity_analysis
        
        # Generate comprehensive visualizations
        visualization_results = self._create_comprehensive_visualizations(results)
        results['visualizations'] = visualization_results
        
        # Save intermediate results
        self._save_results(results)
        
        return results
    
    def _analyze_rationale_diversity_impact(self, df: pd.DataFrame,
                                          aggregated_df: pd.DataFrame) -> Dict[str, Any]:
        """
        Analyze how rationale diversity impacts aggregated forecast performance.
        
        Args:
            df: DataFrame with individual predictions
            aggregated_df: DataFrame with aggregated predictions
            
        Returns:
            Dictionary with diversity impact analysis
        """
        
        diversity_results = {}
        
        try:
            # 1. Calculate prediction diversity
            pivot_df = df.pivot(index='question_id', columns='model', values='prediction')
            prediction_matrix = pivot_df.fillna(pivot_df.mean()).values
            
            overall_diversity = calculate_ensemble_diversity(prediction_matrix)
            diversity_results['overall_diversity_metrics'] = overall_diversity
            
            # 2. Question-level diversity analysis
            question_diversity_data = []
            
            for question_id in pivot_df.index:
                question_preds = pivot_df.loc[question_id].dropna().values
                
                if len(question_preds) > 1:
                    # Calculate diversity metrics for this question
                    diversity_metrics = {
                        'question_id': question_id,
                        'n_models': len(question_preds),
                        'prediction_variance': np.var(question_preds),
                        'prediction_range': np.max(question_preds) - np.min(question_preds),
                        'prediction_std': np.std(question_preds),
                        'coefficient_of_variation': np.std(question_preds) / np.mean(question_preds) if np.mean(question_preds) != 0 else 0
                    }
                    
                    # Add crowd predictions for this question
                    agg_row = aggregated_df[aggregated_df['group_id'] == question_id]
                    if not agg_row.empty:
                        for method in ['simple_average', 'probability_averaging', 'median']:
                            method_col = f'{method}_prediction'
                            if method_col in agg_row.columns:
                                diversity_metrics[f'{method}_prediction'] = agg_row[method_col].iloc[0]
                    
                    question_diversity_data.append(diversity_metrics)
            
            question_diversity_df = pd.DataFrame(question_diversity_data)
            diversity_results['question_level_analysis'] = question_diversity_df
            
            # 3. Diversity vs performance correlation
            if len(question_diversity_df) > 10:
                correlations = {}
                
                for method in ['simple_average', 'probability_averaging', 'median']:
                    method_col = f'{method}_prediction'
                    if method_col in question_diversity_df.columns:
                        
                        # Correlate diversity metrics with prediction values
                        diversity_cols = ['prediction_variance', 'prediction_range', 'prediction_std']
                        
                        for div_col in diversity_cols:
                            if div_col in question_diversity_df.columns:
                                corr = question_diversity_df[div_col].corr(question_diversity_df[method_col])
                                correlations[f'{method}_{div_col}_correlation'] = corr
                
                diversity_results['diversity_performance_correlations'] = correlations
            
            # 4. High vs low diversity performance comparison
            if len(question_diversity_df) > 20:
                
                median_diversity = question_diversity_df['prediction_variance'].median()
                
                high_diversity_questions = question_diversity_df[
                    question_diversity_df['prediction_variance'] >= median_diversity
                ]
                low_diversity_questions = question_diversity_df[
                    question_diversity_df['prediction_variance'] < median_diversity
                ]
                
                comparison_results = {
                    'high_diversity_stats': {
                        'count': len(high_diversity_questions),
                        'mean_variance': high_diversity_questions['prediction_variance'].mean(),
                        'mean_range': high_diversity_questions['prediction_range'].mean()
                    },
                    'low_diversity_stats': {
                        'count': len(low_diversity_questions),
                        'mean_variance': low_diversity_questions['prediction_variance'].mean(),
                        'mean_range': low_diversity_questions['prediction_range'].mean()
                    }
                }
                
                # Compare crowd predictions between high and low diversity groups
                for method in ['simple_average', 'probability_averaging', 'median']:
                    method_col = f'{method}_prediction'
                    if method_col in question_diversity_df.columns:
                        high_div_mean = high_diversity_questions[method_col].mean()
                        low_div_mean = low_diversity_questions[method_col].mean()
                        
                        comparison_results[f'{method}_high_diversity_mean'] = high_div_mean
                        comparison_results[f'{method}_low_diversity_mean'] = low_div_mean
                        comparison_results[f'{method}_diversity_difference'] = high_div_mean - low_div_mean
                
                diversity_results['high_vs_low_diversity_comparison'] = comparison_results
            
            # 5. Model agreement analysis
            model_agreement_data = []
            
            for question_id in pivot_df.index:
                question_preds = pivot_df.loc[question_id].dropna()
                
                if len(question_preds) > 1:
                    # Calculate pairwise agreement
                    agreements = []
                    for i, model1 in enumerate(question_preds.index):
                        for j, model2 in enumerate(question_preds.index):
                            if i < j:
                                pred1, pred2 = question_preds[model1], question_preds[model2]
                                # Agreement as inverse of absolute difference
                                agreement = 1 - abs(pred1 - pred2)
                                agreements.append(agreement)
                    
                    model_agreement_data.append({
                        'question_id': question_id,
                        'mean_agreement': np.mean(agreements),
                        'min_agreement': np.min(agreements),
                        'max_agreement': np.max(agreements),
                        'agreement_variance': np.var(agreements)
                    })
            
            if model_agreement_data:
                agreement_df = pd.DataFrame(model_agreement_data)
                diversity_results['model_agreement_analysis'] = agreement_df
            
        except Exception as e:
            diversity_results['error'] = str(e)
            print(f"⚠️  Error in diversity analysis: {e}")
        
        return diversity_results
    
    def _create_comprehensive_visualizations(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """Create comprehensive visualizations for all analysis results."""
        
        print("\n📊 Creating Comprehensive Visualizations...")
        
        visualization_results = {}
        
        try:
            # 1. Performance comparison visualizations
            if 'performance_comparison' in results:
                perf_figures = self.performance_analyzer.create_performance_visualizations(
                    results['performance_comparison']
                )
                visualization_results['performance_figures'] = list(perf_figures.keys())
            
            # 2. Diversity impact visualization
            if 'diversity_analysis' in results:
                diversity_fig = self._create_diversity_impact_dashboard(results['diversity_analysis'])
                visualization_results['diversity_dashboard'] = 'diversity_impact_dashboard.png'
            
            # 3. Aggregation methods comparison
            if 'aggregated_predictions' in results:
                agg_fig = self._create_aggregation_methods_comparison(results['aggregated_predictions'])
                visualization_results['aggregation_comparison'] = 'aggregation_methods_comparison.png'
            
            # 4. Comprehensive summary dashboard
            summary_fig = self._create_comprehensive_summary_dashboard(results)
            visualization_results['summary_dashboard'] = 'task_5_comprehensive_dashboard.png'
            
        except Exception as e:
            visualization_results['error'] = str(e)
            print(f"⚠️  Error in visualization creation: {e}")
        
        return visualization_results
    
    def _create_diversity_impact_dashboard(self, diversity_analysis: Dict[str, Any]) -> plt.Figure:
        """Create diversity impact analysis dashboard."""
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # 1. Overall diversity metrics
        ax1 = axes[0, 0]
        if 'overall_diversity_metrics' in diversity_analysis:
            metrics = diversity_analysis['overall_diversity_metrics']
            
            metric_names = ['Correlation Diversity', 'Mean Disagreement', 'Mean Prediction Range', 'Mean Entropy']
            metric_keys = ['correlation_diversity', 'mean_disagreement', 'mean_prediction_range', 'mean_prediction_entropy']
            metric_values = [metrics.get(key, 0) for key in metric_keys]
            
            bars = ax1.bar(range(len(metric_names)), metric_values, color=['skyblue', 'lightgreen', 'lightcoral', 'gold'])
            ax1.set_xticks(range(len(metric_names)))
            ax1.set_xticklabels(metric_names, rotation=45, ha='right')
            ax1.set_ylabel('Diversity Score')
            ax1.set_title('Overall Ensemble Diversity Metrics', fontweight='bold')
            ax1.grid(True, alpha=0.3)
            
            # Add value labels
            for bar, value in zip(bars, metric_values):
                height = bar.get_height()
                ax1.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                        f'{value:.3f}', ha='center', va='bottom', fontsize=9)
        
        # 2. Question-level diversity distribution
        ax2 = axes[0, 1]
        if 'question_level_analysis' in diversity_analysis:
            df_div = diversity_analysis['question_level_analysis']
            
            if 'prediction_variance' in df_div.columns:
                ax2.hist(df_div['prediction_variance'], bins=20, alpha=0.7, color='skyblue', edgecolor='black')
                ax2.set_xlabel('Prediction Variance')
                ax2.set_ylabel('Frequency')
                ax2.set_title('Distribution of Prediction Diversity', fontweight='bold')
                ax2.axvline(df_div['prediction_variance'].mean(), color='red', linestyle='--', 
                          label=f'Mean: {df_div["prediction_variance"].mean():.3f}')
                ax2.legend()
                ax2.grid(True, alpha=0.3)
        
        # 3. Diversity vs Performance correlation
        ax3 = axes[1, 0]
        if 'diversity_performance_correlations' in diversity_analysis:
            correlations = diversity_analysis['diversity_performance_correlations']
            
            corr_names = list(correlations.keys())
            corr_values = list(correlations.values())
            
            # Filter out NaN correlations
            valid_correlations = [(name, val) for name, val in zip(corr_names, corr_values) if not np.isnan(val)]
            
            if valid_correlations:
                names, values = zip(*valid_correlations)
                colors = ['green' if v > 0 else 'red' for v in values]
                
                bars = ax3.bar(range(len(names)), values, color=colors, alpha=0.7)
                ax3.set_xticks(range(len(names)))
                ax3.set_xticklabels([name.replace('_', ' ').title() for name in names], rotation=45, ha='right')
                ax3.set_ylabel('Correlation Coefficient')
                ax3.set_title('Diversity-Performance Correlations', fontweight='bold')
                ax3.axhline(y=0, color='black', linestyle='-', alpha=0.3)
                ax3.grid(True, alpha=0.3)
        
        # 4. High vs Low Diversity Comparison
        ax4 = axes[1, 1]
        if 'high_vs_low_diversity_comparison' in diversity_analysis:
            comparison = diversity_analysis['high_vs_low_diversity_comparison']
            
            methods = ['simple_average', 'probability_averaging', 'median']
            high_values = [comparison.get(f'{method}_high_diversity_mean', 0) for method in methods]
            low_values = [comparison.get(f'{method}_low_diversity_mean', 0) for method in methods]
            
            x = np.arange(len(methods))
            width = 0.35
            
            bars1 = ax4.bar(x - width/2, high_values, width, label='High Diversity', alpha=0.7, color='lightcoral')
            bars2 = ax4.bar(x + width/2, low_values, width, label='Low Diversity', alpha=0.7, color='skyblue')
            
            ax4.set_xlabel('Aggregation Method')
            ax4.set_ylabel('Mean Prediction')
            ax4.set_title('High vs Low Diversity Group Predictions', fontweight='bold')
            ax4.set_xticks(x)
            ax4.set_xticklabels([method.replace('_', ' ').title() for method in methods])
            ax4.legend()
            ax4.grid(True, alpha=0.3)
        
        plt.suptitle('Task 5.3: Rationale Diversity Impact Analysis', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        # Save figure
        fig.savefig(self.output_dir / 'diversity_impact_dashboard.png', dpi=300, bbox_inches='tight')
        print("📊 Diversity impact dashboard saved")
        
        return fig
    
    def _create_aggregation_methods_comparison(self, aggregated_df: pd.DataFrame) -> plt.Figure:
        """Create aggregation methods comparison visualization."""
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Find aggregation method columns
        agg_methods = [col for col in aggregated_df.columns if col.endswith('_prediction')]
        method_names = [col.replace('_prediction', '').replace('_', ' ').title() for col in agg_methods]
        
        # 1. Prediction distribution comparison
        ax1 = axes[0, 0]
        for i, (method_col, method_name) in enumerate(zip(agg_methods, method_names)):
            if method_col in aggregated_df.columns:
                predictions = aggregated_df[method_col].dropna()
                if len(predictions) > 0:
                    ax1.hist(predictions, bins=20, alpha=0.6, label=method_name, density=True)
        
        ax1.set_xlabel('Prediction Value')
        ax1.set_ylabel('Density')
        ax1.set_title('Prediction Distributions by Method', fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. Method agreement matrix
        ax2 = axes[0, 1]
        if len(agg_methods) > 1:
            # Calculate correlation matrix between methods
            method_data = aggregated_df[agg_methods].dropna()
            if len(method_data) > 1:
                corr_matrix = method_data.corr()
                
                im = ax2.imshow(corr_matrix, cmap='RdYlBu', vmin=-1, vmax=1)
                ax2.set_xticks(range(len(method_names)))
                ax2.set_yticks(range(len(method_names)))
                ax2.set_xticklabels(method_names, rotation=45, ha='right')
                ax2.set_yticklabels(method_names)
                ax2.set_title('Method Agreement Matrix', fontweight='bold')
                
                # Add correlation values
                for i in range(len(method_names)):
                    for j in range(len(method_names)):
                        text = ax2.text(j, i, f'{corr_matrix.iloc[i, j]:.2f}',
                                      ha="center", va="center", color="black", fontweight='bold')
                
                plt.colorbar(im, ax=ax2)
        
        # 3. Prediction statistics by method
        ax3 = axes[1, 0]
        stats_data = []
        for method_col, method_name in zip(agg_methods, method_names):
            if method_col in aggregated_df.columns:
                predictions = aggregated_df[method_col].dropna()
                if len(predictions) > 0:
                    stats_data.append({
                        'Method': method_name,
                        'Mean': predictions.mean(),
                        'Std': predictions.std(),
                        'Median': predictions.median()
                    })
        
        if stats_data:
            stats_df = pd.DataFrame(stats_data)
            x = np.arange(len(stats_df))
            width = 0.25
            
            ax3.bar(x - width, stats_df['Mean'], width, label='Mean', alpha=0.7)
            ax3.bar(x, stats_df['Std'], width, label='Std Dev', alpha=0.7)
            ax3.bar(x + width, stats_df['Median'], width, label='Median', alpha=0.7)
            
            ax3.set_xlabel('Aggregation Method')
            ax3.set_ylabel('Value')
            ax3.set_title('Prediction Statistics by Method', fontweight='bold')
            ax3.set_xticks(x)
            ax3.set_xticklabels(stats_df['Method'], rotation=45, ha='right')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
        
        # 4. Summary statistics
        ax4 = axes[1, 1]
        ax4.axis('off')
        
        summary_text = "Aggregation Methods Summary:\n\n"
        summary_text += f"Total Questions: {len(aggregated_df)}\n"
        summary_text += f"Methods Implemented: {len(agg_methods)}\n\n"
        
        summary_text += "Methods:\n"
        for method_name in method_names:
            summary_text += f"• {method_name}\n"
        
        summary_text += f"\nDataset Coverage:\n"
        for method_col, method_name in zip(agg_methods, method_names):
            if method_col in aggregated_df.columns:
                coverage = (aggregated_df[method_col].notna().sum() / len(aggregated_df)) * 100
                summary_text += f"• {method_name}: {coverage:.1f}%\n"
        
        ax4.text(0.05, 0.95, summary_text, transform=ax4.transAxes, fontsize=10,
                verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
        
        plt.suptitle('Task 5.1: Wisdom of Crowds Aggregation Methods', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        # Save figure
        fig.savefig(self.output_dir / 'aggregation_methods_comparison.png', dpi=300, bbox_inches='tight')
        print("📊 Aggregation methods comparison saved")
        
        return fig
    
    def _create_comprehensive_summary_dashboard(self, results: Dict[str, Any]) -> plt.Figure:
        """Create comprehensive summary dashboard for Task 5."""
        
        fig = plt.figure(figsize=(20, 16))
        
        # Create grid layout
        gs = fig.add_gridspec(4, 4, hspace=0.3, wspace=0.3)
        
        # Title
        fig.suptitle('TASK 5: Comprehensive Crowd Intelligence Analysis', 
                    fontsize=18, fontweight='bold', y=0.95)
        
        # 1. Individual vs Crowd Performance (top row)
        if 'performance_comparison' in results:
            perf_comp = results['performance_comparison']
            
            # Best individual vs best crowd
            ax1 = fig.add_subplot(gs[0, 0])
            
            if perf_comp.individual_performance and perf_comp.crowd_performance:
                best_ind_acc = max(perf.get('accuracy', 0) for perf in perf_comp.individual_performance.values())
                best_crowd_acc = max(perf.get('accuracy', 0) for perf in perf_comp.crowd_performance.values())
                
                ax1.bar(['Best Individual', 'Best Crowd'], [best_ind_acc, best_crowd_acc], 
                       color=['skyblue', 'lightcoral'], alpha=0.7)
                ax1.set_ylabel('Accuracy')
                ax1.set_title('Best Individual vs Best Crowd', fontweight='bold')
                ax1.grid(True, alpha=0.3)
                
                # Add improvement annotation
                improvement = best_crowd_acc - best_ind_acc
                ax1.text(0.5, max(best_ind_acc, best_crowd_acc) + 0.01, 
                        f'Improvement: {improvement:+.3f}', 
                        ha='center', fontweight='bold', 
                        color='green' if improvement > 0 else 'red')
        
        # 2. Aggregation methods performance
        ax2 = fig.add_subplot(gs[0, 1:3])
        if 'performance_comparison' in results and results['performance_comparison'].crowd_performance:
            crowd_perf = results['performance_comparison'].crowd_performance
            
            methods = list(crowd_perf.keys())
            accuracies = [perf.get('accuracy', 0) for perf in crowd_perf.values()]
            
            bars = ax2.bar(methods, accuracies, color=sns.color_palette("husl", len(methods)), alpha=0.7)
            ax2.set_ylabel('Accuracy')
            ax2.set_title('Crowd Aggregation Methods Performance', fontweight='bold')
            ax2.tick_params(axis='x', rotation=45)
            ax2.grid(True, alpha=0.3)
            
            # Add value labels
            for bar, acc in zip(bars, accuracies):
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width()/2., height + 0.005,
                        f'{acc:.3f}', ha='center', va='bottom', fontsize=9)
        
        # 3. Diversity metrics overview
        ax3 = fig.add_subplot(gs[0, 3])
        if 'diversity_analysis' in results and 'overall_diversity_metrics' in results['diversity_analysis']:
            div_metrics = results['diversity_analysis']['overall_diversity_metrics']
            
            metric_names = ['Correlation\nDiversity', 'Mean\nDisagreement']
            metric_values = [div_metrics.get('correlation_diversity', 0), 
                           div_metrics.get('mean_disagreement', 0)]
            
            ax3.bar(metric_names, metric_values, color=['lightgreen', 'lightcoral'], alpha=0.7)
            ax3.set_ylabel('Score')
            ax3.set_title('Diversity Metrics', fontweight='bold')
            ax3.grid(True, alpha=0.3)
        
        # 4. Model performance comparison (second row)
        ax4 = fig.add_subplot(gs[1, :2])
        if 'performance_comparison' in results and results['performance_comparison'].individual_performance:
            ind_perf = results['performance_comparison'].individual_performance
            
            models = list(ind_perf.keys())
            accuracies = [perf.get('accuracy', 0) for perf in ind_perf.values()]
            brier_scores = [perf.get('brier_score', 1) for perf in ind_perf.values()]
            
            x = np.arange(len(models))
            width = 0.35
            
            ax4_twin = ax4.twinx()
            
            bars1 = ax4.bar(x - width/2, accuracies, width, label='Accuracy', alpha=0.7, color='skyblue')
            bars2 = ax4_twin.bar(x + width/2, brier_scores, width, label='Brier Score', alpha=0.7, color='lightcoral')
            
            ax4.set_xlabel('Model')
            ax4.set_ylabel('Accuracy', color='blue')
            ax4_twin.set_ylabel('Brier Score (lower better)', color='red')
            ax4.set_title('Individual Model Performance', fontweight='bold')
            ax4.set_xticks(x)
            ax4.set_xticklabels(models, rotation=45, ha='right')
            ax4.grid(True, alpha=0.3)
            
            # Legends
            ax4.legend(loc='upper left')
            ax4_twin.legend(loc='upper right')
        
        # 5. Diversity impact analysis
        ax5 = fig.add_subplot(gs[1, 2:])
        if ('diversity_analysis' in results and 
            'high_vs_low_diversity_comparison' in results['diversity_analysis']):
            
            div_comp = results['diversity_analysis']['high_vs_low_diversity_comparison']
            
            methods = ['Simple Average', 'Probability Averaging', 'Median']
            high_div = [div_comp.get(f'{m.lower().replace(" ", "_")}_high_diversity_mean', 0) for m in methods]
            low_div = [div_comp.get(f'{m.lower().replace(" ", "_")}_low_diversity_mean', 0) for m in methods]
            
            x = np.arange(len(methods))
            width = 0.35
            
            ax5.bar(x - width/2, high_div, width, label='High Diversity', alpha=0.7, color='orange')
            ax5.bar(x + width/2, low_div, width, label='Low Diversity', alpha=0.7, color='cyan')
            
            ax5.set_xlabel('Method')
            ax5.set_ylabel('Mean Prediction')
            ax5.set_title('Diversity Impact on Predictions', fontweight='bold')
            ax5.set_xticks(x)
            ax5.set_xticklabels(methods)
            ax5.legend()
            ax5.grid(True, alpha=0.3)
        
        # 6. Key findings summary (third row)
        ax6 = fig.add_subplot(gs[2, :2])
        ax6.axis('off')
        
        findings_text = "KEY FINDINGS:\n\n"
        
        if 'performance_comparison' in results:
            perf_comp = results['performance_comparison']
            
            if hasattr(perf_comp, 'comparison_metrics') and perf_comp.comparison_metrics:
                metrics = perf_comp.comparison_metrics
                
                if 'crowd_vs_individual' in metrics:
                    crowd_vs_ind = metrics['crowd_vs_individual']
                    
                    findings_text += f"Performance Improvements:\n"
                    findings_text += f"• Accuracy vs Best Individual: {crowd_vs_ind.get('accuracy_improvement_over_best', 0):+.3f}\n"
                    findings_text += f"• Methods Better than Best: {crowd_vs_ind.get('methods_better_than_best_individual', 0)}\n"
                    findings_text += f"• Crowd Beats Best Individual: {crowd_vs_ind.get('crowd_beats_best_individual', False)}\n\n"
        
        if 'diversity_analysis' in results:
            div_analysis = results['diversity_analysis']
            
            if 'overall_diversity_metrics' in div_analysis:
                div_metrics = div_analysis['overall_diversity_metrics']
                findings_text += f"Diversity Analysis:\n"
                findings_text += f"• Correlation Diversity: {div_metrics.get('correlation_diversity', 0):.3f}\n"
                findings_text += f"• Mean Disagreement: {div_metrics.get('mean_disagreement', 0):.3f}\n"
                findings_text += f"• Prediction Range: {div_metrics.get('mean_prediction_range', 0):.3f}\n\n"
        
        findings_text += f"Aggregation Methods:\n"
        if 'aggregation_methods' in results:
            for method in results['aggregation_methods']:
                findings_text += f"• {method.replace('_', ' ').title()}\n"
        
        ax6.text(0.05, 0.95, findings_text, transform=ax6.transAxes, fontsize=11,
                verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
        
        # 7. Methodology overview (third row, right side)
        ax7 = fig.add_subplot(gs[2, 2:])
        ax7.axis('off')
        
        methodology_text = "METHODOLOGY:\n\n"
        methodology_text += "Task 5.1 - Aggregation Strategies:\n"
        methodology_text += "• Majority Voting\n"
        methodology_text += "• Probability Averaging\n"
        methodology_text += "• Confidence-Weighted Aggregation\n"
        methodology_text += "• Trimmed Mean & Median\n\n"
        
        methodology_text += "Task 5.2 - Performance Comparison:\n"
        methodology_text += "• Individual model accuracy\n"
        methodology_text += "• Crowd aggregation performance\n"
        methodology_text += "• Statistical significance testing\n"
        methodology_text += "• Calibration error analysis\n\n"
        
        methodology_text += "Task 5.3 - Diversity Analysis:\n"
        methodology_text += "• Prediction variance & disagreement\n"
        methodology_text += "• Model agreement analysis\n"
        methodology_text += "• Diversity-performance correlation\n"
        methodology_text += "• High vs low diversity comparison\n"
        
        ax7.text(0.05, 0.95, methodology_text, transform=ax7.transAxes, fontsize=10,
                verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
        
        # 8. Bottom section - Data summary
        ax8 = fig.add_subplot(gs[3, :])
        ax8.axis('off')
        
        data_summary = "DATA SUMMARY: "
        if 'aggregated_predictions' in results:
            agg_df = results['aggregated_predictions']
            data_summary += f"Questions Analyzed: {len(agg_df)} | "
        
        if 'performance_comparison' in results:
            perf_comp = results['performance_comparison']
            data_summary += f"Individual Models: {len(perf_comp.individual_performance)} | "
            data_summary += f"Crowd Methods: {len(perf_comp.crowd_performance)} | "
        
        data_summary += f"Analysis Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
        
        ax8.text(0.5, 0.5, data_summary, transform=ax8.transAxes, fontsize=12,
                ha='center', va='center', fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.8))
        
        # Save figure
        fig.savefig(self.output_dir / 'task_5_comprehensive_dashboard.png', dpi=300, bbox_inches='tight')
        print("📊 Comprehensive summary dashboard saved")
        
        return fig
    
    def _save_results(self, results: Dict[str, Any]) -> None:
        """Save analysis results to files."""
        
        print("\n💾 Saving Analysis Results...")
        
        # 1. Save aggregated predictions
        if 'aggregated_predictions' in results:
            agg_path = self.output_dir / "task_5_aggregated_predictions.csv"
            results['aggregated_predictions'].to_csv(agg_path, index=False)
            print(f"   Aggregated predictions: {agg_path}")
        
        # 2. Save performance comparison
        if 'performance_comparison' in results:
            perf_path = self.output_dir / "task_5_performance_comparison.json"
            with open(perf_path, 'w') as f:
                json.dump(results['performance_comparison'].to_dict(), f, indent=2, default=str)
            print(f"   Performance comparison: {perf_path}")
        
        # 3. Save diversity analysis
        if 'diversity_analysis' in results:
            div_path = self.output_dir / "task_5_diversity_analysis.json"
            with open(div_path, 'w') as f:
                # Convert DataFrames to dictionaries for JSON serialization
                div_data = results['diversity_analysis'].copy()
                for key, value in div_data.items():
                    if isinstance(value, pd.DataFrame):
                        div_data[key] = value.to_dict('records')
                
                json.dump(div_data, f, indent=2, default=str)
            print(f"   Diversity analysis: {div_path}")
        
        # 4. Save comprehensive summary
        summary_path = self.output_dir / "task_5_comprehensive_summary.json"
        
        summary = {
            'analysis_timestamp': datetime.now().isoformat(),
            'task_5_components': {
                '5.1': 'Wisdom of Crowds Aggregation Strategies',
                '5.2': 'Individual vs Crowd Performance Comparison',
                '5.3': 'Rationale Diversity Impact Analysis'
            },
            'key_metrics': {},
            'key_findings': []
        }
        
        # Add key metrics
        if 'performance_comparison' in results:
            perf_comp = results['performance_comparison']
            
            if perf_comp.individual_performance and perf_comp.crowd_performance:
                best_ind_acc = max(perf.get('accuracy', 0) for perf in perf_comp.individual_performance.values())
                best_crowd_acc = max(perf.get('accuracy', 0) for perf in perf_comp.crowd_performance.values())
                
                summary['key_metrics'] = {
                    'best_individual_accuracy': best_ind_acc,
                    'best_crowd_accuracy': best_crowd_acc,
                    'crowd_improvement': best_crowd_acc - best_ind_acc,
                    'num_individual_models': len(perf_comp.individual_performance),
                    'num_crowd_methods': len(perf_comp.crowd_performance)
                }
                
                summary['key_findings'].append(f"Best crowd method achieved {best_crowd_acc:.3f} accuracy")
                summary['key_findings'].append(f"Improvement over best individual: {best_crowd_acc - best_ind_acc:+.3f}")
        
        if 'diversity_analysis' in results and 'overall_diversity_metrics' in results['diversity_analysis']:
            div_metrics = results['diversity_analysis']['overall_diversity_metrics']
            summary['key_metrics']['correlation_diversity'] = div_metrics.get('correlation_diversity', 0)
            summary['key_metrics']['mean_disagreement'] = div_metrics.get('mean_disagreement', 0)
            
            summary['key_findings'].append(f"Model correlation diversity: {div_metrics.get('correlation_diversity', 0):.3f}")
        
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2, default=str)
        print(f"   Comprehensive summary: {summary_path}")


def load_sample_data(file_path: str = None) -> pd.DataFrame:
    """Load sample data for Task 5 analysis."""
    
    if file_path and os.path.exists(file_path):
        print(f"📂 Loading data from: {file_path}")
        
        if file_path.endswith('.csv'):
            return pd.read_csv(file_path)
        elif file_path.endswith('.json'):
            return pd.read_json(file_path)
        else:
            print("⚠️  Unsupported file format. Creating sample data.")
    
    # Create sample data for demonstration
    print("🧪 Creating sample crowd intelligence data...")
    
    np.random.seed(42)
    
    n_questions = 100
    models = ['DeepSeek-R1', 'Llama-3.3-70B-Instruct', 'Llama-4-Scout-17B-16E-Instruct', 'GPT-4']
    
    sample_data = []
    
    for q_id in range(n_questions):
        # True probability for this question
        true_prob = np.random.beta(2, 2)
        true_binary = int(true_prob > 0.5)
        
        for model in models:
            # Model-specific characteristics
            if model == 'GPT-4':
                base_accuracy = 0.85
                noise_level = 0.10
                confidence_base = 0.80
            elif model == 'Llama-3.3-70B-Instruct':
                base_accuracy = 0.82
                noise_level = 0.12
                confidence_base = 0.75
            elif model == 'Llama-4-Scout-17B-16E-Instruct':
                base_accuracy = 0.78
                noise_level = 0.15
                confidence_base = 0.70
            else:  # DeepSeek-R1
                base_accuracy = 0.75
                noise_level = 0.18
                confidence_base = 0.65
            
            # Generate prediction with model-specific bias
            model_bias = (base_accuracy - 0.5) * 2 * (true_prob - 0.5)
            noise = np.random.normal(0, noise_level)
            
            prediction = np.clip(true_prob + model_bias + noise, 0.01, 0.99)
            
            # Generate confidence score
            confidence = np.clip(confidence_base + np.random.normal(0, 0.1), 0.1, 1.0)
            
            sample_data.append({
                'question_id': f'Q{q_id:03d}',
                'model': model,
                'prediction': prediction,
                'confidence': confidence,
                'true_value': true_binary,
                'true_probability': true_prob
            })
    
    df = pd.DataFrame(sample_data)
    print(f"✅ Created sample dataset with {len(df)} predictions")
    print(f"   Models: {df['model'].nunique()}")
    print(f"   Questions: {df['question_id'].nunique()}")
    
    return df


def main():
    """Main function to run complete Task 5 analysis."""
    
    print("🚀 TASK 5: COMPREHENSIVE CROWD INTELLIGENCE ANALYSIS")
    print("=" * 70)
    print("Wisdom of Crowds vs Individual Models Analysis")
    print()
    
    # Initialize analyzer
    analyzer = ComprehensiveCrowdAnalyzer()
    
    # Load data
    data_file = r"c:\Users\paree\Documents\Thesis\datasets\filtered_dataset.csv"
    df = load_sample_data(data_file)
    
    print(f"📊 Starting analysis of {len(df)} predictions from {df['model'].nunique()} models...")
    
    try:
        # Run complete analysis
        results = analyzer.analyze_complete_dataset(df)
        
        print("\n🎉 TASK 5 ANALYSIS COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        print("✅ Wisdom of crowds aggregation completed (Task 5.1)")
        print("✅ Individual vs crowd comparison completed (Task 5.2)")
        print("✅ Rationale diversity analysis completed (Task 5.3)")
        print(f"✅ Results saved to: {analyzer.output_dir}")
        
        # Print key findings
        if 'performance_comparison' in results:
            perf_comp = results['performance_comparison']
            
            if perf_comp.individual_performance and perf_comp.crowd_performance:
                best_ind = max(perf_comp.individual_performance.items(), 
                             key=lambda x: x[1].get('accuracy', 0))
                best_crowd = max(perf_comp.crowd_performance.items(),
                               key=lambda x: x[1].get('accuracy', 0))
                
                print(f"\n🏆 KEY FINDINGS:")
                print(f"   Best Individual Model: {best_ind[0]} (Accuracy: {best_ind[1].get('accuracy', 0):.3f})")
                print(f"   Best Crowd Method: {best_crowd[0]} (Accuracy: {best_crowd[1].get('accuracy', 0):.3f})")
                
                improvement = best_crowd[1].get('accuracy', 0) - best_ind[1].get('accuracy', 0)
                print(f"   Crowd Improvement: {improvement:+.3f}")
                
                if improvement > 0:
                    print("   🎯 Crowd intelligence outperforms best individual!")
                else:
                    print("   ⚠️  Individual model outperforms crowd methods")
        
    except Exception as e:
        print(f"❌ Analysis failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
