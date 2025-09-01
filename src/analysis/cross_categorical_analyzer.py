"""
Cross-Categorical Rationale Comparison

Task 4.3: Compare rationales across:
- Prompt categories (Q vs Q+B+News vs Component-aware)
- Models (small vs large)
- Forecast horizon (near vs far future)

This module provides comprehensive comparison analysis across different categories.
"""

import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional, Any, Union
from collections import defaultdict, Counter
from datetime import datetime
import warnings
from dataclasses import dataclass, field
from scipy import stats
from scipy.stats import kruskal, mannwhitneyu, chi2_contingency
from pathlib import Path

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Set style for plots
plt.style.use('default')
sns.set_palette("husl")


@dataclass
class ComparisonResults:
    """Data class for storing comparison results."""
    
    category_name: str
    groups: List[str]
    metric_comparisons: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    statistical_tests: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    effect_sizes: Dict[str, float] = field(default_factory=dict)
    summary_stats: Dict[str, pd.DataFrame] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            'category_name': self.category_name,
            'groups': self.groups,
            'metric_comparisons': self.metric_comparisons,
            'statistical_tests': self.statistical_tests,
            'effect_sizes': self.effect_sizes,
            'summary_stats': {k: v.to_dict() for k, v in self.summary_stats.items()}
        }


class CrossCategoricalAnalyzer:
    """
    Comprehensive cross-categorical comparison analyzer for rationale analysis.
    
    Compares rationales across multiple dimensions:
    - Prompt categories (different prompt engineering approaches)
    - Model categories (size, type, capabilities)
    - Temporal categories (forecast horizon)
    - Performance categories (accuracy, confidence)
    """
    
    def __init__(self, output_dir: str = "rationale_analysis_plots"):
        """Initialize the analyzer with output directory."""
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Define standard metrics for analysis
        self.readability_metrics = [
            'flesch_reading_ease', 'flesch_kincaid_grade', 'avg_word_length',
            'avg_sentence_length', 'lexical_diversity', 'complex_word_ratio',
            'named_entity_density', 'word_count'
        ]
        
        self.component_metrics = [
            'conditions_count', 'temporal_cues_count', 'assumptions_count',
            'causal_links_count', 'confidence_markers_count', 'total_components',
            'component_density'
        ]
        
        # Model size categories
        self.model_size_mapping = {
            'small': ['7B', '8B', '11B', '13B'],
            'medium': ['17B', '22B', '30B', '34B'], 
            'large': ['70B', '72B', '175B', '405B']
        }
    
    def categorize_prompt_type(self, df: pd.DataFrame, 
                             prompt_column: str = 'prompt_type') -> pd.DataFrame:
        """
        Categorize prompts into standard types.
        
        Args:
            df: DataFrame with prompt information
            prompt_column: Name of column containing prompt type info
            
        Returns:
            DataFrame with standardized prompt categories
        """
        
        df = df.copy()
        
        def standardize_prompt_type(prompt_info):
            """Standardize prompt type based on content."""
            if pd.isna(prompt_info):
                return "Unknown"
            
            prompt_str = str(prompt_info).lower()
            
            # Component-aware prompts (most complex)
            if any(keyword in prompt_str for keyword in 
                   ['component', 'structure', 'reasoning', 'step']):
                return "Component-aware"
            
            # Question + Background + News (medium complexity)
            elif any(keyword in prompt_str for keyword in 
                     ['background', 'news', 'context', 'information']):
                return "Q+Background+News"
            
            # Simple question (basic)
            elif any(keyword in prompt_str for keyword in 
                     ['question', 'simple', 'basic', 'direct']):
                return "Question-only"
            
            # Default categorization based on content analysis
            else:
                # Try to infer from actual prompt content if available
                if 'prompt_text' in df.columns:
                    prompt_text = str(df.loc[df[prompt_column] == prompt_info, 'prompt_text'].iloc[0] 
                                    if len(df.loc[df[prompt_column] == prompt_info]) > 0 else "")
                    
                    if len(prompt_text) > 500:  # Long prompts likely complex
                        return "Component-aware"
                    elif len(prompt_text) > 200:  # Medium prompts likely have background
                        return "Q+Background+News"
                    else:
                        return "Question-only"
                
                return "Other"
        
        if prompt_column in df.columns:
            df['prompt_category'] = df[prompt_column].apply(standardize_prompt_type)
        else:
            # Try to infer from other columns
            if 'prompt_text' in df.columns:
                df['prompt_category'] = df['prompt_text'].apply(
                    lambda x: self._infer_prompt_category_from_text(x)
                )
            else:
                df['prompt_category'] = "Unknown"
        
        return df
    
    def categorize_model_size(self, df: pd.DataFrame, 
                            model_column: str = 'model') -> pd.DataFrame:
        """
        Categorize models by size.
        
        Args:
            df: DataFrame with model information
            model_column: Name of column containing model names
            
        Returns:
            DataFrame with model size categories
        """
        
        df = df.copy()
        
        def get_model_size_category(model_name):
            """Determine model size category."""
            if pd.isna(model_name):
                return "Unknown"
            
            model_str = str(model_name).upper()
            
            # Extract number followed by 'B' (billion parameters)
            import re
            match = re.search(r'(\d+)B', model_str)
            
            if match:
                size_b = int(match.group(1))
                
                if size_b <= 13:
                    return "Small"
                elif size_b <= 34:
                    return "Medium"
                else:
                    return "Large"
            
            # Fallback: known model categorization
            if any(size_str in model_str for size_str in self.model_size_mapping['small']):
                return "Small"
            elif any(size_str in model_str for size_str in self.model_size_mapping['medium']):
                return "Medium"
            elif any(size_str in model_str for size_str in self.model_size_mapping['large']):
                return "Large"
            
            # Special cases for well-known models
            if 'GPT-4' in model_str:
                return "Large"
            elif 'GPT-3.5' in model_str:
                return "Medium"
            elif 'LLAMA-3.3-70B' in model_str:
                return "Large"
            
            return "Unknown"
        
        if model_column in df.columns:
            df['model_size_category'] = df[model_column].apply(get_model_size_category)
        else:
            df['model_size_category'] = "Unknown"
        
        return df
    
    def categorize_forecast_horizon(self, df: pd.DataFrame,
                                  date_column: str = 'forecast_date',
                                  target_date_column: str = 'target_date') -> pd.DataFrame:
        """
        Categorize forecast horizon (near vs far future).
        
        Args:
            df: DataFrame with date information
            date_column: Column with forecast creation date
            target_date_column: Column with target forecast date
            
        Returns:
            DataFrame with horizon categories
        """
        
        df = df.copy()
        
        if date_column in df.columns and target_date_column in df.columns:
            # Calculate time difference
            df[date_column] = pd.to_datetime(df[date_column], errors='coerce')
            df[target_date_column] = pd.to_datetime(df[target_date_column], errors='coerce')
            
            df['forecast_horizon_days'] = (df[target_date_column] - df[date_column]).dt.days
            
            def categorize_horizon(days):
                """Categorize based on time horizon."""
                if pd.isna(days):
                    return "Unknown"
                elif days <= 30:
                    return "Very Near (≤1 month)"
                elif days <= 90:
                    return "Near (1-3 months)"
                elif days <= 365:
                    return "Medium (3-12 months)"
                else:
                    return "Far (>1 year)"
            
            df['horizon_category'] = df['forecast_horizon_days'].apply(categorize_horizon)
        
        else:
            # Try to infer from question text
            if 'question_text' in df.columns:
                df['horizon_category'] = df['question_text'].apply(
                    self._infer_horizon_from_text
                )
            else:
                df['horizon_category'] = "Unknown"
        
        return df
    
    def compare_across_categories(self, df: pd.DataFrame, 
                                category_column: str,
                                metrics: List[str] = None) -> ComparisonResults:
        """
        Compare metrics across categories with statistical testing.
        
        Args:
            df: DataFrame with data
            category_column: Column defining categories
            metrics: List of metrics to compare
            
        Returns:
            ComparisonResults with detailed analysis
        """
        
        if metrics is None:
            metrics = self.readability_metrics + self.component_metrics
        
        # Filter to available metrics
        available_metrics = [m for m in metrics if m in df.columns]
        
        if not available_metrics:
            raise ValueError("No valid metrics found in DataFrame")
        
        # Get unique categories
        categories = df[category_column].dropna().unique()
        categories = [cat for cat in categories if cat != "Unknown"]
        
        if len(categories) < 2:
            raise ValueError("Need at least 2 categories for comparison")
        
        results = ComparisonResults(
            category_name=category_column,
            groups=list(categories)
        )
        
        print(f"🔍 Comparing across {category_column}")
        print(f"Categories: {categories}")
        print(f"Metrics: {available_metrics}")
        
        # Calculate summary statistics for each category
        for metric in available_metrics:
            metric_data = {}
            group_data = []
            
            for category in categories:
                cat_data = df[df[category_column] == category][metric].dropna()
                
                if len(cat_data) > 0:
                    metric_data[category] = {
                        'mean': cat_data.mean(),
                        'median': cat_data.median(),
                        'std': cat_data.std(),
                        'count': len(cat_data),
                        'q25': cat_data.quantile(0.25),
                        'q75': cat_data.quantile(0.75)
                    }
                    group_data.append(cat_data.values)
                else:
                    metric_data[category] = {
                        'mean': np.nan, 'median': np.nan, 'std': np.nan,
                        'count': 0, 'q25': np.nan, 'q75': np.nan
                    }
                    group_data.append([])
            
            results.metric_comparisons[metric] = metric_data
            
            # Statistical testing
            if len([g for g in group_data if len(g) > 0]) >= 2:
                
                # Kruskal-Wallis test (non-parametric ANOVA)
                try:
                    valid_groups = [g for g in group_data if len(g) > 0]
                    if len(valid_groups) >= 2:
                        h_stat, p_value = kruskal(*valid_groups)
                        
                        results.statistical_tests[metric] = {
                            'test': 'Kruskal-Wallis',
                            'statistic': h_stat,
                            'p_value': p_value,
                            'significant': p_value < 0.05
                        }
                        
                        # Effect size (eta-squared approximation)
                        n_total = sum(len(g) for g in valid_groups)
                        if n_total > 0:
                            eta_squared = (h_stat - len(valid_groups) + 1) / (n_total - len(valid_groups))
                            results.effect_sizes[metric] = max(0, eta_squared)
                
                except Exception as e:
                    print(f"Statistical test failed for {metric}: {e}")
                    results.statistical_tests[metric] = {
                        'test': 'Failed',
                        'error': str(e)
                    }
        
        # Create summary DataFrames
        for metric in available_metrics:
            if metric in results.metric_comparisons:
                summary_data = []
                for category in categories:
                    if category in results.metric_comparisons[metric]:
                        row = {'Category': category}
                        row.update(results.metric_comparisons[metric][category])
                        summary_data.append(row)
                
                if summary_data:
                    results.summary_stats[metric] = pd.DataFrame(summary_data)
        
        return results
    
    def create_comparison_visualizations(self, df: pd.DataFrame, 
                                      results: ComparisonResults,
                                      save_plots: bool = True) -> Dict[str, plt.Figure]:
        """
        Create comprehensive visualizations for category comparisons.
        
        Args:
            df: DataFrame with data
            results: ComparisonResults from comparison analysis
            save_plots: Whether to save plots to disk
            
        Returns:
            Dictionary of matplotlib figures
        """
        
        figures = {}
        category_col = results.category_name
        
        # Define metrics to visualize
        viz_metrics = []
        for metric in self.readability_metrics + self.component_metrics:
            if metric in results.metric_comparisons and metric in df.columns:
                viz_metrics.append(metric)
        
        if not viz_metrics:
            print("No metrics available for visualization")
            return figures
        
        # 1. Box plots for each metric
        n_metrics = len(viz_metrics)
        n_cols = min(3, n_metrics)
        n_rows = (n_metrics + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 4*n_rows))
        if n_metrics == 1:
            axes = [axes]
        elif n_rows == 1:
            axes = axes
        else:
            axes = axes.flatten()
        
        for i, metric in enumerate(viz_metrics):
            ax = axes[i] if len(viz_metrics) > 1 else axes[0]
            
            # Create box plot
            data_for_box = []
            labels = []
            
            for category in results.groups:
                cat_data = df[df[category_col] == category][metric].dropna()
                if len(cat_data) > 0:
                    data_for_box.append(cat_data)
                    labels.append(category)
            
            if data_for_box:
                bp = ax.boxplot(data_for_box, labels=labels, patch_artist=True)
                
                # Color boxes
                colors = sns.color_palette("husl", len(data_for_box))
                for patch, color in zip(bp['boxes'], colors):
                    patch.set_facecolor(color)
                    patch.set_alpha(0.7)
            
            ax.set_title(f'{metric.replace("_", " ").title()}', fontsize=12, fontweight='bold')
            ax.tick_params(axis='x', rotation=45)
            ax.grid(True, alpha=0.3)
            
            # Add significance annotation if available
            if metric in results.statistical_tests:
                p_val = results.statistical_tests[metric].get('p_value', 1.0)
                if p_val < 0.001:
                    sig_text = "***"
                elif p_val < 0.01:
                    sig_text = "**"
                elif p_val < 0.05:
                    sig_text = "*"
                else:
                    sig_text = "ns"
                
                ax.text(0.02, 0.98, f'p{sig_text}', transform=ax.transAxes,
                       verticalalignment='top', fontweight='bold',
                       bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        # Hide empty subplots
        for i in range(len(viz_metrics), len(axes)):
            axes[i].set_visible(False)
        
        plt.tight_layout()
        figures['box_plots'] = fig
        
        if save_plots:
            filename = f'{results.category_name}_box_plots.png'
            fig.savefig(self.output_dir / filename, dpi=300, bbox_inches='tight')
            print(f"Saved box plots: {filename}")
        
        # 2. Radar chart comparison
        if len(viz_metrics) >= 3:
            fig_radar = self._create_radar_chart(df, results, viz_metrics[:6])  # Max 6 for readability
            figures['radar_chart'] = fig_radar
            
            if save_plots:
                filename = f'{results.category_name}_radar_chart.png'
                fig_radar.savefig(self.output_dir / filename, dpi=300, bbox_inches='tight')
                print(f"Saved radar chart: {filename}")
        
        # 3. Heatmap of mean values
        if len(results.groups) >= 2 and len(viz_metrics) >= 2:
            fig_heatmap = self._create_comparison_heatmap(results, viz_metrics)
            figures['heatmap'] = fig_heatmap
            
            if save_plots:
                filename = f'{results.category_name}_heatmap.png'
                fig_heatmap.savefig(self.output_dir / filename, dpi=300, bbox_inches='tight')
                print(f"Saved heatmap: {filename}")
        
        return figures
    
    def _create_radar_chart(self, df: pd.DataFrame, results: ComparisonResults, 
                          metrics: List[str]) -> plt.Figure:
        """Create radar chart comparing categories."""
        
        from math import pi
        
        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
        
        # Number of metrics
        N = len(metrics)
        
        # Compute angle for each metric
        angles = [n / N * 2 * pi for n in range(N)]
        angles += angles[:1]  # Complete the circle
        
        # Colors for each category
        colors = sns.color_palette("husl", len(results.groups))
        
        for i, category in enumerate(results.groups):
            values = []
            
            for metric in metrics:
                if (metric in results.metric_comparisons and 
                    category in results.metric_comparisons[metric]):
                    
                    mean_val = results.metric_comparisons[metric][category]['mean']
                    
                    # Normalize value to 0-1 scale for radar chart
                    all_values = []
                    for cat in results.groups:
                        if (cat in results.metric_comparisons[metric] and
                            not np.isnan(results.metric_comparisons[metric][cat]['mean'])):
                            all_values.append(results.metric_comparisons[metric][cat]['mean'])
                    
                    if all_values and not np.isnan(mean_val):
                        min_val, max_val = min(all_values), max(all_values)
                        if max_val > min_val:
                            normalized_val = (mean_val - min_val) / (max_val - min_val)
                        else:
                            normalized_val = 0.5
                    else:
                        normalized_val = 0.0
                    
                    values.append(normalized_val)
                else:
                    values.append(0.0)
            
            values += values[:1]  # Complete the circle
            
            # Plot
            ax.plot(angles, values, 'o-', linewidth=2, label=category, color=colors[i])
            ax.fill(angles, values, alpha=0.25, color=colors[i])
        
        # Add metric labels
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels([m.replace('_', ' ').title() for m in metrics])
        
        # Customize
        ax.set_ylim(0, 1)
        ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'])
        ax.grid(True)
        
        plt.legend(loc='upper right', bbox_to_anchor=(1.2, 1.0))
        plt.title(f'Radar Chart: {results.category_name.replace("_", " ").title()}', 
                 fontsize=16, fontweight='bold', pad=20)
        
        return fig
    
    def _create_comparison_heatmap(self, results: ComparisonResults, 
                                 metrics: List[str]) -> plt.Figure:
        """Create heatmap of mean values across categories."""
        
        # Prepare data matrix
        data_matrix = []
        metric_labels = []
        
        for metric in metrics:
            if metric in results.metric_comparisons:
                row = []
                for category in results.groups:
                    if category in results.metric_comparisons[metric]:
                        mean_val = results.metric_comparisons[metric][category]['mean']
                        if not np.isnan(mean_val):
                            row.append(mean_val)
                        else:
                            row.append(0.0)
                    else:
                        row.append(0.0)
                
                if any(val != 0 for val in row):  # Only include non-zero rows
                    data_matrix.append(row)
                    metric_labels.append(metric.replace('_', ' ').title())
        
        if not data_matrix:
            return plt.figure()
        
        # Create DataFrame for heatmap
        heatmap_df = pd.DataFrame(data_matrix, 
                                 columns=results.groups, 
                                 index=metric_labels)
        
        # Normalize data for better visualization
        heatmap_df_norm = heatmap_df.div(heatmap_df.max(axis=1), axis=0)
        
        # Create heatmap
        fig, ax = plt.subplots(figsize=(len(results.groups)*1.5 + 2, len(metric_labels)*0.5 + 2))
        
        sns.heatmap(heatmap_df_norm, annot=True, cmap='YlOrRd', 
                   ax=ax, cbar_kws={'label': 'Normalized Value'})
        
        ax.set_title(f'Comparison Heatmap: {results.category_name.replace("_", " ").title()}',
                    fontsize=14, fontweight='bold')
        ax.set_xlabel('Category', fontweight='bold')
        ax.set_ylabel('Metric', fontweight='bold')
        
        plt.tight_layout()
        return fig
    
    def _infer_prompt_category_from_text(self, prompt_text: str) -> str:
        """Infer prompt category from actual prompt text."""
        if pd.isna(prompt_text) or not prompt_text:
            return "Unknown"
        
        text = str(prompt_text).lower()
        text_length = len(text)
        
        # Component-aware indicators
        component_keywords = ['step', 'reasoning', 'component', 'structure', 'analyze', 'break down']
        if any(keyword in text for keyword in component_keywords):
            return "Component-aware"
        
        # Background/context indicators
        context_keywords = ['background', 'context', 'news', 'information', 'given that', 'considering']
        if any(keyword in text for keyword in context_keywords) or text_length > 300:
            return "Q+Background+News"
        
        # Simple question
        if text_length < 100 or text.count('?') == 1:
            return "Question-only"
        
        return "Other"
    
    def _infer_horizon_from_text(self, question_text: str) -> str:
        """Infer forecast horizon from question text."""
        if pd.isna(question_text) or not question_text:
            return "Unknown"
        
        text = str(question_text).lower()
        
        # Near-term indicators
        near_terms = ['next week', 'next month', 'within', 'soon', 'short term']
        if any(term in text for term in near_terms):
            return "Near"
        
        # Far-term indicators  
        far_terms = ['next year', 'by 202', 'long term', 'future', 'eventually']
        if any(term in text for term in far_terms):
            return "Far"
        
        return "Medium"
    
    def run_comprehensive_analysis(self, df: pd.DataFrame) -> Dict[str, ComparisonResults]:
        """
        Run complete cross-categorical analysis.
        
        Args:
            df: DataFrame with rationale data and metrics
            
        Returns:
            Dictionary of ComparisonResults for each category
        """
        
        print("🚀 Starting Comprehensive Cross-Categorical Analysis")
        print("=" * 60)
        
        # Prepare DataFrame with categories
        df_analyzed = df.copy()
        
        # Add categorical columns
        df_analyzed = self.categorize_prompt_type(df_analyzed)
        df_analyzed = self.categorize_model_size(df_analyzed)  
        df_analyzed = self.categorize_forecast_horizon(df_analyzed)
        
        # Define comparison categories
        comparison_categories = {
            'prompt_category': 'Prompt Engineering Approach',
            'model_size_category': 'Model Size',
            'horizon_category': 'Forecast Horizon'
        }
        
        results = {}
        
        for category_col, category_name in comparison_categories.items():
            if category_col in df_analyzed.columns:
                try:
                    print(f"\n📊 Analyzing: {category_name}")
                    
                    # Check if we have enough data
                    value_counts = df_analyzed[category_col].value_counts()
                    valid_categories = value_counts[value_counts >= 10].index.tolist()
                    
                    if len(valid_categories) >= 2:
                        # Filter to valid categories
                        df_filtered = df_analyzed[df_analyzed[category_col].isin(valid_categories)]
                        
                        # Run comparison
                        comparison_result = self.compare_across_categories(
                            df_filtered, category_col
                        )
                        
                        # Create visualizations
                        figures = self.create_comparison_visualizations(
                            df_filtered, comparison_result
                        )
                        
                        results[category_col] = comparison_result
                        
                        print(f"✅ Completed analysis for {category_name}")
                        print(f"   Categories: {comparison_result.groups}")
                        print(f"   Visualizations: {len(figures)} charts created")
                        
                    else:
                        print(f"⚠️  Insufficient data for {category_name} analysis")
                        print(f"   Available categories: {list(value_counts.index)}")
                        print(f"   Sample sizes: {value_counts.to_dict()}")
                
                except Exception as e:
                    print(f"❌ Error analyzing {category_name}: {e}")
                    continue
        
        print(f"\n🎉 Comprehensive analysis completed!")
        print(f"Analyzed {len(results)} category comparisons")
        
        return results


def generate_comprehensive_report(analysis_results: Dict[str, ComparisonResults],
                                output_path: str = "cross_categorical_report.json") -> Dict[str, Any]:
    """
    Generate comprehensive report of cross-categorical analysis.
    
    Args:
        analysis_results: Dictionary of ComparisonResults
        output_path: Path to save report
        
    Returns:
        Dictionary with complete analysis report
    """
    
    report = {
        'analysis_timestamp': datetime.now().isoformat(),
        'categories_analyzed': list(analysis_results.keys()),
        'summary': {},
        'detailed_results': {}
    }
    
    # Generate summary
    for category, results in analysis_results.items():
        category_summary = {
            'groups_compared': results.groups,
            'metrics_analyzed': list(results.metric_comparisons.keys()),
            'significant_differences': [],
            'effect_sizes': results.effect_sizes
        }
        
        # Find significant differences
        for metric, test_result in results.statistical_tests.items():
            if test_result.get('significant', False):
                category_summary['significant_differences'].append({
                    'metric': metric,
                    'p_value': test_result.get('p_value', 1.0),
                    'effect_size': results.effect_sizes.get(metric, 0.0)
                })
        
        report['summary'][category] = category_summary
        report['detailed_results'][category] = results.to_dict()
    
    # Save report
    with open(output_path, 'w') as f:
        json.dump(report, f, indent=2, default=str)
    
    print(f"📋 Comprehensive report saved: {output_path}")
    
    return report


def main():
    """Main function for testing cross-categorical analysis."""
    
    # Create sample data for testing
    np.random.seed(42)
    
    sample_data = []
    models = ['DeepSeek-R1', 'Llama-3.3-70B-Instruct', 'Llama-4-Scout-17B-16E-Instruct']
    prompts = ['Question-only', 'Q+Background+News', 'Component-aware']
    
    for i in range(150):
        # Generate synthetic rationale data
        model = np.random.choice(models)
        prompt = np.random.choice(prompts)
        
        # Simulate realistic metric relationships
        base_readability = 50 + np.random.normal(0, 15)
        if prompt == 'Question-only':
            base_readability += 10  # Simpler prompts = more readable
        elif prompt == 'Component-aware':
            base_readability -= 15  # Complex prompts = less readable
        
        sample_data.append({
            'model': model,
            'prompt_type': prompt,
            'flesch_reading_ease': max(0, min(100, base_readability + np.random.normal(0, 5))),
            'flesch_kincaid_grade': max(1, 20 - base_readability/5 + np.random.normal(0, 2)),
            'avg_word_length': 4.5 + np.random.normal(0, 0.5),
            'avg_sentence_length': 15 + np.random.normal(0, 5),
            'lexical_diversity': 0.4 + np.random.normal(0, 0.1),
            'named_entity_density': 2 + np.random.exponential(1),
            'conditions_count': np.random.poisson(3),
            'temporal_cues_count': np.random.poisson(2),
            'assumptions_count': np.random.poisson(1),
            'causal_links_count': np.random.poisson(2),
            'confidence_markers_count': np.random.poisson(1),
            'word_count': 50 + np.random.exponential(30)
        })
    
    df = pd.DataFrame(sample_data)
    
    # Add derived metrics
    df['total_components'] = (df['conditions_count'] + df['temporal_cues_count'] + 
                             df['assumptions_count'] + df['causal_links_count'] + 
                             df['confidence_markers_count'])
    df['component_density'] = df['total_components'] / df['word_count'] * 100
    df['complex_word_ratio'] = 0.1 + np.random.normal(0, 0.05, len(df))
    
    print("🧪 Testing Cross-Categorical Analysis")
    print("=" * 50)
    print(f"Sample data: {len(df)} rationales")
    print(f"Models: {df['model'].unique()}")
    print(f"Prompt types: {df['prompt_type'].unique()}")
    
    # Run analysis
    analyzer = CrossCategoricalAnalyzer()
    results = analyzer.run_comprehensive_analysis(df)
    
    # Generate report
    report = generate_comprehensive_report(results)
    
    print("\n📊 Analysis Summary:")
    for category, summary in report['summary'].items():
        print(f"\n{category.replace('_', ' ').title()}:")
        print(f"  Groups: {summary['groups_compared']}")
        print(f"  Significant differences: {len(summary['significant_differences'])}")
        
        if summary['significant_differences']:
            for sig_diff in summary['significant_differences'][:3]:  # Show top 3
                metric = sig_diff['metric'].replace('_', ' ').title()
                p_val = sig_diff['p_value']
                print(f"    - {metric}: p={p_val:.4f}")
    
    print("\n✅ Cross-categorical analysis test completed!")


if __name__ == "__main__":
    main()
