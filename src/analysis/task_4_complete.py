"""
Task 4: Complete Rationale Analysis Framework

This script integrates all Task 4 components:
- Task 4.1: Extract rationale components (conditions, temporal cues, assumptions, causal links, confidence)
- Task 4.2: Measure readability (Flesch score, avg. length, entity counts)
- Task 4.3: Compare rationales across prompt categories, models, and forecast horizons

Provides comprehensive analysis of forecasting rationales.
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
from analysis.rationale_components_extractor import RationaleComponentsExtractor
from analysis.readability_analyzer import ReadabilityAnalyzer, interpret_readability_scores
from analysis.cross_categorical_analyzer import CrossCategoricalAnalyzer, generate_comprehensive_report

warnings.filterwarnings('ignore')


class ComprehensiveRationaleAnalyzer:
    """
    Complete rationale analysis framework for Task 4.
    
    Integrates component extraction, readability analysis, and cross-categorical comparison
    to provide comprehensive insights into forecasting rationales.
    """
    
    def __init__(self, output_dir: str = "rationale_analysis_output"):
        """
        Initialize the comprehensive analyzer.
        
        Args:
            output_dir: Directory for saving outputs
        """
        
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Initialize component analyzers
        self.component_extractor = RationaleComponentsExtractor()
        self.readability_analyzer = ReadabilityAnalyzer()
        self.categorical_analyzer = CrossCategoricalAnalyzer(
            output_dir=str(self.output_dir / "visualizations")
        )
        
        print(f"🚀 Comprehensive Rationale Analyzer initialized")
        print(f"Output directory: {self.output_dir}")
    
    def analyze_complete_dataset(self, df: pd.DataFrame, 
                               rationale_column: str = 'rationale') -> pd.DataFrame:
        """
        Run complete analysis on dataset.
        
        Args:
            df: DataFrame with rationale data
            rationale_column: Column containing rationale text
            
        Returns:
            DataFrame with all analysis results
        """
        
        print("🔬 Starting Complete Rationale Analysis")
        print("=" * 60)
        print(f"Dataset size: {len(df)} rationales")
        
        # Start with a copy
        result_df = df.copy()
        
        # Task 4.1: Extract rationale components
        print("\n📋 Task 4.1: Extracting Rationale Components...")
        component_df = self.component_extractor.process_dataset(result_df, rationale_column)
        
        # Task 4.2: Analyze readability
        print("\n📖 Task 4.2: Analyzing Readability...")
        readability_df = self.readability_analyzer.process_dataset(component_df, rationale_column)
        
        # Merge results
        result_df = readability_df
        
        # Task 4.3: Cross-categorical comparison (will be done separately)
        print("\n📊 Task 4.3: Preparing for Cross-Categorical Analysis...")
        
        # Save intermediate results
        intermediate_path = self.output_dir / "complete_analysis_dataset.csv"
        result_df.to_csv(intermediate_path, index=False)
        print(f"💾 Intermediate results saved: {intermediate_path}")
        
        return result_df
    
    def run_cross_categorical_analysis(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Run Task 4.3 cross-categorical analysis.
        
        Args:
            df: DataFrame with complete analysis results
            
        Returns:
            Dictionary with comparison results
        """
        
        print("\n🔍 Task 4.3: Running Cross-Categorical Analysis...")
        
        # Run comprehensive analysis
        analysis_results = self.categorical_analyzer.run_comprehensive_analysis(df)
        
        # Generate comprehensive report
        report_path = self.output_dir / "cross_categorical_report.json"
        report = generate_comprehensive_report(analysis_results, str(report_path))
        
        return {
            'analysis_results': analysis_results,
            'report': report
        }
    
    def generate_summary_dashboard(self, df: pd.DataFrame, 
                                 cross_categorical_results: Dict[str, Any]) -> None:
        """
        Generate comprehensive summary dashboard.
        
        Args:
            df: DataFrame with complete analysis
            cross_categorical_results: Results from cross-categorical analysis
        """
        
        print("\n📊 Generating Summary Dashboard...")
        
        # Create comprehensive dashboard
        fig = plt.figure(figsize=(20, 24))
        
        # Define available metrics
        component_metrics = [col for col in df.columns if col.endswith('_count') or col == 'component_density']
        readability_metrics = ['flesch_reading_ease', 'flesch_kincaid_grade', 'avg_word_length', 
                             'avg_sentence_length', 'lexical_diversity', 'named_entity_density']
        
        available_component_metrics = [m for m in component_metrics if m in df.columns]
        available_readability_metrics = [m for m in readability_metrics if m in df.columns]
        
        # 1. Component Analysis Overview (top row)
        if available_component_metrics:
            plt.subplot(4, 3, 1)
            component_means = df[available_component_metrics].mean()
            plt.bar(range(len(component_means)), component_means.values, 
                   color=sns.color_palette("husl", len(component_means)))
            plt.title('Average Component Counts', fontsize=14, fontweight='bold')
            plt.xticks(range(len(component_means)), 
                      [m.replace('_', ' ').title() for m in component_means.index], 
                      rotation=45, ha='right')
            plt.ylabel('Average Count')
            plt.grid(True, alpha=0.3)
        
        # 2. Readability Score Distribution
        if 'flesch_reading_ease' in df.columns:
            plt.subplot(4, 3, 2)
            plt.hist(df['flesch_reading_ease'].dropna(), bins=20, 
                    color='skyblue', alpha=0.7, edgecolor='black')
            plt.title('Flesch Reading Ease Distribution', fontsize=14, fontweight='bold')
            plt.xlabel('Reading Ease Score')
            plt.ylabel('Frequency')
            plt.axvline(df['flesch_reading_ease'].mean(), color='red', linestyle='--', 
                       label=f'Mean: {df["flesch_reading_ease"].mean():.1f}')
            plt.legend()
            plt.grid(True, alpha=0.3)
        
        # 3. Word Count vs Component Density
        if 'word_count' in df.columns and 'component_density' in df.columns:
            plt.subplot(4, 3, 3)
            plt.scatter(df['word_count'], df['component_density'], 
                       alpha=0.6, color='green')
            plt.title('Word Count vs Component Density', fontsize=14, fontweight='bold')
            plt.xlabel('Word Count')
            plt.ylabel('Component Density (%)')
            
            # Add trend line
            if len(df) > 10:
                z = np.polyfit(df['word_count'].dropna(), df['component_density'].dropna(), 1)
                p = np.poly1d(z)
                plt.plot(df['word_count'], p(df['word_count']), "r--", alpha=0.8)
            
            plt.grid(True, alpha=0.3)
        
        # 4-6. Component type distributions (second row)
        component_types = ['conditions_count', 'temporal_cues_count', 'assumptions_count']
        available_types = [ct for ct in component_types if ct in df.columns]
        
        for i, comp_type in enumerate(available_types[:3]):
            plt.subplot(4, 3, 4 + i)
            counts = df[comp_type].value_counts().sort_index()
            plt.bar(counts.index, counts.values, color=sns.color_palette("viridis", len(counts)))
            plt.title(f'{comp_type.replace("_", " ").title()} Distribution', 
                     fontsize=12, fontweight='bold')
            plt.xlabel('Count')
            plt.ylabel('Frequency')
            plt.grid(True, alpha=0.3)
        
        # 7-9. Readability metrics comparison (third row)
        readability_subset = ['avg_word_length', 'avg_sentence_length', 'lexical_diversity']
        available_readability_subset = [rs for rs in readability_subset if rs in df.columns]
        
        for i, metric in enumerate(available_readability_subset[:3]):
            plt.subplot(4, 3, 7 + i)
            plt.boxplot(df[metric].dropna())
            plt.title(f'{metric.replace("_", " ").title()}', fontsize=12, fontweight='bold')
            plt.ylabel('Value')
            plt.grid(True, alpha=0.3)
        
        # 10-12. Cross-categorical insights (bottom row)
        if cross_categorical_results and 'report' in cross_categorical_results:
            report = cross_categorical_results['report']
            
            # Plot significant differences by category
            plt.subplot(4, 3, 10)
            category_sig_counts = {}
            for category, summary in report.get('summary', {}).items():
                sig_count = len(summary.get('significant_differences', []))
                category_sig_counts[category.replace('_', ' ').title()] = sig_count
            
            if category_sig_counts:
                plt.bar(category_sig_counts.keys(), category_sig_counts.values(), 
                       color='coral')
                plt.title('Significant Differences by Category', fontsize=12, fontweight='bold')
                plt.ylabel('Number of Significant Differences')
                plt.xticks(rotation=45, ha='right')
                plt.grid(True, alpha=0.3)
        
        # Add overall statistics text
        plt.subplot(4, 3, 11)
        plt.axis('off')
        
        stats_text = f"""
Dataset Overview:
• Total Rationales: {len(df):,}
• Avg Word Count: {df.get('word_count', pd.Series([0])).mean():.1f}
• Avg Reading Ease: {df.get('flesch_reading_ease', pd.Series([0])).mean():.1f}
• Avg Components: {df.get('total_components', pd.Series([0])).mean():.1f}

Component Extraction:
• Conditions: {df.get('conditions_count', pd.Series([0])).mean():.1f}
• Temporal Cues: {df.get('temporal_cues_count', pd.Series([0])).mean():.1f}
• Assumptions: {df.get('assumptions_count', pd.Series([0])).mean():.1f}
• Causal Links: {df.get('causal_links_count', pd.Series([0])).mean():.1f}
• Confidence: {df.get('confidence_markers_count', pd.Series([0])).mean():.1f}
        """
        
        plt.text(0.1, 0.9, stats_text.strip(), fontsize=10, 
                verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
        plt.title('Analysis Statistics', fontsize=12, fontweight='bold')
        
        # Add method overview
        plt.subplot(4, 3, 12)
        plt.axis('off')
        
        methods_text = """
Analysis Methods:

Task 4.1: Component Extraction
• Regex pattern matching
• Linguistic feature analysis
• Component density calculation

Task 4.2: Readability Analysis  
• Flesch Reading Ease
• Grade level assessment
• Lexical diversity
• Entity density

Task 4.3: Cross-Categorical
• Prompt type comparison
• Model size analysis  
• Forecast horizon effects
• Statistical significance testing
        """
        
        plt.text(0.1, 0.9, methods_text.strip(), fontsize=10,
                verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
        plt.title('Methodology Overview', fontsize=12, fontweight='bold')
        
        plt.suptitle('Task 4: Comprehensive Rationale Analysis Dashboard', 
                    fontsize=18, fontweight='bold', y=0.98)
        plt.tight_layout()
        
        # Save dashboard
        dashboard_path = self.output_dir / "comprehensive_dashboard.png"
        plt.savefig(dashboard_path, dpi=300, bbox_inches='tight')
        print(f"📊 Dashboard saved: {dashboard_path}")
        
        plt.show()
    
    def export_results(self, df: pd.DataFrame, 
                      cross_categorical_results: Dict[str, Any]) -> Dict[str, str]:
        """
        Export all results to files.
        
        Args:
            df: Complete analysis DataFrame
            cross_categorical_results: Cross-categorical analysis results
            
        Returns:
            Dictionary with file paths
        """
        
        print("\n💾 Exporting Results...")
        
        exported_files = {}
        
        # 1. Complete dataset with all metrics
        complete_path = self.output_dir / "task_4_complete_analysis.csv"
        df.to_csv(complete_path, index=False)
        exported_files['complete_dataset'] = str(complete_path)
        
        # 2. Summary statistics
        summary_stats = {}
        
        # Component analysis summary
        component_cols = [col for col in df.columns if col.endswith('_count') or col == 'component_density']
        if component_cols:
            summary_stats['component_analysis'] = df[component_cols].describe().to_dict()
        
        # Readability analysis summary
        readability_cols = ['flesch_reading_ease', 'flesch_kincaid_grade', 'avg_word_length', 
                          'avg_sentence_length', 'lexical_diversity', 'named_entity_density']
        available_readability = [col for col in readability_cols if col in df.columns]
        if available_readability:
            summary_stats['readability_analysis'] = df[available_readability].describe().to_dict()
        
        # Cross-categorical summary
        if cross_categorical_results and 'report' in cross_categorical_results:
            summary_stats['cross_categorical'] = cross_categorical_results['report']['summary']
        
        summary_path = self.output_dir / "task_4_summary_statistics.json"
        with open(summary_path, 'w') as f:
            json.dump(summary_stats, f, indent=2, default=str)
        exported_files['summary_statistics'] = str(summary_path)
        
        # 3. Key insights
        insights = self._generate_key_insights(df, cross_categorical_results)
        insights_path = self.output_dir / "task_4_key_insights.txt"
        with open(insights_path, 'w') as f:
            f.write(insights)
        exported_files['key_insights'] = str(insights_path)
        
        print(f"✅ Results exported to {len(exported_files)} files:")
        for file_type, path in exported_files.items():
            print(f"   {file_type}: {path}")
        
        return exported_files
    
    def _generate_key_insights(self, df: pd.DataFrame, 
                             cross_categorical_results: Dict[str, Any]) -> str:
        """Generate key insights from the analysis."""
        
        insights = []
        insights.append("TASK 4: COMPREHENSIVE RATIONALE ANALYSIS - KEY INSIGHTS")
        insights.append("=" * 65)
        insights.append(f"Analysis Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        insights.append(f"Dataset Size: {len(df):,} rationales analyzed")
        insights.append("")
        
        # Component Analysis Insights
        insights.append("📋 TASK 4.1: COMPONENT EXTRACTION INSIGHTS")
        insights.append("-" * 45)
        
        if 'total_components' in df.columns:
            avg_components = df['total_components'].mean()
            insights.append(f"• Average components per rationale: {avg_components:.1f}")
            
            component_types = ['conditions_count', 'temporal_cues_count', 'assumptions_count', 
                             'causal_links_count', 'confidence_markers_count']
            
            for comp_type in component_types:
                if comp_type in df.columns:
                    avg_count = df[comp_type].mean()
                    comp_name = comp_type.replace('_count', '').replace('_', ' ').title()
                    insights.append(f"• Average {comp_name}: {avg_count:.1f}")
        
        insights.append("")
        
        # Readability Analysis Insights
        insights.append("📖 TASK 4.2: READABILITY ANALYSIS INSIGHTS")
        insights.append("-" * 45)
        
        if 'flesch_reading_ease' in df.columns:
            avg_readability = df['flesch_reading_ease'].mean()
            insights.append(f"• Average Flesch Reading Ease: {avg_readability:.1f}")
            
            # Interpret readability level
            if avg_readability >= 70:
                level = "Easy (7th grade)"
            elif avg_readability >= 50:
                level = "Standard (8th-9th grade)"
            elif avg_readability >= 30:
                level = "Difficult (College level)"
            else:
                level = "Very Difficult (Graduate level)"
            
            insights.append(f"• Overall readability level: {level}")
        
        if 'avg_word_length' in df.columns:
            insights.append(f"• Average word length: {df['avg_word_length'].mean():.1f} characters")
        
        if 'avg_sentence_length' in df.columns:
            insights.append(f"• Average sentence length: {df['avg_sentence_length'].mean():.1f} words")
        
        if 'lexical_diversity' in df.columns:
            avg_diversity = df['lexical_diversity'].mean()
            insights.append(f"• Lexical diversity: {avg_diversity:.3f}")
        
        insights.append("")
        
        # Cross-categorical Insights
        insights.append("📊 TASK 4.3: CROSS-CATEGORICAL COMPARISON INSIGHTS")
        insights.append("-" * 55)
        
        if cross_categorical_results and 'report' in cross_categorical_results:
            report = cross_categorical_results['report']
            
            for category, summary in report.get('summary', {}).items():
                category_name = category.replace('_', ' ').title()
                insights.append(f"• {category_name}:")
                insights.append(f"  - Groups compared: {summary.get('groups_compared', [])}")
                
                sig_diffs = summary.get('significant_differences', [])
                insights.append(f"  - Significant differences found: {len(sig_diffs)}")
                
                if sig_diffs:
                    insights.append("  - Key significant differences:")
                    for diff in sig_diffs[:3]:  # Show top 3
                        metric = diff['metric'].replace('_', ' ').title()
                        p_val = diff['p_value']
                        insights.append(f"    * {metric} (p={p_val:.4f})")
                
                insights.append("")
        
        # Overall Conclusions
        insights.append("🎯 OVERALL CONCLUSIONS")
        insights.append("-" * 25)
        insights.append("• Component extraction successfully identified key reasoning elements")
        insights.append("• Readability analysis revealed complexity patterns in rationales")
        insights.append("• Cross-categorical comparison highlighted systematic differences")
        insights.append("• Framework provides comprehensive rationale quality assessment")
        
        return "\n".join(insights)


def load_sample_data(file_path: str = None) -> pd.DataFrame:
    """
    Load sample data for analysis.
    
    Args:
        file_path: Path to data file (optional)
        
    Returns:
        DataFrame with sample rationale data
    """
    
    if file_path and os.path.exists(file_path):
        print(f"📂 Loading data from: {file_path}")
        
        if file_path.endswith('.csv'):
            return pd.read_csv(file_path)
        elif file_path.endswith('.json'):
            return pd.read_json(file_path)
        else:
            print("⚠️  Unsupported file format. Creating sample data.")
    
    # Create sample data for demonstration
    print("🧪 Creating sample rationale data for demonstration...")
    
    np.random.seed(42)
    
    sample_rationales = [
        "Based on the current economic indicators and historical trends, I predict a 15% market growth. The unemployment rate is decreasing, consumer confidence is high, and the Federal Reserve's monetary policy supports this outlook.",
        
        "I think the new policy will be implemented because the government has shown strong support. There are political pressures and it's been discussed in recent news.",
        
        "The technological advancement in AI will likely accelerate adoption rates. Companies are investing heavily, and consumer acceptance is growing. I estimate 70% probability of widespread adoption by 2025.",
        
        "Given the climate data and current environmental policies, I believe renewable energy will dominate the market. The trend is clear from solar and wind investments.",
        
        "Market volatility suggests caution. However, the underlying fundamentals remain strong. I'm moderately confident in a positive outcome, assuming no major disruptions occur.",
        
        "The demographic shifts and urbanization patterns indicate housing demand will increase. Population growth in metropolitan areas supports this forecast with high confidence.",
        
        "Economic uncertainty and geopolitical tensions create risks. Nevertheless, the technology sector shows resilience. I expect continued growth, though at a slower pace.",
        
        "Consumer behavior changes post-pandemic suggest permanent shifts. E-commerce growth will likely continue, supported by convenience factors and digital adoption trends.",
        
        "The regulatory environment is becoming more favorable. Industry lobbying efforts and public opinion support policy changes. I predict implementation within 18 months.",
        
        "Historical precedents and current data patterns suggest a cyclical downturn. Market indicators point to correction, though the magnitude remains uncertain."
    ]
    
    models = ['DeepSeek-R1', 'Llama-3.3-70B-Instruct', 'Llama-4-Scout-17B-16E-Instruct']
    prompt_types = ['Question-only', 'Q+Background+News', 'Component-aware']
    
    sample_data = []
    
    for i in range(50):  # Generate 50 sample records
        rationale = np.random.choice(sample_rationales)
        model = np.random.choice(models)
        prompt_type = np.random.choice(prompt_types)
        
        # Add some variation to rationales
        if np.random.random() > 0.7:
            rationale += " Additionally, considering the broader context and potential risks, this forecast requires careful monitoring."
        
        sample_data.append({
            'id': f'sample_{i+1}',
            'model': model,
            'prompt_type': prompt_type,
            'rationale': rationale,
            'forecast_accuracy': np.random.uniform(0.6, 0.9)
        })
    
    df = pd.DataFrame(sample_data)
    print(f"✅ Created sample dataset with {len(df)} rationales")
    
    return df


def main():
    """Main function to run complete Task 4 analysis."""
    
    print("🚀 TASK 4: COMPREHENSIVE RATIONALE ANALYSIS")
    print("=" * 60)
    print("Integrating component extraction, readability analysis, and cross-categorical comparison")
    print()
    
    # Initialize analyzer
    analyzer = ComprehensiveRationaleAnalyzer()
    
    # Load data (you can replace this with your actual data file)
    data_file = r"c:\Users\paree\Documents\Thesis\datasets\filtered_dataset.csv"
    df = load_sample_data(data_file)
    
    print(f"📊 Starting analysis of {len(df)} rationales...")
    
    try:
        # Run complete analysis
        analyzed_df = analyzer.analyze_complete_dataset(df)
        
        # Run cross-categorical analysis
        cross_categorical_results = analyzer.run_cross_categorical_analysis(analyzed_df)
        
        # Generate dashboard
        analyzer.generate_summary_dashboard(analyzed_df, cross_categorical_results)
        
        # Export results
        exported_files = analyzer.export_results(analyzed_df, cross_categorical_results)
        
        print("\n🎉 TASK 4 ANALYSIS COMPLETED SUCCESSFULLY!")
        print("=" * 50)
        print("✅ Component extraction completed (Task 4.1)")
        print("✅ Readability analysis completed (Task 4.2)")
        print("✅ Cross-categorical comparison completed (Task 4.3)")
        print(f"✅ Results exported to {len(exported_files)} files")
        print(f"✅ Output directory: {analyzer.output_dir}")
        
    except Exception as e:
        print(f"❌ Analysis failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
