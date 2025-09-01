"""
Pearson Correlation Matrix Analysis Report Generator

This script provides detailed analysis and interpretation of Pearson correlation coefficients
between evaluation metrics for forecasting models, including statistical significance testing,
effect size interpretation, and practical recommendations.

Author: Research Analysis Script
Date: August 2025
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# ========== CONFIGURATION ========== #
INPUT_DIR = "Outputs/Correlation_Analysis"
OUTPUT_DIR = "Outputs/Pearson_Analysis"
CORRELATION_DATA_FILE = "correlation_analysis_data.csv"

# Correlation strength thresholds
THRESHOLDS = {
    'very_weak': 0.0,
    'weak': 0.3,
    'moderate': 0.5,
    'strong': 0.7,
    'very_strong': 0.9
}

# Visualization settings
plt.style.use('default')
plt.rcParams.update({
    'font.size': 12,
    'axes.titlesize': 16,
    'axes.labelsize': 14,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 12,
    'figure.titlesize': 16,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight'
})

# ========== ANALYSIS FUNCTIONS ========== #

def load_data():
    """Load correlation analysis data."""
    data_path = os.path.join(INPUT_DIR, CORRELATION_DATA_FILE)
    
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data file not found: {data_path}")
    
    df = pd.read_csv(data_path)
    print(f"✅ Loaded data: {len(df)} samples, {len(df.columns)} features")
    return df

def calculate_pearson_matrix_with_significance(df):
    """Calculate Pearson correlation matrix with significance tests."""
    # Select numeric columns only
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [col for col in numeric_cols if col not in ['model']]
    
    if len(numeric_cols) < 2:
        raise ValueError("Insufficient numeric columns for correlation analysis")
    
    numeric_df = df[numeric_cols].dropna()
    
    # Calculate correlation matrix
    corr_matrix = numeric_df.corr(method='pearson')
    
    # Calculate p-values
    n_vars = len(numeric_cols)
    p_matrix = pd.DataFrame(index=numeric_cols, columns=numeric_cols, dtype=float)
    
    for i, col1 in enumerate(numeric_cols):
        for j, col2 in enumerate(numeric_cols):
            if i == j:
                p_matrix.loc[col1, col2] = 0.0
            else:
                data1 = numeric_df[col1].dropna()
                data2 = numeric_df[col2].dropna()
                common_idx = data1.index.intersection(data2.index)
                
                if len(common_idx) > 3:
                    try:
                        _, p_val = pearsonr(data1[common_idx], data2[common_idx])
                        p_matrix.loc[col1, col2] = p_val
                    except:
                        p_matrix.loc[col1, col2] = 1.0
                else:
                    p_matrix.loc[col1, col2] = 1.0
    
    return corr_matrix, p_matrix, numeric_df

def categorize_correlations(corr_matrix, p_matrix, alpha=0.05):
    """Categorize correlations by strength and significance."""
    correlations = []
    
    for i in range(len(corr_matrix.columns)):
        for j in range(i+1, len(corr_matrix.columns)):
            var1 = corr_matrix.columns[i]
            var2 = corr_matrix.columns[j]
            r_val = corr_matrix.iloc[i, j]
            p_val = p_matrix.iloc[i, j]
            
            if not np.isnan(r_val):
                # Determine strength category
                abs_r = abs(r_val)
                if abs_r >= THRESHOLDS['very_strong']:
                    strength = 'Very Strong'
                elif abs_r >= THRESHOLDS['strong']:
                    strength = 'Strong'
                elif abs_r >= THRESHOLDS['moderate']:
                    strength = 'Moderate'
                elif abs_r >= THRESHOLDS['weak']:
                    strength = 'Weak'
                else:
                    strength = 'Very Weak'
                
                # Determine direction
                direction = 'Positive' if r_val > 0 else 'Negative'
                
                # Determine significance
                significant = p_val < alpha
                
                correlations.append({
                    'Variable_1': var1,
                    'Variable_2': var2,
                    'Correlation': r_val,
                    'P_Value': p_val,
                    'Abs_Correlation': abs_r,
                    'Strength': strength,
                    'Direction': direction,
                    'Significant': significant,
                    'Effect_Size': interpret_effect_size(abs_r)
                })
    
    return pd.DataFrame(correlations)

def interpret_effect_size(abs_correlation):
    """Interpret correlation as effect size (Cohen's conventions)."""
    if abs_correlation >= 0.5:
        return 'Large'
    elif abs_correlation >= 0.3:
        return 'Medium'
    elif abs_correlation >= 0.1:
        return 'Small'
    else:
        return 'Negligible'

def generate_summary_statistics(corr_df):
    """Generate summary statistics for correlations."""
    stats = {
        'total_correlations': len(corr_df),
        'significant_correlations': (corr_df['Significant'] == True).sum(),
        'positive_correlations': (corr_df['Direction'] == 'Positive').sum(),
        'negative_correlations': (corr_df['Direction'] == 'Negative').sum(),
        'strength_distribution': corr_df['Strength'].value_counts().to_dict(),
        'effect_size_distribution': corr_df['Effect_Size'].value_counts().to_dict(),
        'mean_correlation': corr_df['Abs_Correlation'].mean(),
        'median_correlation': corr_df['Abs_Correlation'].median(),
        'max_correlation': corr_df['Abs_Correlation'].max(),
        'min_correlation': corr_df['Abs_Correlation'].min()
    }
    return stats

def create_detailed_visualizations(corr_matrix, p_matrix, corr_df):
    """Create detailed visualizations for Pearson analysis."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 1. Annotated Correlation Matrix with Significance Stars
    plt.figure(figsize=(16, 14))
    
    # Create annotation matrix
    annot_matrix = corr_matrix.copy()
    for i in range(len(corr_matrix.columns)):
        for j in range(len(corr_matrix.columns)):
            if i != j:
                r_val = corr_matrix.iloc[i, j]
                p_val = p_matrix.iloc[i, j]
                
                if p_val < 0.001:
                    stars = '***'
                elif p_val < 0.01:
                    stars = '**'
                elif p_val < 0.05:
                    stars = '*'
                else:
                    stars = ''
                
                annot_matrix.iloc[i, j] = f'{r_val:.2f}{stars}'
            else:
                annot_matrix.iloc[i, j] = '1.00'
    
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    
    sns.heatmap(corr_matrix, 
                mask=mask,
                annot=annot_matrix.values,
                fmt='',
                cmap='RdBu_r',
                center=0,
                square=True,
                linewidths=0.5,
                cbar_kws={"shrink": .8})
    
    plt.title('Pearson Correlation Matrix with Significance Levels\n(*p<0.05, **p<0.01, ***p<0.001)')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'pearson_matrix_with_significance.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Correlation Strength Distribution
    plt.figure(figsize=(12, 8))
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    
    # Strength distribution
    strength_counts = corr_df['Strength'].value_counts()
    colors = ['red', 'orange', 'yellow', 'lightgreen', 'darkgreen']
    ax1.pie(strength_counts.values, labels=strength_counts.index, autopct='%1.1f%%',
            colors=colors[:len(strength_counts)], startangle=90)
    ax1.set_title('Distribution of Correlation Strengths')
    
    # Direction distribution
    direction_counts = corr_df['Direction'].value_counts()
    ax2.bar(direction_counts.index, direction_counts.values, 
            color=['blue', 'red'], alpha=0.7)
    ax2.set_title('Positive vs Negative Correlations')
    ax2.set_ylabel('Count')
    
    # Significance distribution
    sig_counts = corr_df['Significant'].value_counts()
    ax3.pie(sig_counts.values, labels=['Non-significant', 'Significant'], 
            autopct='%1.1f%%', colors=['lightcoral', 'lightgreen'], startangle=90)
    ax3.set_title('Statistical Significance (p < 0.05)')
    
    # Correlation magnitude histogram
    ax4.hist(corr_df['Abs_Correlation'], bins=20, color='skyblue', 
             edgecolor='black', alpha=0.7)
    ax4.axvline(corr_df['Abs_Correlation'].mean(), color='red', 
                linestyle='--', label=f'Mean: {corr_df["Abs_Correlation"].mean():.3f}')
    ax4.set_xlabel('Absolute Correlation')
    ax4.set_ylabel('Frequency')
    ax4.set_title('Distribution of Correlation Magnitudes')
    ax4.legend()
    ax4.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'correlation_distributions.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. Top Correlations by Category
    plt.figure(figsize=(14, 10))
    
    # Get top correlations by strength
    top_positive = corr_df[corr_df['Direction'] == 'Positive'].nlargest(10, 'Abs_Correlation')
    top_negative = corr_df[corr_df['Direction'] == 'Negative'].nlargest(10, 'Abs_Correlation')
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 12))
    
    # Top positive correlations
    if not top_positive.empty:
        labels = [f"{row['Variable_1'][:20]} - {row['Variable_2'][:20]}" 
                 for _, row in top_positive.iterrows()]
        colors = ['green' if row['Significant'] else 'lightgreen' 
                 for _, row in top_positive.iterrows()]
        
        bars1 = ax1.barh(range(len(top_positive)), top_positive['Correlation'], 
                        color=colors)
        ax1.set_yticks(range(len(top_positive)))
        ax1.set_yticklabels(labels, fontsize=10)
        ax1.set_xlabel('Correlation Coefficient')
        ax1.set_title('Top 10 Positive Correlations\n(Dark green = significant, Light green = non-significant)')
        ax1.grid(axis='x', alpha=0.3)
        
        # Add correlation values as text
        for i, (_, row) in enumerate(top_positive.iterrows()):
            ax1.text(row['Correlation'] + 0.01, i, f"{row['Correlation']:.3f}", 
                    va='center', fontweight='bold')
    
    # Top negative correlations (by absolute value)
    if not top_negative.empty:
        labels = [f"{row['Variable_1'][:20]} - {row['Variable_2'][:20]}" 
                 for _, row in top_negative.iterrows()]
        colors = ['red' if row['Significant'] else 'lightcoral' 
                 for _, row in top_negative.iterrows()]
        
        bars2 = ax2.barh(range(len(top_negative)), top_negative['Correlation'], 
                        color=colors)
        ax2.set_yticks(range(len(top_negative)))
        ax2.set_yticklabels(labels, fontsize=10)
        ax2.set_xlabel('Correlation Coefficient')
        ax2.set_title('Top 10 Negative Correlations\n(Dark red = significant, Light red = non-significant)')
        ax2.grid(axis='x', alpha=0.3)
        
        # Add correlation values as text
        for i, (_, row) in enumerate(top_negative.iterrows()):
            ax2.text(row['Correlation'] - 0.01, i, f"{row['Correlation']:.3f}", 
                    va='center', ha='right', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'top_correlations_by_direction.png'), dpi=300, bbox_inches='tight')
    plt.close()

def generate_detailed_report(corr_matrix, p_matrix, corr_df, stats, df):
    """Generate comprehensive Pearson correlation analysis report."""
    report_path = os.path.join(OUTPUT_DIR, 'pearson_correlation_detailed_report.txt')
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("DETAILED PEARSON CORRELATION ANALYSIS REPORT\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Dataset: {len(df)} samples across {len(df['model'].unique())} models\n")
        f.write(f"Variables analyzed: {len(corr_matrix.columns)} numeric features\n\n")
        
        # Executive Summary
        f.write("EXECUTIVE SUMMARY\n")
        f.write("-" * 20 + "\n")
        f.write(f"• Total variable pairs examined: {stats['total_correlations']}\n")
        f.write(f"• Statistically significant correlations: {stats['significant_correlations']} ")
        f.write(f"({stats['significant_correlations']/stats['total_correlations']*100:.1f}%)\n")
        f.write(f"• Positive correlations: {stats['positive_correlations']} ")
        f.write(f"({stats['positive_correlations']/stats['total_correlations']*100:.1f}%)\n")
        f.write(f"• Negative correlations: {stats['negative_correlations']} ")
        f.write(f"({stats['negative_correlations']/stats['total_correlations']*100:.1f}%)\n")
        f.write(f"• Mean absolute correlation: {stats['mean_correlation']:.3f}\n")
        f.write(f"• Strongest correlation: {stats['max_correlation']:.3f}\n\n")
        
        # Correlation Strength Distribution
        f.write("CORRELATION STRENGTH DISTRIBUTION\n")
        f.write("-" * 35 + "\n")
        for strength, count in stats['strength_distribution'].items():
            percentage = count / stats['total_correlations'] * 100
            f.write(f"• {strength}: {count} ({percentage:.1f}%)\n")
        f.write("\n")
        
        # Effect Size Distribution
        f.write("EFFECT SIZE DISTRIBUTION (Cohen's Conventions)\n")
        f.write("-" * 45 + "\n")
        for effect, count in stats['effect_size_distribution'].items():
            percentage = count / stats['total_correlations'] * 100
            f.write(f"• {effect}: {count} ({percentage:.1f}%)\n")
        f.write("\n")
        
        # Top 15 Strongest Correlations
        f.write("TOP 15 STRONGEST CORRELATIONS\n")
        f.write("-" * 30 + "\n")
        top_correlations = corr_df.nlargest(15, 'Abs_Correlation')
        
        for i, (_, row) in enumerate(top_correlations.iterrows(), 1):
            sig_marker = "***" if row['P_Value'] < 0.001 else "**" if row['P_Value'] < 0.01 else "*" if row['P_Value'] < 0.05 else ""
            f.write(f"{i:2d}. {row['Variable_1']} <-> {row['Variable_2']}\n")
            f.write(f"    r = {row['Correlation']:6.3f}{sig_marker}, p = {row['P_Value']:.4f}\n")
            f.write(f"    Strength: {row['Strength']}, Effect Size: {row['Effect_Size']}\n\n")
        
        # Strongest Positive Correlations
        f.write("STRONGEST POSITIVE CORRELATIONS (r > 0.5)\n")
        f.write("-" * 40 + "\n")
        strong_positive = corr_df[(corr_df['Direction'] == 'Positive') & 
                                 (corr_df['Abs_Correlation'] > 0.5)].sort_values('Correlation', ascending=False)
        
        if not strong_positive.empty:
            for _, row in strong_positive.iterrows():
                sig_marker = "***" if row['P_Value'] < 0.001 else "**" if row['P_Value'] < 0.01 else "*" if row['P_Value'] < 0.05 else ""
                f.write(f"• {row['Variable_1']} <-> {row['Variable_2']}\n")
                f.write(f"  r = {row['Correlation']:.3f}{sig_marker} (p = {row['P_Value']:.4f})\n")
                f.write(f"  Interpretation: Strong positive relationship - as one increases, the other tends to increase\n\n")
        else:
            f.write("No strong positive correlations (r > 0.5) found.\n\n")
        
        # Strongest Negative Correlations
        f.write("STRONGEST NEGATIVE CORRELATIONS (r < -0.5)\n")
        f.write("-" * 40 + "\n")
        strong_negative = corr_df[(corr_df['Direction'] == 'Negative') & 
                                 (corr_df['Abs_Correlation'] > 0.5)].sort_values('Correlation')
        
        if not strong_negative.empty:
            for _, row in strong_negative.iterrows():
                sig_marker = "***" if row['P_Value'] < 0.001 else "**" if row['P_Value'] < 0.01 else "*" if row['P_Value'] < 0.05 else ""
                f.write(f"• {row['Variable_1']} <-> {row['Variable_2']}\n")
                f.write(f"  r = {row['Correlation']:.3f}{sig_marker} (p = {row['P_Value']:.4f})\n")
                f.write(f"  Interpretation: Strong negative relationship - as one increases, the other tends to decrease\n\n")
        else:
            f.write("No strong negative correlations (r < -0.5) found.\n\n")
        
        # Potential Redundancies
        f.write("POTENTIAL METRIC REDUNDANCIES (r > 0.8)\n")
        f.write("-" * 40 + "\n")
        redundant = corr_df[corr_df['Abs_Correlation'] > 0.8].sort_values('Abs_Correlation', ascending=False)
        
        if not redundant.empty:
            f.write("The following metric pairs show very high correlations and may be measuring\n")
            f.write("similar constructs. Consider removing one from each pair to reduce redundancy:\n\n")
            for _, row in redundant.iterrows():
                f.write(f"• {row['Variable_1']} <-> {row['Variable_2']} (r = {row['Correlation']:.3f})\n")
        else:
            f.write("No highly redundant metrics (r > 0.8) detected.\n")
        f.write("\n")
        
        # Interpretation Guidelines
        f.write("INTERPRETATION GUIDELINES\n")
        f.write("-" * 25 + "\n")
        f.write("Correlation Strength (Cohen's conventions):\n")
        f.write("• 0.10 - 0.29: Small effect\n")
        f.write("• 0.30 - 0.49: Medium effect\n")
        f.write("• 0.50 - 1.00: Large effect\n\n")
        
        f.write("Statistical Significance:\n")
        f.write("• * p < 0.05 (significant)\n")
        f.write("• ** p < 0.01 (highly significant)\n")
        f.write("• *** p < 0.001 (very highly significant)\n\n")
        
        f.write("Practical Implications:\n")
        f.write("• Strong positive correlations suggest metrics measure similar constructs\n")
        f.write("• Strong negative correlations indicate inverse relationships\n")
        f.write("• Very high correlations (r > 0.8) may indicate redundancy\n")
        f.write("• Non-significant correlations suggest independence between metrics\n")
        f.write("• Consider factor analysis if many strong correlations exist\n")
    
    print(f"📄 Detailed Pearson analysis report saved to: {report_path}")

# ========== MAIN EXECUTION ========== #

def main():
    """Main execution function."""
    print("📊 Starting Detailed Pearson Correlation Analysis")
    print("=" * 55)
    
    try:
        # Load data
        print("\n1. Loading correlation data...")
        df = load_data()
        
        # Calculate Pearson matrix with significance
        print("\n2. Calculating Pearson correlations and significance tests...")
        corr_matrix, p_matrix, numeric_df = calculate_pearson_matrix_with_significance(df)
        print(f"✅ Computed {len(corr_matrix.columns)}x{len(corr_matrix.columns)} correlation matrix")
        
        # Categorize correlations
        print("\n3. Categorizing correlations by strength and significance...")
        corr_df = categorize_correlations(corr_matrix, p_matrix)
        print(f"✅ Analyzed {len(corr_df)} unique variable pairs")
        
        # Generate summary statistics
        print("\n4. Computing summary statistics...")
        stats = generate_summary_statistics(corr_df)
        print(f"✅ Found {stats['significant_correlations']} significant correlations")
        
        # Create visualizations
        print("\n5. Creating detailed visualizations...")
        create_detailed_visualizations(corr_matrix, p_matrix, corr_df)
        print("✅ Generated correlation visualizations")
        
        # Generate detailed report
        print("\n6. Generating comprehensive report...")
        generate_detailed_report(corr_matrix, p_matrix, corr_df, stats, df)
        
        # Save correlation data
        corr_output_path = os.path.join(OUTPUT_DIR, 'correlation_details.csv')
        corr_df.to_csv(corr_output_path, index=False)
        print(f"💾 Correlation details saved to: {corr_output_path}")
        
        print(f"\n✅ Analysis complete! All outputs saved in: {OUTPUT_DIR}")
        
        # Quick summary
        print(f"\n🔍 QUICK INSIGHTS:")
        print(f"   • {stats['significant_correlations']}/{stats['total_correlations']} correlations are statistically significant")
        print(f"   • {stats['strength_distribution'].get('Strong', 0) + stats['strength_distribution'].get('Very Strong', 0)} strong+ correlations detected")
        print(f"   • Mean correlation magnitude: {stats['mean_correlation']:.3f}")
        print(f"   • Strongest correlation: {stats['max_correlation']:.3f}")
        
    except Exception as e:
        print(f"❌ Error during analysis: {str(e)}")
        raise

if __name__ == "__main__":
    main()
