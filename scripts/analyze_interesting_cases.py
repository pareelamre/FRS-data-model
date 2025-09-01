"""
Quick Analysis of Extracted Interesting Cases
"""

import pandas as pd
import json

def analyze_interesting_cases():
    print("🔍 INTERESTING CASES ANALYSIS SUMMARY")
    print("=" * 50)
    
    # Load the extracted cases
    df = pd.read_csv('Outputs/Interesting_Cases/interesting_cases.csv')
    
    print(f"📊 Total cases extracted: {len(df)}")
    print(f"📝 Categories covered: {df['category'].nunique()}")
    print()
    
    # Top insights by category
    print("🎯 KEY HIGHLIGHTS BY CATEGORY:")
    print("-" * 35)
    
    # Highest sureness cases
    highest_sureness = df[df['category'].str.contains('Highest Sureness')].nlargest(3, 'sureness_score')
    print("\n🔥 MOST CONFIDENT PREDICTIONS:")
    for _, case in highest_sureness.iterrows():
        print(f"   • {case['model']}: {case['sureness_score']:.3f} - {case['question'][:60]}...")
    
    # Lowest sureness cases
    lowest_sureness = df[df['category'].str.contains('Lowest Sureness')].nsmallest(3, 'sureness_score')
    print("\n🤔 MOST UNCERTAIN PREDICTIONS:")
    for _, case in lowest_sureness.iterrows():
        print(f"   • {case['model']}: {case['sureness_score']:.3f} - {case['question'][:60]}...")
    
    # Most verbose cases
    verbose_cases = df[df['category'] == 'Verbose Rationales'].nlargest(3, 'rationale_length')
    print("\n📚 MOST VERBOSE RATIONALES:")
    for _, case in verbose_cases.iterrows():
        print(f"   • {case['model']}: {case['rationale_length']} words - {case['question'][:60]}...")
    
    # Most modal-heavy cases
    modal_cases = df[df['category'] == 'High Modal Usage'].nlargest(3, 'modal_count')
    print("\n🗣️ HIGHEST MODAL USAGE:")
    for _, case in modal_cases.iterrows():
        print(f"   • {case['model']}: {case['modal_count']} modals - {case['question'][:60]}...")
    
    # Divergent behavior examples
    divergent_cases = df[df['category'] == 'Divergent Model Behavior'].head(3)
    print("\n🔀 DIVERGENT MODEL BEHAVIOR EXAMPLES:")
    for question in divergent_cases['question'].unique()[:2]:
        question_cases = df[df['question'] == question]
        print(f"   📋 Question: {question[:80]}...")
        for _, case in question_cases.iterrows():
            print(f"      {case['model']}: {case['sureness_score']:.3f}")
        print()
    
    # Cases with numeric probabilities
    numeric_cases = df[df['category'].str.contains('Numeric Probability')]
    if len(numeric_cases) > 0:
        print("🔢 NUMERIC PROBABILITY EXAMPLES:")
        for _, case in numeric_cases.head(3).iterrows():
            components = json.loads(case['components_json'])
            numeric_probs = components.get('numeric_probs', [])
            if numeric_probs:
                print(f"   • {case['model']}: {numeric_probs[0]:.1%} prob, {case['sureness_score']:.3f} score")
        print()
    
    # Model-specific patterns
    print("🤖 MODEL-SPECIFIC PATTERNS:")
    print("-" * 25)
    for model in df['model'].unique():
        model_cases = df[df['model'] == model]
        avg_sureness = model_cases['sureness_score'].mean()
        avg_modals = model_cases['modal_count'].mean()
        most_common_category = model_cases['category'].mode().iloc[0]
        
        print(f"{model}:")
        print(f"   • Average sureness in interesting cases: {avg_sureness:.3f}")
        print(f"   • Average modal count: {avg_modals:.1f}")
        print(f"   • Most common interesting category: {most_common_category}")
        print()
    
    print("✨ THESIS INTEGRATION RECOMMENDATIONS:")
    print("-" * 40)
    print("📝 For qualitative analysis, focus on:")
    print("   • Extreme sureness cases (highest/lowest) for each model")
    print("   • Divergent behavior examples showing model differences")
    print("   • High modal usage cases for linguistic analysis")
    print("   • Verbose vs concise rationale comparisons")
    print("   • Cases with numeric probabilities for confidence calibration")
    print()
    print("📊 Use the CSV file for quantitative tables")
    print("📖 Use the Markdown file for thesis appendices")
    print("🔍 Focus on 'selection_reason' column for case justification")

if __name__ == "__main__":
    analyze_interesting_cases()
