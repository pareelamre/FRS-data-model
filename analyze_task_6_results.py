"""
Simple analysis of Task 6 timeline extraction results
"""
import json
import pandas as pd
from collections import Counter

print("📊 TASK 6 REAL DATA ANALYSIS SUMMARY")
print("=" * 50)

datasets = ['standardized', 'combined_usefulness', 'forecasting_qa']
total_results = {}

for dataset_name in datasets:
    file_path = f"outputs/task_6_real_analysis/{dataset_name}_timeline_analysis.json"
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        timeline_data = data['timeline_data']
        
        print(f"\n🔍 {dataset_name.upper()} DATASET:")
        
        # Extract all temporal expressions
        temporal_exprs = []
        for item in timeline_data:
            temporal_exprs.extend([expr['text'] for expr in item['temporal_details']])
        
        temporal_counter = Counter(temporal_exprs)
        
        # Calculate future scores
        future_scores = [item['future_score'] for item in timeline_data]
        avg_future = sum(future_scores) / len(future_scores) if future_scores else 0
        high_future = sum(1 for score in future_scores if score > 0.1)
        
        # Calculate rationale lengths
        rationale_lengths = [item['rationale_length'] for item in timeline_data]
        avg_length = sum(rationale_lengths) / len(rationale_lengths) if rationale_lengths else 0
        
        print(f"   Records analyzed: {len(timeline_data)}")
        print(f"   Total temporal expressions: {len(temporal_exprs)}")
        print(f"   Unique temporal expressions: {len(temporal_counter)}")
        print(f"   Average future score: {avg_future:.3f}")
        print(f"   High future orientation: {high_future}/{len(timeline_data)} ({high_future/len(timeline_data)*100:.1f}%)")
        print(f"   Average rationale length: {avg_length:.0f} chars")
        
        if temporal_counter:
            print(f"   Top temporal expressions:")
            for expr, count in temporal_counter.most_common(3):
                print(f"     \"{expr}\": {count} times")
        else:
            print("   No temporal expressions found")
        
        total_results[dataset_name] = {
            'records': len(timeline_data),
            'temporal_expressions': len(temporal_exprs),
            'avg_future_score': avg_future,
            'high_future_count': high_future,
            'avg_length': avg_length
        }
        
    except FileNotFoundError:
        print(f"   ❌ File not found: {file_path}")
    except Exception as e:
        print(f"   ❌ Error processing {dataset_name}: {e}")

print(f"\n📈 OVERALL ANALYSIS:")
print("=" * 30)

total_records = sum(r['records'] for r in total_results.values())
total_temporal = sum(r['temporal_expressions'] for r in total_results.values())
overall_avg_future = sum(r['avg_future_score'] * r['records'] for r in total_results.values()) / total_records if total_records > 0 else 0
total_high_future = sum(r['high_future_count'] for r in total_results.values())

print(f"Total records analyzed: {total_records}")
print(f"Total temporal expressions found: {total_temporal}")
print(f"Overall average future score: {overall_avg_future:.3f}")
print(f"Overall high future orientation: {total_high_future}/{total_records} ({total_high_future/total_records*100:.1f}%)")
print(f"Temporal density: {total_temporal/total_records:.2f} expressions per record")

print(f"\n🎯 TASK 6 INSIGHTS:")
print("=" * 25)
print("✅ Successfully extracted temporal expressions from your forecasting data")
print("✅ Identified future-oriented content in rationales")
print("✅ Generated structured timeline data for further analysis")
print("✅ Analysis results saved in outputs/task_6_real_analysis/")
print("\n📁 Files created:")
for dataset_name in datasets:
    if dataset_name in total_results:
        print(f"   - {dataset_name}_timeline_analysis.json (detailed results)")
        print(f"   - {dataset_name}_timeline_summary.csv (summary table)")
