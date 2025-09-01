"""
Practical Application of Task 6: Timeline Summarization Extension
to Real Forecasting Data

This script demonstrates how to apply Task 6 to your actual thesis data.
"""

import sys
import os
import pandas as pd
import json
from datetime import datetime

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

def load_real_forecasting_data():
    """Load your actual forecasting datasets."""
    
    print("📂 Loading Real Forecasting Data")
    print("=" * 40)
    
    datasets = {}
    
    try:
        # 1. Load standardized dataset (single model - DeepSeek-R1)
        standardized_path = "datasets/standardized_dataset.csv"
        if os.path.exists(standardized_path):
            datasets['standardized'] = pd.read_csv(standardized_path)
            print(f"   ✅ Loaded standardized dataset: {len(datasets['standardized'])} records")
        
        # 2. Load combined usefulness scored data 
        combined_path = "combined_usefulness_scored.csv"
        if os.path.exists(combined_path):
            datasets['combined_usefulness'] = pd.read_csv(combined_path)
            print(f"   ✅ Loaded combined usefulness data: {len(datasets['combined_usefulness'])} records")
        
        # 3. Load rationale analysis data
        rationale_path = "rationale_analysis_output/complete_analysis_dataset.csv"
        if os.path.exists(rationale_path):
            datasets['rationale_analysis'] = pd.read_csv(rationale_path)
            print(f"   ✅ Loaded rationale analysis data: {len(datasets['rationale_analysis'])} records")
        
        # 4. Load the JSON forecasting data
        json_path = "forecasting_qa_news.json"
        if os.path.exists(json_path):
            with open(json_path, 'r', encoding='utf-8') as f:
                json_data = json.load(f)
            
            # Convert to DataFrame for questions with rationales (from news articles)
            records = []
            for item in json_data[:50]:  # Limit to first 50 for demo
                if isinstance(item, dict) and 'question' in item and 'news_articles' in item:
                    question = item['question']
                    for article in item.get('news_articles', []):
                        if 'summary_llm' in article and article['summary_llm']:
                            records.append({
                                'question_id': item.get('id', 'unknown'),
                                'question': question,
                                'rationale': article['summary_llm'],
                                'model': 'LLM_Summary',
                                'source': 'forecasting_qa_news',
                                'categories': item.get('categories', [])
                            })
            
            if records:
                datasets['forecasting_qa'] = pd.DataFrame(records)
                print(f"   ✅ Loaded ForecastingQA data: {len(datasets['forecasting_qa'])} records")
        
        print(f"\n📊 Total datasets loaded: {len(datasets)}")
        return datasets
        
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        return {}

def prepare_data_for_task_6(datasets):
    """Prepare data in the format expected by Task 6."""
    
    print("\n🔧 Preparing Data for Task 6 Analysis")
    print("=" * 45)
    
    prepared_datasets = {}
    
    # 1. Prepare standardized dataset
    if 'standardized' in datasets:
        df = datasets['standardized'].copy()
        
        # Create the format expected by Task 6
        prepared_df = pd.DataFrame({
            'question_id': range(len(df)),
            'question': df['question'],
            'rationale': df['rationale'],
            'model': 'DeepSeek-R1',  # Single model in this dataset
            'source': 'standardized_dataset'
        })
        
        prepared_datasets['standardized'] = prepared_df
        print(f"   ✅ Prepared standardized data: {len(prepared_df)} records")
    
    # 2. Prepare combined usefulness data
    if 'combined_usefulness' in datasets:
        df = datasets['combined_usefulness'].copy()
        
        # This already has the right format
        prepared_df = pd.DataFrame({
            'question_id': range(len(df)),
            'question': df['question'],
            'rationale': df['rationale_text'],
            'model': df['model'],
            'source': 'combined_usefulness'
        })
        
        prepared_datasets['combined_usefulness'] = prepared_df
        print(f"   ✅ Prepared combined usefulness data: {len(prepared_df)} records")
    
    # 3. Prepare forecasting QA data  
    if 'forecasting_qa' in datasets:
        df = datasets['forecasting_qa'].copy()
        
        prepared_df = pd.DataFrame({
            'question_id': df['question_id'],
            'question': df['question'],
            'rationale': df['rationale'],
            'model': df['model'],
            'source': 'forecasting_qa_news'
        })
        
        prepared_datasets['forecasting_qa'] = prepared_df
        print(f"   ✅ Prepared ForecastingQA data: {len(prepared_df)} records")
    
    return prepared_datasets

def run_task_6_on_real_data(prepared_datasets):
    """Run Task 6 analysis on real forecasting data."""
    
    print("\n🚀 Running Task 6 Analysis on Real Data")
    print("=" * 50)
    
    try:
        # Add current directory to path to ensure imports work
        current_dir = os.path.dirname(os.path.abspath(__file__))
        src_dir = os.path.join(current_dir, 'src')
        if src_dir not in sys.path:
            sys.path.insert(0, src_dir)
        
        from analysis.task_6_complete import ComprehensiveTimelineSummarizer
        
        results = {}
        
        for dataset_name, df in prepared_datasets.items():
            print(f"\n📋 Analyzing {dataset_name} dataset...")
            
            # Initialize analyzer for this dataset
            analyzer = ComprehensiveTimelineSummarizer(
                use_advanced_models=False,  # Use basic models for demo
                output_dir=f"outputs/task_6_real_data/{dataset_name}"
            )
            
            # Run analysis
            try:
                dataset_results = analyzer.run_complete_timeline_analysis(
                    df,
                    question_id_col='question_id',
                    rationale_col='rationale',
                    model_col='model',
                    save_results=True
                )
                
                results[dataset_name] = dataset_results
                
                # Display key results
                print(f"   ✅ Analysis completed for {dataset_name}")
                print(f"      Questions analyzed: {len(dataset_results.question_summaries)}")
                print(f"      Timeline events: {len(dataset_results.timeline_events)}")
                print(f"      Forecast events: {len(dataset_results.forecast_events)}")
                print(f"      Files exported: {len(dataset_results.export_paths)}")
                
            except Exception as e:
                print(f"   ❌ Error analyzing {dataset_name}: {e}")
                continue
        
        return results
        
    except ImportError as e:
        print(f"❌ Task 6 modules not available: {e}")
        print("   Please ensure dependencies are installed or use basic timeline extraction")
        return {}

def demonstrate_timeline_extraction_only(prepared_datasets):
    """Demonstrate basic timeline extraction without full Task 6."""
    
    print("\n🔍 Basic Timeline Extraction Demonstration")
    print("=" * 50)
    
    # Simple timeline extraction using regex patterns
    import re
    from datetime import datetime
    
    # Temporal patterns
    temporal_patterns = [
        r'\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4}\b',
        r'\b\d{1,2}/\d{1,2}/\d{4}\b',
        r'\b\d{4}-\d{1,2}-\d{1,2}\b',
        r'\b(?:next|this|coming)\s+(?:week|month|year|decade)\b',
        r'\b(?:in|within)\s+\d+\s+(?:days?|weeks?|months?|years?)\b',
        r'\b(?:by|before|after|until)\s+\d{4}\b',
        r'\b(?:Q[1-4])\s+\d{4}\b',
        r'\b(?:early|mid|late)\s+\d{4}\b'
    ]
    
    compiled_patterns = [re.compile(pattern, re.IGNORECASE) for pattern in temporal_patterns]
    
    results = {}
    
    for dataset_name, df in prepared_datasets.items():
        print(f"\n📅 Extracting timelines from {dataset_name}...")
        
        timeline_data = []
        
        for idx, row in df.head(10).iterrows():  # Analyze first 10 records
            question = row['question']
            rationale = str(row['rationale'])
            
            # Extract temporal expressions
            temporal_expressions = []
            for pattern in compiled_patterns:
                for match in pattern.finditer(rationale):
                    temporal_expressions.append({
                        'text': match.group(),
                        'start': match.start(),
                        'end': match.end()
                    })
            
            # Look for future indicators
            future_keywords = ['will', 'shall', 'going to', 'expected', 'likely', 'predicted']
            future_score = sum(1 for keyword in future_keywords if keyword in rationale.lower()) / len(future_keywords)
            
            timeline_data.append({
                'question_id': row['question_id'],
                'question': question,
                'model': row['model'],
                'temporal_expressions': len(temporal_expressions),
                'temporal_details': temporal_expressions,
                'future_score': future_score,
                'rationale_length': len(rationale)
            })
        
        results[dataset_name] = timeline_data
        
        # Summary statistics
        total_temporal = sum(item['temporal_expressions'] for item in timeline_data)
        avg_future_score = sum(item['future_score'] for item in timeline_data) / len(timeline_data)
        
        print(f"   ✅ Processed {len(timeline_data)} records")
        print(f"      Total temporal expressions: {total_temporal}")
        print(f"      Average future score: {avg_future_score:.2f}")
        print(f"      Records with temporal expressions: {sum(1 for item in timeline_data if item['temporal_expressions'] > 0)}")
    
    return results

def analyze_timeline_patterns(timeline_results):
    """Analyze patterns in the timeline extraction results."""
    
    print("\n📊 Timeline Pattern Analysis")
    print("=" * 35)
    
    for dataset_name, timeline_data in timeline_results.items():
        print(f"\n🔍 Analysis for {dataset_name}:")
        
        if not timeline_data:
            print("   No data to analyze")
            continue
        
        # Extract temporal expressions text
        all_temporal_expressions = []
        for item in timeline_data:
            for expr in item['temporal_details']:
                all_temporal_expressions.append(expr['text'])
        
        # Count most common temporal expressions
        from collections import Counter
        temporal_counter = Counter(all_temporal_expressions)
        
        print(f"   📅 Temporal Expression Analysis:")
        print(f"      Total unique expressions: {len(temporal_counter)}")
        print(f"      Most common expressions:")
        for expr, count in temporal_counter.most_common(5):
            print(f"         '{expr}': {count} times")
        
        # Future orientation analysis
        future_scores = [item['future_score'] for item in timeline_data]
        avg_future = sum(future_scores) / len(future_scores)
        high_future = sum(1 for score in future_scores if score > 0.3)
        
        print(f"   🔮 Future Orientation Analysis:")
        print(f"      Average future score: {avg_future:.2f}")
        print(f"      High future orientation: {high_future}/{len(timeline_data)} ({high_future/len(timeline_data)*100:.1f}%)")
        
        # Question complexity analysis
        rationale_lengths = [item['rationale_length'] for item in timeline_data]
        avg_length = sum(rationale_lengths) / len(rationale_lengths)
        
        print(f"   📝 Rationale Analysis:")
        print(f"      Average rationale length: {avg_length:.0f} characters")
        print(f"      Complex rationales (>1000 chars): {sum(1 for length in rationale_lengths if length > 1000)}")

def save_analysis_results(timeline_results, output_dir="outputs/task_6_real_analysis"):
    """Save analysis results to files."""
    
    print(f"\n💾 Saving Analysis Results to {output_dir}")
    print("=" * 50)
    
    os.makedirs(output_dir, exist_ok=True)
    
    for dataset_name, timeline_data in timeline_results.items():
        
        # Save detailed results as JSON
        output_file = os.path.join(output_dir, f"{dataset_name}_timeline_analysis.json")
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump({
                'dataset_name': dataset_name,
                'analysis_timestamp': datetime.now().isoformat(),
                'total_records': len(timeline_data),
                'timeline_data': timeline_data
            }, f, indent=2, ensure_ascii=False)
        
        print(f"   ✅ Saved {dataset_name} analysis to {output_file}")
        
        # Save summary CSV
        summary_data = []
        for item in timeline_data:
            summary_data.append({
                'question_id': item['question_id'],
                'question': item['question'][:100] + '...' if len(item['question']) > 100 else item['question'],
                'model': item['model'],
                'temporal_expressions_count': item['temporal_expressions'],
                'future_score': item['future_score'],
                'rationale_length': item['rationale_length']
            })
        
        summary_df = pd.DataFrame(summary_data)
        summary_file = os.path.join(output_dir, f"{dataset_name}_timeline_summary.csv")
        summary_df.to_csv(summary_file, index=False)
        
        print(f"   ✅ Saved {dataset_name} summary to {summary_file}")

def main():
    """Main execution function."""
    
    print("🎯 TASK 6: REAL DATA APPLICATION")
    print("=" * 50)
    print("Applying Timeline Summarization Extension to your actual forecasting data")
    print(f"Analysis started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Load real data
    datasets = load_real_forecasting_data()
    
    if not datasets:
        print("❌ No datasets could be loaded. Please check file paths.")
        return
    
    # Prepare data for Task 6
    prepared_datasets = prepare_data_for_task_6(datasets)
    
    if not prepared_datasets:
        print("❌ No datasets could be prepared.")
        return
    
    # Try full Task 6 analysis first
    print("\n🎯 Attempting Full Task 6 Analysis...")
    task_6_results = run_task_6_on_real_data(prepared_datasets)
    
    # If that fails, fall back to basic timeline extraction
    if not task_6_results:
        print("\n🔄 Falling back to Basic Timeline Extraction...")
        timeline_results = demonstrate_timeline_extraction_only(prepared_datasets)
        
        # Analyze patterns
        analyze_timeline_patterns(timeline_results)
        
        # Save results
        save_analysis_results(timeline_results)
    
    else:
        print(f"\n🎉 Full Task 6 Analysis Completed Successfully!")
        print(f"   Datasets analyzed: {len(task_6_results)}")
        for dataset_name, results in task_6_results.items():
            print(f"   {dataset_name}: {len(results.question_summaries)} summaries generated")
    
    print(f"\n✅ Analysis completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("📁 Check the outputs/ directory for results and visualizations")

if __name__ == "__main__":
    main()
