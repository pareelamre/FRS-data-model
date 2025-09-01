"""
Quick test for Task 5 implementation
"""

import sys
import os
import numpy as np
import pandas as pd

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

def test_task_5_basic_functionality():
    """Test basic functionality of Task 5 components."""
    
    print("🧪 Testing Task 5 Basic Functionality")
    print("=" * 45)
    
    try:
        # Test wisdom of crowds aggregator
        from analysis.wisdom_of_crowds import WisdomOfCrowdsAggregator
        
        aggregator = WisdomOfCrowdsAggregator()
        
        # Test simple aggregation
        predictions = [0.7, 0.6, 0.8, 0.5]
        result = aggregator.simple_average(predictions)
        
        print(f"✅ Simple average aggregation: {result.aggregated_prediction:.3f}")
        
        # Test confidence weighted
        confidence_scores = [0.8, 0.9, 0.7, 0.6]
        conf_result = aggregator.confidence_weighted_aggregation(predictions, confidence_scores)
        
        print(f"✅ Confidence weighted aggregation: {conf_result.aggregated_prediction:.3f}")
        
        # Test individual vs crowd analyzer
        from analysis.individual_vs_crowd import IndividualVsCrowdAnalyzer
        
        perf_analyzer = IndividualVsCrowdAnalyzer()
        
        # Test metrics calculation
        test_preds = np.array([0.7, 0.8, 0.6, 0.9])
        test_true = np.array([1, 1, 0, 1])
        
        metrics = perf_analyzer.calculate_prediction_accuracy(test_preds, test_true)
        
        print(f"✅ Performance metrics calculation: Accuracy = {metrics.get('accuracy', 0):.3f}")
        
        print(f"\n🎉 Task 5 basic functionality test PASSED!")
        return True
        
    except Exception as e:
        print(f"❌ Task 5 functionality test FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False

def create_test_dataset():
    """Create a small test dataset for validation."""
    
    np.random.seed(42)
    
    # Create sample predictions
    models = ['Model_A', 'Model_B', 'Model_C']
    n_questions = 20
    
    data = []
    
    for q_id in range(n_questions):
        true_val = np.random.choice([0, 1])
        
        for model in models:
            # Add some model-specific bias
            if model == 'Model_A':
                bias = 0.1
            elif model == 'Model_B':
                bias = -0.05
            else:
                bias = 0.0
            
            pred = np.clip(true_val + bias + np.random.normal(0, 0.2), 0.01, 0.99)
            conf = np.random.uniform(0.5, 1.0)
            
            data.append({
                'question_id': f'Q{q_id:02d}',
                'model': model,
                'prediction': pred,
                'confidence': conf,
                'true_value': true_val
            })
    
    return pd.DataFrame(data)

def test_full_pipeline():
    """Test the complete Task 5 pipeline."""
    
    print("\n🔄 Testing Complete Task 5 Pipeline")
    print("=" * 45)
    
    try:
        # Create test data
        df = create_test_dataset()
        print(f"📊 Created test dataset: {len(df)} predictions")
        
        # Test aggregation
        from analysis.wisdom_of_crowds import WisdomOfCrowdsAggregator
        
        aggregator = WisdomOfCrowdsAggregator()
        agg_df = aggregator.aggregate_predictions(
            df,
            prediction_column='prediction',
            confidence_column='confidence',
            methods=['simple_average', 'confidence_weighted', 'median']
        )
        
        print(f"✅ Aggregation completed: {len(agg_df)} groups processed")
        
        # Test performance comparison
        from analysis.individual_vs_crowd import IndividualVsCrowdAnalyzer
        
        analyzer = IndividualVsCrowdAnalyzer()
        comparison = analyzer.compare_individual_vs_crowd(
            df, agg_df, true_values_column='true_value'
        )
        
        print(f"✅ Performance comparison completed")
        print(f"   Individual models: {len(comparison.individual_performance)}")
        print(f"   Crowd methods: {len(comparison.crowd_performance)}")
        
        # Test diversity calculation
        from analysis.wisdom_of_crowds import calculate_ensemble_diversity
        
        pivot_df = df.pivot(index='question_id', columns='model', values='prediction')
        pred_matrix = pivot_df.fillna(pivot_df.mean()).values
        
        diversity = calculate_ensemble_diversity(pred_matrix)
        print(f"✅ Diversity analysis completed")
        print(f"   Correlation diversity: {diversity.get('correlation_diversity', 0):.3f}")
        
        print(f"\n🎉 Complete Task 5 pipeline test PASSED!")
        return True
        
    except Exception as e:
        print(f"❌ Pipeline test FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Run all Task 5 tests."""
    
    print("🚀 TASK 5: COMPREHENSIVE TESTING")
    print("=" * 50)
    
    # Test basic functionality
    basic_test = test_task_5_basic_functionality()
    
    # Test full pipeline
    pipeline_test = test_full_pipeline()
    
    # Overall result
    if basic_test and pipeline_test:
        print(f"\n🎉 ALL TASK 5 TESTS PASSED!")
        print("Task 5 implementation is ready for use.")
        return True
    else:
        print(f"\n❌ SOME TESTS FAILED")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
