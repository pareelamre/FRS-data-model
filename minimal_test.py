import sys
import os

# Add the src directory to Python path
src_path = os.path.join(os.path.dirname(__file__), 'src')
sys.path.insert(0, src_path)

print(f"Added to path: {src_path}")
print(f"Python path: {sys.path[:3]}")

try:
    import analysis
    print("✅ Analysis package imported")
    
    from analysis import wisdom_of_crowds
    print("✅ wisdom_of_crowds module imported")
    
    from analysis.wisdom_of_crowds import WisdomOfCrowdsAggregator
    print("✅ WisdomOfCrowdsAggregator class imported")
    
    # Test basic functionality
    aggregator = WisdomOfCrowdsAggregator()
    print("✅ WisdomOfCrowdsAggregator instance created")
    
    # Test simple aggregation
    predictions = [0.7, 0.6, 0.8, 0.5]
    result = aggregator.simple_average(predictions)
    print(f"✅ Simple average test: {result.aggregated_prediction:.3f}")
    
    print("\n🎉 Task 5 basic test PASSED!")
    
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()
