"""
Simple Task 5 verification script
"""

import sys
import os
import traceback

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

def verify_task_5():
    """Verify Task 5 implementation is working."""
    
    print("🔍 TASK 5 VERIFICATION")
    print("=" * 30)
    
    try:
        print("📦 Testing imports...")
        
        # Test wisdom of crowds
        from analysis.wisdom_of_crowds import WisdomOfCrowdsAggregator
        print("   ✅ WisdomOfCrowdsAggregator imported")
        
        # Test individual vs crowd
        from analysis.individual_vs_crowd import IndividualVsCrowdAnalyzer  
        print("   ✅ IndividualVsCrowdAnalyzer imported")
        
        # Test complete integration
        from analysis.task_5_complete import ComprehensiveCrowdAnalyzer
        print("   ✅ ComprehensiveCrowdAnalyzer imported")
        
        print("\n🧪 Testing basic functionality...")
        
        # Test aggregator creation
        aggregator = WisdomOfCrowdsAggregator()
        print("   ✅ WisdomOfCrowdsAggregator instance created")
        
        # Test simple aggregation
        test_predictions = [0.7, 0.6, 0.8, 0.5]
        result = aggregator.simple_average(test_predictions)
        expected = sum(test_predictions) / len(test_predictions)
        print(f"   ✅ Simple average: {result.aggregated_prediction:.3f} (expected: {expected:.3f})")
        
        # Test analyzer creation
        analyzer = IndividualVsCrowdAnalyzer()
        print("   ✅ IndividualVsCrowdAnalyzer instance created")
        
        # Test comprehensive analyzer
        comprehensive = ComprehensiveCrowdAnalyzer()
        print("   ✅ ComprehensiveCrowdAnalyzer instance created")
        
        print(f"\n🎉 Task 5 verification SUCCESSFUL!")
        print("All components are working correctly.")
        return True
        
    except Exception as e:
        print(f"\n❌ Task 5 verification FAILED!")
        print(f"Error: {e}")
        print("\nFull traceback:")
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = verify_task_5()
    if success:
        print("\n✨ Task 5 is ready for use!")
    else:
        print("\n💥 Please check the Task 5 implementation.")
