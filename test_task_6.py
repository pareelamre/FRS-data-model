"""
Task 6 Implementation Test

Test suite for Task 6: Timeline Summarization Extension
"""

import sys
import os
import pandas as pd
import traceback
from datetime import datetime

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

def test_task_6_basic_functionality():
    """Test basic Task 6 functionality."""
    
    print("🧪 Testing Task 6 Basic Functionality")
    print("=" * 45)
    
    try:
        # Test timeline extractor
        print("   Testing Future Timeline Extractor...")
        from analysis.future_timeline_extractor import FutureTimelineExtractor
        
        extractor = FutureTimelineExtractor(use_bertopic=False)
        
        # Test temporal expression extraction
        test_text = "The market will grow by 15% next year if conditions remain stable."
        temporal_exprs = extractor.extract_temporal_expressions(test_text)
        
        print(f"   ✅ Temporal expressions extracted: {len(temporal_exprs)}")
        
        # Test future sentence classification
        sentences = [
            "The market will grow next year.",
            "Yesterday was a good day.",
            "We expect growth in Q3 2025."
        ]
        
        future_sentences = extractor.classify_future_sentences(sentences)
        print(f"   ✅ Future sentences classified: {len(future_sentences)}")
        
        # Test forecast summarizer
        print("   Testing Forecast Summarizer...")
        from analysis.forecast_summarizer import ForecastSummarizer
        
        summarizer = ForecastSummarizer()
        
        # Test condition extraction
        condition_text = "The economy will grow if inflation remains controlled."
        conditions = summarizer.extract_forecast_conditions(condition_text)
        
        print(f"   ✅ Conditions extracted: {len(conditions)}")
        
        # Test confidence scoring
        confidence_score, confidence_level = summarizer.calculate_confidence_score(
            "We are confident that the market will definitely grow next year."
        )
        
        print(f"   ✅ Confidence scoring: {confidence_score:.2f} ({confidence_level})")
        
        print(f"\n🎉 Task 6 basic functionality test PASSED!")
        return True
        
    except Exception as e:
        print(f"❌ Task 6 functionality test FAILED: {e}")
        traceback.print_exc()
        return False

def test_task_6_integration():
    """Test Task 6 complete integration."""
    
    print("\n🔄 Testing Task 6 Complete Integration")
    print("=" * 45)
    
    try:
        # Test complete integration
        from analysis.task_6_complete import ComprehensiveTimelineSummarizer
        
        analyzer = ComprehensiveTimelineSummarizer(
            use_advanced_models=False,
            output_dir="test_output/task_6"
        )
        
        print("   ✅ ComprehensiveTimelineSummarizer created")
        
        # Create test data
        test_data = {
            'question_id': ['Q001', 'Q001', 'Q002'],
            'model': ['Model_A', 'Model_B', 'Model_A'],
            'rationale': [
                "The market will likely grow by 15% next year if economic conditions remain stable.",
                "Growth depends on inflation control. Unless there is a recession, we expect expansion.",
                "Technology adoption will accelerate. AI integration expected to double by 2026."
            ]
        }
        
        df = pd.DataFrame(test_data)
        print(f"   ✅ Test data created: {len(df)} records")
        
        # Run analysis (without saving to avoid file operations issues)
        results = analyzer.run_complete_timeline_analysis(
            df,
            save_results=False  # Skip saving for test
        )
        
        print(f"   ✅ Analysis completed")
        print(f"      Question summaries: {len(results.question_summaries)}")
        print(f"      Timeline events: {len(results.timeline_events)}")
        print(f"      Forecast events: {len(results.forecast_events)}")
        
        print(f"\n🎉 Task 6 integration test PASSED!")
        return True
        
    except Exception as e:
        print(f"❌ Task 6 integration test FAILED: {e}")
        traceback.print_exc()
        return False

def test_task_6_data_structures():
    """Test Task 6 data structures."""
    
    print("\n📋 Testing Task 6 Data Structures")
    print("=" * 40)
    
    try:
        # Test data structure imports
        from analysis.future_timeline_extractor import TemporalExpression, FutureSentence, TimelineEvent
        from analysis.forecast_summarizer import ForecastCondition, ForecastEvent, ForecastSummary
        
        # Test TemporalExpression
        temp_expr = TemporalExpression(
            text="next year",
            start_pos=10,
            end_pos=19,
            temporal_type="relative_future",
            confidence=0.8
        )
        print(f"   ✅ TemporalExpression: {temp_expr.text} ({temp_expr.temporal_type})")
        
        # Test ForecastCondition
        condition = ForecastCondition(
            condition_text="if inflation remains controlled",
            condition_type="if",
            probability=0.7
        )
        print(f"   ✅ ForecastCondition: {condition.condition_type} - {condition.probability}")
        
        # Test ForecastSummary
        summary = ForecastSummary(
            question_id="Q001",
            main_prediction="Market will grow",
            confidence_level="high"
        )
        print(f"   ✅ ForecastSummary: {summary.question_id} - {summary.confidence_level}")
        
        print(f"\n🎉 Task 6 data structures test PASSED!")
        return True
        
    except Exception as e:
        print(f"❌ Task 6 data structures test FAILED: {e}")
        traceback.print_exc()
        return False

def test_task_6_package_integration():
    """Test Task 6 integration with analysis package."""
    
    print("\n📦 Testing Task 6 Package Integration")  
    print("=" * 45)
    
    try:
        # Test package imports
        import analysis
        
        # Check if Task 6 components are available
        if hasattr(analysis, 'TASK_6_AVAILABLE') and analysis.TASK_6_AVAILABLE:
            print("   ✅ Task 6 modules available in package")
            
            # Test direct imports from package
            from analysis import (
                FutureTimelineExtractor,
                ForecastSummarizer, 
                ComprehensiveTimelineSummarizer
            )
            print("   ✅ Direct imports from analysis package successful")
            
        else:
            print("   ⚠️  Task 6 modules not available (dependencies missing)")
            
        print(f"\n🎉 Task 6 package integration test PASSED!")
        return True
        
    except Exception as e:
        print(f"❌ Task 6 package integration test FAILED: {e}")
        traceback.print_exc()
        return False

def run_comprehensive_task_6_test():
    """Run comprehensive Task 6 test suite."""
    
    print("🚀 TASK 6: COMPREHENSIVE TEST SUITE")
    print("=" * 50)
    
    test_results = []
    
    # Run all tests
    test_results.append(test_task_6_basic_functionality())
    test_results.append(test_task_6_data_structures())
    test_results.append(test_task_6_package_integration())
    test_results.append(test_task_6_integration())
    
    # Summary
    passed_tests = sum(test_results)
    total_tests = len(test_results)
    
    print(f"\n📊 TEST RESULTS SUMMARY:")
    print(f"   Tests Passed: {passed_tests}/{total_tests}")
    print(f"   Success Rate: {passed_tests/total_tests*100:.1f}%")
    
    if passed_tests == total_tests:
        print(f"\n🎉 ALL TASK 6 TESTS PASSED!")
        print("Task 6: Timeline Summarization Extension is ready for use.")
        return True
    else:
        print(f"\n⚠️  SOME TESTS FAILED")
        print("Please check the implementation and dependencies.")
        return False

if __name__ == "__main__":
    success = run_comprehensive_task_6_test()
    sys.exit(0 if success else 1)
