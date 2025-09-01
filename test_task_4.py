"""
Simple test script for Task 4 components
"""

import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

def test_task_4_imports():
    """Test that all Task 4 modules can be imported."""
    
    print("🧪 Testing Task 4 Module Imports")
    print("=" * 40)
    
    try:
        from analysis.rationale_components_extractor import RationaleComponentsExtractor
        print("✅ RationaleComponentsExtractor imported successfully")
    except Exception as e:
        print(f"❌ RationaleComponentsExtractor import failed: {e}")
        return False
    
    try:
        from analysis.readability_analyzer import ReadabilityAnalyzer
        print("✅ ReadabilityAnalyzer imported successfully")
    except Exception as e:
        print(f"❌ ReadabilityAnalyzer import failed: {e}")
        return False
    
    try:
        from analysis.cross_categorical_analyzer import CrossCategoricalAnalyzer
        print("✅ CrossCategoricalAnalyzer imported successfully")
    except Exception as e:
        print(f"❌ CrossCategoricalAnalyzer import failed: {e}")
        return False
    
    try:
        from analysis.task_4_complete import ComprehensiveRationaleAnalyzer
        print("✅ ComprehensiveRationaleAnalyzer imported successfully")
    except Exception as e:
        print(f"❌ ComprehensiveRationaleAnalyzer import failed: {e}")
        return False
    
    return True

def test_basic_functionality():
    """Test basic functionality of Task 4 components."""
    
    print("\n🔧 Testing Basic Functionality")
    print("=" * 35)
    
    try:
        # Test component extractor
        from analysis.rationale_components_extractor import RationaleComponentsExtractor
        extractor = RationaleComponentsExtractor()
        
        test_text = "If the market continues to grow, then I expect a 15% increase. I believe this will happen because consumer confidence is high."
        components = extractor.extract_components(test_text)
        
        print(f"✅ Component extraction test: Found {components.total_components} components")
        
        # Test readability analyzer
        from analysis.readability_analyzer import ReadabilityAnalyzer
        analyzer = ReadabilityAnalyzer(use_spacy=False, use_textstat=False)  # Use fallback methods
        
        metrics = analyzer.analyze_readability(test_text)
        print(f"✅ Readability analysis test: Flesch score = {metrics.flesch_reading_ease:.1f}")
        
        # Test cross-categorical analyzer
        from analysis.cross_categorical_analyzer import CrossCategoricalAnalyzer
        cat_analyzer = CrossCategoricalAnalyzer()
        print("✅ Cross-categorical analyzer initialized")
        
        return True
        
    except Exception as e:
        print(f"❌ Functionality test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Run all tests."""
    
    print("🚀 TASK 4: MODULE VALIDATION")
    print("=" * 50)
    
    # Test imports
    imports_ok = test_task_4_imports()
    
    if imports_ok:
        # Test functionality
        functionality_ok = test_basic_functionality()
        
        if functionality_ok:
            print("\n🎉 ALL TESTS PASSED!")
            print("Task 4 implementation is ready for use.")
            return True
        else:
            print("\n❌ Functionality tests failed")
            return False
    else:
        print("\n❌ Import tests failed")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
