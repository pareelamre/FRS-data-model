"""
Simple test runner for sureness extractor
"""

from sureness_extractor import SurenessExtractor

def test_sureness_extractor():
    print("🧪 Running Unit Tests")
    print("=" * 40)
    
    extractor = SurenessExtractor()
    
    test_cases = [
        ("It will likely pass", "> 0.7", "high_certainty"),
        ("It might possibly fail", "< 0.45", "low_certainty"),
        ("There is a 70% chance", "≈ 0.70 ± 0.03", "numeric_probability"),
        ("It will not pass", "< 0.4", "negation"),
        ("If X, then Y might happen", "< 0.5", "conditional")
    ]
    
    for i, (test_text, expected, test_type) in enumerate(test_cases, 1):
        result = extractor.calculate_sureness_score(test_text)
        score = result['sureness_score']
        
        print(f"{i}. Test: '{test_text}'")
        print(f"   Score: {score:.3f} | Expected: {expected}")
        print(f"   Label: {result['sureness_label']} | Components: {result['modal_high'] + result['modal_mid'] + result['modal_low']} modals")
        
        # Validate expectations
        if test_type == "high_certainty" and score > 0.7:
            print("   ✅ PASS")
        elif test_type == "low_certainty" and score < 0.45:
            print("   ✅ PASS")
        elif test_type == "numeric_probability" and abs(score - 0.70) < 0.03:
            print("   ✅ PASS")
        elif test_type == "negation" and score < 0.4:
            print("   ✅ PASS")
        elif test_type == "conditional" and score < 0.5:  # Should be reduced from baseline
            print("   ✅ PASS")
        else:
            print("   ❌ FAIL")
        print()

if __name__ == "__main__":
    test_sureness_extractor()
