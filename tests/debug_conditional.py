"""
Debug test for conditional penalty
"""

from sureness_extractor import SurenessExtractor

def debug_conditional():
    extractor = SurenessExtractor(debug=True)
    
    test_text = "If X, then Y will happen"
    print(f"Testing: '{test_text}'")
    
    # Check conditional detection
    conditional_count = extractor.count_conditionals(test_text)
    print(f"Conditional count: {conditional_count}")
    
    # Check modal detection
    tokens = extractor.tokenize_with_positions(test_text)
    cue_matches = extractor.find_modals_and_certainty(tokens)
    print(f"Modal/certainty matches: {cue_matches}")
    
    # Full analysis
    result = extractor.calculate_sureness_score(test_text)
    print(f"Final result: {result}")
    
    # Parse components JSON
    import json
    components = json.loads(result['sureness_components_json'])
    print(f"Base score: {components['base_score']}")
    print(f"Final score: {components['final_score']}")
    print(f"Conditional count in components: {components['conditional_count']}")

if __name__ == "__main__":
    debug_conditional()
