import json

def check_parsing_issues():
    # Load credibility evaluation file
    with open('Models/DeepSeek-R1/credibility_evaluation_responses.json', 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"=== PARSING ISSUES ANALYSIS ===")
    print(f"Total entries: {len(data)}")
    print()
    
    # Check for incomplete parsing
    incomplete_source_cred = []
    incomplete_answer = []
    incomplete_confidence = []
    incomplete_rationale = []
    
    for i, item in enumerate(data):
        if 'response' in item:
            response = item['response']
            
            # Check source_credibility
            if 'source_credibility' in response:
                source_cred = response['source_credibility']
                if source_cred == ":" or source_cred == "" or len(source_cred.strip()) <= 2:
                    incomplete_source_cred.append((i, item.get('question_index', 'N/A')))
            
            # Check predicted_answer
            if 'predicted_answer' in response:
                answer = response['predicted_answer']
                if answer == "" or answer is None:
                    incomplete_answer.append((i, item.get('question_index', 'N/A')))
            
            # Check predicted_confidence
            if 'predicted_confidence' in response:
                conf = response['predicted_confidence']
                if conf == 0.5 or conf is None:  # Default value often indicates unparsed
                    # Let's be more specific and check if it's really unparsed
                    if 'raw_response' in response and '0.5' not in response['raw_response']:
                        incomplete_confidence.append((i, item.get('question_index', 'N/A')))
            
            # Check rationale
            if 'rationale' in response:
                rationale = response['rationale']
                if rationale == "" or rationale is None or rationale.startswith("- **Source Credibility**"):
                    incomplete_rationale.append((i, item.get('question_index', 'N/A')))
    
    print(f"Entries with incomplete source_credibility: {len(incomplete_source_cred)}")
    if incomplete_source_cred:
        print("  Question indices:", [q_idx for _, q_idx in incomplete_source_cred])
        
    print(f"Entries with incomplete predicted_answer: {len(incomplete_answer)}")
    if incomplete_answer:
        print("  Question indices:", [q_idx for _, q_idx in incomplete_answer])
        
    print(f"Entries with potential incomplete confidence: {len(incomplete_confidence)}")
    if incomplete_confidence:
        print("  Question indices:", [q_idx for _, q_idx in incomplete_confidence])
        
    print(f"Entries with incomplete rationale: {len(incomplete_rationale)}")
    if incomplete_rationale:
        print("  Question indices:", [q_idx for _, q_idx in incomplete_rationale])
    
    print()
    
    # Let's examine a few specific cases
    print("=== DETAILED EXAMINATION OF POTENTIAL ISSUES ===")
    
    # Look for entries where source_credibility is just ":"
    for i, item in enumerate(data):
        if 'response' in item and 'source_credibility' in item['response']:
            source_cred = item['response']['source_credibility']
            if source_cred.strip() == ":":
                print(f"Entry {i} (question_index: {item.get('question_index', 'N/A')})")
                print(f"  Source credibility: '{source_cred}'")
                print(f"  Raw response preview: {item['response'].get('raw_response', '')[:100]}...")
                print()
                
    # Also check for entries where multiple fields might be unparsed
    print("=== ENTRIES WITH MULTIPLE PARSING ISSUES ===")
    
    for i, item in enumerate(data):
        if 'response' in item:
            response = item['response']
            issues = []
            
            # Check all parsing issues
            if response.get('source_credibility', '').strip() in [':', '']:
                issues.append('source_credibility')
            if response.get('predicted_answer', '') == '':
                issues.append('predicted_answer')
            if response.get('rationale', '').startswith('- **Source Credibility**'):
                issues.append('rationale_format')
            if response.get('predicted_confidence') == 0.5 and 'confidence' in response.get('raw_response', ''):
                # Check if raw response has different confidence
                raw = response.get('raw_response', '')
                if 'confidence' in raw.lower() and '0.5' not in raw:
                    issues.append('confidence')
            
            if len(issues) >= 2:  # Multiple issues
                print(f"Entry {i} (question_index: {item.get('question_index', 'N/A')}): {', '.join(issues)}")

if __name__ == "__main__":
    check_parsing_issues()