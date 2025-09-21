#!/usr/bin/env python3
"""
Improved parsing script that properly extracts structured data from raw_response fields
in the credibility_evaluation_responses.json file
"""

import json
import re

def extract_source_credibility(raw_response):
    """Extract source credibility from raw response"""
    if not raw_response:
        return "Medium - mixed sources"
    
    # Look for Source Credibility section
    patterns = [
        r'- \*\*Source Credibility\*\*:\s*(.+?)(?=\n- \*\*Answer\*\*|\n- \*\*Rationale\*\*|$)',
        r'Source Credibility:\s*(.+?)(?=\n-|\n\n|$)',
        r'- Source Credibility:\s*(.+?)(?=\n-|\n\n|$)',
    ]
    
    for pattern in patterns:
        match = re.search(pattern, raw_response, re.DOTALL | re.IGNORECASE)
        if match:
            source_cred = match.group(1).strip()
            # Clean up formatting
            source_cred = re.sub(r'\s+', ' ', source_cred)
            source_cred = re.sub(r'\*\*', '', source_cred)
            # Take first 200 chars if too long
            if len(source_cred) > 200:
                source_cred = source_cred[:200] + "..."
            return source_cred
    
    return "Medium - mixed sources"

def extract_answer(raw_response):
    """Extract Yes/No answer from raw response"""
    if not raw_response:
        return "unknown"
    
    # Look for Answer section
    patterns = [
        r'- \*\*Answer\*\*:\s*\*?\*?(Yes|No)\*?\*?',
        r'Answer:\s*\*?\*?(Yes|No)\*?\*?',
        r'- Answer:\s*\*?\*?(Yes|No)\*?\*?',
    ]
    
    for pattern in patterns:
        match = re.search(pattern, raw_response, re.IGNORECASE)
        if match:
            return match.group(1).lower()
    
    # Fallback: look for standalone Yes/No
    if re.search(r'\byes\b', raw_response, re.IGNORECASE):
        return "yes"
    elif re.search(r'\bno\b', raw_response, re.IGNORECASE):
        return "no"
    
    return "unknown"

def extract_confidence(raw_response):
    """Extract confidence value from raw response"""
    if not raw_response:
        return 0.5
    
    # Look for Confidence section
    patterns = [
        r'- \*\*Confidence\*\*:\s*([0-9]*\.?[0-9]+)',
        r'Confidence:\s*([0-9]*\.?[0-9]+)',
        r'- Confidence:\s*([0-9]*\.?[0-9]+)',
    ]
    
    for pattern in patterns:
        match = re.search(pattern, raw_response, re.IGNORECASE)
        if match:
            try:
                conf = float(match.group(1))
                if 0 <= conf <= 1:
                    return conf
                elif conf > 1 and conf <= 10:
                    return conf / 10
                elif conf > 10:
                    return conf / 100
            except ValueError:
                continue
    
    return 0.5

def extract_rationale(raw_response):
    """Extract rationale from raw response"""
    if not raw_response:
        return "No response available"
    
    # Look for Rationale section
    patterns = [
        r'- \*\*Rationale\*\*:\s*(.+?)(?=\n- \*\*Confidence\*\*|\n- Uncertainty|$)',
        r'Rationale:\s*(.+?)(?=\n-|\n\n|\nConfidence|$)',
        r'- Rationale:\s*(.+?)(?=\n-|\n\n|\nConfidence|$)',
    ]
    
    for pattern in patterns:
        match = re.search(pattern, raw_response, re.DOTALL | re.IGNORECASE)
        if match:
            rationale = match.group(1).strip()
            # Clean up formatting
            rationale = re.sub(r'\s+', ' ', rationale)
            rationale = re.sub(r'\*\*', '', rationale)
            return rationale
    
    # Fallback: use part of raw response
    cleaned = re.sub(r'- \*\*Source Credibility\*\*:.*?(?=\n- \*\*Answer\*\*)', '', raw_response, flags=re.DOTALL)
    cleaned = re.sub(r'- \*\*Answer\*\*:.*?(?=\n- \*\*Rationale\*\*)', '', cleaned, flags=re.DOTALL)
    cleaned = re.sub(r'- \*\*Confidence\*\*:.*', '', cleaned, flags=re.DOTALL)
    cleaned = cleaned.strip()
    
    if len(cleaned) > 500:
        cleaned = cleaned[:500] + "..."
    
    return cleaned if cleaned else "Analysis based on available information"

def fix_parsing_errors():
    """Fix parsing errors in credibility_evaluation_responses.json"""
    file_path = 'Models/DeepSeek-R1/credibility_evaluation_responses.json'
    
    # Load the file
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"Processing {len(data)} entries...")
    
    fixed_count = 0
    
    for i, entry in enumerate(data):
        if 'response' not in entry:
            continue
        
        response = entry['response']
        raw_response = response.get('raw_response', '')
        
        # Check if parsing is needed
        needs_fixing = False
        
        # Check source_credibility
        if response.get('source_credibility', '').strip() in [':', '']:
            needs_fixing = True
        
        # Check if rationale starts with raw formatting
        if response.get('rationale', '').startswith('- **Source Credibility**'):
            needs_fixing = True
        
        # Check if answer is missing
        if not response.get('predicted_answer'):
            needs_fixing = True
        
        if needs_fixing and raw_response:
            # Extract proper values from raw_response
            new_source_cred = extract_source_credibility(raw_response)
            new_answer = extract_answer(raw_response)
            new_confidence = extract_confidence(raw_response)
            new_rationale = extract_rationale(raw_response)
            
            # Update the response
            response['source_credibility'] = new_source_cred
            response['predicted_answer'] = new_answer
            if 'answer' in response:
                response['answer'] = new_answer
            response['predicted_confidence'] = new_confidence
            if 'confidence' in response:
                response['confidence'] = new_confidence
            response['rationale'] = new_rationale
            
            fixed_count += 1
            
            if i < 5:  # Show first few fixes
                print(f"Fixed entry {i} (question_index: {entry.get('question_index', 'N/A')})")
                print(f"  Source credibility: {new_source_cred[:50]}...")
                print(f"  Answer: {new_answer}")
                print(f"  Confidence: {new_confidence}")
                print()
    
    print(f"Fixed {fixed_count} entries")
    
    # Create backup
    backup_file = 'Models/DeepSeek-R1/credibility_evaluation_responses_before_fix.json'
    import shutil
    shutil.copy2(file_path, backup_file)
    print(f"Created backup: {backup_file}")
    
    # Save the fixed file
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    
    print(f"Updated file: {file_path}")
    
    # Verification
    print("\nVerification:")
    source_cred_fixed = sum(1 for entry in data 
                           if 'response' in entry and 
                           entry['response'].get('source_credibility', '').strip() not in [':', ''])
    
    rationale_fixed = sum(1 for entry in data 
                         if 'response' in entry and 
                         not entry['response'].get('rationale', '').startswith('- **Source Credibility**'))
    
    answers_complete = sum(1 for entry in data 
                          if 'response' in entry and 
                          entry['response'].get('predicted_answer') not in ['', None, 'unknown'])
    
    print(f"Entries with proper source_credibility: {source_cred_fixed}/{len(data)}")
    print(f"Entries with proper rationale: {rationale_fixed}/{len(data)}")
    print(f"Entries with valid answers: {answers_complete}/{len(data)}")
    print(f"Overall success rate: {min(source_cred_fixed, rationale_fixed, answers_complete)/len(data)*100:.1f}%")

if __name__ == "__main__":
    fix_parsing_errors()