#!/usr/bin/env python3
"""
Parse and fix null values in the existing credibility_evaluation_responses.json file
Focus on response fields: source_credibility, answer, confidence, rationale
"""

import json
import re

def improved_parse_response(raw_response):
    """Improved parsing function to handle various response formats"""
    if not raw_response:
        return {
            "source_credibility": "Medium - mixed sources",
            "predicted_answer": "unknown", 
            "rationale": "No response available",
            "predicted_confidence": 0.5
        }
    
    response_text = raw_response.strip()


    # Extract source credibility
    source_credibility_patterns = [
        r'Source Credibility:\s*([^-\n]+?)(?=\n-|\n\n|$)',
        r'credibility[:\s]*([^.\n]+)',
        r'sources?[:\s]*([^.\n]+)',
        r'-\s*\*?\*?([^:]+?):\s*([^.\n]+)'  # Pattern for "- **Source**: High/Medium/Low"
    ]
    
    source_credibility = "Medium - mixed sources"  # default
    for pattern in source_credibility_patterns:
        match = re.search(pattern, response_text, re.IGNORECASE | re.DOTALL)
        if match:
            if len(match.groups()) > 1:
                source_credibility = f"{match.group(1).strip()}: {match.group(2).strip()}"
            else:
                source_credibility = match.group(1).strip()
            # Clean up formatting
            source_credibility = re.sub(r'\*+', '', source_credibility)
            source_credibility = source_credibility.replace('\n', ' ').strip()
            break
    
    # Extract answer with multiple patterns
    answer_patterns = [
        r'Answer:\s*\*?\*?(Yes|No)\*?\*?',
        r'answer[:\s]*\*?\*?(Yes|No)\*?\*?',
        r'prediction[:\s]*\*?\*?(Yes|No)\*?\*?',
        r'(Yes|No)\s*(?:,|\.|$|\n)',
        r'likely\s*\*?\*?(Yes|No)\*?\*?',
        r'probably\s*\*?\*?(Yes|No)\*?\*?'
    ]
    
    answer = "unknown"
    for pattern in answer_patterns:
        match = re.search(pattern, response_text, re.IGNORECASE)
        if match:
            answer = match.group(1).lower()
            break
    
    # If still unknown, use simple heuristics
    if answer == "unknown":
        response_lower = response_text.lower()
        yes_count = response_lower.count('yes')
        no_count = response_lower.count('no')
        
        if yes_count > no_count and yes_count > 0:
            answer = "yes"
        elif no_count > yes_count and no_count > 0:
            answer = "no"
        elif 'likely' in response_lower or 'probably' in response_lower:
            if 'unlikely' in response_lower or 'not likely' in response_lower:
                answer = "no"
            else:
                answer = "yes"
    
    # Extract rationale
    rationale_patterns = [
        r'Rationale:\s*([^-]+?)(?=\n-|\n\n|$)',
        r'reasoning:\s*([^-\n]+)',
        r'because\s*([^.\n]+)',
        r'explanation:\s*([^-\n]+)'
    ]
    
    rationale = response_text[:300] + "..." if len(response_text) > 300 else response_text  # default
    for pattern in rationale_patterns:
        match = re.search(pattern, response_text, re.IGNORECASE | re.DOTALL)
        if match:
            rationale = match.group(1).strip()
            # Clean up formatting
            rationale = re.sub(r'\*+', '', rationale)
            rationale = rationale.replace('\n', ' ').strip()
            break
    
    # Extract confidence
    confidence_patterns = [
        r'Confidence:\s*\*?\*?([0-9]*\.?[0-9]+)\*?\*?',
        r'confidence\s*(?:is|of|:)?\s*([0-9]*\.?[0-9]+)',
        r'([0-9]*\.?[0-9]+)\s*confidence',
        r'([0-9]*\.?[0-9]+)\s*(?:out of 1|/1\.0)'
    ]
    
    confidence = 0.5  # default
    for pattern in confidence_patterns:
        match = re.search(pattern, response_text, re.IGNORECASE)
        if match:
            try:
                conf_value = float(match.group(1))
                if 0 <= conf_value <= 1:
                    confidence = conf_value
                elif conf_value > 1 and conf_value <= 10:  # Scale down if out of 10
                    confidence = conf_value / 10
                elif conf_value > 10 and conf_value <= 100:  # Scale down if percentage
                    confidence = conf_value / 100
                break
            except ValueError:
                continue
    
    return {
        "source_credibility": source_credibility,
        "predicted_answer": answer,
        "rationale": rationale,
        "predicted_confidence": confidence
    }

def main():
    # Load the current credibility evaluation file
    file_path = 'Models/DeepSeek-R1/credibility_evaluation_responses.json'
    
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    print(f"Processing {len(data)} responses for improved parsing...")
    
    # Track improvements
    improvements = 0
    null_fixes = 0
    
    # Process each response
    for i, response in enumerate(data):
        if 'response' not in response:
            continue
            
        response_obj = response['response']
        
        # Check for null values or missing fields
        needs_parsing = False
        
        if response_obj.get('source_credibility') is None:
            needs_parsing = True
            null_fixes += 1
            
        if response_obj.get('predicted_answer') is None or response_obj.get('answer') is None:
            needs_parsing = True
            null_fixes += 1
            
        if response_obj.get('predicted_confidence') is None or response_obj.get('confidence') is None:
            needs_parsing = True
            null_fixes += 1
            
        if response_obj.get('rationale') is None:
            needs_parsing = True
            null_fixes += 1
        
        # Also check if current values are empty or "unknown"
        current_answer = response_obj.get('predicted_answer') or response_obj.get('answer', '')
        if current_answer in ['unknown', '', None]:
            needs_parsing = True
        
        if needs_parsing and 'raw_response' in response_obj:
            raw_response = response_obj['raw_response']
            
            # Re-parse with improved function
            improved = improved_parse_response(raw_response)
            
            # Update the response object
            response_obj['source_credibility'] = improved['source_credibility']
            response_obj['predicted_answer'] = improved['predicted_answer']
            response_obj['rationale'] = improved['rationale']
            response_obj['predicted_confidence'] = improved['predicted_confidence']
            
            # Also update legacy field names if they exist
            if 'answer' in response_obj:
                response_obj['answer'] = improved['predicted_answer']
            if 'confidence' in response_obj:
                response_obj['confidence'] = improved['predicted_confidence']
            
            improvements += 1
            
            if i < 5:  # Show first few improvements
                print(f"Improved response {i}: {current_answer} -> {improved['predicted_answer']}")

    print(f"Fixed {null_fixes} null values")
    print(f"Improved {improvements} responses")
    
    # Create backup
    backup_file = 'Models/DeepSeek-R1/credibility_evaluation_responses_backup.json'
    import shutil
    shutil.copy2(file_path, backup_file)
    print(f"Created backup: {backup_file}")
    
    # Save the improved version
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    
    print(f"Updated main file: {file_path}")
    
    # Verification
    print("\nVerification:")
    answers_count = {}
    confidence_sum = 0
    null_count = 0
    
    for response in data:
        if 'response' in response:
            answer = response['response'].get('predicted_answer') or response['response'].get('answer', 'null')
            confidence = response['response'].get('predicted_confidence') or response['response'].get('confidence', 0)
            
            if answer is None:
                null_count += 1
                answer = 'null'
                
            answers_count[answer] = answers_count.get(answer, 0) + 1
            confidence_sum += confidence if confidence is not None else 0
    
    print(f"Answer distribution: {answers_count}")
    print(f"Remaining null answers: {null_count}")
    print(f"Average confidence: {confidence_sum / len(data):.3f}")

if __name__ == "__main__":
    main()