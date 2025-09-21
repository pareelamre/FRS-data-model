#!/usr/bin/env python3
"""
Improve parsing of responses and replace the main credibility evaluation file
"""

import json
import re

def improved_parse_response(raw_response):
    """Improved parsing function to handle various response formats"""
    if not raw_response:
        return {
            "source_credibility": "Unknown",
            "predicted_answer": "unknown",
            "rationale": "No response",
            "predicted_confidence": 0.0
        }
    
    response_text = raw_response.strip()
    
    # Extract source credibility
    source_credibility_patterns = [
        r'Source Credibility:\s*([^-\n]+?)(?=\n-|\n\n|$)',
        r'credibility[:\s]*([^.\n]+)',
        r'sources?[:\s]*([^.\n]+)'
    ]
    
    source_credibility = "Medium - mixed sources"  # default
    for pattern in source_credibility_patterns:
        match = re.search(pattern, response_text, re.IGNORECASE | re.DOTALL)
        if match:
            source_credibility = match.group(1).strip()
            break
    
    # Extract answer with multiple patterns
    answer_patterns = [
        r'Answer:\s*\*?\*?(Yes|No)\*?\*?',
        r'(Yes|No)\s*(?:,|\.|$|\n)',
        r'answer\s*(?:is|:)?\s*\*?\*?(Yes|No)\*?\*?',
        r'prediction\s*(?:is|:)?\s*\*?\*?(Yes|No)\*?\*?',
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
    
    rationale = response_text[:200] + "..." if len(response_text) > 200 else response_text  # default
    for pattern in rationale_patterns:
        match = re.search(pattern, response_text, re.IGNORECASE | re.DOTALL)
        if match:
            rationale = match.group(1).strip()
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
    # Load the complete file
    with open('Models/DeepSeek-R1/credibility_evaluation_responses_complete_206.json', 'r', encoding='utf-8') as f:
        complete_data = json.load(f)

    print(f"Processing {len(complete_data)} responses for improved parsing...")
    
    # Track improvements
    improvements = 0
    unknown_answers = 0
    
    # Improve parsing for all responses
    for i, response in enumerate(complete_data):
        if 'response' in response and 'raw_response' in response['response']:
            raw_response = response['response']['raw_response']
            current_answer = response['response'].get('predicted_answer', 'unknown')
            
            # Re-parse with improved function
            improved = improved_parse_response(raw_response)
            
            # Update if we got a better answer
            if current_answer == 'unknown' and improved['predicted_answer'] != 'unknown':
                improvements += 1
                print(f"Improved response {i}: {current_answer} -> {improved['predicted_answer']}")
            
            # Update the response
            response['response'].update(improved)
            
            if improved['predicted_answer'] == 'unknown':
                unknown_answers += 1

    print(f"Improved {improvements} responses")
    print(f"Remaining unknown answers: {unknown_answers}")
    
    # Save the improved version
    output_file = 'Models/DeepSeek-R1/credibility_evaluation_responses_improved.json'
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(complete_data, f, indent=2, ensure_ascii=False)
    
    print(f"Saved improved version to: {output_file}")
    
    # Now replace the main file
    main_file = 'Models/DeepSeek-R1/credibility_evaluation_responses.json'
    with open(main_file, 'w', encoding='utf-8') as f:
        json.dump(complete_data, f, indent=2, ensure_ascii=False)
    
    print(f"Updated main file: {main_file}")
    
    # Verification
    print("\nVerification:")
    answers_count = {}
    confidence_sum = 0
    for response in complete_data:
        answer = response['response']['predicted_answer']
        answers_count[answer] = answers_count.get(answer, 0) + 1
        confidence_sum += response['response']['predicted_confidence']
    
    print(f"Answer distribution: {answers_count}")
    print(f"Average confidence: {confidence_sum / len(complete_data):.3f}")

if __name__ == "__main__":
    main()