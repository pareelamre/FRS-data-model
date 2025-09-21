#!/usr/bin/env python3
"""
Fix duplicates in credibility evaluation responses and ensure exactly 206 unique questions.
Also fix any remaining parsing issues.
"""

import json
import re
import os
from collections import defaultdict

def improved_parse_response(response_text):
    """Improved parsing function to handle different response formats."""
    if not response_text:
        return {
            "source_credibility": None,
            "answer": None,
            "rationale": None,
            "confidence": None,
            "raw_response": response_text
        }
    
    parsed = {
        "source_credibility": None,
        "answer": None,
        "rationale": None,
        "confidence": None,
        "raw_response": response_text
    }
    
    # Extract Source Credibility - handle both formats
    source_match = re.search(r'(?:\*\*)?Source Credibility(?:\*\*)?\s*:?\s*(.*?)(?=(?:\*\*)?Answer(?:\*\*)?|\n\n|$)', response_text, re.DOTALL | re.IGNORECASE)
    if source_match:
        source_text = source_match.group(1).strip()
        # Clean up formatting
        source_text = re.sub(r'\n\s*-\s*', '; ', source_text)
        source_text = re.sub(r'\s+', ' ', source_text)
        parsed["source_credibility"] = source_text[:500]  # Limit length
    
    # Extract Answer - look for **No** or **Yes** format as well
    answer_match = re.search(r'(?:\*\*)?Answer(?:\*\*)?\s*:?\s*(?:\*\*)?(Yes|No)(?:\*\*)?', response_text, re.IGNORECASE)
    if answer_match:
        parsed["answer"] = answer_match.group(1).lower()
    
    # Extract Rationale
    rationale_match = re.search(r'(?:\*\*)?Rationale(?:\*\*)?\s*:?\s*(.*?)(?=(?:\*\*)?Confidence(?:\*\*)?|\n\n|$)', response_text, re.DOTALL | re.IGNORECASE)
    if rationale_match:
        rationale_text = rationale_match.group(1).strip()
        # Clean up formatting and remove trailing dashes
        rationale_text = re.sub(r'\s+', ' ', rationale_text)
        rationale_text = rationale_text.rstrip(' -')  # Remove trailing dashes
        parsed["rationale"] = rationale_text[:1000]  # Limit length
    
    # Extract Confidence - look for **0.75** format as well
    confidence_match = re.search(r'(?:\*\*)?Confidence(?:\*\*)?\s*:?\s*(?:\*\*)?((?:[0-9]*\.?[0-9]+))(?:\*\*)?', response_text, re.IGNORECASE)
    if confidence_match:
        try:
            conf_val = float(confidence_match.group(1))
            # Handle confidence values > 1.0 (assume they're percentages)
            if conf_val > 1.0:
                conf_val = conf_val / 100.0
            parsed["confidence"] = conf_val
        except (ValueError, AttributeError):
            parsed["confidence"] = None
    
    return parsed

def fix_duplicates_and_parsing():
    """Fix duplicates and parsing issues in the credibility evaluation file."""
    
    final_file = "Models/DeepSeek-R1/credibility_evaluation_all_206_responses.json"
    
    if not os.path.exists(final_file):
        print(f"Error: {final_file} not found!")
        return
    
    print(f"Loading data from {final_file}...")
    with open(final_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"Original data contains {len(data)} entries")
    
    # Group by question ID to identify duplicates
    id_groups = defaultdict(list)
    for item in data:
        if "original_question_data" in item and "id" in item["original_question_data"]:
            question_id = item["original_question_data"]["id"]
            id_groups[question_id].append(item)
    
    print(f"Found {len(id_groups)} unique question IDs")
    
    # For each question ID, keep only the best response (most recent or most complete)
    unique_responses = []
    
    for question_id, responses in id_groups.items():
        if len(responses) == 1:
            # Only one response, just check parsing
            response = responses[0]
        else:
            # Multiple responses, choose the best one
            print(f"Question ID {question_id} has {len(responses)} duplicate responses")
            
            # Score responses based on completeness and recency
            scored_responses = []
            for resp in responses:
                score = 0
                
                # Check parsing completeness
                if resp["response"]["answer"] is not None:
                    score += 2
                if resp["response"]["confidence"] is not None:
                    score += 2
                if resp["response"]["source_credibility"] is not None:
                    score += 1
                if resp["response"]["rationale"] is not None:
                    score += 1
                
                # Prefer more recent responses
                if "query_timestamp" in resp:
                    try:
                        from datetime import datetime
                        timestamp = datetime.fromisoformat(resp["query_timestamp"])
                        # Add small bonus for recency (newer = higher score)
                        score += (timestamp.year - 2020) * 0.1
                    except:
                        pass
                
                scored_responses.append((score, resp))
            
            # Sort by score and take the best one
            scored_responses.sort(key=lambda x: x[0], reverse=True)
            response = scored_responses[0][1]
            print(f"  Selected response with score {scored_responses[0][0]}")
        
        # Fix parsing if needed
        if (response["response"]["answer"] is None or 
            response["response"]["confidence"] is None):
            
            if "raw_response" in response["response"] and response["response"]["raw_response"]:
                print(f"  Fixing parsing for question ID {question_id}")
                new_parsed = improved_parse_response(response["response"]["raw_response"])
                
                # Update only the null fields
                for key in ["answer", "confidence", "source_credibility", "rationale"]:
                    if response["response"][key] is None and new_parsed[key] is not None:
                        response["response"][key] = new_parsed[key]
        
        unique_responses.append(response)
    
    # Sort by question ID for consistency
    unique_responses.sort(key=lambda x: x["original_question_data"]["id"])
    
    print(f"\nAfter deduplication: {len(unique_responses)} unique responses")
    
    # Verify we have all 206 questions from the original dataset
    with open('forecasting_qa_news_after_2024_filtered.json', 'r', encoding='utf-8') as f:
        original_data = json.load(f)
    
    original_ids = set(q['id'] for q in original_data)
    response_ids = set(r["original_question_data"]["id"] for r in unique_responses)
    
    missing_ids = original_ids - response_ids
    extra_ids = response_ids - original_ids
    
    if missing_ids:
        print(f"⚠️  Missing {len(missing_ids)} question IDs: {sorted(missing_ids)}")
    if extra_ids:
        print(f"⚠️  Extra {len(extra_ids)} question IDs: {sorted(extra_ids)}")
    
    if len(unique_responses) == 206 and not missing_ids and not extra_ids:
        print("✅ Perfect! Exactly 206 unique questions from the original dataset")
    
    # Save the cleaned file
    clean_file = "Models/DeepSeek-R1/credibility_evaluation_206_cleaned.json"
    with open(clean_file, 'w', encoding='utf-8') as f:
        json.dump(unique_responses, f, indent=2, ensure_ascii=False)
    
    print(f"\n✅ Cleaned data saved to: {clean_file}")
    
    # Generate summary statistics
    successful_answers = sum(1 for r in unique_responses if r["response"]["answer"] is not None)
    successful_confidence = sum(1 for r in unique_responses if r["response"]["confidence"] is not None)
    successful_source_cred = sum(1 for r in unique_responses if r["response"]["source_credibility"] is not None)
    successful_rationale = sum(1 for r in unique_responses if r["response"]["rationale"] is not None)
    
    print(f"\n📊 Final Statistics:")
    print(f"Total responses: {len(unique_responses)}")
    print(f"Successfully parsed answers: {successful_answers}/{len(unique_responses)} ({successful_answers/len(unique_responses)*100:.1f}%)")
    print(f"Successfully parsed confidence: {successful_confidence}/{len(unique_responses)} ({successful_confidence/len(unique_responses)*100:.1f}%)")
    print(f"Successfully parsed source credibility: {successful_source_cred}/{len(unique_responses)} ({successful_source_cred/len(unique_responses)*100:.1f}%)")
    print(f"Successfully parsed rationale: {successful_rationale}/{len(unique_responses)} ({successful_rationale/len(unique_responses)*100:.1f}%)")
    
    # Show some examples of parsing issues if any
    parsing_issues = []
    for r in unique_responses[:10]:  # Check first 10
        if (r["response"]["answer"] is None or r["response"]["confidence"] is None):
            parsing_issues.append(r["original_question_data"]["id"])
    
    if parsing_issues:
        print(f"\n⚠️  Parsing issues found in questions: {parsing_issues[:5]}")
        print("Raw response example:")
        for r in unique_responses:
            if r["original_question_data"]["id"] == parsing_issues[0]:
                print(f"'{r['response']['raw_response'][:200]}...'")
                break

def main():
    """Main function."""
    print("=== Fix Duplicates and Parsing Issues ===")
    fix_duplicates_and_parsing()

if __name__ == "__main__":
    main()