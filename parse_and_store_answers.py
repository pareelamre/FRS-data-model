#!/usr/bin/env python3
"""
Parse all responses to extract and store predicted answers and confidence values.
"""

import json
import re
import os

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
        answer_text = answer_match.group(1).strip('*').lower()
        parsed["answer"] = answer_text
    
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

def parse_and_store_answers():
    """Parse all responses and ensure predicted answers and confidence are stored."""
    
    # Check for the cleaned dataset file
    cleaned_file = "Models/DeepSeek-R1/credibility_evaluation_206_cleaned.json"
    
    if not os.path.exists(cleaned_file):
        print(f"Error: {cleaned_file} not found!")
        print("Available files:")
        models_dir = "Models/DeepSeek-R1"
        if os.path.exists(models_dir):
            for f in os.listdir(models_dir):
                if f.endswith('.json'):
                    print(f"  - {f}")
        return
    
    print(f"Loading data from {cleaned_file}...")
    with open(cleaned_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"Processing {len(data)} responses...")
    
    # Statistics tracking
    fixed_count = 0
    total_with_answers = 0
    total_with_confidence = 0
    unparseable_responses = []
    
    for i, item in enumerate(data):
        question_id = item["original_question_data"]["id"]
        response = item["response"]
        
        # Check if parsing is needed
        needs_parsing = (
            response["answer"] is None or 
            response["confidence"] is None or
            response["source_credibility"] is None or
            response["rationale"] is None
        )
        
        if needs_parsing and "raw_response" in response and response["raw_response"]:
            print(f"Parsing question {question_id}...")
            
            # Re-parse the response
            new_parsed = improved_parse_response(response["raw_response"])
            
            # Update fields that are currently null
            for key in ["answer", "confidence", "source_credibility", "rationale"]:
                if response[key] is None and new_parsed[key] is not None:
                    response[key] = new_parsed[key]
                    if key in ["answer", "confidence"]:
                        fixed_count += 1
            
            # If still no answer/confidence, mark as unparseable
            if response["answer"] is None or response["confidence"] is None:
                unparseable_responses.append({
                    "question_id": question_id,
                    "question": item["original_question_data"]["question"][:100],
                    "raw_response": response["raw_response"][:200] if response["raw_response"] else "No raw response"
                })
        
        # Update statistics
        if response["answer"] is not None:
            total_with_answers += 1
        if response["confidence"] is not None:
            total_with_confidence += 1
        
        # Add predicted_answer and predicted_confidence fields for easier access
        item["predicted_answer"] = response["answer"]
        item["predicted_confidence"] = response["confidence"]
        
        # Also add the ground truth answer for comparison
        item["ground_truth_answer"] = item["original_question_data"]["answer"]
    
    # Save the updated data
    output_file = "Models/DeepSeek-R1/credibility_evaluation_206_parsed.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    
    print(f"\n✅ Parsed data saved to: {output_file}")
    
    # Print statistics
    print(f"\n📊 Parsing Statistics:")
    print(f"Total responses: {len(data)}")
    print(f"Responses with answers: {total_with_answers}/{len(data)} ({total_with_answers/len(data)*100:.1f}%)")
    print(f"Responses with confidence: {total_with_confidence}/{len(data)} ({total_with_confidence/len(data)*100:.1f}%)")
    print(f"Fields fixed during parsing: {fixed_count}")
    
    if unparseable_responses:
        print(f"\n⚠️  {len(unparseable_responses)} responses still have parsing issues:")
        for item in unparseable_responses[:5]:  # Show first 5
            print(f"  - Question {item['question_id']}: {item['question']}...")
            print(f"    Raw response: {item['raw_response']}...")
            print()
    
    # Create a summary of answers
    answer_counts = {"yes": 0, "no": 0, "null": 0}
    confidence_stats = []
    
    for item in data:
        answer = item["predicted_answer"]
        confidence = item["predicted_confidence"]
        
        if answer is None:
            answer_counts["null"] += 1
        else:
            # Clean the answer in case it has formatting
            clean_answer = answer.strip('*').lower()
            if clean_answer in answer_counts:
                answer_counts[clean_answer] += 1
            else:
                answer_counts["null"] += 1  # Treat unexpected answers as null
        
        if confidence is not None:
            confidence_stats.append(confidence)
    
    print(f"\n📈 Answer Distribution:")
    for answer, count in answer_counts.items():
        print(f"  {answer}: {count} ({count/len(data)*100:.1f}%)")
    
    if confidence_stats:
        import statistics
        print(f"\n📈 Confidence Statistics:")
        print(f"  Mean: {statistics.mean(confidence_stats):.3f}")
        print(f"  Median: {statistics.median(confidence_stats):.3f}")
        print(f"  Min: {min(confidence_stats):.3f}")
        print(f"  Max: {max(confidence_stats):.3f}")
    
    # Create a comparison with ground truth
    correct_predictions = 0
    total_comparable = 0
    
    for item in data:
        predicted = item["predicted_answer"]
        ground_truth = item["ground_truth_answer"]
        
        if predicted is not None and ground_truth is not None:
            total_comparable += 1
            if predicted == ground_truth:
                correct_predictions += 1
    
    if total_comparable > 0:
        accuracy = correct_predictions / total_comparable
        print(f"\n🎯 Accuracy Comparison:")
        print(f"  Comparable predictions: {total_comparable}/{len(data)}")
        print(f"  Correct predictions: {correct_predictions}/{total_comparable} ({accuracy*100:.1f}%)")
    
    return output_file

def main():
    """Main function."""
    print("=== Parse and Store Predicted Answers ===")
    output_file = parse_and_store_answers()
    
    if output_file:
        print(f"\n🎉 Complete! Parsed dataset available at: {output_file}")
        print("\nThe dataset now includes:")
        print("  - predicted_answer: The model's Yes/No prediction")
        print("  - predicted_confidence: The model's confidence score (0.0-1.0)")
        print("  - ground_truth_answer: The actual answer from the dataset")
        print("  - All original response fields (source_credibility, rationale, etc.)")

if __name__ == "__main__":
    main()