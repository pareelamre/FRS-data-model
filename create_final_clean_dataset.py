#!/usr/bin/env python3
"""
Create the final clean dataset with predicted_answer and predicted_confidence fields.
"""

import json
import os

def create_final_clean_dataset():
    """Create the final clean dataset with all necessary fields."""
    
    # Load the current best dataset
    final_file = "Models/DeepSeek-R1/credibility_evaluation_final_complete.json"
    
    if not os.path.exists(final_file):
        print("Error: Final complete file not found!")
        return
    
    with open(final_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"Processing {len(data)} responses...")
    
    # Clean and enhance each item
    cleaned_data = []
    
    for item in data:
        # Extract the necessary information
        response = item["response"]
        
        # Create a clean item with all necessary fields
        clean_item = {
            "question_id": item["original_question_data"]["id"],
            "question": item["original_question_data"]["question"],
            "ground_truth_answer": item["original_question_data"]["answer"],
            "predicted_answer": response.get("answer"),
            "predicted_confidence": response.get("confidence"),
            "source_credibility": response.get("source_credibility"),
            "rationale": response.get("rationale"),
            "raw_response": response.get("raw_response"),
            "query_timestamp": item["query_timestamp"],
            "model": item["model"],
            "prompt_type": item["prompt_type"],
            "original_question_data": item["original_question_data"]  # Keep full original data
        }
        
        cleaned_data.append(clean_item)
    
    # Sort by question ID
    cleaned_data.sort(key=lambda x: x["question_id"])
    
    # Save the clean dataset
    output_file = "Models/DeepSeek-R1/credibility_evaluation_clean_final_193.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(cleaned_data, f, indent=2, ensure_ascii=False)
    
    print(f"✅ Clean dataset saved to: {output_file}")
    
    # Generate statistics
    total_responses = len(cleaned_data)
    successful_answers = sum(1 for item in cleaned_data if item["predicted_answer"] is not None)
    successful_confidence = sum(1 for item in cleaned_data if item["predicted_confidence"] is not None)
    
    # Calculate accuracy
    correct_predictions = 0
    comparable_predictions = 0
    
    for item in cleaned_data:
        predicted = item["predicted_answer"]
        ground_truth = item["ground_truth_answer"]
        
        if predicted is not None and ground_truth is not None:
            comparable_predictions += 1
            if predicted == ground_truth:
                correct_predictions += 1
    
    # Answer distribution
    answer_counts = {"yes": 0, "no": 0, "null": 0}
    confidence_values = []
    
    for item in cleaned_data:
        answer = item["predicted_answer"]
        confidence = item["predicted_confidence"]
        
        if answer is None:
            answer_counts["null"] += 1
        else:
            # Clean the answer to handle formatting issues
            clean_answer = answer.strip('*').lower()
            if clean_answer in answer_counts:
                answer_counts[clean_answer] += 1
            else:
                answer_counts["null"] += 1  # Treat unexpected formats as null
        
        if confidence is not None:
            confidence_values.append(confidence)
    
    # Print comprehensive summary
    print("\n" + "="*60)
    print("FINAL CREDIBILITY EVALUATION DATASET SUMMARY")
    print("="*60)
    
    print(f"\n📊 Dataset Coverage:")
    print(f"  Total questions in original dataset: 206")
    print(f"  Successfully queried: {total_responses} ({total_responses/206*100:.1f}%)")
    print(f"  Failed to query: {206-total_responses} questions")
    
    print(f"\n📈 Parsing Success:")
    print(f"  Responses with answers: {successful_answers}/{total_responses} ({successful_answers/total_responses*100:.1f}%)")
    print(f"  Responses with confidence: {successful_confidence}/{total_responses} ({successful_confidence/total_responses*100:.1f}%)")
    
    print(f"\n🎯 Prediction Accuracy:")
    if comparable_predictions > 0:
        accuracy = correct_predictions / comparable_predictions
        print(f"  Comparable predictions: {comparable_predictions}/{total_responses}")
        print(f"  Correct predictions: {correct_predictions}/{comparable_predictions} ({accuracy*100:.1f}%)")
    
    print(f"\n📋 Answer Distribution:")
    for answer, count in answer_counts.items():
        print(f"  {answer.capitalize()}: {count} ({count/total_responses*100:.1f}%)")
    
    if confidence_values:
        import statistics
        print(f"\n📊 Confidence Statistics:")
        print(f"  Mean: {statistics.mean(confidence_values):.3f}")
        print(f"  Median: {statistics.median(confidence_values):.3f}")
        print(f"  Min: {min(confidence_values):.3f}")
        print(f"  Max: {max(confidence_values):.3f}")
        print(f"  Std Dev: {statistics.stdev(confidence_values):.3f}")
    
    # Missing questions info
    with open('forecasting_qa_news_after_2024_filtered.json', 'r', encoding='utf-8') as f:
        original_data = json.load(f)
    
    all_ids = set(q['id'] for q in original_data)
    response_ids = set(item["question_id"] for item in cleaned_data)
    missing_ids = sorted(all_ids - response_ids)
    
    print(f"\n❌ Missing Questions ({len(missing_ids)}):")
    questions_by_id = {q['id']: q for q in original_data}
    for qid in missing_ids:
        if qid in questions_by_id:
            question_text = questions_by_id[qid]['question'][:80] + "..."
            print(f"  - ID {qid}: {question_text}")
    
    print(f"\n✅ Dataset Ready for Analysis!")
    print(f"   File: {output_file}")
    print(f"   Contains all necessary fields for credibility evaluation analysis")
    
    return output_file

def main():
    """Main function."""
    print("=== Creating Final Clean Dataset ===")
    create_final_clean_dataset()

if __name__ == "__main__":
    main()