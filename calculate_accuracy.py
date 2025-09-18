#!/usr/bin/env python3
"""
Calculate accuracy of DeepSeek-R1 predictions vs actual answers
Compares predicted_answer with actual_answer from the responses JSON
"""

import json
from collections import Counter, defaultdict

def load_responses():
    """Load the DeepSeek-R1 responses"""
    try:
        with open('Models/DeepSeek-R1/scads_deepseek_r1_responses.json', 'r', encoding='utf-8') as f:
            return json.load(f)
    except UnicodeDecodeError:
        # Try with different encoding if UTF-8 fails
        with open('Models/DeepSeek-R1/scads_deepseek_r1_responses.json', 'r', encoding='utf-8', errors='ignore') as f:
            return json.load(f)

def extract_answer(answer_text):
    """Normalize answer text to standard format"""
    if not answer_text:
        return "unknown"
    
    answer = str(answer_text).lower().strip()
    
    # Handle various answer formats
    if answer in ['yes', 'y', 'true', '1']:
        return 'yes'
    elif answer in ['no', 'n', 'false', '0']:
        return 'no'
    elif answer in ['uncertain', 'unsure', 'maybe', 'unclear']:
        return 'uncertain'
    else:
        return answer

def calculate_accuracy(responses):
    """Calculate accuracy metrics"""
    total_questions = 0
    correct_predictions = 0
    errors = []
    
    # Track predictions by category
    prediction_breakdown = defaultdict(lambda: {'correct': 0, 'total': 0})
    confidence_breakdown = defaultdict(list)
    
    print("Analyzing predictions...")
    print("=" * 60)
    
    for i, response_data in enumerate(responses):
        # Skip error entries
        if 'error' in response_data:
            print(f"Skipping entry {i+1}: Error - {response_data.get('error', 'Unknown error')}")
            continue
        
        # Extract response data
        response = response_data.get('response', {})
        original_data = response_data.get('original_question_data', {})
        
        # Skip if no valid response
        if not response or 'error' in response:
            print(f"Skipping entry {i+1}: No valid response")
            continue
        
        # Get predicted and actual answers
        predicted = extract_answer(response.get('predicted_answer', ''))
        actual = extract_answer(original_data.get('answer', ''))
        
        # Skip if we don't have both answers
        if predicted == 'unknown' or actual == 'unknown':
            print(f"Skipping entry {i+1}: Missing answer data (predicted: {predicted}, actual: {actual})")
            continue
        
        total_questions += 1
        question_id = original_data.get('id', f'Q{i+1}')
        question_text = original_data.get('question', '')[:80] + "..."
        
        # Check if prediction is correct
        is_correct = (predicted == actual)
        if is_correct:
            correct_predictions += 1
            status = "✓ CORRECT"
        else:
            status = "✗ INCORRECT"
            errors.append({
                'question_id': question_id,
                'question': question_text,
                'predicted': predicted,
                'actual': actual,
                'confidence': response.get('confidence', 'N/A')
            })
        
        # Track by category
        categories = original_data.get('categories', ['uncategorized'])
        for category in categories:
            prediction_breakdown[category]['total'] += 1
            if is_correct:
                prediction_breakdown[category]['correct'] += 1
        
        # Track confidence
        confidence = response.get('confidence', 'N/A')
        if confidence != 'N/A':
            try:
                conf_val = float(confidence)
                confidence_breakdown[is_correct].append(conf_val)
            except (ValueError, TypeError):
                pass
        
        print(f"Q{total_questions:3d} (ID: {question_id}): {status}")
        print(f"     Question: {question_text}")
        print(f"     Predicted: {predicted}, Actual: {actual}, Confidence: {confidence}")
        print()
    
    return {
        'total_questions': total_questions,
        'correct_predictions': correct_predictions,
        'errors': errors,
        'prediction_breakdown': dict(prediction_breakdown),
        'confidence_breakdown': dict(confidence_breakdown)
    }

def print_summary(results):
    """Print comprehensive accuracy summary"""
    total = results['total_questions']
    correct = results['correct_predictions']
    incorrect = total - correct
    
    if total == 0:
        print("No valid predictions found to analyze.")
        return
    
    accuracy = (correct / total) * 100
    
    print("=" * 80)
    print("DEEPSEEK-R1 FORECASTING ACCURACY ANALYSIS")
    print("=" * 80)
    
    print(f"\n📊 OVERALL RESULTS:")
    print(f"   Total Questions Analyzed: {total}")
    print(f"   Correct Predictions: {correct}")
    print(f"   Incorrect Predictions: {incorrect}")
    print(f"   Accuracy: {accuracy:.2f}%")
    
    # Accuracy by category
    print(f"\n📈 ACCURACY BY CATEGORY:")
    breakdown = results['prediction_breakdown']
    for category, stats in sorted(breakdown.items()):
        cat_accuracy = (stats['correct'] / stats['total']) * 100 if stats['total'] > 0 else 0
        print(f"   {category}: {stats['correct']}/{stats['total']} ({cat_accuracy:.1f}%)")
    
    # Confidence analysis
    confidence_data = results['confidence_breakdown']
    if True in confidence_data and False in confidence_data:
        correct_conf = confidence_data[True]
        incorrect_conf = confidence_data[False]
        
        print(f"\n🎯 CONFIDENCE ANALYSIS:")
        if correct_conf:
            avg_correct_conf = sum(correct_conf) / len(correct_conf)
            print(f"   Average confidence for correct predictions: {avg_correct_conf:.3f}")
        if incorrect_conf:
            avg_incorrect_conf = sum(incorrect_conf) / len(incorrect_conf)
            print(f"   Average confidence for incorrect predictions: {avg_incorrect_conf:.3f}")
    
    # Show some errors
    errors = results['errors']
    if errors:
        print(f"\n❌ SAMPLE INCORRECT PREDICTIONS (showing first 10):")
        for i, error in enumerate(errors[:10]):
            print(f"   {i+1}. ID {error['question_id']}: Predicted '{error['predicted']}', Actual '{error['actual']}' (Conf: {error['confidence']})")
            print(f"      {error['question']}")
        
        if len(errors) > 10:
            print(f"   ... and {len(errors) - 10} more incorrect predictions")
    
    # Answer distribution
    print(f"\n📋 ANSWER DISTRIBUTION:")
    
    # Load responses with proper encoding
    try:
        with open('Models/DeepSeek-R1/scads_deepseek_r1_responses.json', 'r', encoding='utf-8', errors='ignore') as f:
            all_responses = json.load(f)
        
        all_predicted = []
        all_actual = []
        
        for response_data in all_responses:
            if 'error' not in response_data:
                response = response_data.get('response', {})
                original = response_data.get('original_question_data', {})
                
                pred = extract_answer(response.get('predicted_answer', ''))
                actual = extract_answer(original.get('answer', ''))
                
                if pred != 'unknown' and actual != 'unknown':
                    all_predicted.append(pred)
                    all_actual.append(actual)
        
        pred_counts = Counter(all_predicted)
        actual_counts = Counter(all_actual)
        
        print(f"   Predicted: {dict(pred_counts)}")
        print(f"   Actual:    {dict(actual_counts)}")
        
    except UnicodeDecodeError as e:
        print(f"   Error reading response file: {e}")
    except Exception as e:
        print(f"   Error analyzing answer distribution: {e}")

def save_accuracy_report(results):
    """Save detailed accuracy report to file"""
    report = {
        'summary': {
            'total_questions': results['total_questions'],
            'correct_predictions': results['correct_predictions'],
            'accuracy_percentage': (results['correct_predictions'] / results['total_questions'] * 100) if results['total_questions'] > 0 else 0
        },
        'category_breakdown': results['prediction_breakdown'],
        'confidence_analysis': results['confidence_breakdown'],
        'errors': results['errors']
    }
    
    with open('Models/DeepSeek-R1/accuracy_analysis.json', 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    
    print(f"\n💾 Detailed accuracy report saved to: Models/DeepSeek-R1/accuracy_analysis.json")

def main():
    print("Loading DeepSeek-R1 responses...")
    
    try:
        responses = load_responses()
        print(f"Loaded {len(responses)} response entries")
        
        # Calculate accuracy
        results = calculate_accuracy(responses)
        
        # Print summary
        print_summary(results)
        
        # Save detailed report
        save_accuracy_report(results)
        
    except FileNotFoundError:
        print("Error: scads_deepseek_r1_responses.json not found in Models/DeepSeek-R1/")
        print("Make sure you've run the query script first.")
    except UnicodeDecodeError as e:
        print(f"Error: Unicode decoding failed - {e}")
        print("Trying alternative encoding...")
    except Exception as e:
        print(f"Error analyzing responses: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
