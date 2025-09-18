#!/usr/bin/env python3
"""
Simple progress monitor for the predicted future events dataset generation
"""

import json
import os
from datetime import datetime

def check_progress():
    """Check the progress of the dataset generation"""
    results_file = "Models/DeepSeek-R1/predicted_future_events_responses.json"
    
    if not os.path.exists(results_file):
        print("❌ Results file not found yet")
        return
    
    try:
        with open(results_file, 'r', encoding='utf-8') as f:
            results = json.load(f)
        
        total_questions = 206
        processed_count = len(results)
        
        print(f"📊 Progress Report - {datetime.now().strftime('%H:%M:%S')}")
        print(f"=" * 50)
        print(f"✅ Processed: {processed_count}/{total_questions}")
        print(f"📈 Progress: {(processed_count/total_questions)*100:.1f}%")
        print(f"⏳ Remaining: {total_questions - processed_count}")
        
        if processed_count > 0:
            # Check success rate
            successful = sum(1 for r in results if "error" not in r.get("response", {}))
            error_count = processed_count - successful
            
            print(f"✅ Successful: {successful}")
            print(f"❌ Errors: {error_count}")
            print(f"📊 Success Rate: {(successful/processed_count)*100:.1f}%")
            
            # Show last few results
            print(f"\n📝 Recent Results:")
            for i, result in enumerate(results[-3:]):
                response = result.get("response", {})
                original_q = result.get("original_question_data", {})
                
                print(f"  {i+1}. ID {original_q.get('id', 'N/A')}: {original_q.get('question', 'N/A')[:60]}...")
                if "error" not in response:
                    print(f"     Answer: {response.get('parsed_answer', 'N/A')} | Confidence: {response.get('parsed_confidence', 'N/A')}")
                else:
                    print(f"     ❌ Error: {response.get('error', 'Unknown')}")
        
        # Estimate completion time if we have enough data
        if processed_count >= 3:
            timestamps = [r.get("query_timestamp") for r in results[-3:]]
            if all(timestamps):
                from dateutil.parser import parse
                times = [parse(ts) for ts in timestamps]
                avg_time_per_question = (times[-1] - times[0]).total_seconds() / 2  # 2 intervals between 3 timestamps
                
                remaining_time = avg_time_per_question * (total_questions - processed_count)
                hours = int(remaining_time // 3600)
                minutes = int((remaining_time % 3600) // 60)
                
                print(f"\n⏱️  Estimated time remaining: {hours}h {minutes}m")
        
    except Exception as e:
        print(f"❌ Error checking progress: {e}")

if __name__ == "__main__":
    check_progress()
