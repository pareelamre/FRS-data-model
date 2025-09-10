import json
from datetime import datetime

def filter_forecasting_data():
    """
    Filter forecasting data to include only entries with resolve_time >= 2024-01-01
    """
    # Read the original JSON file
    input_file = 'forecasting_qa_news.json'
    output_file = 'forecasting_qa_news_after_2024_filtered.json'
    
    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        print(f"Loaded {len(data)} entries from {input_file}")
        
        # Filter entries with resolve_time >= 2024-01-01
        filtered_entries = []
        cutoff_date = datetime(2024, 1, 1)
        
        for entry in data:
            if 'resolve_time' in entry and entry['resolve_time']:
                try:
                    # Parse the resolve_time string
                    resolve_time_str = entry['resolve_time']
                    # Handle different date formats
                    if 'T' in resolve_time_str:
                        resolve_time = datetime.fromisoformat(resolve_time_str.replace('Z', '+00:00'))
                    else:
                        resolve_time = datetime.strptime(resolve_time_str, '%Y-%m-%d')
                    
                    # Check if resolve_time is >= 2024-01-01
                    if resolve_time >= cutoff_date:
                        filtered_entries.append(entry)
                        print(f"Including entry ID {entry.get('id', 'Unknown')}: {entry.get('question', 'No question')[:80]}...")
                
                except (ValueError, TypeError) as e:
                    print(f"Error parsing date for entry ID {entry.get('id', 'Unknown')}: {e}")
                    continue
        
        print(f"\nFiltered to {len(filtered_entries)} entries with resolve_time >= 2024-01-01")
        
        # Write filtered data to new file
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(filtered_entries, f, indent=4, ensure_ascii=False)
        
        print(f"Filtered data written to {output_file}")
        
        # Display summary of filtered entries
        print("\nSummary of filtered entries:")
        for entry in filtered_entries:
            resolve_time = entry.get('resolve_time', 'Unknown')
            question = entry.get('question', 'No question')[:100]
            print(f"- ID {entry.get('id', 'Unknown')}: {question}... (Resolved: {resolve_time})")
    
    except FileNotFoundError:
        print(f"Error: {input_file} not found in the current directory")
    except json.JSONDecodeError as e:
        print(f"Error: Invalid JSON in {input_file}: {e}")
    except Exception as e:
        print(f"Unexpected error: {e}")

if __name__ == "__main__":
    filter_forecasting_data()
