import json

def analyze_files():
    # Load both files
    with open('Models/DeepSeek-R1/credibility_evaluation_responses.json', 'r', encoding='utf-8') as f:
        credibility_data = json.load(f)
    
    with open('Models/DeepSeek-R1/scads_deepseek_r1_responses.json', 'r', encoding='utf-8') as f:
        scads_data = json.load(f)
    
    print("=== FILE BASIC STATISTICS ===")
    print(f"Credibility evaluation responses: {len(credibility_data)} entries")
    print(f"SCADS DeepSeek-R1 responses: {len(scads_data)} entries")
    print()
    
    # Check structure of first item in each file
    print("=== STRUCTURE ANALYSIS ===")
    print("Credibility file - first item keys:")
    if credibility_data:
        print("  ", list(credibility_data[0].keys()))
    
    print("SCADS file - first item keys:")
    if scads_data:
        print("  ", list(scads_data[0].keys()))
    print()
    
    # Get question indices for comparison
    print("=== QUESTION INDEX ANALYSIS ===")
    
    # Extract indices from credibility file
    credibility_indices = []
    for item in credibility_data:
        if 'question_index' in item:
            credibility_indices.append(item['question_index'])
        elif 'original_question_data' in item and 'id' in item['original_question_data']:
            credibility_indices.append(item['original_question_data']['id'])
    
    # Extract indices from scads file  
    scads_indices = []
    for item in scads_data:
        if 'question_index' in item:
            scads_indices.append(item['question_index'])
        elif 'original_question_data' in item and 'id' in item['original_question_data']:
            scads_indices.append(item['original_question_data']['id'])
    
    print(f"Credibility indices found: {len(credibility_indices)}")
    print(f"SCADS indices found: {len(scads_indices)}")
    
    if credibility_indices and scads_indices:
        credibility_set = set(credibility_indices)
        scads_set = set(scads_indices)
        
        missing_in_credibility = scads_set - credibility_set
        missing_in_scads = credibility_set - scads_set
        
        print(f"Missing in credibility file: {sorted(missing_in_credibility)}")
        print(f"Missing in SCADS file: {sorted(missing_in_scads)}")
        print(f"Common indices: {len(credibility_set & scads_set)}")
    print()
    
    # Check response structure differences
    print("=== RESPONSE STRUCTURE COMPARISON ===")
    
    if credibility_data and 'response' in credibility_data[0]:
        print("Credibility file response fields:")
        print("  ", list(credibility_data[0]['response'].keys()))
    
    if scads_data and 'response' in scads_data[0]:
        print("SCADS file response fields:")
        print("  ", list(scads_data[0]['response'].keys()))
    print()
    
    # Check for specific fields that might differ
    print("=== FIELD AVAILABILITY ANALYSIS ===")
    
    # Check for credibility evaluation specific fields
    cred_with_source_cred = sum(1 for item in credibility_data 
                               if 'response' in item and 'source_credibility' in item['response'])
    cred_with_predicted_answer = sum(1 for item in credibility_data 
                                   if 'response' in item and 'predicted_answer' in item['response'])
    
    print(f"Credibility file:")
    print(f"  Items with source_credibility: {cred_with_source_cred}")
    print(f"  Items with predicted_answer: {cred_with_predicted_answer}")
    
    # Check for SCADS specific fields
    scads_with_analysis = sum(1 for item in scads_data 
                             if 'response' in item and 'analysis' in item['response'])
    scads_with_predicted_answer = sum(1 for item in scads_data 
                                    if 'response' in item and 'predicted_answer' in item['response'])
    
    print(f"SCADS file:")
    print(f"  Items with analysis: {scads_with_analysis}")
    print(f"  Items with predicted_answer: {scads_with_predicted_answer}")
    print()

if __name__ == "__main__":
    analyze_files()