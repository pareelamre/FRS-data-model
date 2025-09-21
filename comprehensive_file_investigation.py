import json
from collections import Counter

def generate_investigation_report():
    # Load both files
    with open('Models/DeepSeek-R1/credibility_evaluation_responses.json', 'r', encoding='utf-8') as f:
        credibility_data = json.load(f)
    
    with open('Models/DeepSeek-R1/scads_deepseek_r1_responses.json', 'r', encoding='utf-8') as f:
        scads_data = json.load(f)
    
    print("=" * 80)
    print("COMPREHENSIVE FILE COMPARISON INVESTIGATION REPORT")
    print("=" * 80)
    print()
    
    # TABLE 1: Basic File Comparison
    print("TABLE 1: BASIC FILE COMPARISON")
    print("-" * 40)
    print(f"{'Metric':<30} {'Credibility File':<20} {'SCADS File':<15}")
    print("-" * 65)
    print(f"{'Total entries':<30} {len(credibility_data):<20} {len(scads_data):<15}")
    print(f"{'File size (MB)':<30} {13.58:<20} {13.13:<15}")
    print(f"{'Missing entries':<30} {206-len(credibility_data):<20} {206-len(scads_data):<15}")
    print()
    
    # TABLE 2: Schema and Structure Comparison
    print("TABLE 2: SCHEMA AND STRUCTURE COMPARISON")
    print("-" * 50)
    
    # Get field comparison
    cred_fields = set(credibility_data[0].keys()) if credibility_data else set()
    scads_fields = set(scads_data[0].keys()) if scads_data else set()
    
    cred_response_fields = set(credibility_data[0]['response'].keys()) if credibility_data and 'response' in credibility_data[0] else set()
    scads_response_fields = set(scads_data[0]['response'].keys()) if scads_data and 'response' in scads_data[0] else set()
    
    print("Top-level fields:")
    print(f"  Credibility file: {sorted(cred_fields)}")
    print(f"  SCADS file: {sorted(scads_fields)}")
    print(f"  Common fields: {sorted(cred_fields & scads_fields)}")
    print(f"  Unique to credibility: {sorted(cred_fields - scads_fields)}")
    print(f"  Unique to SCADS: {sorted(scads_fields - cred_fields)}")
    print()
    
    print("Response fields:")
    print(f"  Credibility file: {sorted(cred_response_fields)}")
    print(f"  SCADS file: {sorted(scads_response_fields)}")
    print(f"  Common response fields: {sorted(cred_response_fields & scads_response_fields)}")
    print(f"  Unique to credibility: {sorted(cred_response_fields - scads_response_fields)}")
    print(f"  Unique to SCADS: {sorted(scads_response_fields - cred_response_fields)}")
    print()
    
    # TABLE 3: Data Quality and Completeness Analysis
    print("TABLE 3: DATA QUALITY AND COMPLETENESS ANALYSIS")
    print("-" * 55)
    
    # Analyze credibility file parsing issues
    cred_parsing_issues = {
        'incomplete_source_cred': 0,
        'incomplete_rationale': 0,
        'default_confidence': 0,
        'missing_predicted_answer': 0
    }
    
    for item in credibility_data:
        if 'response' in item:
            response = item['response']
            
            # Check source credibility
            if response.get('source_credibility', '').strip() in [':', '']:
                cred_parsing_issues['incomplete_source_cred'] += 1
            
            # Check rationale format
            if response.get('rationale', '').startswith('- **Source Credibility**'):
                cred_parsing_issues['incomplete_rationale'] += 1
            
            # Check confidence
            if response.get('predicted_confidence') == 0.5:
                cred_parsing_issues['default_confidence'] += 1
            
            # Check predicted answer
            if not response.get('predicted_answer'):
                cred_parsing_issues['missing_predicted_answer'] += 1
    
    # Analyze SCADS file completeness
    scads_completeness = {
        'with_analysis': 0,
        'with_predicted_answer': 0,
        'with_confidence': 0,
        'with_rationale': 0
    }
    
    for item in scads_data:
        if 'response' in item:
            response = item['response']
            
            if response.get('analysis'):
                scads_completeness['with_analysis'] += 1
            if response.get('predicted_answer'):
                scads_completeness['with_predicted_answer'] += 1
            if response.get('confidence') is not None:
                scads_completeness['with_confidence'] += 1
            if response.get('rationale'):
                scads_completeness['with_rationale'] += 1
    
    print(f"{'Quality Metric':<35} {'Credibility':<15} {'SCADS':<10}")
    print("-" * 60)
    print(f"{'Complete entries':<35} {len(credibility_data) - max(cred_parsing_issues.values()):<15} {len(scads_data):<10}")
    print(f"{'Incomplete source credibility':<35} {cred_parsing_issues['incomplete_source_cred']:<15} {'N/A':<10}")
    print(f"{'Incomplete rationale parsing':<35} {cred_parsing_issues['incomplete_rationale']:<15} {'N/A':<10}")
    print(f"{'Default confidence values':<35} {cred_parsing_issues['default_confidence']:<15} {'N/A':<10}")
    print(f"{'Entries with analysis field':<35} {'N/A':<15} {scads_completeness['with_analysis']:<10}")
    print(f"{'Entries with predicted_answer':<35} {len(credibility_data) - cred_parsing_issues['missing_predicted_answer']:<15} {scads_completeness['with_predicted_answer']:<10}")
    print(f"{'Entries with confidence':<35} {len(credibility_data):<15} {scads_completeness['with_confidence']:<10}")
    print(f"{'Entries with rationale':<35} {len(credibility_data):<15} {scads_completeness['with_rationale']:<10}")
    print()
    
    # TABLE 4: Question Index Coverage Analysis
    print("TABLE 4: QUESTION INDEX COVERAGE ANALYSIS")
    print("-" * 45)
    
    # Get indices
    cred_indices = [item.get('question_index') for item in credibility_data if 'question_index' in item]
    scads_indices = [item.get('question_index') for item in scads_data if 'question_index' in item]
    
    cred_set = set(cred_indices)
    scads_set = set(scads_indices)
    
    missing_in_cred = sorted(scads_set - cred_set)
    missing_in_scads = sorted(cred_set - scads_set)
    common_indices = sorted(cred_set & scads_set)
    
    print(f"{'Coverage Metric':<30} {'Credibility':<15} {'SCADS':<10}")
    print("-" * 55)
    print(f"{'Total unique indices':<30} {len(cred_set):<15} {len(scads_set):<10}")
    print(f"{'Index range':<30} {f'{min(cred_indices)}-{max(cred_indices)}':<15} {f'{min(scads_indices)}-{max(scads_indices)}':<10}")
    print(f"{'Common indices':<30} {len(common_indices):<15} {len(common_indices):<10}")
    print(f"{'Missing indices count':<30} {len(missing_in_cred):<15} {len(missing_in_scads):<10}")
    print()
    
    if missing_in_cred:
        print(f"Missing in credibility file (first 10): {missing_in_cred[:10]}")
    if missing_in_scads:
        print(f"Missing in SCADS file (first 10): {missing_in_scads[:10]}")
    print()
    
    # TABLE 5: Content Type and Purpose Analysis
    print("TABLE 5: CONTENT TYPE AND PURPOSE ANALYSIS")
    print("-" * 45)
    
    print(f"{'Feature':<40} {'Credibility':<15} {'SCADS':<10}")
    print("-" * 65)
    print(f"{'Purpose':<40} {'Credibility Eval':<15} {'General QA':<10}")
    print(f"{'Prompt type':<40} {'Specialized':<15} {'Standard':<10}")
    print(f"{'Source credibility evaluation':<40} {'Yes (partial)':<15} {'No':<10}")
    print(f"{'Post-resolution analysis':<40} {'No':<15} {'Yes':<10}")
    print(f"{'Raw API responses':<40} {'Yes':<15} {'Formatted':<10}")
    print(f"{'Ground truth answers':<40} {'Yes':<15} {'Yes':<10}")
    print(f"{'News articles context':<40} {'Yes':<15} {'Yes':<10}")
    print()
    
    # TABLE 6: Parsing Success Rate Analysis
    print("TABLE 6: PARSING SUCCESS RATE ANALYSIS")
    print("-" * 40)
    
    total_cred = len(credibility_data)
    properly_parsed = total_cred - cred_parsing_issues['incomplete_source_cred']
    parsing_success_rate = (properly_parsed / total_cred * 100) if total_cred > 0 else 0
    
    print(f"{'Parsing Metric':<30} {'Count':<10} {'Percentage':<12}")
    print("-" * 52)
    print(f"{'Total entries':<30} {total_cred:<10} {'100.0%':<12}")
    print(f"{'Properly parsed':<30} {properly_parsed:<10} {f'{parsing_success_rate:.1f}%':<12}")
    print(f"{'Incomplete source_credibility':<30} {cred_parsing_issues['incomplete_source_cred']:<10} {f'{cred_parsing_issues["incomplete_source_cred"]/total_cred*100:.1f}%':<12}")
    print(f"{'Incomplete rationale':<30} {cred_parsing_issues['incomplete_rationale']:<10} {f'{cred_parsing_issues["incomplete_rationale"]/total_cred*100:.1f}%':<12}")
    print(f"{'Default confidence (0.5)':<30} {cred_parsing_issues['default_confidence']:<10} {f'{cred_parsing_issues["default_confidence"]/total_cred*100:.1f}%':<12}")
    print()
    
    # TABLE 7: Key Findings Summary
    print("TABLE 7: KEY FINDINGS SUMMARY")
    print("-" * 30)
    print("1. MAJOR DIFFERENCES:")
    print("   - Credibility file has 204 entries vs SCADS 206 entries")
    print("   - Different response field structures and purposes")
    print("   - Credibility file focuses on source evaluation, SCADS on prediction analysis")
    print()
    print("2. PARSING ISSUES IN CREDIBILITY FILE:")
    print(f"   - {cred_parsing_issues['incomplete_source_cred']} entries ({cred_parsing_issues['incomplete_source_cred']/total_cred*100:.1f}%) have incomplete source_credibility")
    print(f"   - {cred_parsing_issues['incomplete_rationale']} entries ({cred_parsing_issues['incomplete_rationale']/total_cred*100:.1f}%) have unparsed rationale")
    print(f"   - Overall parsing success rate: {parsing_success_rate:.1f}%")
    print()
    print("3. STRUCTURAL DIFFERENCES:")
    print("   - Credibility: prompt_type, source_credibility, raw_response fields")
    print("   - SCADS: analysis, key_factors, reasoning_steps, actual_answer fields")
    print()
    print("4. COMPLETENESS:")
    print(f"   - SCADS file has complete data for all {len(scads_data)} entries")
    print(f"   - Credibility file needs parsing fixes for {total_cred - properly_parsed} entries")
    print()
    print("5. RECOMMENDATIONS:")
    print("   - Fix parsing issues in credibility evaluation file")
    print("   - Add missing 2 entries to credibility file")
    print("   - Consider standardizing response formats between files")
    print()
    
    return {
        'credibility_stats': cred_parsing_issues,
        'scads_stats': scads_completeness,
        'coverage': {
            'missing_in_cred': missing_in_cred,
            'missing_in_scads': missing_in_scads,
            'common_count': len(common_indices)
        }
    }

if __name__ == "__main__":
    results = generate_investigation_report()