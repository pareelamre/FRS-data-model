import json

# Quick check of file structure
print('Checking resolution-aligned file...')
with open(r'Models\DeepSeek-R1-ResolutionAligned\resolution_aligned_responses.json', 'r', encoding='utf-8') as f:
    res_data = json.load(f)
print(f'Loaded {len(res_data)} resolution-aligned responses')
print('Sample entry keys:', list(res_data[0].keys()) if res_data else 'No data')

print('\nChecking baseline file...')
with open(r'Models\DeepSeek-R1\scads_deepseek_r1_responses.json', 'r', encoding='utf-8') as f:
    base_data = json.load(f)
print(f'Loaded {len(base_data)} baseline responses')
print('Sample entry keys:', list(base_data[0].keys()) if base_data else 'No data')
if base_data and 'response' in base_data[0]:
    print('Sample response keys:', list(base_data[0]['response'].keys()))
