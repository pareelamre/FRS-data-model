import re

def attach_features(df):
    """Attach rationale features to the DataFrame."""
    def count_matches(pattern, text):
        return len(re.findall(pattern, text))

    df['temporal_hits'] = df['rationale'].apply(lambda x: count_matches(r"\b(20\d{2}|Jan|Feb|Mar|Apr|May|...|by|before|after|quarter|week|month)\b", x))
    df['conditional_hits'] = df['rationale'].apply(lambda x: count_matches(r"\b(if|unless|provided that|assuming)\b", x))
    df['causal_hits'] = df['rationale'].apply(lambda x: count_matches(r"\b(because|therefore|due to|as a result|leads to|causes)\b", x))
    df['modal_hits'] = df['rationale'].apply(lambda x: count_matches(r"\b(likely|unlikely|probab|might|may|could|confidence)\b", x))
    df['counterarg_hits'] = df['rationale'].apply(lambda x: count_matches(r"\b(however|although|but|nevertheless)\b", x))
    df['len_tokens'] = df['rationale'].apply(lambda x: len(x.split()))
    return df

# Define usefulness_proxy_0_5 based on available fields in the DataFrame
def usefulness_proxy_0_5(entry):
    """Calculate usefulness score based on available rationale features."""
    score = 0.0
    
    # Check if we have rationale text
    if 'rationale' not in entry or not entry['rationale']:
        return 0.0
    
    rationale_text = str(entry['rationale']).lower()
    
    # ✅ Key component presence (based on simple text analysis)
    
    # Check for conditional language
    conditional_keywords = ['if', 'unless', 'provided that', 'assuming', 'given that', 'in case']
    if any(keyword in rationale_text for keyword in conditional_keywords):
        score += 1
    
    # Check for modal/uncertainty language
    modal_keywords = ['likely', 'unlikely', 'probably', 'might', 'may', 'could', 'possibly', 'potentially']
    if any(keyword in rationale_text for keyword in modal_keywords):
        score += 1
    
    # Check for temporal information
    temporal_keywords = ['by', 'before', 'after', 'during', 'until', 'since', 'when']
    temporal_patterns = r'\b(20\d{2}|Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|\d{1,2}\/\d{1,2}\/\d{2,4})'
    if any(keyword in rationale_text for keyword in temporal_keywords) or re.search(temporal_patterns, rationale_text):
        score += 1
    
    # Check for proper nouns/named entities (simple approximation)
    named_entity_pattern = r'\b[A-Z][a-z]+(?:\s[A-Z][a-z]+)*\b'
    named_entities = re.findall(named_entity_pattern, entry['rationale'])
    if len(named_entities) >= 2:
        score += 1
    
    # 🔍 Length-based score (longer rationales might be more informative)
    if len(rationale_text.split()) > 50:
        score += 0.5
    
    # 🎯 Basic correspondence (presence of question-related terms)
    if 'question' in entry:
        question_words = set(entry['question'].lower().split())
        rationale_words = set(rationale_text.split())
        common_words = question_words.intersection(rationale_words)
        if len(common_words) > 2:  # Some overlap beyond common words
            score += 0.5
    
    # 📊 Causal linkage
    causal_keywords = ['because', 'therefore', 'due to', 'as a result', 'leads to', 'causes', 'thus', 'hence']
    if any(keyword in rationale_text for keyword in causal_keywords):
        score += 0.5
    
    return min(round(score, 2), 5.0)
