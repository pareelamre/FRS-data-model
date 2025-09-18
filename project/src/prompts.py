import json

def build_baseline(question: str) -> str:
    """Build the baseline prompt."""
    return f"{question}\nAnswer yes/no, give a brief rationale, and a confidence in [0,1].\nOutput JSON: {{\"answer\":\"yes|no\",\"confidence\":float,\"rationale\":\"...\"}}"

def build_resolution_alignment(question: str, resolution_criteria: str) -> str:
    """Build the resolution-alignment prompt."""
    return (
        f"{question}\nWhen answering, explicitly mirror the resolution criteria in your reasoning.\n"
        f"Resolution Criteria: {resolution_criteria}\n"
        f"Answer yes/no, add a brief rationale, and a confidence in [0,1].\n"
        f"Output JSON: {{\"answer\":\"yes|no\",\"confidence\":float,\"rationale\":\"...\"}}"
    )
