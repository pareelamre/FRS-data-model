from __future__ import annotations

from typing import Any, Dict, List, Optional


def tag_with_time_taggers(text: str, reference_time: Optional[str] = None) -> List[Dict[str, Any]]:
    """Optional wrapper around SUTime/HeidelTime.

    Returns a list of tags like {"text": ..., "type": ..., "value": ...}.
    If no tagger is available, returns an empty list (graceful skip).
    """
    tags: List[Dict[str, Any]] = []
    # Try SUTime via sutime (if installed)
    try:
        from sutime import SUTime  # type: ignore

        jar_files = None  # rely on default
        sutime = SUTime(jars=jar_files, mark_time_ranges=True)
        parsed = sutime.parse(text, reference_time=reference_time)
        for p in parsed:
            tags.append({"text": p.get("text"), "type": p.get("type"), "value": p.get("value")})
        if tags:
            return tags
    except Exception:
        pass
    # Try HeidelTime (stub — real integration depends on local setup)
    try:
        import heideltime  # type: ignore  # noqa: F401

        # Placeholder: actual use would require Java server/bindings.
        # Return empty to signal not available.
    except Exception:
        pass
    return tags

