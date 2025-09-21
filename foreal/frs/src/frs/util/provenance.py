from __future__ import annotations

import hashlib
import subprocess
from typing import Any, Dict


def git_rev() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def sha1_text(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def make_provenance(components: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "git_rev": git_rev(),
        "component_hashes": {k: sha1_text(str(v)) for k, v in components.items()},
        "params": params,
    }

