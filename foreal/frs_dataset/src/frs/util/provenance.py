from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
from datetime import UTC, datetime
from typing import Any, Dict, Iterable, Optional


def now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def get_git_rev() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def get_versions() -> Dict[str, str]:
    versions: Dict[str, str] = {}
    def _ver(mod: str) -> Optional[str]:
        try:
            m = __import__(mod)
            return getattr(m, "__version__", None) or getattr(m, "VERSION", None) or None
        except Exception:
            return None
    for mod in [
        "pydantic",
        "jsonschema",
        "requests",
        "feedparser",
        "spacy",
        "datasketch",
        "dateparser",
        "numpy",
    ]:
        v = _ver(mod)
        if v:
            versions[mod] = str(v)
    return versions


def hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def hash_file(path: str) -> Optional[str]:
    if not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def seed_everything(seed: int = 1337) -> None:
    random.seed(seed)
    try:
        import numpy as np  # type: ignore

        np.random.seed(seed)
    except Exception:
        pass
    try:
        import torch  # type: ignore

        if hasattr(torch, "manual_seed"):
            torch.manual_seed(seed)
            if hasattr(torch, "cuda") and hasattr(torch.cuda, "manual_seed_all"):
                torch.cuda.manual_seed_all(seed)  # type: ignore[attr-defined]
    except Exception:
        pass


def build_provenance(
    components: Dict[str, Any],
    params: Dict[str, Any],
    input_hashes: Optional[Iterable[str]] = None,
    settings: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "run_timestamp": now_iso(),
        "code_commit": get_git_rev(),
        "input_hashes": list(input_hashes) if input_hashes is not None else [],
        "component_versions": get_versions(),
        "components": components,
        "settings": settings or params,
    }

