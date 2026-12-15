"""General helper utilities for hashing, formatting, cleanup, and JSON parsing."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Iterable, Optional


def format_file_size(num_bytes: int) -> str:
    """Format byte count into human-readable units."""
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def compute_sha256(data: bytes) -> str:
    """Compute SHA-256 hex digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def cleanup_temp_files(paths: Iterable[str | Path]) -> int:
    """Safely remove temporary files; returns count of deleted files."""
    removed = 0
    for path in paths:
        if not path:
            continue
        p = Path(path)
        try:
            if p.is_file():
                os.remove(p)
                removed += 1
        except OSError:
            pass
    return removed


def detect_hindi_request(query: str, ui_language: str = "English") -> bool:
    """Determine if the user expects a Hindi response."""
    if ui_language.strip().lower() == "hindi":
        return True
    q = (query or "").lower()
    if re.search(r"[\u0900-\u097F]", query or ""):
        return True
    hindi_triggers = (
        "in hindi",
        "hindi me",
        "hindi mein",
        "explain hindi",
        "translate to hindi",
        "हिंदी",
        "हिन्दी",
    )
    return any(trigger in q for trigger in hindi_triggers)


def extract_json_from_llm(raw_text: str) -> Optional[Any]:
    """Parse JSON object or array from LLM output, tolerating code fences and preamble."""
    if not raw_text:
        return None

    text = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Fallback: locate outermost JSON array or object
    for open_ch, close_ch in (("[", "]"), ("{", "}")):
        start = text.find(open_ch)
        end = text.rfind(close_ch)
        if start != -1 and end > start:
            candidate = text[start : end + 1]
            # Remove trailing commas before ] or }
            candidate = re.sub(r",\s*([}\]])", r"\1", candidate)
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                continue
    return None
