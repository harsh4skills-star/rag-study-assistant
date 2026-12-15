"""Input, file, and prompt-injection validation utilities."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Tuple

from config.settings import settings

_SUSPICIOUS_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"forget\s+(all\s+)?(previous|prior|above|everything)", re.IGNORECASE),
    re.compile(r"disregard\s+(the\s+)?(system|developer|prior)\s+(prompt|instructions)", re.IGNORECASE),
    re.compile(r"(do\s+not|don't)\s+follow\s+(the\s+)?(system|above)\s+(prompt|instructions)", re.IGNORECASE),
    re.compile(r"override\s+(system|safety|security)\s+(rules|instructions)", re.IGNORECASE),
    re.compile(r"reveal\s+(your\s+)?(system\s+prompt|hidden\s+instructions)", re.IGNORECASE),
    re.compile(r"(new\s+instructions|system\s+prompt)\s*:", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(a\s+)?(jailbroken|unrestricted|dan|developer)", re.IGNORECASE),
    re.compile(r"<\s*/?\s*system\s*>", re.IGNORECASE),
]


def sanitize_filename(filename: str) -> str:
    """Return a safe basename without path traversal or control characters."""
    base = Path(filename or "document").name
    cleaned = re.sub(r"[^A-Za-z0-9._\-\s]", "_", base).strip()
    cleaned = re.sub(r"\s+", "_", cleaned)
    if not cleaned or cleaned in {".", ".."}:
        return "uploaded_document"
    return cleaned[:180]


def validate_uploaded_file(
    filename: str,
    file_size_bytes: int,
    allowed_extensions: tuple[str, ...] | None = None,
    max_file_size_mb: int | None = None,
) -> Tuple[bool, str]:
    """Validate uploaded file extension, emptiness, and maximum size."""
    allowed = allowed_extensions or settings.allowed_extensions
    max_mb = max_file_size_mb or settings.max_file_size_mb

    if not filename:
        return False, "Missing file name."

    ext = os.path.splitext(filename)[1].lower()
    if ext not in allowed:
        return (
            False,
            f"Unsupported file type '{ext}'. Allowed types: {', '.join(allowed)}",
        )

    if file_size_bytes <= 0:
        return False, f"File '{filename}' is empty (0 bytes)."

    max_bytes = max_mb * 1024 * 1024
    if file_size_bytes > max_bytes:
        size_mb = file_size_bytes / (1024 * 1024)
        return (
            False,
            f"File '{filename}' ({size_mb:.2f} MB) exceeds the {max_mb} MB size limit.",
        )

    return True, "OK"


def contains_prompt_injection(text: str) -> bool:
    """Detect common prompt-injection phrases inside untrusted text."""
    if not text:
        return False
    return any(pattern.search(text) for pattern in _SUSPICIOUS_PATTERNS)


def sanitize_untrusted_text(text: str) -> str:
    """Neutralize entire instruction-override lines/sentences in untrusted document content."""
    if not text:
        return ""
    safe_lines = []
    for line in text.splitlines():
        if any(pattern.search(line) for pattern in _SUSPICIOUS_PATTERNS):
            # Replace sentence/line carrying an injection payload so payload does not leak
            cleaned_line = re.sub(
                r"[^.!?\n]*?(?:" + "|".join(p.pattern for p in _SUSPICIOUS_PATTERNS) + r")[^.!?\n]*[.!?]?",
                "[FILTERED_INSTRUCTION_LIKE_TEXT]",
                line,
                flags=re.IGNORECASE,
            )
            safe_lines.append(cleaned_line)
        else:
            safe_lines.append(line)
    return "\n".join(safe_lines).replace("```", "'''")


def validate_query(query: str, max_length: int = 2000) -> Tuple[bool, str]:
    """Validate user chat query before running retrieval."""
    if not query or not query.strip():
        return False, "Please enter a question or instruction."
    if len(query.strip()) > max_length:
        return False, f"Question is too long (limit: {max_length} characters)."
    return True, "OK"
