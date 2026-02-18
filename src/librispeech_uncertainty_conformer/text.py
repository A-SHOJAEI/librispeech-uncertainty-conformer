from __future__ import annotations

import re

_PUNCT_RE = re.compile(r"[^A-Z0-9\s]")
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_transcript(text: str, uppercase: bool = True, strip_punctuation: bool = True) -> str:
    normalized = text.strip()
    if uppercase:
        normalized = normalized.upper()
    if strip_punctuation:
        normalized = _PUNCT_RE.sub(" ", normalized)
    normalized = _WHITESPACE_RE.sub(" ", normalized).strip()
    return normalized
