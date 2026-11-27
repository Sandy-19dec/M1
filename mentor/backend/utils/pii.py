"""
Mentor — PII Scrubber.

Sanitizes text before it enters ephemeral session memory or summary curation.
Removes phone numbers, emails, national IDs (Aadhaar/PAN), URLs, and
explicit self-disclosed names in English and Hinglish.
"""
from __future__ import annotations
import re

# Ordered from most specific to broader patterns
_PII_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    # Email addresses
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[EMAIL]"),
    # URLs
    (re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE), "[URL]"),
    # Indian PAN card (ABCDE1234F)
    (re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b"), "[ID]"),
    # Aadhaar-like 12 digits (grouped or plain)
    (re.compile(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b"), "[ID]"),
    # Phone numbers (+91 / 10-digit Indian or international)
    (re.compile(r"(?:\+?\d{1,3}[\s-]?)?(?:\(?\d{3,5}\)?[\s-]?)?\d{6,10}\b"), "[PHONE]"),
    # Explicit English / Hinglish self-identified names ("my name is Priya", "mera naam Rahul hai")
    (
        re.compile(
            r"\b(my name is|i am called|call me|mera naam)\s+([A-Z][a-zA-Z]{1,24}|[a-zA-Z]{2,20})(?=\s+(?:hai|hu|hoon)\b|[.,!?\s]|$)",
            re.IGNORECASE,
        ),
        r"\1 [NAME]",
    ),
]


def scrub_pii(text: str) -> str:
    """
    Replace sensitive PII tokens with safe placeholders.
    Preserves emotional semantics while stripping identifiers.
    """
    if not text:
        return text
    cleaned = text
    for pattern, replacement in _PII_PATTERNS:
        cleaned = pattern.sub(replacement, cleaned)
    return cleaned
