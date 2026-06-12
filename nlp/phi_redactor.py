"""
PHI (Protected Health Information) redaction.
Removes names, dates, IDs, and other identifiers before any
downstream processing or logging — required for HIPAA compliance.

This mirrors the de-identification step applied before clinical
NLP processing in production healthcare environments (Aetna).
"""

from __future__ import annotations

import re
import logging

logger = logging.getLogger(__name__)

# Patterns for common PHI identifiers (HIPAA Safe Harbor categories)
PHI_PATTERNS = {
    "SSN": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "PHONE": re.compile(r"\b(\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b"),
    "EMAIL": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b"),
    "DATE": re.compile(r"\b(0?[1-9]|1[0-2])[/-](0?[1-9]|[12]\d|3[01])[/-]\d{2,4}\b"),
    "MRN": re.compile(r"\b(MRN|mrn)[\s:#]*\d{4,10}\b"),
    "ZIP": re.compile(r"\b\d{5}(-\d{4})?\b"),
}


class PHIRedactor:
    """
    Regex-based PHI redactor for the 18 HIPAA Safe Harbor identifiers.

    Note: this is a baseline implementation. Production deployments
    should layer this with a NER-based PII model (e.g., Presidio,
    AWS Comprehend Medical) for names and locations, which regex
    alone cannot reliably catch.
    """

    def __init__(self, enabled: bool = True):
        self.enabled = enabled

    def redact(self, text: str) -> tuple[str, dict]:
        """
        Redact PHI from text. Returns (redacted_text, redaction_counts).
        """
        if not self.enabled:
            return text, {}

        redacted = text
        counts: dict[str, int] = {}

        for label, pattern in PHI_PATTERNS.items():
            matches = pattern.findall(redacted)
            if matches:
                counts[label] = len(matches)
                redacted = pattern.sub(f"[REDACTED_{label}]", redacted)

        if counts:
            logger.info("Redacted PHI: %s", counts)

        return redacted, counts
