"""
End-to-end clinical NLP pipeline: PHI redaction -> entity extraction
-> prior-auth summary. Single entry point used by the API.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass

from nlp.phi_redactor import PHIRedactor
from nlp.entity_extractor import ClinicalEntityExtractor
from nlp.prior_auth import build_prior_auth_summary

logger = logging.getLogger(__name__)


@dataclass
class ClinicalNLPResult:
    redacted_text: str
    phi_redactions: dict
    entities: list[dict]
    entity_counts: dict
    entity_types_found: int
    prior_auth_summary: dict
    latency_ms: float


class ClinicalNLPPipeline:
    def __init__(self, min_score: float = 0.5):
        enable_phi = os.getenv("ENABLE_PHI_REDACTION", "true").lower() == "true"
        self.redactor = PHIRedactor(enabled=enable_phi)
        self.extractor = ClinicalEntityExtractor(min_score=min_score)

    def process(self, text: str) -> ClinicalNLPResult:
        t0 = time.perf_counter()

        redacted_text, phi_counts = self.redactor.redact(text)

        # Run extraction on original text (redaction is for logging/storage,
        # not for clinical interpretation which needs the real values)
        extraction = self.extractor.extract(text)
        summary = build_prior_auth_summary(extraction["entities"])

        latency_ms = (time.perf_counter() - t0) * 1000

        logger.info(
            "Processed note: %d entities across %d types in %.0fms",
            len(extraction["entities"]), extraction["entity_types_found"], latency_ms
        )

        return ClinicalNLPResult(
            redacted_text=redacted_text,
            phi_redactions=phi_counts,
            entities=extraction["entities"],
            entity_counts=extraction["entity_counts"],
            entity_types_found=extraction["entity_types_found"],
            prior_auth_summary=summary.to_dict(),
            latency_ms=latency_ms,
        )
