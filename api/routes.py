from __future__ import annotations

import logging
import os

from fastapi import APIRouter, HTTPException
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
from starlette.responses import Response

from api.schemas import ExtractRequest, ExtractResponse, HealthResponse
from nlp.pipeline import ClinicalNLPPipeline
from monitoring.prometheus_metrics import (
    EXTRACTION_REQUESTS, EXTRACTION_LATENCY, ENTITIES_EXTRACTED,
)

logger = logging.getLogger(__name__)
router = APIRouter()

_pipeline = None


def get_pipeline() -> ClinicalNLPPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = ClinicalNLPPipeline()
    return _pipeline


@router.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(
        status="ok",
        spacy_model=os.getenv("SPACY_MODEL", "en_core_web_sm"),
        ner_model=os.getenv("HF_NER_MODEL", "d4data/biomedical-ner-all"),
        phi_redaction_enabled=os.getenv("ENABLE_PHI_REDACTION", "true").lower() == "true",
    )


@router.post("/extract", response_model=ExtractResponse)
async def extract(request: ExtractRequest):
    """
    Extract structured medical entities from a clinical note.
    Returns PHI-redacted text, entities with confidence scores,
    and a prior-authorization summary.
    """
    try:
        pipeline = get_pipeline()
        result = pipeline.process(request.text)
    except Exception as e:
        logger.exception("Extraction failed: %s", e)
        raise HTTPException(status_code=500, detail=str(e))

    EXTRACTION_REQUESTS.inc()
    EXTRACTION_LATENCY.observe(result.latency_ms / 1000)
    ENTITIES_EXTRACTED.inc(len(result.entities))

    return ExtractResponse(
        redacted_text=result.redacted_text,
        phi_redactions=result.phi_redactions,
        entities=result.entities,
        entity_counts=result.entity_counts,
        entity_types_found=result.entity_types_found,
        prior_auth_summary=result.prior_auth_summary,
        latency_ms=result.latency_ms,
    )


@router.get("/metrics")
async def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
