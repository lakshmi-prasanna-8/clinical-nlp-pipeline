from __future__ import annotations
from pydantic import BaseModel, Field


class ExtractRequest(BaseModel):
    text: str = Field(..., min_length=10, max_length=10000, description="Clinical note text")

    class Config:
        json_schema_extra = {
            "example": {
                "text": "Patient is a 67-year-old male presenting with chest pain and shortness of breath. History of hypertension, currently on lisinopril 10mg once daily. Recommend cardiology referral."
            }
        }


class EntityModel(BaseModel):
    text: str
    label: str
    start: int
    end: int
    score: float


class PriorAuthSummaryModel(BaseModel):
    diagnoses: list[str]
    medications: list[str]
    procedures: list[str]
    symptoms: list[str]
    lab_values: list[str]
    history: list[str]
    flags: list[str]
    completeness_score: float


class ExtractResponse(BaseModel):
    redacted_text: str
    phi_redactions: dict
    entities: list[EntityModel]
    entity_counts: dict
    entity_types_found: int
    prior_auth_summary: PriorAuthSummaryModel
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    spacy_model: str
    ner_model: str
    phi_redaction_enabled: bool
