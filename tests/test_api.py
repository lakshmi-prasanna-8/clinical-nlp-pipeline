import pytest
from unittest.mock import MagicMock, patch
from httpx import AsyncClient, ASGITransport

from api.main import app
from nlp.pipeline import ClinicalNLPResult


MOCK_RESULT = ClinicalNLPResult(
    redacted_text="Patient presents with chest pain.",
    phi_redactions={},
    entities=[
        {"text": "chest pain", "label": "SIGN_SYMPTOM", "start": 20, "end": 30, "score": 0.92}
    ],
    entity_counts={"SIGN_SYMPTOM": 1},
    entity_types_found=1,
    prior_auth_summary={
        "diagnoses": [], "medications": [], "procedures": [],
        "symptoms": ["chest pain"], "lab_values": [], "history": [],
        "flags": ["NO_DIAGNOSIS_FOUND", "NO_TREATMENT_FOUND"],
        "completeness_score": 0.33,
    },
    latency_ms=120.5,
)


@pytest.mark.asyncio
async def test_health():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/api/v1/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


@pytest.mark.asyncio
async def test_extract():
    mock_pipeline = MagicMock()
    mock_pipeline.process.return_value = MOCK_RESULT

    with patch("api.routes.get_pipeline", return_value=mock_pipeline):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post(
                "/api/v1/extract",
                json={"text": "Patient presents with chest pain and shortness of breath."}
            )
    assert resp.status_code == 200
    data = resp.json()
    assert "entities" in data
    assert "prior_auth_summary" in data
    assert data["entity_types_found"] == 1


@pytest.mark.asyncio
async def test_extract_validation():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post("/api/v1/extract", json={"text": "short"})
    assert resp.status_code == 422


@pytest.mark.asyncio
async def test_metrics():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/api/v1/metrics")
    assert resp.status_code == 200
    assert b"clinical_extraction_requests_total" in resp.content
