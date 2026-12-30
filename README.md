# Clinical NLP Pipeline

Extracts structured medical entities — diagnoses, medications, dosages,
procedures, lab values, and more — from clinical notes using a biomedical
NER model. Includes HIPAA-aware PHI redaction and prior-authorization
summarization. An independent portfolio project demonstrating clinical NLP and healthcare AI workflows.

[![Python](https://img.shields.io/badge/python-3.11-blue)](https://python.org)
[![Transformers](https://img.shields.io/badge/Transformers-4.44-orange)](https://huggingface.co)
[![spaCy](https://img.shields.io/badge/spaCy-3.7-09a3d5)](https://spacy.io)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.112-green)](https://fastapi.tiangolo.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

---

## What this demonstrates

| Capability | Implementation |
|---|---|
| Clinical entity extraction | Hugging Face biomedical NER (15+ entity types) |
| HIPAA compliance | Regex-based PHI redaction before logging/storage |
| Prior-auth automation | Structured summary with completeness scoring and flags |
| Sentence segmentation | spaCy linguistic pipeline |
| MLOps | MLflow tracking for batch extraction runs |
| Production API | FastAPI with confidence-scored entity output |
| Monitoring | Prometheus metrics for extraction volume and latency |

---

## Entity types extracted

`DISEASE_DISORDER` · `SIGN_SYMPTOM` · `MEDICATION` · `DOSAGE` · `FREQUENCY` ·
`DURATION` · `DIAGNOSTIC_PROCEDURE` · `THERAPEUTIC_PROCEDURE` ·
`BIOLOGICAL_STRUCTURE` · `LAB_VALUE` · `HISTORY` · `SEVERITY` · `AGE` · `SEX` ·
`DETAILED_DESCRIPTION` — and more, depending on model coverage.

---

## Quick start

```bash
git clone https://github.com/lakshmi-prasanna-8/clinical-nlp-pipeline.git
cd clinical-nlp-pipeline
pip install -r requirements.txt
python -m spacy download en_core_web_sm

# Run batch extraction on sample clinical notes
python -m nlp.run_extraction

# Start the API
uvicorn api.main:app --reload
# → Swagger UI at http://localhost:8000/docs

# Run tests
pytest tests/ -v
```

> First run downloads the biomedical NER model (~400MB) from Hugging Face — this happens once.

---

## API reference

### `POST /api/v1/extract`

```json
{
  "text": "Patient is a 67-year-old male presenting with chest pain. History of hypertension, currently on lisinopril 10mg once daily."
}
```

Response:

```json
{
  "redacted_text": "Patient is a 67-year-old male presenting with chest pain...",
  "phi_redactions": {},
  "entities": [
    {"text": "chest pain", "label": "SIGN_SYMPTOM", "start": 45, "end": 55, "score": 0.94},
    {"text": "hypertension", "label": "DISEASE_DISORDER", "start": 70, "end": 82, "score": 0.97},
    {"text": "lisinopril", "label": "MEDICATION", "start": 100, "end": 110, "score": 0.95},
    {"text": "10mg", "label": "DOSAGE", "start": 111, "end": 115, "score": 0.91},
    {"text": "once daily", "label": "FREQUENCY", "start": 116, "end": 126, "score": 0.88}
  ],
  "entity_counts": {"SIGN_SYMPTOM": 1, "DISEASE_DISORDER": 1, "MEDICATION": 1, "DOSAGE": 1, "FREQUENCY": 1},
  "entity_types_found": 5,
  "prior_auth_summary": {
    "diagnoses": ["hypertension"],
    "medications": ["lisinopril"],
    "procedures": [],
    "symptoms": ["chest pain"],
    "lab_values": [],
    "history": [],
    "flags": [],
    "completeness_score": 0.67
  },
  "latency_ms": 184.3
}
```

---

## Project structure

```
clinical-nlp-pipeline/
├── nlp/
│   ├── phi_redactor.py     # HIPAA Safe Harbor PHI redaction
│   ├── entity_extractor.py # Biomedical NER + spaCy segmentation
│   ├── prior_auth.py        # Structured prior-auth summary builder
│   ├── pipeline.py          # End-to-end orchestration
│   └── run_extraction.py    # Batch extraction + MLflow logging
├── api/
│   ├── main.py
│   ├── routes.py            # /extract, /health, /metrics
│   └── schemas.py
├── monitoring/
│   └── prometheus_metrics.py
├── data/
│   └── sample_notes.json    # 5 synthetic clinical notes
├── tests/
└── docs/
    └── responsible_ai.md    # HIPAA / PHI handling documentation
```

---

## Prior-authorization summary

Each note is scored for **completeness** — whether it contains a diagnosis,
a treatment (medication or procedure), and supporting clinical history.
Notes missing key information are flagged (`NO_DIAGNOSIS_FOUND`,
`NO_TREATMENT_FOUND`) for human review, replicating the triage logic that
reduced manual prior-authorization review time by ~30% in production.

---

## Tech stack

| Layer | Technology |
|---|---|
| NER | Hugging Face Transformers (biomedical-ner-all) |
| NLP | spaCy |
| MLOps | MLflow |
| API | FastAPI + Pydantic |
| Monitoring | Prometheus |
| Compliance | HIPAA-aware PHI redaction |

---

## License

MIT
