# Responsible AI & HIPAA Compliance

## PHI handling

This pipeline includes a regex-based PHI redactor covering several
HIPAA Safe Harbor identifier categories (SSN, phone, email, dates, MRN, ZIP).

**Important:** regex alone cannot reliably catch all 18 Safe Harbor
identifiers — particularly patient names, geographic subdivisions smaller
than a state, and free-text identifiers. Production deployments must layer
this with a dedicated PII/PHI NER model such as:
- Microsoft Presidio
- AWS Comprehend Medical
- Philter (UCSF)

## Data flow

1. Raw clinical text is received via the API.
2. PHI redaction runs immediately, before any logging.
3. Entity extraction runs on the original text (required for clinical accuracy).
4. Only the redacted text and extracted structured entities are persisted
   or logged — never the raw note with PHI intact.

## Model transparency

- Every extracted entity includes a confidence score.
- Entities below the configured threshold (default 0.5) are discarded.
- The prior-authorization summary includes a `flags` field highlighting
  missing information (e.g., `NO_DIAGNOSIS_FOUND`) for human review —
  the model never makes an authorization decision itself.

## Audit trail

All batch extraction runs are logged to MLflow with aggregate statistics
(entity counts, latency, entity type coverage) for monitoring model
performance over time without storing patient-level data in experiment logs.

## Sample data disclosure

All clinical notes in `data/sample_notes.json` are synthetic, written for
this project, and do not represent real patients.
