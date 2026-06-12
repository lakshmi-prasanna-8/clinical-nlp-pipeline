from nlp.prior_auth import build_prior_auth_summary


SAMPLE_ENTITIES = [
    {"text": "hypertension", "label": "DISEASE_DISORDER", "start": 0, "end": 12, "score": 0.9},
    {"text": "lisinopril", "label": "MEDICATION", "start": 20, "end": 30, "score": 0.95},
    {"text": "chest pain", "label": "SIGN_SYMPTOM", "start": 40, "end": 50, "score": 0.85},
    {"text": "blood pressure", "label": "LAB_VALUE", "start": 60, "end": 74, "score": 0.7},
]


class TestPriorAuthSummary:
    def test_groups_entities_correctly(self):
        summary = build_prior_auth_summary(SAMPLE_ENTITIES)
        assert "hypertension" in summary.diagnoses
        assert "lisinopril" in summary.medications
        assert "chest pain" in summary.symptoms
        assert "blood pressure" in summary.lab_values

    def test_no_diagnosis_flag(self):
        entities = [e for e in SAMPLE_ENTITIES if e["label"] != "DISEASE_DISORDER"]
        summary = build_prior_auth_summary(entities)
        assert "NO_DIAGNOSIS_FOUND" in summary.flags

    def test_no_treatment_flag(self):
        entities = [e for e in SAMPLE_ENTITIES if e["label"] not in ("MEDICATION", "THERAPEUTIC_PROCEDURE", "DIAGNOSTIC_PROCEDURE")]
        summary = build_prior_auth_summary(entities)
        assert "NO_TREATMENT_FOUND" in summary.flags

    def test_completeness_score(self):
        summary = build_prior_auth_summary(SAMPLE_ENTITIES)
        d = summary.to_dict()
        assert 0 <= d["completeness_score"] <= 1

    def test_empty_entities(self):
        summary = build_prior_auth_summary([])
        assert summary.diagnoses == []
        assert "NO_DIAGNOSIS_FOUND" in summary.flags
        assert "NO_TREATMENT_FOUND" in summary.flags
