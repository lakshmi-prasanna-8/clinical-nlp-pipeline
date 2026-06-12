from nlp.phi_redactor import PHIRedactor


class TestPHIRedactor:
    def test_redacts_ssn(self):
        redactor = PHIRedactor(enabled=True)
        text = "Patient SSN is 123-45-6789."
        redacted, counts = redactor.redact(text)
        assert "123-45-6789" not in redacted
        assert "SSN" in counts

    def test_redacts_phone(self):
        redactor = PHIRedactor(enabled=True)
        text = "Contact patient at 555-123-4567."
        redacted, counts = redactor.redact(text)
        assert "555-123-4567" not in redacted

    def test_redacts_email(self):
        redactor = PHIRedactor(enabled=True)
        text = "Email patient at john.doe@example.com for follow-up."
        redacted, counts = redactor.redact(text)
        assert "john.doe@example.com" not in redacted
        assert "EMAIL" in counts

    def test_disabled_redactor_passthrough(self):
        redactor = PHIRedactor(enabled=False)
        text = "SSN 123-45-6789"
        redacted, counts = redactor.redact(text)
        assert redacted == text
        assert counts == {}

    def test_clinical_text_unaffected(self):
        redactor = PHIRedactor(enabled=True)
        text = "Patient presents with chest pain and shortness of breath."
        redacted, counts = redactor.redact(text)
        assert "chest pain" in redacted
