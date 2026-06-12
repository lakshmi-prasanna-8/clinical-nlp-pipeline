"""
Clinical entity extraction using a Hugging Face biomedical NER model
(d4data/biomedical-ner-all) plus spaCy for sentence segmentation and
general linguistic features.

Extracts 15+ structured medical entity types:
  - DISEASE_DISORDER, SIGN_SYMPTOM, MEDICATION, DOSAGE, FREQUENCY,
    DURATION, LAB_VALUE, DIAGNOSTIC_PROCEDURE, THERAPEUTIC_PROCEDURE,
    BIOLOGICAL_STRUCTURE, AGE, SEX, HISTORY, SEVERITY, DETAILED_DESCRIPTION,
    and more — depending on model coverage.

Mirrors production pipeline at Aetna processing enterprise-scale
clinical notes and claims documents.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, asdict

logger = logging.getLogger(__name__)

_nlp_pipeline = None
_spacy_model = None


@dataclass
class Entity:
    text: str
    label: str
    start: int
    end: int
    score: float

    def to_dict(self) -> dict:
        return asdict(self)


def _get_hf_pipeline():
    """Lazy-load the Hugging Face biomedical NER pipeline."""
    global _nlp_pipeline
    if _nlp_pipeline is None:
        from transformers import pipeline
        model_name = os.getenv("HF_NER_MODEL", "d4data/biomedical-ner-all")
        logger.info("Loading biomedical NER model: %s", model_name)
        _nlp_pipeline = pipeline(
            "ner",
            model=model_name,
            aggregation_strategy="simple",
        )
    return _nlp_pipeline


def _get_spacy_model():
    """Lazy-load the spaCy model for sentence segmentation."""
    global _spacy_model
    if _spacy_model is None:
        import spacy
        model_name = os.getenv("SPACY_MODEL", "en_core_web_sm")
        try:
            _spacy_model = spacy.load(model_name)
        except OSError:
            logger.warning(
                "spaCy model '%s' not found. Run: python -m spacy download %s",
                model_name, model_name
            )
            _spacy_model = spacy.blank("en")
    return _spacy_model


class ClinicalEntityExtractor:
    """
    Extracts structured medical entities from clinical text.

    Usage:
        extractor = ClinicalEntityExtractor()
        result = extractor.extract("Patient presents with chest pain...")
        print(result["entities"])
    """

    def __init__(self, min_score: float = 0.5):
        self.min_score = min_score

    def extract(self, text: str) -> dict:
        """
        Extract entities and sentence segments from clinical text.

        Returns:
            {
                "entities": [Entity, ...],
                "entity_counts": {label: count, ...},
                "sentence_count": int,
                "entity_types_found": int,
            }
        """
        entities = self._extract_entities(text)
        sentences = self._segment_sentences(text)

        entity_counts: dict[str, int] = {}
        for ent in entities:
            entity_counts[ent.label] = entity_counts.get(ent.label, 0) + 1

        return {
            "entities": [e.to_dict() for e in entities],
            "entity_counts": entity_counts,
            "sentence_count": len(sentences),
            "entity_types_found": len(entity_counts),
        }

    def _extract_entities(self, text: str) -> list[Entity]:
        pipeline = _get_hf_pipeline()
        raw_results = pipeline(text)

        entities = []
        for r in raw_results:
            if r["score"] >= self.min_score:
                entities.append(Entity(
                    text=r["word"],
                    label=r["entity_group"],
                    start=r["start"],
                    end=r["end"],
                    score=round(float(r["score"]), 4),
                ))
        return entities

    def _segment_sentences(self, text: str) -> list[str]:
        nlp = _get_spacy_model()
        doc = nlp(text)
        if doc.has_annotation("SENT_START"):
            return [sent.text.strip() for sent in doc.sents]
        # Fallback: naive split
        return [s.strip() for s in text.split(".") if s.strip()]
