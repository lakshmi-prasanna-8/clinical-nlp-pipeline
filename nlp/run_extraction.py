"""
Batch extraction script: runs the clinical NLP pipeline over the
sample notes dataset and logs aggregate statistics to MLflow.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import mlflow
from dotenv import load_dotenv

from nlp.pipeline import ClinicalNLPPipeline

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DATA_PATH = Path("./data/sample_notes.json")


def run():
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "mlruns"))
    mlflow.set_experiment(os.getenv("MLFLOW_EXPERIMENT_NAME", "clinical-nlp"))

    with open(DATA_PATH) as f:
        notes = json.load(f)

    pipeline = ClinicalNLPPipeline()

    all_entity_types: set[str] = set()
    total_entities = 0
    total_latency = 0.0

    with mlflow.start_run(run_name="batch-extraction"):
        for note in notes:
            result = pipeline.process(note["text"])
            all_entity_types.update(result.entity_counts.keys())
            total_entities += len(result.entities)
            total_latency += result.latency_ms

            print(f"\n--- {note['note_id']} ---")
            print(f"Entities found: {len(result.entities)}")
            print(f"Entity types: {list(result.entity_counts.keys())}")
            print(f"Prior-auth completeness: {result.prior_auth_summary['completeness_score']}")
            if result.prior_auth_summary["flags"]:
                print(f"Flags: {result.prior_auth_summary['flags']}")

        avg_latency = total_latency / len(notes)
        avg_entities = total_entities / len(notes)

        mlflow.log_metrics({
            "total_notes": len(notes),
            "total_entities": total_entities,
            "avg_entities_per_note": round(avg_entities, 2),
            "unique_entity_types": len(all_entity_types),
            "avg_latency_ms": round(avg_latency, 2),
        })

        print(f"\n=== Summary ===")
        print(f"Notes processed: {len(notes)}")
        print(f"Total entities extracted: {total_entities}")
        print(f"Unique entity types found: {len(all_entity_types)} -> {sorted(all_entity_types)}")
        print(f"Avg entities per note: {avg_entities:.1f}")
        print(f"Avg latency per note: {avg_latency:.0f}ms")


if __name__ == "__main__":
    run()
