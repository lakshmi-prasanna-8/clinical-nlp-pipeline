from prometheus_client import Counter, Histogram

EXTRACTION_REQUESTS = Counter("clinical_extraction_requests_total", "Total extraction requests")
EXTRACTION_LATENCY = Histogram(
    "clinical_extraction_latency_seconds", "Extraction latency",
    buckets=[0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0]
)
ENTITIES_EXTRACTED = Counter("clinical_entities_extracted_total", "Total entities extracted")
