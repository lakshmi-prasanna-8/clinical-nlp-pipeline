from __future__ import annotations

import logging
import os

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

load_dotenv()
logging.basicConfig(level=getattr(logging, os.getenv("LOG_LEVEL", "INFO").upper()))

from api.routes import router

app = FastAPI(
    title="Clinical NLP Pipeline",
    description=(
        "Extracts structured medical entities (diagnoses, medications, dosages, "
        "procedures, lab values) from clinical notes using a biomedical NER model. "
        "Includes HIPAA-aware PHI redaction and prior-authorization summarization."
    ),
    version="1.0.0",
)

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.include_router(router, prefix="/api/v1")


@app.get("/")
async def root():
    return {
        "service": "Clinical NLP Pipeline",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/api/v1/health",
    }
